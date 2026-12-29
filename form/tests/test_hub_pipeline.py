"""The pose pipeline on real encoded video: a live track, a re-score from the stream after the row (the
side view read by RTMPose both times, the other by MediaPipe's full and heavy models), the hub's absolute time
and the view in the track, and the video deleted after its export and re-score when retention is none. Live, the hub's
model runs on the newest picture, so the overlay a camera page draws never waits behind a backlog (a page's
pose was 20 s to minutes old when the model fell behind). A view whose page's browser reads the pose keeps the
page's landmarks as its live track.

The pictures are rendered here (a moving figure on a plain wall, encoded by libx264 the way a browser
encoder's Annex B output arrives), one test's from a still of a rower: there is no camera in the tests."""

import io
import itertools
import json
import multiprocessing as mp
import queue
import socket
import tarfile
import time
from pathlib import Path

import av
import numpy as np
import pytest

from rowform import framing
from rowform.hub import pipeline, webpose
from rowform.hub.export import export
from rowform.hub.keep import LOOK_EVERY_S, Quiet
from rowform.hub.pipeline import (Recording, TrackSink, _newest_first, live_worker, page_landmarks, rescore,
                                  spool_pictures)
from rowform.hub.protocol import H264_DELTA, H264_KEY, JPEG, Frame
from rowform.hub.spool import read_meta
from rowform.hub.video import FrameDecoder
from rowform.track import JOINT_NAMES, read_csv

from conftest import FIXTURES, SHUT_LID

T0_MS = 1_800_000_000_000.0
FPS = 30
W, H = 640, 360
# Landmark messages a camera page sent while Chrome read the Navy rowing video (fixtures/README.md).
KP = [json.loads(line) for line in (Path(__file__).parent / "fixtures" / "navy-browser-kp.jsonl").read_text().splitlines()]


def picture(i: int) -> np.ndarray:
    img = np.full((H, W, 3), 200, np.uint8)
    x = 100 + i * 6
    img[100:260, x : x + 60] = (40, 40, 160)  # a body-sized block that moves right
    return img


def encode(n: int, picture=picture) -> list[tuple[int, bytes]]:
    """H.264 Annex B access units from n pictures, a keyframe every second, as WebCodecs delivers them."""
    out = av.open(io.BytesIO(), "w", format="h264")
    stream = out.add_stream("libx264", rate=FPS)
    (stream.height, stream.width), stream.pix_fmt = picture(0).shape[:2], "yuv420p"
    stream.options = {"preset": "ultrafast", "tune": "zerolatency", "g": str(FPS), "bf": "0"}
    units = []
    for i in range(n):
        frame = av.VideoFrame.from_ndarray(picture(i), format="bgr24")
        frame.pts = i
        for packet in stream.encode(frame):
            units.append((H264_KEY if packet.is_keyframe else H264_DELTA, bytes(packet)))
    for packet in stream.encode(None):
        units.append((H264_KEY if packet.is_keyframe else H264_DELTA, bytes(packet)))
    return units


@pytest.fixture(scope="module")
def stream():
    return encode(60)


def test_decoder_returns_each_picture_with_its_own_capture_time(stream):
    dec = FrameDecoder()
    got = []
    for i, (kind, payload) in enumerate(stream):
        got += dec.decode(kind, T0_MS + i * 33.3, payload)
    assert len(got) == 60
    assert [round(t - T0_MS, 1) for t, _ in got[:3]] == [0.0, 33.3, 66.6]
    assert got[0][1].shape == (H, W, 3)
    assert abs(float(got[0][1][150, 120, 0]) - 40) < 25  # the block is where it was drawn (blue channel)


def test_decoder_skips_pictures_until_a_keyframe_then_recovers(stream):
    dec = FrameDecoder()
    assert dec.decode(*stream[5][:1], T0_MS, stream[5][1]) == []
    first = dec.decode(stream[0][0], T0_MS, stream[0][1])
    assert len(first) == 1


def test_decoder_reads_jpeg_fallback_frames():
    import cv2

    ok, buf = cv2.imencode(".jpg", picture(0))
    (t, img), = FrameDecoder().decode(JPEG, T0_MS, buf.tobytes())
    assert t == T0_MS and img.shape == (H, W, 3)


def test_decoding_a_picture_without_keeping_it_leaves_the_next_one_whole(stream):
    """The live process decodes every picture of a backlog, since each refers to the one before, but needs only
    the last as an image."""
    dec = FrameDecoder()
    for i, (kind, payload) in enumerate(stream[:9]):
        assert dec.decode(kind, T0_MS + i, payload, keep=False) == []
    (t, img), = dec.decode(stream[9][0], T0_MS + 9, stream[9][1])
    assert t == T0_MS + 9
    x = 100 + 9 * 6  # where picture(9) drew the block
    assert abs(float(img[150, x + 30, 0]) - 40) < 25  # inside the block (blue channel)
    assert abs(float(img[150, x - 30, 0]) - 200) < 25  # the wall just left of it


def frame_msgs(stream):
    return [("frame", kind, T0_MS + i * 1000 / FPS, 0.0, payload) for i, (kind, payload) in enumerate(stream)]


def test_a_backlog_is_decoded_from_its_last_keyframe(stream):
    keys = [i for i, (kind, _) in enumerate(stream) if kind == H264_KEY]
    assert keys == [0, 30]  # a keyframe each second, as the page sends
    frames, reset, stop = _newest_first(frame_msgs(stream))
    assert [m[2] for m in frames] == [T0_MS + i * 1000 / FPS for i in range(30, 60)]
    assert reset and not stop  # the decoder starts again at that keyframe


def test_a_backlog_without_a_newer_keyframe_continues_the_stream(stream):
    frames, reset, _ = _newest_first(frame_msgs(stream)[31:40])
    assert len(frames) == 9 and not reset


def test_a_reset_drops_what_came_before_it_and_a_stop_ends_the_backlog(stream):
    msgs = frame_msgs(stream)
    frames, reset, stop = _newest_first(msgs[31:35] + [("reset",)] + msgs[30:33] + [("stop",)] + msgs[33:36])
    assert [m[2] for m in frames] == [m[2] for m in msgs[30:33]]
    assert reset and stop


def test_the_live_model_runs_on_the_newest_picture_of_a_backlog(stream):
    """The overlay's lag: a page sees the pose of the newest picture, not one queued seconds earlier."""
    inq, outq = queue.Queue(), queue.Queue()
    for i, (kind, payload) in enumerate(stream):
        inq.put(("frame", kind, T0_MS + i * 1000 / FPS, time.time() * 1000.0, payload))
    inq.put(("stop",))
    live_worker(inq, outq, T0_MS, "full")
    said = []
    while not outq.empty():
        said.append(outq.get())
    assert [m[1] for m in said if m[0] == "lm"] == [T0_MS + 59 * 1000 / FPS]  # one model run, on the last picture
    (stats,) = [m[1] for m in said if m[0] == "stats"]
    assert stats["received"] == 60 and stats["skipped"] == 59 and stats["model_fps"] > 0


def test_each_picture_the_hubs_model_reads_says_whether_it_was_black(tmp_path):
    """On three rows of Dec 25-27, 2026 a side laptop filming with its lid shut sent black pictures all through, and
    the hub took them for an empty room. Each reading of the hub's live model now says whether its picture was black,
    and the recording's hint says so once a second of them was."""
    import cv2

    lit = cv2.imread(str(FIXTURES / "navy-finish.jpg"))
    said = {}
    for name, image in (("shut lid", SHUT_LID), ("lit", lit)):
        inq, outq = queue.Queue(), queue.Queue()
        for i, (kind, payload) in enumerate(encode(15, lambda i: image)):
            inq.put(("frame", kind, T0_MS + i * 1000 / FPS, time.time() * 1000.0, payload))
        inq.put(("stop",))
        live_worker(inq, outq, T0_MS, "full")
        said[name] = [m for m in (outq.get() for _ in range(outq.qsize())) if m[0] == "lm"]
    (_, when, shape, lm, dark), = said["shut lid"]
    assert dark is True and lm is None
    assert said["lit"][0][4] is False
    rec = Recording("side", T0_MS, tmp_path, model="full")
    for i in range(40):  # 1.3 s of the shut lid's readings
        rec.add_pose(when + i * 1000 / FPS, shape, lm, source="hub", dark=dark)
    assert rec.look["hint"] == framing.BLACK
    assert rec.finish(timeout=10)


def test_the_side_view_is_read_by_rtmpose_live_and_after_the_row(tmp_path):
    """From the side MediaPipe loses the rower, so the hub reads that view with RTMPose throughout, and the
    track says so. The film is the Navy video's finish, held still for a second."""
    import cv2

    image = cv2.imread(str(Path(__file__).parent / "fixtures" / "navy-finish.jpg"))[:, 150:]  # the back off the edge
    film = encode(15, lambda i: image[:, : image.shape[1] // 2 * 2])
    rec = Recording("side", T0_MS, tmp_path)
    for i, (kind, payload) in enumerate(film):
        rec.feed(Frame(kind, T0_MS + i * 1000 / FPS, payload))
    assert rec.finish(timeout=180)
    live = read_csv(rec.paths.track)
    assert live.meta["model"] == "rtmpose-m" and live.meta["pose_source"] == "hub"
    rescore(rec.paths.meta, tmp_path, keep="none")
    track = read_csv(rec.paths.track)
    assert track.meta["model"] == "rtmpose-m" and track.meta["rescored"] == "1" and len(track) == 15
    for got in (live, track):
        assert np.isfinite(got.joint("right_hip")).all()  # MediaPipe's full model finds nobody in this picture
        assert got.joint("right_hip")[-1] == pytest.approx([235 - 150, 299], abs=30)  # the heavy track's hip; the thigh is 130 long


def test_the_front_left_view_is_read_by_the_same_model_as_the_side_one(tmp_path):
    """The side view built out of both cameras is only as good as both readings: on a recorded row MediaPipe's
    front-left torso put its catch about 10 degrees off."""
    assert Recording("front45", T0_MS, tmp_path).model == "rtmpose-m"


def test_a_row_is_filmed_exported_rescored_and_its_video_deleted(tmp_path, stream):
    rec = Recording("front45", T0_MS, tmp_path, model="full")
    for i, (kind, payload) in enumerate(stream):
        rec.feed(Frame(kind, T0_MS + i * 1000 / FPS, payload))
    assert rec.finish(timeout=180)

    live = read_csv(rec.paths.track)
    assert live.meta["view"] == "front45" and live.meta["model"] == "full"
    assert float(live.meta["t0"]) == pytest.approx(T0_MS / 1000, abs=0.001)  # absolute hub time of t = 0
    # Fed faster than real time, the live model skips to the newest picture: a gappy track ending on the last one.
    assert live.t[-1] == pytest.approx(59 / FPS, abs=0.001)
    assert rec.live_stats["received"] == 60 and rec.live_stats["frame"] == f"{W}x{H}"
    assert read_meta(rec.paths.meta)["state"] == "pending"
    assert rec.paths.spool.exists()  # the only copy of the film until it is re-scored

    export(rec.paths.spool, tmp_path)  # the hub's first turn after the row (rowform.hub.export)
    rescore(rec.paths.meta, tmp_path, model="full", keep="none")
    heavy = read_csv(rec.paths.track)
    assert heavy.meta["rescored"] == "1" and len(heavy) == 60  # the re-score sees every picture
    assert heavy.t[1] - heavy.t[0] == pytest.approx(1 / FPS, abs=0.001)
    assert not rec.paths.spool.exists() and not rec.paths.meta.exists()


def test_keep_week_leaves_the_video_after_the_rescore(tmp_path, stream):
    rec = Recording("side", T0_MS, tmp_path, model="full")
    for i, (kind, payload) in enumerate(stream[:30]):
        rec.feed(Frame(kind, T0_MS + i * 1000 / FPS, payload))
    rec.finish(timeout=180)
    rescore(rec.paths.meta, tmp_path, model="full", keep="week")
    assert rec.paths.spool.exists()
    assert read_meta(rec.paths.meta)["state"] == "rescored"


# -- a row that starts during a re-score ------------------------------------------------------------------------
# On m1studio1 on Dec 27, 2026 the afternoon row's re-score ran through the whole evening row: its model and the
# live one shared the GPU, which the re-score's nice level does not reach. The export, the video keep and the
# overnight re-read all wait while a stream reads `recording`; the re-score's every picture now does too.

def filmed(sessions_dir, stream) -> Recording:
    """A row's front-left stream, spooled as the page sent it; the hub's own live model does not read it."""
    rec = Recording("front45", T0_MS, sessions_dir, model="full")
    for i, (kind, payload) in enumerate(stream):
        rec.feed(Frame(kind, T0_MS + i * 1000 / FPS, payload), live=False)
    rec.finish(timeout=60)
    return rec


def next_row_starts(sessions_dir) -> Recording:
    """The next row's side camera, as the hub opens it on the row's first frame: its stream reads `recording`."""
    return Recording("side", T0_MS + 600_000, sessions_dir, model="full")


def looked_every_call():
    ticks = itertools.count(0.0, LOOK_EVERY_S)
    return lambda: next(ticks)


def test_a_rescore_reads_no_picture_while_a_row_that_started_during_it_films(tmp_path, stream, monkeypatch):
    rec = filmed(tmp_path, stream)
    read, rows, waits = [], [], []
    real_open = pipeline.open_reader

    class Watched:
        """The re-score's own model, its reads noted; the next row starts after its 20th picture."""

        def __init__(self, *args, **kwargs):
            self._reader = real_open(*args, **kwargs)

        def __enter__(self):
            self._model = self._reader.__enter__()
            return self

        def __exit__(self, *exc):
            return self._reader.__exit__(*exc)

        @property
        def back(self):
            return self._model.back

        def process(self, t, image):
            lm = self._model.process(t, image)
            read.append(t)
            if len(read) == 20:
                rows.append(next_row_starts(tmp_path))
            return lm

    def sleep(s):
        waits.append(len(read))
        if len(waits) == 3:
            rows[0].finish(timeout=10)  # the next row is over

    monkeypatch.setattr(pipeline, "open_reader", Watched)
    rescore(rec.paths.meta, tmp_path, model="full", keep="week",
            quiet=Quiet(tmp_path, "the re-score", sleep=sleep, clock=looked_every_call()))

    assert waits == [20, 20, 20]  # three looks at a filming row, and not one picture read meanwhile
    track = read_csv(rec.paths.track)
    assert len(read) == 60 and len(track) == 60 and track.meta["rescored"] == "1"  # it went on once the row was over


def test_the_posture_and_moment_steps_read_the_film_only_while_nobody_rows(tmp_path, stream):
    rec = filmed(tmp_path, stream)
    got, rows, waits = [], [], []

    def sleep(s):
        waits.append(len(got))
        if len(waits) == 2:
            rows[0].finish(timeout=10)

    quiet = Quiet(tmp_path, "the re-score", sleep=sleep, clock=looked_every_call())
    for t, image in spool_pictures(rec.paths, T0_MS, quiet):
        got.append(t)
        if len(got) == 10:
            rows.append(next_row_starts(tmp_path))

    assert waits == [10, 10] and len(got) == 60


def test_a_stream_with_nothing_decodable_keeps_its_video_and_live_track(tmp_path):
    rec = Recording("side", T0_MS, tmp_path, model="full")
    rec.feed(Frame(H264_DELTA, T0_MS, b"\x00\x00\x00\x01garbage"))
    rec.finish(timeout=60)
    with pytest.raises(RuntimeError):
        rescore(rec.paths.meta, tmp_path, model="full", keep="none")
    assert rec.paths.spool.exists() and read_meta(rec.paths.meta)["state"] == "pending"


def test_track_sink_writes_whole_files_only(tmp_path):
    sink = TrackSink("side", T0_MS, "full")
    assert not sink.write(tmp_path / "x.pose.csv")  # nothing filmed: no empty track
    sink.add(T0_MS, (H, W, 3), None)
    assert sink.write(tmp_path / "x.pose.csv")
    assert not list(tmp_path.glob("*.part"))


def test_a_track_names_the_computer_whose_clock_stamped_it(tmp_path, monkeypatch):
    # The hub runs beside the PM5 bridge so its frames and the bridge's stroke times share one
    # computer's clock; the track names that computer. macOS can answer with a .local name.
    monkeypatch.setattr(socket, "gethostname", lambda: "m1studio1.local")
    sink = TrackSink("side", T0_MS, "full")
    sink.add(T0_MS, (H, W, 3), None)
    assert sink.write(tmp_path / "side.pose.csv")
    assert read_csv(tmp_path / "side.pose.csv").meta["clock"] == "m1studio1"


# -- the pose read in the page's own browser ------------------------------------
def test_a_pages_landmarks_become_a_track_row_in_pixels():
    first = KP[0]  # left shoulder (MediaPipe landmark 11): x 0.288, y 0.2793 of 1280x720, visibility 0.9995
    row = page_landmarks(first["lm"], first["wl"], first["w"], first["h"])
    assert row[JOINT_NAMES.index("left_shoulder")] == pytest.approx([368.64, 201.096, 0.9995, -0.0093, -0.4409, 0.1443])
    assert row[JOINT_NAMES.index("right_heel")][:3] == pytest.approx([663.808, 523.152, 0.9632])  # landmark 30
    assert page_landmarks([], [], first["w"], first["h"]) is None  # nobody in the picture


def browser_landmarks(i):
    return page_landmarks(KP[i]["lm"], KP[i]["wl"], KP[i]["w"], KP[i]["h"])


def test_a_row_read_in_the_browser_is_the_live_track_and_the_hubs_model_never_starts(tmp_path, stream):
    rec = Recording("side", T0_MS, tmp_path, model="full")
    for i, (kind, payload) in enumerate(stream[:30]):
        t = T0_MS + i * 1000 / FPS
        rec.feed(Frame(kind, t, payload), live=False)
        rec.add_pose(t, (720, 1280), browser_landmarks(i))
    assert mp.active_children() == []  # no pose process of the hub's
    assert rec.finish(timeout=60)
    track = read_csv(rec.paths.track)
    assert track.meta["pose_source"] == "browser" and len(track) == 30
    assert track.joint("left_shoulder")[0] == pytest.approx([368.6, 201.1])  # KP[0]'s, in pixels
    assert rec.paths.spool.exists()  # the film stays for the heavy re-score after the row


def test_each_pose_gives_the_side_camera_its_hint_and_the_bodys_hinge(tmp_path):
    """The captain: "This thing could potentially actually track my posture", and "the camera could also give
    suggestions about repositioning, directly in the view". Whichever model read a pose, the recording keeps
    what the newest one says, for the camera page to draw."""
    rec = Recording("side", T0_MS, tmp_path, model="full")
    rec.add_pose(T0_MS, (720, 1280), browser_landmarks(0))
    # KP[0]'s side nearer the camera (right), in pixels: shoulder (329, 207), hip (356, 399).
    # Hinge atan(-27 / 192) = -8 (leaning back).
    assert rec.look["posture"] == pytest.approx({"hinge": -8.0}, abs=0.5)
    assert rec.look["hint"] is None
    # Then nobody in view: the hint holds a second before it shows, so not at half a second, but at 1.3 s.
    for i in range(1, 16):
        rec.add_pose(T0_MS + i * 1000 / FPS, (720, 1280), None)
    assert rec.look == {"hint": None, "posture": None}
    for i in range(16, 40):
        rec.add_pose(T0_MS + i * 1000 / FPS, (720, 1280), None)
    assert rec.look == {"hint": framing.NOBODY, "posture": None}
    assert rec.finish(timeout=10)


def test_the_live_hinge_keeps_to_the_side_most_pictures_name_the_nearer(tmp_path):
    """RTMPose gives no depth, so picture by picture its scores name the nearer side, and on the Navy video cut
    at the hips (fixtures/README.md) they name the far side in 30 of 157 pictures. A hinge read from the
    far side's shoulder and hip jumps a few degrees, so the live hinge reads the side most pictures named."""
    track = read_csv(Path(__file__).parent / "fixtures" / "navy-feet-cut.pose.csv")
    rec = Recording("side", T0_MS, tmp_path, model="rtmpose-m")

    def hinge(i: int, side: str) -> float:
        # The rower faces the right of the picture.
        (sx, sy), (hx, hy) = track.joint(f"{side}_shoulder")[i], track.joint(f"{side}_hip")[i]
        return float(np.degrees(np.arctan2(sx - hx, hy - sy)))

    read = []
    for i in range(len(track)):
        landmarks = np.concatenate([track.xy[i], track.vis[i][:, None], track.world[i]], axis=1)
        rec.add_pose(T0_MS + track.t[i] * 1000, (track.height, track.width), landmarks)
        got = rec.look["posture"]
        read.append(got and min(("right", "left"), key=lambda side: abs(hinge(i, side) - got["hinge"])))
    # The clip opens on two seconds filmed from the front quarter, where the hinge is foreshortened and none is read.
    assert read[10] is None
    # The near side is the right. The first 14 pictures name the left; from the 40th on, the hinge is always
    # the right side's, though 16 of those pictures alone name the left.
    assert set(read[40:]) == {"right"}
    assert rec.finish(timeout=10)


def test_a_row_whose_page_takes_over_from_the_hub_keeps_one_track_in_time_order(tmp_path, stream):
    """The page's model was still loading when filming began, so the hub's model read the first second; the
    hub's landmarks for those frames reach the track after the page's for the frames that follow."""
    rec = Recording("front45", T0_MS, tmp_path, model="full")
    for i, (kind, payload) in enumerate(stream):
        t = T0_MS + i * 1000 / FPS
        if i < 30:
            rec.feed(Frame(kind, t, payload), live=True)
        else:
            rec.feed(Frame(kind, t, payload), live=False)
            rec.add_pose(t, (H, W), page_landmarks(KP[i - 30]["lm"], KP[i - 30]["wl"], W, H))
    assert rec.finish(timeout=180)
    track = read_csv(rec.paths.track)
    assert track.meta["pose_source"] == "browser+hub"
    # The hub's model skips to the newest picture of what piled up, so it read some of its 30 frames, the last always.
    assert 30 < len(track) <= 60
    assert track.t[-31] == pytest.approx(29 / FPS, abs=0.001) and track.t[-30] == pytest.approx(30 / FPS, abs=0.001)
    assert (track.t[1:] > track.t[:-1]).all()


def test_a_package_that_does_not_match_its_published_hash_is_refused(tmp_path):
    """The hub serves this package's JavaScript to the camera pages, so an altered copy must never land."""
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w:gz") as tar:
        for member, _ in webpose.FILES.values():
            data = b"export const PoseLandmarker = null;"
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="integrity"):
        webpose.unpack(blob.getvalue(), tmp_path / "web")
    assert not (tmp_path / "web").exists()
