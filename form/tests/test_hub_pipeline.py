"""The pose pipeline on real encoded video: a live full-model track, a heavy re-score from the stream after
the row, the hub's absolute time and the view in the track, and the video deleted after the re-score when
retention is none. Live, the model runs on the newest picture, so the overlay a camera page draws never waits
behind a backlog (a page's pose was 20 s to minutes old when the model fell behind).

The pictures are rendered here (a moving figure on a plain wall, encoded by libx264 the way a browser
encoder's Annex B output arrives): there is no camera in the tests."""

import io
import queue
import socket
import time

import av
import numpy as np
import pytest

from rowform.hub.pipeline import Recording, TrackSink, _newest_first, live_worker, rescore
from rowform.hub.protocol import H264_DELTA, H264_KEY, JPEG, Frame
from rowform.hub.spool import read_meta
from rowform.hub.video import FrameDecoder
from rowform.track import read_csv

T0_MS = 1_800_000_000_000.0
FPS = 30
W, H = 640, 360


def picture(i: int) -> np.ndarray:
    img = np.full((H, W, 3), 200, np.uint8)
    x = 100 + i * 6
    img[100:260, x : x + 60] = (40, 40, 160)  # a body-sized block that moves right
    return img


def encode(n: int) -> list[tuple[int, bytes]]:
    """H.264 Annex B access units from n pictures, a keyframe every second, as WebCodecs delivers them."""
    out = av.open(io.BytesIO(), "w", format="h264")
    stream = out.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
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


def test_the_live_model_runs_on_the_newest_picture_of_a_backlog(tmp_path, stream):
    """The overlay's lag: a page sees the pose of the newest picture, not one queued seconds earlier."""
    inq, outq = queue.Queue(), queue.Queue()
    for i, (kind, payload) in enumerate(stream):
        inq.put(("frame", kind, T0_MS + i * 1000 / FPS, time.time() * 1000.0, payload))
    inq.put(("stop",))
    live_worker(inq, outq, "side", T0_MS, str(tmp_path / "side.pose.csv"), "full")
    said = []
    while not outq.empty():
        said.append(outq.get())
    assert [m[1] for m in said if m[0] == "pose"] == [T0_MS + 59 * 1000 / FPS]  # one model run, on the last picture
    (stats,) = [m[1] for m in said if m[0] == "stats"]
    assert stats["received"] == 60 and stats["skipped"] == 59 and stats["model_fps"] > 0
    track = read_csv(tmp_path / "side.pose.csv")
    assert len(track) == 1 and track.t[0] == pytest.approx(59 / FPS, abs=0.001)


def test_a_row_is_filmed_rescored_and_its_video_deleted(tmp_path, stream):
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
