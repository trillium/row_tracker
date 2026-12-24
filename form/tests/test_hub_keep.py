"""Keeping every row's video, small: `--keep compressed` re-encodes each finished stream on the Mac's hardware
(rowform.hub.keep), checks the copy by decoding it, and only then deletes the spool.

The asks (ROT-75, Dec 23): "the videos can be compressed so that they are not as large afterwards", "keeping the
video of me doing this thing, especially having two angles, would let us run the same data with the joint points
as well", "it must not slow the live hub"; and, for low disk, "delete the oldest rows' video first". The pictures
are rendered here and encoded by libx264 as a browser's encoder delivers them; their stamps are real hub stamps
(fixtures/README.md). The HEVC encode and decode are the computer's own VideoToolbox, as on the hub's computer."""

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from rowform import cli
from rowform.hub import keep
from rowform.hub.export import export
from rowform.hub.gate import CaptureGate
from rowform.hub.pipeline import Recording, rescore, spool_pictures
from rowform.hub.protocol import JPEG, Frame
from rowform.hub.server import Hub
from rowform.hub.spool import Paths, read_meta, read_spool, write_meta
from rowform.hub.video import pictures
from rowform.track import read_csv

from conftest import FIXTURES
from test_hub_export import STAMPS, mp4_pictures, spool_of
from test_hub_pipeline import FPS, T0_MS, encode, picture
from test_hub_server import FakeRecording, until

pytestmark = pytest.mark.skipif("hevc_videotoolbox" not in av.codecs_available,
                                reason="the keep step needs the Mac's VideoToolbox HEVC encoder")


@pytest.fixture(scope="module")
def units():
    return encode(60)  # a keyframe every 30 pictures


def frames_of(units, stamps):
    return [Frame(kind, t, payload) for (kind, payload), t in zip(units, stamps)]


def rescored(sessions, frames, view="side"):
    """A stream the hub has re-scored: its spool and meta in .spool, its track beside them."""
    paths = spool_of(sessions, frames, view=view, state="rescored", rescored_at=time.time(),
                     exported_at=time.time())
    paths.track.write_text("t,x\n")
    return paths


def noisy(i: int) -> np.ndarray:
    """A textured wall, so quality changes the bytes (a plain one costs the same at any quality)."""
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (0, 0), 2)
    return np.roll(base, i * 4, axis=1)


# -- the copy ----------------------------------------------------------------------------------------------

def test_the_copy_is_hevc_hvc1_with_every_picture_and_the_spools_stamps(tmp_path, units):
    # Five times in two seconds this real recording's stamps stepped back by 2.2 to 4.9 s.
    stamps = STAMPS["side-clock-moving"]
    paths = spool_of(tmp_path, frames_of(units, stamps))

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    assert done.frames == 60 and done.left_out == 0
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps]
    assert b"hvc1" in done.video.read_bytes()
    with av.open(str(done.video)) as video:
        assert video.streams.video[0].codec_context.name == "hevc"
    got = mp4_pictures(done.video)
    assert len(got) == 60
    times = [t for t, _ in got]
    assert all(b > a for a, b in zip(times, times[1:]))  # an MP4's clock only goes forward, whatever the stamps did
    assert not list((tmp_path / "video").glob("*.part"))


def test_the_copy_looks_like_the_spools_pictures(tmp_path, units):
    stamps = STAMPS["front45-steady"]
    paths = spool_of(tmp_path, frames_of(units[30:60], stamps))

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    for (when, want), (kept_when, got) in zip(pictures(paths.spool), pictures(done.video)):
        assert kept_when == when
        assert np.abs(want.astype(int) - got.astype(int)).mean() < 6


def test_a_picture_without_its_keyframe_is_left_out_as_the_export_leaves_it(tmp_path, units):
    stamps = STAMPS["front45-steady"]
    paths = spool_of(tmp_path, frames_of(units[25:55], stamps))  # five deltas, then a keyframe

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    assert (done.frames, done.left_out) == (25, 5)
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps[5:]]
    assert len(mp4_pictures(done.video)) == 25


def test_a_jpeg_spool_is_kept_too(tmp_path):
    stamps = STAMPS["front45-steady"]
    jpegs = [cv2.imencode(".jpg", picture(i))[1].tobytes() for i in range(len(stamps))]
    paths = spool_of(tmp_path, [Frame(JPEG, t, j) for t, j in zip(stamps, jpegs)], view="front45")

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    assert done.frames == 30
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps]


def test_the_quality_is_the_one_the_encoder_applies_not_one_it_ignores(tmp_path, monkeypatch):
    """PyAV leaves the command line's q:v unused; the constant quality takes effect through the QSCALE flag."""
    film = encode(30, noisy)
    stamps = STAMPS["front45-steady"]
    paths = spool_of(tmp_path, frames_of(film, stamps))
    size = {}
    for quality in (20, 55, 90):
        monkeypatch.setattr(keep, "QUALITY", quality)
        size[quality] = keep.compress_spool(paths.spool, tmp_path / f"q{quality}").bytes
    assert size[20] < size[55] < size[90]
    assert size[90] > 3 * size[20]


def test_keyframes_are_at_most_ten_seconds_apart_and_not_the_cameras_one_a_second(tmp_path, monkeypatch):
    """The interval keeps the copy small (the ask above). Which pictures become keyframes is not fixed:
    VideoToolbox adds its own while another program encodes video, 22 in all in this film beside three such
    programs. The longest stretch without one still tells the 10 s asked for from the camera's one a second."""
    n = 650
    film = encode(n)
    asked = set()
    real = keep._encoder

    def encoder(*args):
        stream = real(*args)
        asked.add(stream.codec_context.gop_size)
        return stream

    monkeypatch.setattr(keep, "_encoder", encoder)
    paths = spool_of(tmp_path, [Frame(kind, T0_MS + i * 1000 / FPS, payload) for i, (kind, payload) in enumerate(film)])

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    with av.open(str(done.video)) as video:
        keyframes = [i for i, p in enumerate(video.demux(video=0)) if p.size and p.is_keyframe]
    longest = max(b - a for a, b in zip(keyframes, keyframes[1:] + [n]))
    assert asked == {10 * FPS}
    assert keyframes[0] == 0 and FPS < longest <= 10 * FPS


def test_a_copy_looks_whether_a_row_started_before_its_passes_and_while_it_decodes_the_copy(tmp_path):
    """It must not slow the live hub: the spool's reads, the encode and the check of the copy all stop for a row."""
    film = encode(250)
    paths = spool_of(tmp_path, [Frame(kind, T0_MS + i * 1000 / FPS, payload) for i, (kind, payload) in enumerate(film)])
    part, stamps_part = (tmp_path / "video" / f"{paths.spool.stem}.{ext}.part" for ext in ("mp4", "timestamps.txt"))
    phase = []

    def look():
        # The stamps file is written once the encode is done; the .part appears with its first picture.
        phase.append("check" if stamps_part.exists() else "encode" if part.exists() else "before")

    keep.compress_spool(paths.spool, tmp_path / "video", pause=look)

    # One look at the start, then three (pictures 0, 100, 200) in each of the frame_num pass and the stamp pass.
    assert phase.count("before") == 7
    assert phase.count("encode") == 2  # pictures 100 and 200 of the encode
    assert phase.count("check") == 3  # pictures 0, 100 and 200 of the copy


def test_a_jpeg_spool_is_looked_at_as_often_before_the_encode(tmp_path):
    n = 150
    jpegs = [cv2.imencode(".jpg", picture(i % 30))[1].tobytes() for i in range(n)]
    paths = spool_of(tmp_path, [Frame(JPEG, T0_MS + i * 1000 / FPS, j) for i, j in enumerate(jpegs)], view="front45")
    part = tmp_path / "video" / f"{paths.spool.stem}.mp4.part"
    before = []

    keep.compress_spool(paths.spool, tmp_path / "video", pause=lambda: before.append(1) if not part.exists() else None)

    assert len(before) == 4  # the start, the count of pictures (100), the stamp pass (0 and 100)


def test_a_copy_that_decodes_short_is_refused_and_leaves_nothing(tmp_path, units, monkeypatch):
    """The check is the decode of the copy: an encoder that drops a picture must not pass."""
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    real = av.container.OutputContainer.mux
    lost = keep._ticks(STAMPS["side-clock-moving"])[6]

    def lossy(self, packet):
        if packet.pts != lost:  # the seventh picture never reaches the file, on the software retry too
            real(self, packet)

    monkeypatch.setattr(av.container.OutputContainer, "mux", lossy)
    with pytest.raises(keep.KeepError, match=r"decodes to \d+ pictures, the spool holds 60"):
        keep.compress_spool(paths.spool, tmp_path / "video")
    assert not any((tmp_path / "video").iterdir())


def test_a_stream_the_hardware_decoder_cannot_read_goes_through_the_software_one(tmp_path, units, monkeypatch):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    real = keep._context

    def context(codec, hardware):
        if hardware:
            raise av.error.FFmpegError(1, "VideoToolbox could not start")
        return real(codec, hardware)

    monkeypatch.setattr(keep, "_context", context)

    done = keep.compress_spool(paths.spool, tmp_path / "video")

    assert done.frames == 60


# -- the job -----------------------------------------------------------------------------------------------

def test_a_kept_stream_moves_its_meta_beside_the_video_and_its_spool_goes(tmp_path, units):
    paths = rescored(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))

    done = keep.keep_stream(paths.meta, tmp_path)

    assert not paths.spool.exists() and not paths.meta.exists()
    meta = read_meta(done.meta)
    assert done.meta == tmp_path / "video" / paths.meta.name
    assert meta["state"] == "kept" and meta["kept_bytes"] == done.video.stat().st_size and meta["kept_frames"] == 60
    assert meta["keep_settings"] == {"codec": "hevc_videotoolbox", "tag": "hvc1", "quality": 55,
                                     "keyframe_every_s": 10, "decoder": "videotoolbox"}
    assert paths.track.exists()  # the track and the rest of the row stay


def test_a_copy_that_fails_leaves_the_spool_and_its_meta_and_says_why(tmp_path, units):
    """A recording whose picture size changes cannot be one video: the spool is the only copy and stays."""
    small = encode(30, lambda i: picture(i)[:, :320])
    big = frames_of(units[:30], STAMPS["front45-steady"])
    later = [Frame(k, t + 5000, p) for (k, p), t in zip(small, STAMPS["front45-steady"])]
    paths = rescored(tmp_path, big + later)
    before = paths.spool.read_bytes()

    with pytest.raises(keep.KeepError, match="changes size"):
        keep.keep_stream(paths.meta, tmp_path)

    assert paths.spool.read_bytes() == before
    meta = read_meta(paths.meta)
    assert meta["state"] == "rescored" and "changes size" in meta["keep_error"]
    assert not any((tmp_path / "video").iterdir())


def test_a_stream_not_yet_rescored_is_never_deleted(tmp_path, units):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]), state="pending")

    with pytest.raises(keep.KeepError, match="not re-scored"):
        keep.keep_stream(paths.meta, tmp_path)

    assert paths.spool.exists() and paths.meta.exists()


def test_the_job_waits_while_a_stream_reads_recording_and_runs_after(tmp_path, units):
    paths = rescored(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    live = spool_of(tmp_path, frames_of(units[:30], STAMPS["front45-steady"]), view="front45", state="recording")

    # The command start_keep runs, with its log in a pipe so the test knows when the job has begun to wait.
    proc = subprocess.Popen([sys.executable, "-m", "rowform", "--sessions-dir", str(tmp_path), "hub", "keep",
                             str(paths.meta)], stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stderr:  # the libraries' own noise comes first
            if "waits for it to end" in line:
                break
        else:
            pytest.fail("the job ended without saying it waited")
        assert proc.poll() is None
        assert paths.spool.exists() and not (tmp_path / "video").exists()
        write_meta(Paths.from_meta(tmp_path, live.meta), state="pending")  # the row is over
        assert proc.wait(timeout=300) == 0
    finally:
        proc.kill()
    assert not paths.spool.exists()
    assert (tmp_path / "video" / f"{paths.spool.stem}.mp4").exists()


def test_the_job_is_its_own_process_in_the_background_band(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.append(cmd))
    keep.start_keep(tmp_path / ".spool" / "a-hub-side.json", tmp_path)
    cmd = seen[0]
    assert cmd[:3] == ["taskpolicy", "-b", "nice"] and cmd[3:5] == ["-n", "20"]
    assert cmd[-3:] == ["hub", "keep", str(tmp_path / ".spool" / "a-hub-side.json")]


def test_row_form_keep_copies_a_spool_by_hand_and_leaves_it(tmp_path, units, capsys):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]), state="rescored")

    cli.main(["--sessions-dir", str(tmp_path), "keep", str(paths.spool.parent), "--out", str(tmp_path / "out")])

    assert paths.spool.exists() and paths.meta.exists()
    assert read_meta(tmp_path / "out" / paths.meta.name)["state"] == "kept"
    assert "60 pictures" in capsys.readouterr().out


# -- reading the kept video -----------------------------------------------------------------------------------

def test_pictures_from_a_kept_video_have_the_spools_stamps(tmp_path, units):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    done = keep.compress_spool(paths.spool, tmp_path / "video")

    assert [t for t, _ in pictures(done.video)] == [t for t, _ in pictures(paths.spool)] == STAMPS["side-clock-moving"]


def test_a_stamps_file_that_does_not_match_its_video_is_refused(tmp_path, units):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    done = keep.compress_spool(paths.spool, tmp_path / "video")
    lines = done.timestamps.read_text().splitlines()
    done.timestamps.write_text("\n".join(lines[:-1]) + "\n")

    with pytest.raises(ValueError, match="holds more pictures than its 59 stamps"):
        list(pictures(done.video))


def test_a_stamps_file_with_a_line_too_many_is_refused_too(tmp_path, units):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    done = keep.compress_spool(paths.spool, tmp_path / "video")
    done.timestamps.write_text(done.timestamps.read_text() + "1800000000000.000\n")

    with pytest.raises(ValueError, match="holds 60 pictures, its stamps file 61"):
        list(pictures(done.video))


def test_a_kept_row_can_be_rescored_again_by_row_form_hub_rescore(tmp_path):
    """The Navy video's finish, held still for a second: the track from the kept copy lands where the spool's does."""
    image = cv2.imread(str(FIXTURES / "navy-finish.jpg"))[:, 150:]
    film = encode(15, lambda i: image[:, : image.shape[1] // 2 * 2])
    rec = Recording("side", T0_MS, tmp_path)
    for i, (kind, payload) in enumerate(film):
        rec.feed(Frame(kind, T0_MS + i * 1000 / FPS, payload))
    assert rec.finish(timeout=180)
    rescore(rec.paths.meta, tmp_path, keep="compressed")
    assert rec.paths.spool.exists()  # compressed deletes nothing itself
    from_spool = read_csv(rec.paths.track)

    export(rec.paths.spool, tmp_path)  # the hub's first turn after the row
    kept = keep.keep_stream(rec.paths.meta, tmp_path)
    cli.main(["--sessions-dir", str(tmp_path), "hub", "rescore", str(kept.meta)])

    again = read_csv(rec.paths.track)
    assert again.meta["rescored"] == "1" and len(again) == len(from_spool) == 15
    assert again.joint("right_hip")[-1] == pytest.approx(from_spool.joint("right_hip")[-1], abs=8)
    assert read_meta(kept.meta)["state"] == "kept"
    assert len(list(spool_pictures(Paths.from_meta(tmp_path, kept.meta), T0_MS))) == 15


# -- free space ---------------------------------------------------------------------------------------------

def test_below_the_floor_the_oldest_kept_videos_go_and_nothing_else(tmp_path):
    video = tmp_path / "video"
    video.mkdir()
    names = ["20261201T060000-hub-side", "20261202T060000-hub-side", "20261203T060000-hub-side"]
    names_started = {n: i * 86_400_000 for i, n in enumerate(names)}
    for name in names:
        (video / f"{name}.mp4").write_bytes(b"v" * 400_000)
        (video / f"{name}.timestamps.txt").write_text("1.0\n")
        started = 1_800_000_000_000 + names_started[name]
        (video / f"{name}.json").write_text(json.dumps({"state": "kept", "kept_bytes": 400_000, "started_ms": started}))
    safe = [tmp_path / ".spool" / "20261204T060000-hub-side.spool", tmp_path / "20261201T060000-hub-side.pose.csv",
            tmp_path / "20261201T060000-hub-side.posture.json", tmp_path / "20261201T060000-hub-side.moments.json",
            tmp_path / "20261201T060000-joined.json"]
    safe[0].parent.mkdir()
    for p in safe:
        p.write_bytes(b"x" * 1000)

    def used():
        return sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())

    total = used() + 300_000  # a disk with 300 kB free; the floor wants 1 MB
    floor = 1_000_000

    removed = keep.enforce_floor(tmp_path, floor=floor, free=lambda _: total - used())

    assert {p.name for p in removed} == {f"{n}.{ext}" for n in names[:2] for ext in ("mp4", "timestamps.txt")}
    assert (video / f"{names[2]}.mp4").exists()  # the newest row's video stays: the floor was cleared by two
    assert read_meta(video / f"{names[0]}.json")["state"] == "video_deleted"
    assert all(p.exists() for p in safe)  # a spool, track, posture, moments and joined session are never touched
    assert total - used() >= floor


def test_the_newest_row_keeps_both_views_videos_whatever_the_floor_says(tmp_path):
    """The captain's low-disk answer: recent rows stay, the earliest lose their pictures."""
    video = tmp_path / "video"
    video.mkdir()
    rows = {"20261201T060000-hub-side": 0, "20261201T060001-hub-front45": 1_000,
            "20261203T060000-hub-side": 172_800_000, "20261203T060001-hub-front45": 172_801_000}
    for name, offset in rows.items():
        (video / f"{name}.mp4").write_bytes(b"v" * 1000)
        (video / f"{name}.json").write_text(json.dumps({"state": "kept", "started_ms": 1_800_000_000_000 + offset}))

    removed = keep.enforce_floor(tmp_path, floor=10**12, free=lambda _: 0)  # nothing could ever lift it

    assert {p.name for p in removed if p.suffix == ".mp4"} == {"20261201T060000-hub-side.mp4",
                                                              "20261201T060001-hub-front45.mp4"}
    assert (video / "20261203T060000-hub-side.mp4").exists() and (video / "20261203T060001-hub-front45.mp4").exists()
    status = keep.archive_status(tmp_path, floor=10**12, free=lambda _: 0)
    assert status["kept"] == 2 and status["deletable"] == 0 and status["floor_breached"] is True
    assert status["removed_for_disk"] == 2 and status["removed_for_disk_at"] > 0
    assert status["oldest"] == "20261203T060000-hub-side"


def test_a_disk_with_nothing_left_to_delete_stays_under_the_floor_and_says_so(tmp_path):
    (tmp_path / ".spool").mkdir()
    spool = tmp_path / ".spool" / "20261204T060000-hub-side.spool"
    spool.write_bytes(b"x" * 1000)

    assert keep.enforce_floor(tmp_path, floor=10**9, free=lambda _: 5) == []
    status = keep.archive_status(tmp_path, floor=10**9, free=lambda _: 5)
    assert status["floor_breached"] is True and spool.exists()


def test_the_floor_is_fifty_gigabytes():
    assert keep.FLOOR_BYTES == 50 * 10**9


# -- the hub ---------------------------------------------------------------------------------------------------

class Run:
    """Stands in for a keep, export or re-score process: ends after `seconds`, and leaves in the stream's meta
    what the real one leaves there on success (`effect`)."""

    def __init__(self, ran, meta, seconds=0.05, code=0, effect=None):
        self.ran, self.meta, self.code, self.effect = ran, meta, code, effect
        self.started, self.seconds = time.monotonic(), seconds
        self.ended = None
        ran.append(self)

    def poll(self):
        if self.ended is None and time.monotonic() - self.started >= self.seconds:
            self.ended = time.monotonic()
            if self.effect and not self.code and self.meta.exists():
                write_meta(Paths.from_meta(self.meta.parent.parent, self.meta), **self.effect)
        return self.code if self.ended is not None else None

    def wait(self):
        while self.poll() is None:
            time.sleep(0.005)
        return self.code

    def terminate(self):
        self.ended = self.ended or time.monotonic()


def keep_hub(tmp_path, ran, seconds=0.05, **kw):
    """A hub keeping compressed, its three kinds of process stood in for; `ran` lists them in the order started."""
    FakeRecording.made.clear()
    hub = Hub(tmp_path, keep="compressed", gate=CaptureGate(grace_s=0.0), recording_factory=FakeRecording,
              camera_url=None,
              exporter=lambda meta, _: Run(ran, meta, seconds, effect={"exported_at": 1.0}),
              rescorer=lambda meta, *_: Run(ran, meta, seconds, effect={"state": "rescored"}),
              keeper=lambda meta, _: Run(ran, meta, seconds), **kw)
    hub.export_poll_s = 0.02
    return hub


def kind_of(hub, run):
    return "export" if run.effect == {"exported_at": 1.0} else "rescore" if run.effect else "keep"


async def test_after_a_row_the_exports_come_first_then_the_rescores_and_each_view_is_kept_after_the_join(tmp_path):
    ran = []
    hub = keep_hub(tmp_path, ran)
    hub.gate.update(True)
    await hub.start()
    hub.recordings = {view: FakeRecording(view, 0.0, tmp_path) for view in ("side", "front45")}
    for view in ("side", "front45"):  # the streams' metas, which the real recordings write
        (tmp_path / ".spool").mkdir(exist_ok=True)
        (tmp_path / f"{view}.json").write_text(json.dumps({"state": "pending"}))
    hub.gate.update(False)
    await hub.on_gate(False)

    await until(lambda: len(ran) == 6 and all(j.poll() is not None for j in ran), 5.0)
    assert [(kind_of(hub, j), j.meta.stem) for j in ran] == [
        ("export", "side"), ("export", "front45"), ("rescore", "side"), ("rescore", "front45"),
        ("keep", "side"), ("keep", "front45")]
    first = ran[:4]
    assert all(a.ended <= b.started for a, b in zip(first, first[1:]))  # exports and re-scores one at a time
    await hub.stop()


async def test_a_stream_is_kept_only_once_exported_so_the_two_never_write_one_video(tmp_path, units):
    """A stream a restart finds re-scored but not exported is exported first and its copy follows."""
    left = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]), state="rescored",
                    rescored_at=time.time())
    ran = []
    hub = keep_hub(tmp_path, ran, seconds=0.2)
    await hub.start()

    await until(lambda: len(ran) == 2 and ran[1].poll() is not None, 5.0)
    assert [kind_of(hub, r) for r in ran] == ["export", "keep"]
    assert ran[0].ended <= ran[1].started
    await hub.stop()


async def test_a_restart_drops_a_cut_short_copy_and_keeps_the_streams_still_not_kept(tmp_path, units):
    done = rescored(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    failed = rescored(tmp_path, frames_of(units[:30], STAMPS["front45-steady"]), view="front45")
    write_meta(failed, keep_error="KeepError: the last start's failure")
    (tmp_path / "video").mkdir()
    cut = tmp_path / "video" / f"{done.spool.stem}.mp4.part"
    cut.write_bytes(b"half")
    ran = []
    hub = keep_hub(tmp_path, ran)
    hub.gate.update(False)

    await hub.start()

    await until(lambda: len(ran) == 2)
    assert not cut.exists()
    assert {r.meta.stem for r in ran} == {done.meta.stem, failed.meta.stem}
    await hub.stop()


async def test_a_stream_the_restart_re_scores_is_exported_and_kept_after_its_rescore(tmp_path, units):
    left = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]), state="pending")
    ran = []
    hub = keep_hub(tmp_path, ran)
    await hub.start()

    await until(lambda: len(ran) == 3 and ran[2].poll() is not None, 5.0)
    assert sorted(kind_of(hub, r) for r in ran) == ["export", "keep", "rescore"]
    assert ran[-1].meta == left.meta and kind_of(hub, ran[-1]) == "keep"
    await hub.stop()


async def test_the_floor_is_read_at_start(tmp_path):
    video = tmp_path / "video"
    video.mkdir()
    for name, at in (("20261201T060000-hub-side", 0), ("20261203T060000-hub-side", 172_800_000)):
        (video / f"{name}.mp4").write_bytes(b"v" * 100)
        (video / f"{name}.json").write_text(json.dumps({"state": "kept", "started_ms": 1_800_000_000_000 + at}))
    hub = keep_hub(tmp_path, [], floor_bytes=10**15)  # a floor no disk clears

    await hub.start()

    assert not (video / "20261201T060000-hub-side.mp4").exists()
    assert (video / "20261203T060000-hub-side.mp4").exists()
    await hub.stop()


async def test_status_names_a_stream_whose_copy_failed_as_waiting_with_why(tmp_path, units):
    paths = rescored(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    write_meta(paths, keep_error="KeepError: the copy decodes to 59 pictures, the spool holds 60")
    hub = keep_hub(tmp_path, [], floor_bytes=10**9)

    video = hub.video_status()

    assert video["failed"] == [{"stream": paths.meta.stem,
                                "error": "KeepError: the copy decodes to 59 pictures, the spool holds 60"}]
    assert video["waiting"] == 1 and video["kept"] == 0 and video["floor_gb"] == 1.0


async def test_status_has_a_video_block_only_when_keeping_compressed(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    kept = tmp_path / "video"
    kept.mkdir()
    (kept / "20261201T060000-hub-side.json").write_text(json.dumps({"state": "kept", "kept_bytes": 12_345_678}))
    for mode, has in (("compressed", True), ("none", False)):
        hub = Hub(tmp_path, keep=mode, camera_url=None)
        async with TestClient(TestServer(hub.app())) as client:
            body = await (await client.get("/api/status")).json()
        assert body["keep"] == mode and ("video" in body) is has
        if has:
            assert body["video"]["kept"] == 1 and body["video"]["kept_bytes"] == 12_345_678
            assert body["video"]["failed"] == [] and body["video"]["floor_gb"] == 50.0
            assert body["video"]["oldest"] == "20261201T060000-hub-side"


async def test_a_keep_job_in_the_hub_never_holds_the_rescore_queue(tmp_path, units):
    """The next row's re-score starts while an earlier keep still runs: they do not take turns."""
    ran = []
    hub = keep_hub(tmp_path, ran)
    hub._keeper = lambda meta, _: Run(ran, meta, 30.0)
    paths = rescored(tmp_path, frames_of(units, STAMPS["side-clock-moving"]))
    await hub.start()
    await until(lambda: len(ran) == 1)
    assert hub.keep_running == paths.meta
    other = spool_of(tmp_path, frames_of(units[:30], STAMPS["front45-steady"]), view="front45", state="pending")
    hub._rescore_queue.put_nowait(other.meta)

    await until(lambda: len(ran) == 2 and ran[1].poll() is not None, 3.0)
    assert kind_of(hub, ran[1]) == "rescore" and ran[0].ended is None  # the re-score ran and ended, the keep did not
    await hub.stop()


def test_a_raw_export_of_the_same_name_is_replaced_by_the_smaller_checked_copy(tmp_path):
    """The hub exports the raw MP4 right after the row; the keep job then replaces it ("compressed so that they
    are not as large afterwards")."""
    film = encode(60, noisy)
    paths = rescored(tmp_path, frames_of(film, STAMPS["side-clock-moving"]))
    raw = export(paths.spool, tmp_path)
    raw_bytes = raw.video.stat().st_size

    done = keep.keep_stream(paths.meta, tmp_path)

    assert done.video == raw.video and done.video.stat().st_size < raw_bytes
    assert done.timestamps.read_text() == raw.timestamps.read_text()


def test_a_stream_not_exported_yet_is_not_kept(tmp_path, units):
    paths = spool_of(tmp_path, frames_of(units, STAMPS["side-clock-moving"]), state="rescored")
    with pytest.raises(keep.KeepError, match="no export yet"):
        keep.keep_stream(paths.meta, tmp_path)
    assert paths.spool.exists() and not (tmp_path / "video").exists()
