"""A hub recording as a video: `row form export` copies a spool's pictures into an MP4 without re-encoding them,
each as far from the one before as its stamp says, with every picture's hub time in `<name>.timestamps.txt`; and
the hub runs that same command after each row, one job at a time, at the lowest priority, never while the cameras
film.

The asks (Dec 23): the command "consistent across the runs", "we get our like raw video and then we process it
immediately"; then "I don't want it to block active work. So if, for example, I'm rowing on my stream and the
device is streaming, then I shouldn't be like taking resources away from that." The re-score takes its turn the
same way: on Dec 27, 2026 one ran through a whole row beside the live pose model, on the GPU, which nice does not
reach. The pictures are rendered and encoded here (test_hub_pipeline.encode); their stamps are real hub stamps
(fixtures/README.md)."""

import asyncio
import json
import subprocess
import time

import av
import cv2
import numpy as np
import pytest

from rowform import cli
from rowform.hub.export import export
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import JPEG, Frame
from rowform.hub.server import Hub
from rowform.hub.spool import Paths, SpoolWriter, read_meta, write_meta
from rowform.hub.video import FrameDecoder

from conftest import FIXTURES
from test_hub_pipeline import encode, picture
from test_hub_server import FakeRecording, until

STAMPS = json.loads((FIXTURES / "hub-frame-stamps.json").read_text())


@pytest.fixture(scope="module")
def units():
    return encode(60)  # a keyframe every 30 pictures


def spool_of(sessions_dir, frames, view="side", **meta) -> Paths:
    """A recording's spool and .json as the hub leaves them in sessions/.spool once the row is over."""
    paths = Paths.for_recording(sessions_dir, view, frames[0].capture_ms)
    writer = SpoolWriter(paths)
    for frame in frames:
        writer.write(frame)
    writer.close()
    write_meta(paths, view=view, started_ms=frames[0].capture_ms, **({"state": "pending"} | meta))
    return paths


def mp4_pictures(path) -> list[tuple[float, np.ndarray]]:
    with av.open(str(path)) as video:
        return [(float(f.time), f.to_ndarray(format="bgr24")) for f in video.decode(video=0)]


def gaps_ms(times) -> list[float]:
    return [round((b - a) * 1000, 2) for a, b in zip(times, times[1:])]


def test_a_spool_becomes_an_mp4_of_its_own_pictures_with_each_ones_hub_time_beside_it(tmp_path, units):
    # The hub films from whatever picture arrives once the cameras come on: here five that refer to an
    # earlier keyframe, which no player could show, before the next one.
    stamps = STAMPS["front45-steady"]
    frames = [Frame(kind, t, payload) for (kind, payload), t in zip(units[25:55], stamps)]
    paths = spool_of(tmp_path, frames)

    done = export(paths.spool, tmp_path)

    assert (done.codec, done.frames, done.left_out) == ("h264", 25, 5)
    assert done.video == tmp_path / "video" / f"{paths.spool.stem}.mp4"
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps[5:]]
    pictures = mp4_pictures(done.video)
    decoder = FrameDecoder()  # the hub's own, as the re-score reads the spool
    spooled = [img for f in frames[5:] for _, img in decoder.decode(f.kind, f.capture_ms, f.payload)]
    assert len(pictures) == len(spooled) == 25
    # The very pictures the spool holds: a re-encode would change them.
    assert all(np.array_equal(mine, theirs) for (_, mine), theirs in zip(pictures, spooled))
    # Each picture as far after the one before as its stamp; the two pictures stamped alike 1 ms apart.
    expected = [max(round(b - a, 2), 1.0) for a, b in zip(stamps[5:], stamps[6:])]
    assert gaps_ms([t for t, _ in pictures]) == pytest.approx(expected, abs=0.02)


def test_a_stamp_that_steps_back_keeps_its_time_in_the_file_and_its_place_in_the_video(tmp_path, units):
    # Five times in two seconds this real recording's stamps stepped back by 2.2 to 4.9 s while its
    # pictures kept coming every 33 ms: the hub's clock for that page moved.
    stamps = STAMPS["side-clock-moving"]
    frames = [Frame(kind, t, payload) for (kind, payload), t in zip(units, stamps)]

    done = export(spool_of(tmp_path, frames).spool, tmp_path)

    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps]
    pictures = mp4_pictures(done.video)
    assert len(pictures) == 60  # every picture plays, the stepped-back ones in their place
    steps = [round(b - a, 2) for a, b in zip(stamps, stamps[1:])]
    assert sum(s < 0 for s in steps) == 5
    assert gaps_ms([t for t, _ in pictures]) == pytest.approx([s if s > 0 else 1.0 for s in steps], abs=0.02)


def test_pictures_whose_keyframe_never_reached_the_spool_are_left_out_so_the_mp4_decodes_to_every_picture_it_holds(
        tmp_path, units):
    # kept-row-20261222's front45 stream lost two keyframes: ffprobe decoded 64,466 of the 64,522 pictures it
    # held, the 28 pictures after each lost keyframe referring to a picture nobody had. Here the keyframe
    # that opens the second second goes missing with the pictures just after it, with real hub stamps.
    stamps = STAMPS["side-clock-moving"]
    kept = [u for i, u in enumerate(units) if not 30 <= i < 36]  # the keyframe and the five pictures after it
    frames = [Frame(kind, t, payload) for (kind, payload), t in zip(kept, stamps)]

    done = export(spool_of(tmp_path, frames).spool, tmp_path)

    assert (done.frames, done.left_out) == (30, 24)  # the first second only; the next keyframe is past the end
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps[:30]]
    assert len(mp4_pictures(done.video)) == done.frames == 30


def test_a_picture_lost_mid_second_leaves_the_pictures_after_it_in_the_mp4(tmp_path, units):
    # The real stream also lost single pictures (frame_num stepped by two): a decoder conceals the gap and
    # shows every picture after it, so none of them is left out.
    stamps = STAMPS["side-clock-moving"]
    kept = [u for i, u in enumerate(units) if i != 10]
    frames = [Frame(kind, t, payload) for (kind, payload), t in zip(kept, stamps)]

    done = export(spool_of(tmp_path, frames).spool, tmp_path)

    assert (done.frames, done.left_out) == (59, 0)
    assert len(mp4_pictures(done.video)) == 59


def test_a_jpeg_spool_becomes_a_motion_jpeg_mp4_of_the_same_files(tmp_path):
    """The page sends JPEG where the browser has no H.264 encoder (/camera?codec=jpeg forces it)."""
    stamps = STAMPS["front45-steady"]
    jpegs = [cv2.imencode(".jpg", picture(i))[1].tobytes() for i in range(len(stamps))]

    done = export(spool_of(tmp_path, [Frame(JPEG, t, j) for t, j in zip(stamps, jpegs)], view="front45").spool,
                  tmp_path)

    assert (done.codec, done.frames, done.left_out) == ("mjpeg", 30, 0)
    with av.open(str(done.video)) as video:
        assert [bytes(p) for p in video.demux(video=0) if p.size] == jpegs
    assert done.timestamps.read_text().splitlines() == [f"{t:.3f}" for t in stamps]


@pytest.mark.parametrize("target", ["spool", "json", "spool folder", "sessions folder"])
def test_row_form_export_takes_a_spool_its_json_or_a_folder(tmp_path, units, capsys, target):
    stamps = STAMPS["front45-steady"]
    paths = spool_of(tmp_path, [Frame(kind, t, payload) for (kind, payload), t in zip(units[30:60], stamps)])
    named = {"spool": paths.spool, "json": paths.meta, "spool folder": paths.spool.parent,
             "sessions folder": tmp_path}[target]

    cli.main(["--sessions-dir", str(tmp_path), "export", str(named)])

    video = tmp_path / "video" / f"{paths.spool.stem}.mp4"
    assert len(mp4_pictures(video)) == 30
    assert video.with_suffix(".timestamps.txt").read_text().splitlines() == [f"{t:.3f}" for t in stamps]
    assert "30 pictures" in capsys.readouterr().out
    meta = read_meta(paths.meta)
    assert meta["video"] == str(video) and meta["video_frames"] == 30 and meta["exported_at"] > 0


# -- the hub's turn after the row ---------------------------------------------------------------------------

class Job:
    """Stands in for the hub's export or re-score process: it runs for `seconds` unless stopped, and notes in
    `ran` when it started and ended."""

    def __init__(self, ran: list, kind: str, meta, seconds: float):
        self.ran, self.kind, self.name = ran, kind, meta.stem
        self.started, self.seconds = time.monotonic(), seconds
        self.code = None
        ran.append(self)

    def poll(self):
        if self.code is None and time.monotonic() - self.started >= self.seconds:
            self.code, self.ended = 0, time.monotonic()
        return self.code

    def wait(self):
        while self.poll() is None:
            time.sleep(0.005)
        return self.code

    def terminate(self):
        if self.code is None:
            self.code, self.ended = -15, time.monotonic()


def lane_hub(tmp_path, ran, export_s=0.1, rescore_s=0.1, grace_s=0.0):
    FakeRecording.made.clear()
    hub = Hub(tmp_path, gate=CaptureGate(grace_s=grace_s), recording_factory=FakeRecording, camera_url=None,
              exporter=lambda meta, _: Job(ran, "export", meta, export_s),
              rescorer=lambda meta, *_: Job(ran, "rescore", meta, rescore_s))
    hub.export_poll_s = 0.02
    return hub


@pytest.mark.parametrize("filming", ["PM5 connected", "a recording still open"])
async def test_an_export_waits_while_the_cameras_film_and_runs_once_they_stop(tmp_path, units, filming):
    # A stream from an earlier row, not yet a video, as the hub finds it when it restarts mid-row.
    stamps = STAMPS["front45-steady"]
    left = spool_of(tmp_path, [Frame(kind, t, payload) for (kind, payload), t in zip(units[30:60], stamps)],
                    state="rescored", rescored_at=time.time())
    ran = []
    hub = lane_hub(tmp_path, ran)
    if filming == "PM5 connected":
        hub.gate.update(True)
    else:
        hub.recordings = {"side": FakeRecording("side", stamps[0], tmp_path)}
    await hub.start()

    await asyncio.sleep(0.3)  # fifteen looks at the cameras
    assert ran == []
    hub.gate.update(False)
    hub.recordings = {}
    await until(lambda: ran and ran[0].poll() == 0)
    assert [(j.kind, j.name) for j in ran] == [("export", left.meta.stem)]
    await hub.stop()


@pytest.mark.parametrize("filming", ["PM5 connected", "a recording still open"])
async def test_a_rescore_waits_while_the_cameras_film_and_starts_once_they_stop(tmp_path, units, filming):
    # A stream from an earlier row, exported but not re-scored, as the hub finds it when it restarts mid-row.
    stamps = STAMPS["front45-steady"]
    left = spool_of(tmp_path, [Frame(kind, t, payload) for (kind, payload), t in zip(units[30:60], stamps)],
                    exported_at=time.time())
    ran = []
    hub = lane_hub(tmp_path, ran)
    if filming == "PM5 connected":
        hub.gate.update(True)
    else:
        hub.recordings = {"side": FakeRecording("side", stamps[0], tmp_path)}
    await hub.start()

    await asyncio.sleep(0.3)  # fifteen looks at the cameras
    assert ran == []
    hub.gate.update(False)
    hub.recordings = {}
    await until(lambda: ran and ran[0].poll() == 0)
    assert [(j.kind, j.name) for j in ran] == [("rescore", left.meta.stem)]
    await hub.stop()


async def test_after_a_row_both_exports_run_first_then_the_rescores_one_job_at_a_time(tmp_path):
    ran = []
    hub = lane_hub(tmp_path, ran)
    hub.gate.update(True)
    await hub.start()
    hub.recordings = {view: FakeRecording(view, 0.0, tmp_path) for view in ("side", "front45")}
    hub.gate.update(False)
    await hub.on_gate(False)  # the PM5 is gone: the row is over

    await until(lambda: len(ran) == 4 and all(j.poll() is not None for j in ran))
    assert [(j.kind, j.name) for j in ran] == [("export", "side"), ("export", "front45"),
                                              ("rescore", "side"), ("rescore", "front45")]
    assert all(a.ended <= b.started for a, b in zip(ran, ran[1:]))  # never two at once
    await hub.stop()


async def test_a_row_that_starts_during_an_export_stops_it_and_it_runs_again_after(tmp_path, units):
    stamps = STAMPS["front45-steady"]
    left = spool_of(tmp_path, [Frame(kind, t, payload) for (kind, payload), t in zip(units[30:60], stamps)],
                    state="rescored", rescored_at=time.time())
    ran = []
    hub = lane_hub(tmp_path, ran, export_s=0.5)
    await hub.start()
    await until(lambda: len(ran) == 1)

    hub.gate.update(True)  # the PM5 connects: the next row begins
    await until(lambda: ran[0].code is not None)
    assert ran[0].code == -15  # stopped, not left to finish beside the row
    await asyncio.sleep(0.2)
    assert len(ran) == 1
    hub.gate.update(False)
    await until(lambda: len(ran) == 2 and ran[1].poll() == 0)
    assert ran[1].name == left.meta.stem
    await hub.stop()


async def test_the_hub_exports_with_row_form_export_at_the_lowest_priority_then_lets_retention_go(
        tmp_path, units, monkeypatch):
    stamps = STAMPS["front45-steady"]
    left = spool_of(tmp_path, [Frame(kind, t, payload) for (kind, payload), t in zip(units[30:60], stamps)],
                    state="rescored", rescored_at=time.time())
    commands = []
    real_popen = subprocess.Popen

    def popen(cmd, *args, **kwargs):
        commands.append(cmd)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    hub = Hub(tmp_path, keep="none", gate=CaptureGate(grace_s=0.0), recording_factory=FakeRecording, camera_url=None,
              rescorer=lambda *a: Job([], "rescore", a[0], 0.0))
    hub.export_poll_s = 0.05
    await hub.start()

    await until(lambda: not left.spool.exists(), seconds=60)
    await hub.stop()
    assert not left.spool.exists() and not left.meta.exists()  # keep none: the stream goes once its MP4 exists
    (cmd,) = commands
    # macOS's background band (CPU, disk and network after everything else), and the last nice level.
    assert cmd[:5] == ["taskpolicy", "-b", "nice", "-n", "20"]
    assert cmd[6:] == ["-m", "rowform", "--sessions-dir", str(tmp_path), "export", str(left.meta)]
    video = tmp_path / "video" / f"{left.spool.stem}.mp4"
    assert len(mp4_pictures(video)) == 30
    assert video.with_suffix(".timestamps.txt").read_text().splitlines() == [f"{t:.3f}" for t in stamps]
