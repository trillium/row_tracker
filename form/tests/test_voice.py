"""`row form voice`: a kept row's sound rebuilt from the Talon and Handy recordings.

Intents (the user's ask and the approved plan): gather audio and text from the recording computer, place each
clip by its write time and length, read the two clocks' offset, check it against the PM5's strokes, mix it
under the kept video with the pictures copied, and run only on m1studio1.

fixtures/voice_readings.json holds readings of a real row: names, tags, write times, lengths, loudness every
50 ms, Handy's log lines, picture stamps and stroke messages. It holds no sound and no dictation (only the short
Talon commands that name its files), so the tests make sound of the recorded length (noise at the recorded
loudness, or a tone).
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from rowform import cli
from rowform.clip.job import Writer
from rowform.hub.spool import read_meta
from rowform.join.pm5 import PM5Stroke, hub_times
from rowform.voice import VoiceError, gather, job, mix, place, strokefit

READINGS = json.loads((Path(__file__).parent / "fixtures" / "voice_readings.json").read_text())
TALON = {Path(t["name"]).stem.rsplit("-", 1)[-1]: t for t in READINGS["talon"]}
HANDY = {Path(h["name"]).stem[6:]: h for h in READINGS["handy"]}
ROW = "20261223T163200"
STAMPS = READINGS["stamps_ms"]


def write_audio(path: Path, samples: np.ndarray, tags: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    codec, container = ("flac", "flac") if path.suffix == ".flac" else ("pcm_s16le", "wav")
    with av.open(str(path), "w", format=container) as out:
        stream = out.add_stream(codec, rate=16000, layout="mono")
        out.metadata.update(tags or {})
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
        for at in range(0, len(pcm), 4096):
            frame = av.AudioFrame.from_ndarray(pcm[None, at:at + 4096], format="s16", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base = 16000, at, Fraction(1, 16000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))


def tone(samples: int) -> np.ndarray:
    return 0.3 * np.sin(2 * np.pi * 440 * np.arange(samples) / 16000)


def at_loudness(level_db: list[int], samples: int) -> np.ndarray:
    level = np.repeat(10 ** (np.array(level_db) / 20), 800)
    level = np.pad(level, (0, samples - len(level)), mode="edge")
    return level * np.random.default_rng(0).standard_normal(samples)


def recording_computer(home: Path) -> None:
    """The recordings and records, where Talon and Handy keep them."""
    month = home / ".talon" / "recordings" / "2026-12"
    for t in TALON.values():
        path = month / t["name"].removeprefix("talon/")
        write_audio(path, tone(t["samples"]), t["tags"])
        os.utime(path, (t["written"], t["written"]))
    handy = home / "Library" / "Application Support" / "com.pais.handy"
    for h in HANDY.values():
        path = handy / "recordings" / Path(h["name"]).name
        write_audio(path, at_loudness(h["level_db"], h["samples"]))
        os.utime(path, (h["written"], h["written"]))
    db = sqlite3.connect(handy / "history.db")
    db.execute("create table transcription_history (file_name text, transcription_text text)")
    db.executemany("insert into transcription_history values (?, ?)",
                   [("handy-1798072865.wav", "demo down"), ("handy-1790000000.wav", "from another week")])
    db.commit()
    db.close()
    logs = home / "Library" / "Logs" / "com.pais.handy"
    logs.mkdir(parents=True)
    another_day = READINGS["log_lines"][0].replace("2026-12-23", "2026-12-20")
    (logs / "handy.log").write_text("\n".join([another_day, *READINGS["log_lines"]]) + "\n")


def stream_meta(sessions: Path, **extra) -> None:
    meta = {"state": "kept", "row_ms": 1798069000000.0, "ended_ms": 1798072900000.0, **extra}
    path = sessions / "video" / "20261223T163619-hub-side.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta))


@pytest.fixture
def row_folder(tmp_path):
    sessions = tmp_path / "sessions"
    stream_meta(sessions)
    return sessions, gather.find_row(sessions, "20261223T163619")


@pytest.fixture
def ssh_to_here(tmp_path, monkeypatch):
    """`ssh host command` run on this computer, as the recording computer: its own home, its clock 2 s ahead."""
    home = tmp_path / "home"
    recording_computer(home)
    ahead = tmp_path / "ahead"
    ahead.mkdir()
    (ahead / "sitecustomize.py").write_text("import time\nreal = time.time\ntime.time = lambda: real() + 2.0\n")
    script = tmp_path / "ssh"
    script.write_text('#!/bin/sh\nwhile [ "$1" = -o ]; do shift 2; done\nshift\n'
                      f'HOME="{home}" PYTHONPATH="{ahead}" exec /bin/sh -c "$*"\n')
    script.chmod(0o755)
    monkeypatch.setattr(gather, "SSH", [str(script)])
    return home


def gathered(sessions: Path, row: str) -> Path:
    gather.gather(sessions, row, "macbook")
    return gather.folder(sessions, row)


def test_a_row_is_named_by_the_stamp_of_any_of_its_videos(row_folder):
    assert row_folder[1] == time.strftime("%Y%m%dT%H%M%S", time.localtime(1798069000))


def test_gather_brings_the_rows_recordings_and_only_its_part_of_the_records(row_folder, ssh_to_here):
    sessions, row = row_folder
    into = gathered(sessions, row)
    manifest = gather.read_manifest(into)
    assert set(manifest["files"]) == {t["name"] for t in TALON.values()} | {h["name"] for h in HANDY.values()}
    assert manifest["files"]["talon/demo up-KPBInbI5.flac"]["written"] == pytest.approx(1798072360.757355, abs=1e-5)
    assert manifest["complete"]
    assert (into / "handy" / "stops.log").read_text().splitlines() == READINGS["log_lines"]
    assert place.history_texts(into / "handy" / "history.db") == {"handy-1798072865.wav": "demo down"}
    assert b"from another week" not in (into / "handy" / "history.db").read_bytes()
    [reading] = gather.clock_readings(sessions, row)
    assert reading["offset_ms"] == pytest.approx(2000, abs=100)


def test_a_copy_that_fails_is_asked_for_again(row_folder, monkeypatch):
    sessions, row = row_folder
    monkeypatch.setattr(gather, "SSH", ["/usr/bin/false"])
    with pytest.raises(VoiceError):
        gather.gather(sessions, row, "macbook")
    assert gather.unfinished(sessions) == [row]


def test_a_row_listed_as_it_films_is_asked_for_until_seven_days_after_its_start(row_folder):
    """Intent (the README's Voice section): a row's copy is tried again for 7 days. A row the hub listed as it
    began filming, and never asked for, counts them from its start."""
    sessions, row = row_folder
    row_ms = read_meta(next((sessions / "video").glob("*-hub-side.json")))["row_ms"]
    gather.listed(sessions, row, row_ms)
    assert gather.unfinished(sessions, now_s=row_ms / 1000 + 6 * 86400) == [row]
    assert gather.unfinished(sessions, now_s=row_ms / 1000 + 8 * 86400) == []


def test_only_named_files_leave_the_answer(tmp_path):
    answer = io.BytesIO()
    with tarfile.open(fileobj=answer, mode="w") as tar:
        for name in ("talon/../../outside.flac", "talon/settings.py", "handy/handy-1798072865.wav"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    assert list(gather.unpack(answer.getvalue(), tmp_path / "row")) == ["handy/handy-1798072865.wav"]
    assert not (tmp_path / "outside.flac").exists()


def test_each_clip_starts_when_it_was_said(row_folder, ssh_to_here):
    sessions, row = row_folder
    into = gathered(sessions, row)
    found, unplaced = place.clips(into, gather.read_manifest(into)["files"])
    clips = {c.id: c for c in found}
    assert not unplaced
    # Talon: write time - total_ms - audio_ms.
    assert clips["N5m0XsuT"].start_ms == pytest.approx(1798072345427.6, abs=0.1)
    assert clips["KPBInbI5"].start_ms == pytest.approx(1798072359529.9, abs=0.1)
    assert clips["DXwgu4OC"].source == "talon-reject"
    assert clips["KPBInbI5"].text == "demo up"
    # Handy with a log line: write time - 380245 frames / 16000, and the 21.2 s it cut put back.
    long_cut = clips["handy-1798072865"]
    assert long_cut.start_ms == pytest.approx(1798072841672.2, abs=0.1)
    assert long_cut.seconds == pytest.approx(380245 / 16000, abs=0.001)
    assert long_cut.text == "demo down"
    # 42.2 s of sound for 45.8 s recorded: six quiet stretches share the pauses, and it ends as it was written.
    pauses = clips["handy-1798070322"]
    assert len(pauses.segments) == 7
    assert pauses.start_ms == pytest.approx(1798070276957.4, abs=0.1)
    assert pauses.start_ms + pauses.seconds * 1000 == pytest.approx(1798070322760.1, abs=1)
    # No quiet stretch for its 0.4 s: the sound ends as the recording stopped.
    assert clips["handy-1798072728"].start_ms == pytest.approx(1798072726750.9, abs=0.1)
    # No log line left: its 7.968 s end at the write time.
    assert clips["handy-1798069115"].start_ms == pytest.approx(1798069107529.3, abs=0.1)
    assert "estimated" in clips["handy-1798069115"].how


def kept_video(sessions: Path) -> Path:
    """A kept side video with one black picture per recorded stamp."""
    path = sessions / "video" / "20261223T163619-hub-side.mp4"
    out = Writer(path, 64, 64)
    for ms in STAMPS:
        out.add(np.zeros((64, 64, 3), np.uint8), ms)
    out.close()
    path.with_suffix(".timestamps.txt").write_text("".join(f"{ms:.3f}\n" for ms in STAMPS))
    return path


def packets(path: Path) -> list[bytes]:
    with av.open(str(path)) as video:
        return [bytes(p) for p in video.demux(video.streams.video[0]) if p.pts is not None]


def loud(sound: np.ndarray, rate: int, at_s: float) -> bool:
    piece = sound[int(at_s * rate):int((at_s + 0.1) * rate)]
    return float(np.sqrt((piece ** 2).mean())) > 0.05


def test_the_video_gets_each_clip_under_its_picture_and_keeps_its_pictures(row_folder, ssh_to_here):
    sessions, row = row_folder
    into = gathered(sessions, row)
    (into / "clock.jsonl").write_text('{"at_ms": 1798072360000, "offset_ms": 19.26, "rtt_ms": 11.46}\n')
    video = kept_video(sessions)

    made = job.make(sessions, row, host=None)

    listed = {c["id"]: c for c in json.loads(made.listing.read_text())["clips"]}
    # (1798072359529.9 - 19.26 - the first stamp 1798072357782.145) / 1000
    assert listed["KPBInbI5"]["video_s"] == 1.73
    assert [i for i, c in listed.items() if c["heard"]] == ["KPBInbI5"]
    sound = place.read_audio(made.video, 48000)
    assert loud(sound, 48000, 1.8) and not loud(sound, 48000, 1.5) and not loud(sound, 48000, 3.1)
    assert packets(made.video) == packets(video)
    with av.open(str(made.video)) as out:
        audio = out.streams.audio[0]
        assert (audio.codec_context.name, audio.codec_context.sample_rate) == ("aac", 48000)

    dropped = job.make(sessions, row, drop=("KPBInbI5",), host=None)
    assert not loud(place.read_audio(dropped.video, 48000), 48000, 1.8)


def test_a_room_clip_gets_the_sound_of_the_pictures_it_was_cut_from(row_folder):
    sessions, _ = row_folder
    film = sessions / "video" / "20261223T163619-hub-front45.mp4"
    out = Writer(film, 64, 64)
    for ms in STAMPS:
        out.add(np.zeros((64, 64, 3), np.uint8), ms)
    out.close()
    film.with_suffix(".timestamps.txt").write_text("".join(f"{ms:.3f}\n" for ms in STAMPS))
    start = (STAMPS[60] - STAMPS[0]) / 1000
    clip = sessions / "clips" / f"{film.stem}-{start:.1f}-{start + 3:.1f}-black.mp4"
    clip.parent.mkdir()
    cut = Writer(clip, 64, 64)
    for ms in STAMPS[60:150]:
        cut.add(np.zeros((64, 64, 3), np.uint8), ms)
    cut.close()
    assert list(mix.room_clip(sessions, clip).hub_ms) == STAMPS[60:150]


def test_where_two_recordings_overlap_handys_is_heard_once(tmp_path):
    for name in ("talon.flac", "handy.wav"):
        write_audio(tmp_path / name, tone(16000))
    picture = mix.Picture(tmp_path, np.array([0.0, 2.0]), np.array([0.0, 2000.0]), 2.0)
    clips = [place.Clip(n, n, f, [place.Segment(500.0, 0.0, 1.0)], "", None)
             for n, f in (("talon", "talon.flac"), ("handy", "handy.wav"))]
    sound, _ = mix.track(tmp_path, clips, picture, lambda ms: ms)
    assert np.abs(sound).max() == pytest.approx(0.3, abs=0.01)


STROKES = [PM5Stroke.from_message(m) for m in READINGS["strokes"]]


def flywheel_noise(first_s: float, seconds: float, late_s: float) -> np.ndarray:
    """Noise that swells to each of the row's strokes and fades after it, heard `late_s` late."""
    t = first_s + np.arange(int(seconds * 16000)) / 16000 - late_s
    level = np.full(len(t), 0.002)
    for stroke, at in zip(STROKES, hub_times(STROKES)):
        drive = dict(stroke.detail)["drive_time_s"] or 0.8
        rising = (t > at - drive) & (t <= at)
        level[rising] = np.maximum(level[rising], 0.2 * (t[rising] - at + drive) / drive)
        fading = t > at
        level[fading] = np.maximum(level[fading], 0.2 * np.exp(-(t[fading] - at) / 2.0))
    return level * np.random.default_rng(0).standard_normal(len(t))


FIRST_S = 1798071800.0


@pytest.mark.parametrize("offset_ms, placed_by, shift_s", [
    (0.0, "strokes", -1.3),     # the clock says the sound is on time, the strokes that it is 1.3 s late
    (1300.0, "clock", -1.3),    # they agree
    (None, "strokes", -1.3),    # no reading
])
def test_the_strokes_place_the_sound_only_when_the_clock_cannot(tmp_path, offset_ms, placed_by, shift_s):
    write_audio(tmp_path / "handy.wav", flywheel_noise(FIRST_S, 260, 1.3))
    clip = place.Clip("h", "handy", "handy.wav", [place.Segment(FIRST_S * 1000, 0.0, 260.0)], "", None)
    readings = [] if offset_ms is None else [{"at_ms": FIRST_S * 1000, "offset_ms": offset_ms, "rtt_ms": 10}]
    to_hub, record = job.timing(tmp_path, [clip], readings, STROKES)
    assert record["placed_by"] == placed_by
    assert (to_hub(FIRST_S * 1000) - FIRST_S * 1000) / 1000 == pytest.approx(shift_s, abs=0.1)


def test_a_match_only_half_the_sound_holds_moves_nothing():
    # On a real row a match by chance would have moved every clip 0.6 s off a clock read to 10 ms.
    sound = flywheel_noise(FIRST_S, 260, 1.3)
    odd = ((FIRST_S + np.arange(len(sound)) / 16000) // 30) % 2 == 1
    sound[odd] = 0.02 * np.random.default_rng(1).standard_normal(int(odd.sum()))
    assert strokefit.fit([(FIRST_S, sound)], 16000, STROKES) is None


def test_sound_with_no_rowing_in_it_moves_nothing():
    noise = 0.05 * np.random.default_rng(1).standard_normal(260 * 16000)
    assert strokefit.fit([(FIRST_S, noise)], 16000, STROKES) is None


def test_it_runs_only_on_the_computer_with_the_video(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "macbookpro.local")
    with pytest.raises(SystemExit, match="only on m1studio1"):
        cli.main(["--sessions-dir", str(tmp_path), "voice", ROW])


def test_the_hubs_copy_runs_though_it_starts_at_the_lowest_priority(tmp_path):
    # Fixes a crash found on m1studio1: the hub starts the copy under `nice -n 20` (gather.start_gather).
    code = ("import socket, sys; socket.gethostname = lambda: 'm1studio1'; "
            "from rowform import cli; cli.main(sys.argv[1:])")
    done = subprocess.run(["nice", "-n", "20", sys.executable, "-c", code, "--sessions-dir", str(tmp_path),
                           "voice", ROW, "--gather-only"], capture_output=True, text=True, timeout=120)
    assert f"nothing of row {ROW}" in done.stderr and "Traceback" not in done.stderr
