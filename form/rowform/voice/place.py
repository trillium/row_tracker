"""Where each recording sits on the MacBook's clock.

Talon writes a clip once it has recognised it and tags how long both took, so it began that long before its
write time. (Its timestamp_s tag is another clock, seen 50 s off within one row.) Handy writes a WAV as the
recording stops, but drops the pauses while recording: its log line gives the length with them, so the start
is exact, and the dropped time is put back where the clip is still quiet.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .macbook import STOPPED, log_time

RATE = 16000  # both recorders' rate, and what Handy counts its frames in
FRAME_S = 0.05
QUIET_DB = 30.0  # under the clip's loud parts (its 95th percentile) by this much is quiet
PAUSE_S = 1.0
STOP_EARLY_S, STOP_LATE_S = 1.5, 5.0  # the log stamps whole seconds, and the WAV follows its line
LESS_CUT_S = 0.05
FRAMES = re.compile(STOPPED + r" .*?(\d+) frames")


@dataclass
class Segment:
    """A stretch of a recording that sounded without a pause: where it starts in the file and in time."""

    at_ms: float  # MacBook clock
    offset_s: float
    seconds: float


@dataclass
class Clip:
    id: str
    source: str  # talon, talon-reject or handy
    file: str  # under the row's folder
    segments: list[Segment]
    how: str
    text: str | None

    @property
    def start_ms(self) -> float:
        return self.segments[0].at_ms

    @property
    def seconds(self) -> float:
        """From its first sound to its last, the pauses put back included."""
        last = self.segments[-1]
        return (last.at_ms - self.start_ms) / 1000 + last.seconds


def read_audio(path: Path, rate: int = RATE) -> np.ndarray:
    """A recording's sound as mono float32 at `rate`."""
    out = []
    with av.open(str(path)) as audio:
        resample = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for frame in audio.decode(audio=0):
            out += [f.to_ndarray().reshape(-1) for f in resample.resample(frame)]
        out += [f.to_ndarray().reshape(-1) for f in resample.resample(None)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def talon_clip(path: Path, name: str, written_s: float) -> Clip | None:
    """None for a file without the tags that place it."""
    with av.open(str(path)) as audio:
        tags = {k.lower(): v for k, v in audio.metadata.items()}
        stream = audio.streams.audio[0]
        length = float(stream.duration * stream.time_base) if stream.duration else None
    try:
        audio_s, total_s = float(tags["audio_ms"]) / 1000, float(tags["total_ms"]) / 1000
    except (KeyError, ValueError):
        return None
    reject = name.startswith("talon/reject/")
    # A file is named `<words heard>-<8 letters>.flac`, or the letters alone for one Talon did not take.
    code = path.stem.rsplit("-", 1)[-1]
    text = tags.get("text") or tags.get("emit") or None
    return Clip(code, "talon-reject" if reject else "talon", name,
                [Segment((written_s - total_s - audio_s) * 1000, 0.0, length or audio_s)],
                "Talon: written, less its processing and audio time", text)


def stop_lines(text: str) -> list[tuple[float, int]]:
    """(epoch seconds, frames) of each of Handy's "recording stopped" log lines."""
    out = []
    for line in text.splitlines():
        t, m = log_time(line), FRAMES.search(line)
        if t is not None and m:
            out.append((t, int(m.group(1))))
    return out


def match_stops(written: dict[str, tuple[float, int]], lines: list[tuple[float, int]]) -> dict[str, int]:
    """{clip: frames} for the clips whose log line is there: the nearest line at the clip's write time that
    counts no fewer frames than the file holds. Each line serves one clip."""
    pairs = sorted((abs(written_s - t), name, i)
                   for name, (written_s, samples) in written.items()
                   for i, (t, frames) in enumerate(lines)
                   if -STOP_EARLY_S <= written_s - t <= STOP_LATE_S and frames >= samples - RATE // 10)
    out, used = {}, set()
    for _, name, i in pairs:
        if name not in out and i not in used:
            out[name] = lines[i][1]
            used.add(i)
    return out


def quiet_stretches(audio: np.ndarray, rate: int = RATE) -> list[tuple[float, float]]:
    """(start, end) seconds of every stretch of a second or more that stays quiet against the clip."""
    n = int(rate * FRAME_S)
    if len(audio) < n:
        return []
    frames = audio[:len(audio) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-7)
    quiet = np.concatenate([[False], db < np.percentile(db, 95) - QUIET_DB, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    return [(a * FRAME_S, b * FRAME_S) for a, b in edges.reshape(-1, 2) if (b - a) * FRAME_S >= PAUSE_S - 1e-9]


def restore(start_ms: float, seconds: float, cut_s: float,
            quiet: list[tuple[float, float]]) -> list[Segment]:
    """The clip's sound with `cut_s` of pause put back, shared among its quiet stretches by their length and
    inserted in the middle of each. Without a quiet stretch it goes in front, so the clip ends as the recording
    stopped: what Handy drops most is the silence before the first word, and where Talon heard the same words,
    a clip placed from its start was up to half a second early."""
    total = sum(b - a for a, b in quiet)
    if cut_s < LESS_CUT_S:
        return [Segment(start_ms, 0.0, seconds)]
    if not total:
        return [Segment(start_ms + cut_s * 1000, 0.0, seconds)]
    out, offset, added = [], 0.0, 0.0
    for a, b in quiet:
        middle = (a + b) / 2
        if middle > offset:
            out.append(Segment(start_ms + (offset + added) * 1000, offset, middle - offset))
            offset = middle
        added += cut_s * (b - a) / total
    out.append(Segment(start_ms + (offset + added) * 1000, offset, seconds - offset))
    return out


def handy_clip(name: str, audio: np.ndarray, written_s: float, frames: int | None, text: str | None) -> Clip:
    samples = len(audio) / RATE
    if frames is None:
        segments, how = [Segment((written_s - samples) * 1000, 0.0, samples)], \
            "Handy: estimated, no log line, so it ends at its write time"
    else:
        start_ms = (written_s - frames / RATE) * 1000
        cut = max(frames / RATE - samples, 0.0)
        quiet = quiet_stretches(audio)
        segments = restore(start_ms, samples, cut, quiet)
        how = "Handy: write time less the logged length"
        if cut >= LESS_CUT_S:
            how += (f", {cut:.1f} s of pauses put back at {len(quiet)} quiet stretches" if quiet
                    else f"; {cut:.1f} s of pauses have no quiet stretch to go back to, so they go in front")
    return Clip(Path(name).stem, "handy", name, segments, how, text)


def history_texts(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    db = sqlite3.connect(path)
    try:
        return dict(db.execute("select file_name, transcription_text from transcription_history"))
    finally:
        db.close()


def clips(folder: Path, files: dict[str, dict]) -> tuple[list[Clip], list[str]]:
    """Every recording of the row in time order, and the files that could not be placed."""
    out, unplaced, handy = [], [], {}
    for name, info in sorted(files.items()):
        path = folder / name
        if not name.endswith((".flac", ".wav")) or not path.exists():
            continue
        try:
            if name.endswith(".flac"):
                clip = talon_clip(path, name, info["written"])
                out.append(clip) if clip else unplaced.append(name)
            else:
                handy[name] = (info["written"], read_audio(path))
        except (av.FFmpegError, IndexError):  # a file caught while it was being written
            unplaced.append(name)
    stops = folder / "handy" / "stops.log"
    lengths = match_stops({n: (w, len(a)) for n, (w, a) in handy.items()},
                          stop_lines(stops.read_text()) if stops.exists() else [])
    texts = history_texts(folder / "handy" / "history.db")
    for name, (written, audio) in handy.items():
        out.append(handy_clip(name, audio, written, lengths.get(name), texts.get(Path(name).name)))
    return sorted(out, key=lambda c: c.start_ms), unplaced
