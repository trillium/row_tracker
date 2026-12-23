"""A kept row's front-left video, its pose track, and the times that pick a stretch of it."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import av
import numpy as np

from ..hub.export import video_dir
from ..hub.spool import read_meta
from ..track import JOINT_NAMES, read_csv

VIEW = "front45"
SAME_ROW_S = 30.0  # a row's two cameras start this close, so either one's stamp names the row
POSE_GAP_S = 0.05  # a pose read farther than this from a picture is not that picture's


class ClipError(RuntimeError):
    """Why no clip can be made, in words for the person who asked."""


def find_video(sessions_dir: Path, row: str) -> Path:
    """The kept front-left video `row` names: its own name, the row's `YYYYMMDDTHHMMSS` stamp, or its path."""
    folder = video_dir(sessions_dir)
    kept = []
    for meta_path in sorted(folder.glob(f"*-hub-{VIEW}.json")):
        film = meta_path.with_suffix(".mp4")
        if read_meta(meta_path).get("state") == "kept" and film.exists() and film.with_suffix(".timestamps.txt").exists():
            kept.append(film)
    name = Path(row).name.split(".")[0]
    for film in kept:
        if film.stem == name:
            return film
    wanted = _stamped(name)
    near = [] if wanted is None else [
        (abs((_stamped(f.stem) - wanted).total_seconds()), f) for f in kept if _stamped(f.stem) is not None]
    if near and min(near)[0] <= SAME_ROW_S:
        return min(near)[1]
    have = ", ".join(f.stem[:15] for f in kept) or "none"
    raise ClipError(f"no kept front-left video for {row!r} in {folder}; kept rows: {have}")


def _stamped(name: str) -> datetime | None:
    try:
        return datetime.strptime(name[:15], "%Y%m%dT%H%M%S")
    except ValueError:
        return None


def parse_time(text: str, first_ms: float) -> float:
    """Seconds after the video's first picture, from `395.4` (seconds), `6:35` (minutes into the video) or
    `20:26:12` (the clock on this computer, on the day the row began)."""
    if not re.fullmatch(r"\d+(\.\d+)?|(\d+:){1,2}\d+(\.\d+)?", text):
        raise ClipError(f"{text!r} is not a time: give seconds (395.4), M:SS (6:35) or a clock time (20:26:12)")
    parts = [float(p) for p in text.split(":")]
    if len(parts) < 3:
        return parts[0] if len(parts) == 1 else parts[0] * 60 + parts[1]
    first = datetime.fromtimestamp(first_ms / 1000)
    at = first.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
        hours=parts[0], minutes=parts[1], seconds=parts[2])
    if (first - at).total_seconds() > 12 * 3600:  # a row that began before midnight
        at += timedelta(days=1)
    return (at - first).total_seconds()


class Footage:
    """A kept video's pictures by number, each with its hub time from the stamps file (rowform.hub.video)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.ms = np.array([float(x) for x in self.path.with_suffix(".timestamps.txt").read_text().split()])
        with av.open(str(self.path)) as video:
            stream = video.streams.video[0]
            self.width, self.height = stream.codec_context.width, stream.codec_context.height
            pts = sorted(p.pts for p in video.demux(stream) if p.pts is not None)
        if len(pts) != len(self.ms):
            raise ClipError(f"{self.path.name} holds {len(pts)} pictures, its stamps file {len(self.ms)}")
        self._pts = pts
        self._number = {p: i for i, p in enumerate(pts)}
        self.seconds = (self.ms - self.ms[0]) / 1000

    def between(self, start_s: float, end_s: float) -> np.ndarray:
        """The numbers of the pictures stamped from start_s up to end_s, in the order the video holds them."""
        return np.flatnonzero((self.seconds >= start_s) & (self.seconds < end_s))

    def pictures(self, numbers) -> Iterator[tuple[int, np.ndarray]]:
        """(number, BGR picture) for the wanted numbers, in order, decoding from the keyframe before the first."""
        wanted = sorted(int(n) for n in numbers)
        if not wanted:
            return
        left = set(wanted)
        with av.open(str(self.path)) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            stream.codec_context.thread_count = 2
            video.seek(self._pts[wanted[0]], stream=stream, backward=True)
            for frame in video.decode(stream):
                n = self._number.get(frame.pts)
                if n in left:
                    left.discard(n)
                    yield n, frame.to_ndarray(format="bgr24")
                if not left or (n is not None and n >= wanted[-1]):
                    break
        if left:
            raise ClipError(f"{self.path.name} did not decode {len(left)} of the pictures asked for")


class Poses:
    """The row's pose track by hub time: the teacher's (rowform.reread) when the row has one."""

    def __init__(self, sessions_dir: Path, name: str):
        teacher = Path(sessions_dir) / f"{name}.teacher.pose.csv"
        live = Path(sessions_dir) / f"{name}.pose.csv"
        self.path = teacher if teacher.exists() else live
        if not self.path.exists():
            raise ClipError(f"no pose track for {name} ({live.name}) in {sessions_dir}")
        track = read_csv(self.path)
        if "t0" not in track.meta:
            raise ClipError(f"{self.path.name} has no t0, so its poses cannot be matched to the video")
        self._t = float(track.meta["t0"]) + track.t
        self._points = np.nan_to_num(np.concatenate([track.xy, track.vis[..., None]], axis=2))

    def at(self, ms: float) -> np.ndarray:
        """(joints, x y confidence) for the picture stamped `ms`; all zeros where the track has none."""
        if len(self._t):
            k = int(np.argmin(np.abs(self._t - ms / 1000)))
            if abs(self._t[k] - ms / 1000) <= POSE_GAP_S:
                return self._points[k]
        return np.zeros((len(JOINT_NAMES), 3))
