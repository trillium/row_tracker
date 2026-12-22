"""Moments a hand goes to the lower back, found in a side-view pose track.

A hand held on the lower back can mean the back hurts; it can as well mean a
shirt being pulled straight or an itch. So a moment is never a finding about
the back, only a prompt: the hub keeps a short GIF of each one, and after the
row the rower answers whether their back hurt then. The answer is kept with
the moment.

A moment is paired with the back's curve (rowform.posture) to cut the noise:
a hand held ASK_HOLD_S or longer is always asked about; a shorter one, down to
MIN_HOLD_S, only when the back was rounder than the row's usual curve in the
BEFORE_S seconds before it.

The moments of a track live in one JSON file beside it (MomentsFile), its
GIFs beside that; like the track they measure a person's body, so they stay in
the git-ignored sessions folder.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .posture import back_bend, behind_of
from .track import PoseTrack

FORMAT = "rowform-moments/1"

# Where a wrist counts as on the lower back, in the torso's own frame: `up` along
# the hip-to-shoulder line (0 at the hips, 1 at the shoulders) and `out` behind
# that line, both as shares of its length. The back's surface lies about a fifth
# of the line behind it; hands on the hips sit near the line itself, and hands
# on the handle are always in front of it.
UP_MIN, UP_MAX = -0.1, 0.5
OUT_MIN, OUT_MAX = 0.12, 0.6
# A hand leaving the back for a moment (or the model losing the hidden wrist)
# does not end the hold.
GAP_S = 0.4
MIN_HOLD_S = 0.75
ASK_HOLD_S = 2.0
# Holds closer than this are one moment.
JOIN_S = 3.0
BEFORE_S = 20.0
ROUNDER_DEG = 3.0

# The GIF: from LEAD_S before the hand arrives to TAIL_S after it leaves, at
# most CLIP_S long, GIF_FPS pictures a second, GIF_WIDTH pixels wide.
LEAD_S, TAIL_S, CLIP_S = 2.0, 1.0, 8.0
GIF_FPS = 8
GIF_WIDTH = 360

ANSWERS = ("yes", "no")


@dataclass
class Moment:
    number: int
    start: float  # track seconds: when the hand reached the lower back
    end: float  # when it left
    hand: str  # "left" or "right"
    back_before: float | None  # the back's median bend in the BEFORE_S seconds before, degrees
    back_usual: float | None  # the back's median bend over the whole track, degrees
    gif: str | None = None  # file name beside the moments file
    answer: str | None = None  # "yes" (the back hurt then) or "no"; None until asked
    answered_at: str | None = None

    @property
    def clip(self) -> tuple[float, float]:
        """The track seconds the GIF shows."""
        return self.start - LEAD_S, min(self.end + TAIL_S, self.start - LEAD_S + CLIP_S)


def _mid(track: PoseTrack, joint: str) -> np.ndarray:
    return (track.joint(f"left_{joint}") + track.joint(f"right_{joint}")) / 2


def track_facing(track: PoseTrack) -> int:
    """Which way along x the body faces over the track (posture.facing, by its median)."""
    for ahead, behind in ((track.joint("nose"), _mid(track, "ear")), (_mid(track, "ankle"), _mid(track, "hip"))):
        dx = ahead[:, 0] - behind[:, 0]
        if np.any(np.isfinite(dx)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = float(np.nanmedian(dx))
            if m != 0.0:
                return 1 if m > 0 else -1
    return 0


def wrist_on_back(track: PoseTrack) -> dict[str, np.ndarray]:
    """Per frame, whether each wrist is on the lower back: {"left": (N,) bool, "right": ...}."""
    hip, sh = _mid(track, "hip"), _mid(track, "shoulder")
    axis = sh - hip
    length = np.linalg.norm(axis, axis=1)
    forward = track_facing(track)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        u = axis / length[:, None]
        behind = behind_of(u, np.full(len(track), forward))
        for side in ("left", "right"):
            rel = track.joint(f"{side}_wrist") - hip
            up = np.sum(rel * u, axis=1) / length
            away = np.sum(rel * behind, axis=1) / length
            on = (up >= UP_MIN) & (up <= UP_MAX) & (away >= OUT_MIN) & (away <= OUT_MAX)
            out[side] = on & (forward != 0) & np.isfinite(up) & np.isfinite(away)
    return out


def _holds(t: np.ndarray, on: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) frame index of each run of `on`, gaps up to GAP_S bridged."""
    runs: list[list[int]] = []
    for i in np.flatnonzero(on):
        if runs and t[i] - t[runs[-1][1]] <= GAP_S:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    return [(a, b) for a, b in runs]


def _median(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return round(float(np.median(x)), 1) if len(x) else None


def find(track: PoseTrack) -> list[Moment]:
    """The moments worth asking about, in time order."""
    if len(track) < 2:
        return []
    t = track.t
    on = wrist_on_back(track)
    holds = []
    for side, flags in on.items():
        holds += [(t[a], t[b], side) for a, b in _holds(t, flags)]
    holds.sort()
    joined: list[list] = []
    for start, end, side in holds:
        if joined and start - joined[-1][1] <= JOIN_S:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end, side])

    bend = back_bend(track.back)
    usual = _median(bend)
    out = []
    for start, end, side in joined:
        hold = end - start
        before = _median(bend[(t >= start - BEFORE_S) & (t < start)])
        rounder = before is not None and usual is not None and before - usual >= ROUNDER_DEG
        if hold >= ASK_HOLD_S or (hold >= MIN_HOLD_S and rounder):
            out.append(Moment(len(out) + 1, round(float(start), 2), round(float(end), 2), side, before, usual))
    return out


# -- GIFs --------------------------------------------------------------------
def clip_frames(frames: Iterable[tuple[float, np.ndarray]], moments: list[Moment]) -> dict[int, list[np.ndarray]]:
    """Picks each moment's GIF pictures out of (track seconds, BGR picture) in time order, GIF_FPS a second,
    shrunk to GIF_WIDTH. Stops reading once the last clip has ended."""
    import cv2

    picked: dict[int, list[np.ndarray]] = {m.number: [] for m in moments}
    due = {m.number: m.clip[0] for m in moments}
    last_end = max((m.clip[1] for m in moments), default=-math.inf)
    for t, image in frames:
        if t > last_end:
            break
        for m in moments:
            lo, hi = m.clip
            if lo <= t <= hi and t >= due[m.number]:
                h, w = image.shape[:2]
                size = (GIF_WIDTH, max(2, round(h * GIF_WIDTH / w)))
                picked[m.number].append(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
                due[m.number] += 1.0 / GIF_FPS
    return picked


def write_gif(pictures: list[np.ndarray], path: Path) -> bool:
    """An endlessly repeating GIF of BGR pictures at GIF_FPS; False when there was nothing to write."""
    import cv2

    if not pictures:
        return False
    anim = cv2.Animation()
    anim.frames = pictures
    anim.durations = [round(1000 / GIF_FPS)] * len(pictures)
    anim.loop_count = 0
    tmp = path.with_name(path.name + ".part.gif")
    if not cv2.imwriteanimation(str(tmp), anim):
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, path)
    return True


# -- the file ----------------------------------------------------------------
@dataclass
class MomentsFile:
    """The moments of one pose track. `t0` is the epoch second of the track's t = 0 (the hub's tracks
    have one), so a moment can be shown by its clock time as well as its time into the row."""

    track: str
    t0: float | None
    moments: list[Moment] = field(default_factory=list)

    @staticmethod
    def path_for(track_path: Path) -> Path:
        return track_path.with_name(track_path.name.removesuffix(".pose.csv") + ".moments.json")

    @staticmethod
    def gif_name(track_path: Path, number: int) -> str:
        return f"{track_path.name.removesuffix('.pose.csv')}.moment-{number:02d}.gif"

    def to_dict(self) -> dict:
        return {"format": FORMAT, "track": self.track, "t0": self.t0, "moments": [asdict(m) for m in self.moments]}

    @classmethod
    def read(cls, path: Path) -> "MomentsFile":
        data = json.loads(path.read_text())
        if data.get("format") != FORMAT:
            raise ValueError(f"{path.name} is not a {FORMAT} file")
        return cls(data["track"], data.get("t0"), [Moment(**m) for m in data["moments"]])

    def write(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        os.replace(tmp, path)  # the answer page never reads a half-written file

    def unanswered(self) -> int:
        return sum(1 for m in self.moments if m.answer is None)


def save(track_path: Path, track: PoseTrack, frames: Iterator[tuple[float, np.ndarray]] | None) -> Path | None:
    """Finds the track's moments and writes their GIFs and the moments file beside it.

    frames: the track's pictures as (track seconds, BGR picture), read only up to the last moment;
    None leaves the moments without GIFs. Returns the moments file, or None when there was no moment."""
    moments = find(track)
    if not moments:
        return None
    if frames is not None:
        for number, pictures in clip_frames(frames, moments).items():
            name = MomentsFile.gif_name(track_path, number)
            if write_gif(pictures, track_path.with_name(name)):
                moments[number - 1].gif = name
    t0 = track.meta.get("t0")
    out = MomentsFile(track_path.name, float(t0) if t0 else None, moments)
    path = MomentsFile.path_for(track_path)
    out.write(path)
    return path


_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.moments\.json$")


def all_files(sessions_dir: Path) -> list[Path]:
    """Every moments file in the sessions folder, newest row first."""
    return sorted((p for p in sessions_dir.glob("*.moments.json") if _NAME.match(p.name)), reverse=True)


def answer(sessions_dir: Path, file_name: str, number: int, value: str) -> Moment:
    """Stores the rower's answer for one moment; returns it. ValueError for an unknown file, moment or answer."""
    if value not in ANSWERS:
        raise ValueError(f"the answer must be one of {ANSWERS}")
    if not _NAME.match(file_name):
        raise ValueError("unknown moments file")
    path = sessions_dir / file_name
    if not path.is_file():
        raise ValueError("unknown moments file")
    data = MomentsFile.read(path)
    for m in data.moments:
        if m.number == number:
            m.answer = value
            m.answered_at = datetime.now().astimezone().isoformat(timespec="seconds")
            data.write(path)
            return m
    raise ValueError(f"no moment {number} in {file_name}")


def waiting(sessions_dir: Path) -> int:
    """How many moments still wait for an answer."""
    total = 0
    for path in all_files(sessions_dir):
        try:
            total += MomentsFile.read(path).unanswered()
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return total
