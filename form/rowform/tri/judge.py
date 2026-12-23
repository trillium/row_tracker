"""Decides which side view a row is judged from: the side camera's own, or the one built out of both cameras.

Where the side camera stands square to the rower, its own picture is read, as it always was. Where it stands
farther round, its picture is foreshortened, and all seven rules read the built view instead (`sideview`). Which of
the two it is comes from the rig, so nobody has to say that a laptop was moved. Until the cameras have been placed,
a side camera that is clearly not square gets no angles judged at all: a flat reading of a turned body is not a
rough answer, it is a wrong one.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np

from ..join.offsets import absolute_times
from ..kinematics import SMOOTH_SECONDS, Kinematics, _angle, _fill_gaps, compute, smooth
from ..rules import StrokeResult
from ..session import SIDE_ON_WARN, TURNED
from ..track import PoseTrack
from .calibrate import CalibrationError, Rig, RigMismatch, place
from .sideview import build_side_view

SQUARE_DEG = 20.0  # turned no farther than this, a lean of 25 degrees still reads within 1.5 of itself
BLOCK_S = 300.0  # a row's cameras are placed again for every stretch this long, so a laptop moved mid-row is found
SIDE_CAMERA, BOTH_CAMERAS, UNREAD = "side camera", "both cameras", "not judged"
_ANGLES = ("knee", "elbow", "lean", "shin", "wrist_cm", "wrist_frac", "neck", "back")


@dataclass
class Reading:
    kinematics: Kinematics
    source: str  # SIDE_CAMERA, BOTH_CAMERAS or UNREAD
    info: dict = field(default_factory=dict)  # what the joined session keeps about it
    notes: list[str] = field(default_factory=list)  # warnings for the row
    built: Kinematics | None = None  # beside a square side camera's own reading: what the built view says
    rigs: list[tuple[float, Rig]] = field(default_factory=list)  # a whole row's: where the cameras stood from each time on


def is_square(flat: Kinematics, rig: Rig | None) -> bool:
    """Whether the side camera's own picture can be judged. Its view is set aside only on two witnesses: the rig,
    and how far apart the shoulders look. Without a rig they alone must leave no doubt."""
    if rig is None:
        return not flat.side_on_ratio > TURNED
    return abs(rig.facing_deg("side")) <= SQUARE_DEG or not flat.side_on_ratio > SIDE_ON_WARN


def _hip(track: PoseTrack, k: Kinematics) -> np.ndarray:
    """The shoulder-hip-knee angle of the built view, prepared as `compute` prepares the others."""
    shoulder, hip, knee = (np.stack([_fill_gaps(track.joint(f"{k.side}_{j}")[:, i], track.t) for i in (0, 1)], 1)
                           for j in ("shoulder", "hip", "knee"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return smooth(_angle(shoulder, hip, knee), max(1, int(round(SMOOTH_SECONDS * k.fps)) | 1))


def _describe(rig: Rig) -> dict:
    return {"placed": rig.created, "side_deg": round(rig.facing_deg("side"), 1),
            "front45_deg": round(rig.facing_deg("front45"), 1), "miss_px": round(rig.miss_px, 1)}


def read(side: PoseTrack, front: PoseTrack | None = None, rig: Rig | None = None, lag_s: float | None = None,
         why: str = "the cameras are not placed yet") -> Reading:
    """One stretch, with the rig both cameras stood in. `why` is said where there is none."""
    flat = compute(side)
    track = None
    if rig is not None and front is not None and lag_s is not None:
        try:
            track = build_side_view(rig, side, front, lag_s)
        except RigMismatch as exc:
            rig, why = None, str(exc)
    if track is None:
        if is_square(flat, rig):
            return Reading(flat, SIDE_CAMERA, {"angles": SIDE_CAMERA, "reason": why})
        blank = np.full(len(flat), np.nan)
        return Reading(replace(flat, **{name: blank for name in _ANGLES}), UNREAD, {"angles": UNREAD, "reason": why},
                       [f"The side camera stands at an angle, and the side view could not be built from both cameras "
                        f"({why}): the body's angles are not judged."])
    built = compute(track, "right")  # both halves are the same body in a built view
    built = replace(built, hip=_hip(track, built))
    if is_square(flat, rig):
        return Reading(replace(flat, hip=built.hip), SIDE_CAMERA, {"angles": SIDE_CAMERA, **_describe(rig)},
                       built=built)
    return Reading(built, BOTH_CAMERAS, {"angles": BOTH_CAMERAS, **_describe(rig)})


def _joined(parts: list[Kinematics]) -> Kinematics:
    """Stretches of one row end to end. Every measure is of the body itself, so stretches filmed from different
    places join without a step; what holds for a whole track is taken from the first."""
    arrays = {f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Kinematics)
              if isinstance(getattr(parts[0], f.name), np.ndarray)}
    return replace(parts[0], **arrays)


def read_row(side: PoseTrack, front: PoseTrack | None, rig: Rig | None = None) -> Reading:
    """A whole row, the cameras placed afresh from every BLOCK_S of it. `rig` is the one the row's live verdicts
    used, if any: it starts the search, and stands in for a row too short to place them from."""
    if front is None:
        return read(side, why="no front-left view was filmed")
    edges = np.arange(side.t[0], side.t[-1], BLOCK_S)
    if len(edges) > 1 and side.t[-1] - edges[-1] < BLOCK_S / 2:
        edges = edges[:-1]  # a short last stretch joins the one before
    at = [*np.searchsorted(side.t, edges), len(side)]
    blocks = [side.slice(int(a), int(b)) for a, b in zip(at, at[1:]) if b - a >= 2]
    rigs: list[Rig | None] = []
    near, why = rig, "the cameras could not be placed"
    for block in blocks:
        try:
            near = place(block, front, near)
            rigs.append(near)
        except CalibrationError as exc:
            why = str(exc)
            rigs.append(None)
    found = [i for i, r in enumerate(rigs) if r is not None]
    if not found and rig is None:
        return read(side, why=why)
    parts, stood = [], []
    for i, block in enumerate(blocks):
        its = rigs[min(found, key=lambda j: abs(j - i))] if found else rig
        parts.append(read(block, front, its, its.lag_s))
        stood.append((float(absolute_times(block)[0]), its))
    sources = {p.source for p in parts}
    if sources == {SIDE_CAMERA} and all(p.built is not None for p in parts):
        # The side camera's own reading is made of the whole row at once, exactly as with one camera.
        built = _joined([p.built for p in parts])
        return Reading(replace(compute(side), hip=built.hip), SIDE_CAMERA, parts[-1].info, built=built, rigs=stood)
    last = next((p for p in reversed(parts) if p.source == BOTH_CAMERAS), parts[-1])
    joined = _joined([p.kinematics if p.kinematics.hip is not None
                      else replace(p.kinematics, hip=np.full(len(p.kinematics), np.nan)) for p in parts])
    return Reading(joined, last.source, last.info, list(dict.fromkeys(n for p in parts for n in p.notes)), rigs=stood)


def compare(own: list[StrokeResult], built: list[StrokeResult]) -> dict:
    """The built view against the side camera's own, over the same strokes: per rule how often both said the same,
    and per measure how far the built one is off, at the median and for two strokes in three."""
    rules, off = {}, {}
    for a, b in zip(own, built):
        for mine, theirs in zip(a.rules, b.rules):
            if "skip" not in (mine.status, theirs.status):
                same = rules.setdefault(mine.key, {"strokes": 0, "same": 0})
                same["strokes"] += 1
                same["same"] += mine.status == theirs.status
            values = {c.name: c.value for c in theirs.checks}
            for c in mine.checks:
                other = values.get(c.name)
                if c.value is not None and other is not None and np.isfinite(c.value) and np.isfinite(other):
                    off.setdefault(f"{mine.key}: {c.name}", []).append(other - c.value)
    return {"rules": rules,
            "measures": {name: {"strokes": len(x), "off": round(float(np.median(x)), 2),
                                "within": round(float(np.percentile(np.abs(np.array(x) - np.median(x)), 67)), 2)}
                         for name, x in off.items()}}
