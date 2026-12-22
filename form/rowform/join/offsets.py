"""Each view's fixed capture offset, learned from the data, and frame pairing.

Every frame the hub stamps is on the hub computer's clock, but a camera page
stamps what it knows: the time it received the frame, or the browser's capture
time. Either way each camera keeps a roughly fixed error of its own (encoder
and network delay, a different capture-clock basis), which no ping measures.
The same physical motion therefore lands at different stamps in the two views.
The side view is the reference: the PM5 lag learned later in `match` absorbs
whatever error the side view has. What is learned here is how much later (+) or
earlier (-) the other view stamps the same instant.

It is found by lining up the same joint's motion in both views: the joint's
position relative to the hip, in torso lengths, is a signal both cameras see
whatever their angle (a 45 degree view sees the fore-aft swing as a smaller
swing, which the correlation does not mind). Several joints vote and the
median lag is used, so a joint one camera mislabels cannot move it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..kinematics import SMOOTH_SECONDS, _fill_gaps, smooth
from ..track import PoseTrack

SEARCH_S = 0.6  # a stroke is over 2 s long, so a lag within +-0.6 s cannot be mistaken for a whole stroke
GRID_S = 0.01  # the shared time grid the signals are resampled on
LAG_STEP_S = 0.004
MIN_CORR = 0.6  # a joint whose motion does not match across the views is not a vote
MIN_VOTES = 2
MIN_OVERLAP_S = 6.0  # about two strokes: less shows too little of the cycle to line up
PAIR_TOLERANCE_S = 0.017  # half a frame at 30 fps: the nearest frame of a view is always this close or missing

_JOINTS = ("wrist", "elbow", "knee", "ankle")


@dataclass(frozen=True)
class Offset:
    offset_s: float  # the view stamps an instant this much later than the reference does
    correlation: float  # median correlation of the voting joints
    votes: int
    spread_s: float  # largest minus smallest voting lag: how much the joints disagree

    def to_dict(self) -> dict:
        return {"offset_s": round(self.offset_s, 4), "correlation": round(self.correlation, 2),
                "votes": self.votes, "spread_s": round(self.spread_s, 4)}


def absolute_times(track: PoseTrack) -> np.ndarray:
    """A hub track's frame times on the hub computer's clock (epoch seconds)."""
    return float(track.meta.get("t0", 0.0)) + track.t


def _signals(track: PoseTrack) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per joint, (frame time, joint position relative to the same-side hip in torso lengths) for x and y."""
    t = absolute_times(track)
    dt = np.diff(t)
    fps = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else 30.0
    window = max(1, int(round(SMOOTH_SECONDS * fps)) | 1)
    out = {}
    for side in ("left", "right"):
        hip = track.joint(f"{side}_hip")
        shoulder = track.joint(f"{side}_shoulder")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a side nobody was seen on is all NaN
            torso = np.nanmedian(np.linalg.norm(shoulder - hip, axis=1))
        if not np.isfinite(torso) or torso <= 0:
            continue
        for name in _JOINTS:
            joint = track.joint(f"{side}_{name}")
            for axis, label in ((0, "x"), (1, "y")):
                rel = _fill_gaps((joint[:, axis] - hip[:, axis]) / torso, t)
                out[f"{side}_{name}_{label}"] = (t, smooth(rel, window))
    return out


def _resample(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.full(len(grid), np.nan)
    y = np.interp(grid, t[ok], x[ok])
    # Past a long dropout the interpolation only repeats an edge value: blank it.
    nearest = np.searchsorted(t[ok], grid).clip(1, ok.sum() - 1)
    gap = t[ok][nearest] - t[ok][nearest - 1]
    y[(gap > 0.5) | (grid < t[ok][0]) | (grid > t[ok][-1])] = np.nan
    return y


def _best_lag(ref: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray],
              search_s: float) -> tuple[float, float] | None:
    """(lag in seconds, correlation) at which `other` best matches `ref` shifted, or None."""
    (tr, xr), (to, xo) = ref, other
    lo, hi = max(tr[0], to[0]) + search_s, min(tr[-1], to[-1]) - search_s
    if hi - lo < MIN_OVERLAP_S:
        return None
    grid = np.arange(lo, hi, GRID_S)
    a = _resample(tr, xr, grid)
    if np.count_nonzero(np.isfinite(a)) < 0.6 * len(grid):
        return None
    lags = np.arange(-search_s, search_s + LAG_STEP_S / 2, LAG_STEP_S)
    scores = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        # `other` sampled at t + lag: if its stamps run `lag` late, this is the same instant as `ref` at t.
        b = _resample(to, xo, grid + lag)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 0.6 * len(grid):
            continue
        u, v = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        den = np.sqrt(np.sum(u * u) * np.sum(v * v))
        if den > 0:
            scores[i] = np.sum(u * v) / den
    if not np.any(np.isfinite(scores)):
        return None
    # A joint can move opposite ways in two views (toward the camera in one, away in the other):
    # either sign counts, since one search window holds only one stroke's phase.
    mag = np.abs(scores)
    best = int(np.nanargmax(mag))
    lag = float(lags[best])
    if 0 < best < len(lags) - 1 and np.all(np.isfinite(mag[best - 1 : best + 2])):
        y0, y1, y2 = mag[best - 1 : best + 2]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            lag += float(0.5 * (y0 - y2) / denom * LAG_STEP_S)
    return lag, float(mag[best])


def learn_offset(reference: PoseTrack, other: PoseTrack, search_s: float = SEARCH_S) -> Offset | None:
    """How much later `other` stamps an instant than `reference` does, or None where the two views
    do not show enough shared motion to tell (the other view is then not judged)."""
    ref_sig, other_sig = _signals(reference), _signals(other)
    lags, corrs = [], []
    for key, ref in ref_sig.items():
        if key in other_sig:
            found = _best_lag(ref, other_sig[key], search_s)
            if found and found[1] >= MIN_CORR:
                lags.append(found[0])
                corrs.append(found[1])
    if len(lags) < MIN_VOTES:
        return None
    return Offset(float(np.median(lags)), float(np.median(corrs)), len(lags), float(max(lags) - min(lags)))


def pair_frames(t_ref: np.ndarray, t_other: np.ndarray, offset_s: float = 0.0,
                tolerance_s: float = PAIR_TOLERANCE_S) -> list[tuple[int, int]]:
    """(reference index, other index) of each frame with a partner within `tolerance_s` once `other`'s
    stamps have the offset taken off. Each frame is used once, nearest first; both arrays rise."""
    corrected = np.asarray(t_other, dtype=float) - offset_s
    t_ref = np.asarray(t_ref, dtype=float)
    if len(t_ref) == 0 or len(corrected) == 0:
        return []
    right = np.searchsorted(corrected, t_ref).clip(1, len(corrected) - 1) if len(corrected) > 1 else None
    candidates = []
    for i, t in enumerate(t_ref):
        near = [0] if right is None else [int(right[i] - 1), int(right[i])]
        for j in near:
            gap = abs(corrected[j] - t)
            if gap <= tolerance_s:
                candidates.append((gap, i, j))
    used_i, used_j, pairs = set(), set(), []
    for gap, i, j in sorted(candidates):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j))
    return sorted(pairs)
