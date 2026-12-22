"""Joint angles and handle position, per frame, from a side-view pose track.

Conventions (image coordinates, y grows downward):
  knee, elbow   interior joint angle in degrees; 180 is a straight limb.
  lean          torso (hip to shoulder) angle from vertical in degrees;
                positive leans toward the feet (forward), negative leans back.
  shin          shin (ankle to knee) angle from vertical in degrees, unsigned.
  handle_cm     horizontal wrist distance from the feet: smallest at the
                catch, largest at the finish.
  wrist_cm      wrist height above the feet.
  wrist_frac    wrist position along the torso: 0 at the hip, 1 at the shoulder.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .track import PoseTrack

_SIDE_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

# Smoothing window for every signal. MediaPipe landmarks jitter by a few
# pixels frame to frame; 0.1 s keeps a 0.5 s drive's shape intact.
SMOOTH_SECONDS = 0.1

# The ruler for centimetres: an adult's shoulder joint to hip joint, 0.288 of
# the height (Drillis and Contini), at 1.68 m. One camera cannot tell a small
# rower nearby from a tall one farther off, so a rower 10 cm taller reads 6%
# short. The torso stays in the picture when the feet do not.
TORSO_CM = 48.0
# The torso's pixels are the median over this long, about ten strokes or more:
# leaning and rounding average out, and a camera moved mid-row is followed.
SCALE_SECONDS = 60.0
_SCALE_STEP_S = 5.0


@dataclass
class Kinematics:
    t: np.ndarray
    side: str  # "left" or "right": the body side facing the camera
    forward: int  # +1 when the feet are to the right of the hips in the image
    cm_per_px: float  # the track's median; each frame is scaled by its own
    fps: float
    knee: np.ndarray
    elbow: np.ndarray
    lean: np.ndarray
    shin: np.ndarray
    handle_cm: np.ndarray
    wrist_cm: np.ndarray
    wrist_frac: np.ndarray
    visibility: np.ndarray  # mean visibility of the side's joints, per frame
    side_on_ratio: float  # shoulder separation / torso length; near 0 when side-on

    def __len__(self) -> int:
        return len(self.t)


def choose_side(track: PoseTrack) -> str:
    """The body side MediaPipe sees best, which is the side facing the camera."""
    score = {}
    for side in ("left", "right"):
        v = np.stack([track.joint_vis(f"{side}_{j}") for j in _SIDE_JOINTS])
        score[side] = float(np.nansum(v))
    return max(score, key=score.get)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b, degrees, for (N, 2) point arrays."""
    u, w = a - b, c - b
    cos = np.sum(u * w, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _fill_gaps(x: np.ndarray, t: np.ndarray, max_gap_s: float = 0.25) -> np.ndarray:
    """Linearly bridge short dropouts; longer ones stay NaN."""
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    filled = np.interp(t, t[ok], x[ok])
    # Only bridge gaps shorter than max_gap_s.
    i = 0
    n = len(x)
    while i < n:
        if not ok[i]:
            j = i
            while j < n and not ok[j]:
                j += 1
            inside = i > 0 and j < n
            if inside and t[j] - t[i - 1] <= max_gap_s:
                x[i:j] = filled[i:j]
            i = j
        else:
            i += 1
    return x


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that ignores NaN and keeps the array length."""
    if window <= 1:
        return x.copy()
    half = window // 2
    ok = np.isfinite(x)
    vals = np.where(ok, x, 0.0)
    kernel = np.ones(2 * half + 1)
    num = np.convolve(vals, kernel, mode="same")
    den = np.convolve(ok.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def _torso_px(sh: np.ndarray, hip: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The torso's steady length in pixels around each frame, NaN where no torso is seen at all."""
    px = np.linalg.norm(sh - hip, axis=1)
    seen = np.isfinite(px)
    t_seen, px = t[seen], px[seen]
    at, lengths = [], []
    for mid in np.arange(t[0], t[-1] + _SCALE_STEP_S, _SCALE_STEP_S):
        lo, hi = np.searchsorted(t_seen, (mid - SCALE_SECONDS / 2, mid + SCALE_SECONDS / 2))
        if hi > lo:
            at.append(mid)
            lengths.append(np.median(px[lo:hi]))
    return np.interp(t, at, lengths) if at else np.full(len(t), np.nan)


def compute(track: PoseTrack, side: str | None = None) -> Kinematics:
    if len(track) < 2:
        raise ValueError("need at least two frames of pose data")
    side = side or choose_side(track)
    t = track.t
    dt = np.diff(t)
    fps = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else 30.0
    window = max(1, int(round(SMOOTH_SECONDS * fps)) | 1)

    def pt(name: str) -> np.ndarray:
        p = track.joint(f"{side}_{name}")
        return np.stack([_fill_gaps(p[:, 0], t), _fill_gaps(p[:, 1], t)], axis=1)

    sh, el, wr, hip, kn, an = (pt(j) for j in _SIDE_JOINTS)

    forward = 1 if np.nanmedian(an[:, 0] - hip[:, 0]) >= 0 else -1

    scale = TORSO_CM / _torso_px(sh, hip, t)
    # The feet stay on the footplate, so one place stands for them all along.
    # Below the picture's edge the ankle is a guess that wanders by half a body
    # length, which reads as strokes when the handle is measured from it.
    foot = np.nanmedian(an, axis=0) if np.isfinite(an).any() else np.full(2, np.nan)

    knee = _angle(hip, kn, an)
    elbow = _angle(sh, el, wr)
    lean = np.degrees(np.arctan2(forward * (sh[:, 0] - hip[:, 0]), hip[:, 1] - sh[:, 1]))
    shin = np.degrees(np.arctan2(np.abs(kn[:, 0] - an[:, 0]), an[:, 1] - kn[:, 1]))
    handle_cm = forward * (foot[0] - wr[:, 0]) * scale
    wrist_cm = (foot[1] - wr[:, 1]) * scale
    axis = sh - hip
    with np.errstate(invalid="ignore", divide="ignore"):
        wrist_frac = np.sum((wr - hip) * axis, axis=1) / np.sum(axis * axis, axis=1)

    # A frame with nobody detected counts as nothing visible.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vis = np.nanmean(np.stack([track.joint_vis(f"{side}_{j}") for j in _SIDE_JOINTS]), axis=0)
    vis = np.nan_to_num(vis, nan=0.0)

    # How far from side-on the camera is: in a true side view both shoulders
    # sit at nearly the same x. MediaPipe still guesses the hidden shoulder, so
    # this is a warning sign only.
    other = "right" if side == "left" else "left"
    other_sh = track.joint(f"{other}_shoulder")
    torso_len = np.linalg.norm(axis, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        side_on = np.abs(other_sh[:, 0] - track.joint(f"{side}_shoulder")[:, 0]) / torso_len
    side_on_ratio = float(np.nanmedian(side_on)) if np.any(np.isfinite(side_on)) else float("nan")

    return Kinematics(
        t=t,
        side=side,
        forward=forward,
        cm_per_px=float(np.median(scale)),
        fps=fps,
        knee=smooth(knee, window),
        elbow=smooth(elbow, window),
        lean=smooth(lean, window),
        shin=smooth(shin, window),
        handle_cm=smooth(handle_cm, window),
        wrist_cm=smooth(wrist_cm, window),
        wrist_frac=smooth(wrist_frac, window),
        visibility=vis,
        side_on_ratio=side_on_ratio,
    )
