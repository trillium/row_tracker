"""Joint angles and handle position, per frame, from a side-view pose track.

Conventions (image coordinates, y grows downward):
  knee, elbow   interior joint angle in degrees; 180 is a straight limb.
  lean          torso (hip to shoulder) angle from vertical in degrees;
                positive leans toward the feet (forward), negative leans back.
  shin          shin (ankle to knee) angle from vertical in degrees, unsigned.
  handle_cm     horizontal wrist distance from the ankle: smallest at the
                catch, largest at the finish.
  wrist_cm      wrist height above the ankle.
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


@dataclass
class Kinematics:
    t: np.ndarray
    side: str  # "left" or "right": the body side facing the camera
    forward: int  # +1 when the feet are to the right of the hips in the image
    cm_per_px: float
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

    # Pixel scale from MediaPipe's metric world landmarks: the leg (hip-knee-
    # ankle) lies in the image plane in a side view, so its world length over
    # its pixel length converts pixels to centimetres.
    wh, wk, wa = (track.joint_world(f"{side}_{j}") for j in ("hip", "knee", "ankle"))
    world_leg = np.linalg.norm(wh - wk, axis=1) + np.linalg.norm(wk - wa, axis=1)
    px_leg = np.linalg.norm(hip - kn, axis=1) + np.linalg.norm(kn - an, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = 100.0 * world_leg / px_leg
    cm_per_px = float(np.nanmedian(ratio)) if np.any(np.isfinite(ratio)) else float("nan")

    knee = _angle(hip, kn, an)
    elbow = _angle(sh, el, wr)
    lean = np.degrees(np.arctan2(forward * (sh[:, 0] - hip[:, 0]), hip[:, 1] - sh[:, 1]))
    shin = np.degrees(np.arctan2(np.abs(kn[:, 0] - an[:, 0]), an[:, 1] - kn[:, 1]))
    handle_cm = forward * (an[:, 0] - wr[:, 0]) * cm_per_px
    wrist_cm = (an[:, 1] - wr[:, 1]) * cm_per_px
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
        cm_per_px=cm_per_px,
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
