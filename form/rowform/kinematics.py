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
  neck, back    posture measures in degrees (rowform.posture); NaN where the
                ears or the back's outline were not read.

A pose model puts every joint somewhere, also one the picture does not show:
feet below its edge land beside the hips, and a hand past it stays at the edge.
The knee, elbow, shin and wrist heights are NaN there. handle_cm is not, for a
hand held at the picture's edge still turns there, which is all `strokes` asks.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .posture import back_bend, hinge_angle, neck_angle
from .track import PoseTrack, in_sight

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

# Below this score, over a few strokes' worth of pictures, the hands are the
# model's guess: the rower has left, or the picture misses the hands. On a real
# 80-minute row the score was 0.6 or more at every stroke the rowing machine
# counted, and under 0.3 nearly all the time once the rower had left.
HANDS_SCORE = 0.45
HANDS_SECONDS = 5.0
_HANDS_STEP_S = 0.5


# A limb is seen at a moment when the picture shows all of it in at least half of
# this long around: a guessed joint's score passes for a sighting now and then.
SEEN_SECONDS = 0.5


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
    neck: np.ndarray
    back: np.ndarray
    visibility: np.ndarray  # mean visibility of the side's joints, per frame
    side_on_ratio: float  # shoulder separation / torso length; near 0 when side-on
    hip: np.ndarray | None = None  # shoulder-hip-knee angle; only a view built from both cameras has one (rowform.tri.judge)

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


def _rolling_median(x: np.ndarray, t: np.ndarray, seconds: float, step: float) -> np.ndarray:
    """The median of x over `seconds` around each frame, taken every `step` seconds; NaN where x has no value at all."""
    seen = np.isfinite(x)
    t_seen, x = t[seen], x[seen]
    at, medians = [], []
    for mid in np.arange(t[0], t[-1] + step, step):
        lo, hi = np.searchsorted(t_seen, (mid - seconds / 2, mid + seconds / 2))
        if hi > lo:
            at.append(mid)
            medians.append(np.median(x[lo:hi]))
    return np.interp(t, at, medians) if at else np.full(len(t), np.nan)


def _seen(track: PoseTrack, names: list[str], fps: float) -> np.ndarray:
    """Per frame, whether the picture shows all of these joints at about that moment."""
    if "built_from" in track.meta:
        # No picture with edges: rowform.tri.sideview leaves out each moment its cameras did not see a joint in. What is
        # left of a joint past their edges is the few guesses that strayed inside, so it too must be there most of the time.
        shown = np.all([np.isfinite(track.joint(n)).all(1) for n in names], axis=0)
    else:
        shown = np.all([in_sight(track.joint(n), track.joint_vis(n), (track.width, track.height)) for n in names], axis=0)
    return smooth(shown.astype(float), max(1, int(round(SEEN_SECONDS * fps)) | 1)) >= 0.5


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

    # The feet are ahead of the hips, and so are the hands: they tell where the feet were never seen.
    # A view built from two cameras has the feet to the right by its making (rowform.tri.sideview); asked of the few
    # guessed ankles left there when both cameras cut the feet off, a whole row read backwards, finishes as catches.
    ahead = an if np.isfinite(an).any() else wr
    forward = 1 if "built_from" in track.meta or np.nanmedian(ahead[:, 0] - hip[:, 0]) >= 0 else -1

    hands = np.nan_to_num(track.joint_vis(f"{side}_wrist"))
    hands_seen = _rolling_median(hands, t, HANDS_SECONDS, _HANDS_STEP_S) >= HANDS_SCORE
    torso_px = np.where(hands_seen, np.linalg.norm(sh - hip, axis=1), np.nan)
    scale = np.where(hands_seen, TORSO_CM / _rolling_median(torso_px, t, SCALE_SECONDS, _SCALE_STEP_S), np.nan)
    # The feet stay on the footplate, so one place stands for them all along.
    # Below the picture's edge the ankle is a guess that wanders by half a body
    # length, which reads as strokes when the handle is measured from it.
    # Never seen, the hands' own farthest reach stands in, so stroke lengths and the handle's path still read.
    if np.isfinite(an).any():
        foot = np.nanmedian(an, axis=0)
    else:
        reach = np.percentile(forward * wr[np.isfinite(wr[:, 0]), 0], 98) if np.isfinite(wr).any() else np.nan
        foot = np.array([forward * reach, np.nanmedian(wr[:, 1]) if np.isfinite(wr).any() else np.nan])

    leg, arm, wrist, wrist_and_torso = (_seen(track, [f"{side}_{j}" for j in joints], fps) for joints in (
        ("hip", "knee", "ankle"), ("shoulder", "elbow", "wrist"), ("wrist",), ("shoulder", "hip", "wrist")))
    knee = _angle(hip, kn, an)
    elbow = _angle(sh, el, wr)
    lean = hinge_angle(sh, hip, forward)
    shin = np.degrees(np.arctan2(np.abs(kn[:, 0] - an[:, 0]), an[:, 1] - kn[:, 1]))
    handle_cm = forward * (foot[0] - wr[:, 0]) * scale
    wrist_cm = (foot[1] - wr[:, 1]) * scale
    axis = sh - hip
    with np.errstate(invalid="ignore", divide="ignore"):
        wrist_frac = np.sum((wr - hip) * axis, axis=1) / np.sum(axis * axis, axis=1)
    neck = neck_angle(sh, pt("ear"), lean, forward)
    back = _fill_gaps(back_bend(track.back), t)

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
        cm_per_px=float(np.nanmedian(scale)) if np.isfinite(scale).any() else float("nan"),
        fps=fps,
        knee=np.where(leg, smooth(knee, window), np.nan),
        elbow=np.where(arm, smooth(elbow, window), np.nan),
        lean=smooth(lean, window),
        shin=np.where(leg, smooth(shin, window), np.nan),
        handle_cm=smooth(handle_cm, window),
        wrist_cm=np.where(wrist, smooth(wrist_cm, window), np.nan),
        wrist_frac=np.where(wrist_and_torso, smooth(wrist_frac, window), np.nan),
        neck=smooth(neck, window),
        back=smooth(back, window),
        visibility=vis,
        side_on_ratio=side_on_ratio,
    )
