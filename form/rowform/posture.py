"""Posture from the side view: the torso's hinge, the neck, and the back's curve.

  hinge  the hip-to-shoulder line's angle from vertical (Kinematics.lean):
         positive leans toward the feet, negative leans back.
  neck   the shoulder-to-ear line's angle from the hip-to-shoulder line:
         0 is the head in line with the torso, positive is the head forward
         of that line (toward the feet), negative is the head back.
  back   the bend of the back's own outline, read from MediaPipe's body
         mask where the track's points place the back: the angle between a
         line along the lower half of the back and a line along the upper
         half. 0 is a flat back, positive is rounded
         (bowed out behind), negative is arched (hollow). Each body has its own
         resting curve, so a change from stroke to stroke or from the finish to
         the catch says more than the number itself.

All three are measures, not verdicts: no rule passes or fails on them.

The outline is read from the picture while the model still has it
(back_outline, called by rowform.pose, or by rowform.rtmpose for the side
view) and kept in the pose track as offsets from the hip-to-shoulder line
(track.BACK_STATIONS); everything after that is pure numpy on the track.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .track import BACK_STATIONS, JOINT_NAMES

# The body mask is a 0-1 chance per pixel that it shows the person.
MASK_LEVEL = 0.5
# How far behind the hip-to-shoulder line to look for the back's edge, as a share
# of the line's length. A seated adult's back lies well inside a third.
MAX_REACH = 0.6
# An edge this close to an arm or a hand (as a share of the hip-to-shoulder
# line) may be the arm's edge, not the back's: at the finish the elbows go
# behind the body, and a hand on the back covers it.
ARM_CLEARANCE = 0.15
# A half of the back needs this many read stations for a line through it.
MIN_STATIONS = 3


def _j(landmarks: np.ndarray, name: str) -> np.ndarray:
    return landmarks[JOINT_NAMES.index(name), 0:2]


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if not np.all(np.isfinite(ab)) or denom == 0.0:
        return math.inf
    u = min(1.0, max(0.0, float((p - a) @ ab) / denom))
    return float(np.linalg.norm(p - (a + u * ab)))


def facing(landmarks: np.ndarray) -> int:
    """Which way along x the body faces in one picture: +1, -1, or 0 when it cannot tell.

    The nose is ahead of the ears along the body's front, square to the
    hip-to-shoulder line, whatever the body does: seated, leaning back, or bent
    over with the head hanging, where the nose is below the ears rather than
    ahead of them in x. The feet are the fallback, ahead of the hips on a rowing
    machine."""
    nose = _j(landmarks, "nose")
    ears = (_j(landmarks, "left_ear") + _j(landmarks, "right_ear")) / 2
    hip = (_j(landmarks, "left_hip") + _j(landmarks, "right_hip")) / 2
    sh = (_j(landmarks, "left_shoulder") + _j(landmarks, "right_shoulder")) / 2
    feet = (_j(landmarks, "left_ankle") + _j(landmarks, "right_ankle")) / 2
    axis = sh - hip
    # The front of a body facing +x: behind_of's direction turned around.
    front = np.array([-axis[1], axis[0]]) if np.all(np.isfinite(axis)) and np.any(axis) else np.array([1.0, 0.0])
    for along, ahead, behind in ((front, nose, ears), (np.array([1.0, 0.0]), feet, hip)):
        d = float((ahead - behind) @ along)
        if math.isfinite(d) and d != 0.0:
            return 1 if d > 0 else -1
    return 0


def behind_of(axis_unit: np.ndarray, forward: int | np.ndarray) -> np.ndarray:
    """The unit vector square to the hip-to-shoulder line pointing out of the back.

    axis_unit: (2,) or (N, 2) unit vectors from hip to shoulder; forward: +1 or -1
    as `facing` gives it. Upright it points straight back, bent over it points up."""
    u = np.asarray(axis_unit, dtype=float)
    return np.asarray(forward)[..., None] * np.stack([u[..., 1], -u[..., 0]], axis=-1)


def back_outline(mask: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Where the back's edge lies in one picture, at each of BACK_STATIONS.

    mask: (H, W) body mask. landmarks: (J, 6) as rowform.pose reads them, in
    pixels. The line runs from the middle of the hips to the middle of the
    shoulders; at each station the edge is the first pixel, walking straight
    back from the line, that the mask no longer counts as the body (behind_of
    gives the direction). Returns offsets as shares of the line's
    length, NaN where the edge was not read."""
    out = np.full(len(BACK_STATIONS), np.nan)
    mask = np.asarray(mask)
    mask = mask.reshape(mask.shape[:2])  # MediaPipe gives (H, W, 1)
    hip = (_j(landmarks, "left_hip") + _j(landmarks, "right_hip")) / 2
    sh = (_j(landmarks, "left_shoulder") + _j(landmarks, "right_shoulder")) / 2
    forward = facing(landmarks)
    if not (np.all(np.isfinite(hip)) and np.all(np.isfinite(sh))) or forward == 0:
        return out
    axis = sh - hip
    length = float(np.linalg.norm(axis))
    if length < 10.0:  # pixels: too small a body to read an outline from
        return out
    behind = behind_of(axis / length, forward)
    h, w = mask.shape[:2]
    arms = [(_j(landmarks, f"{s}_shoulder"), _j(landmarks, f"{s}_elbow"), _j(landmarks, f"{s}_wrist"))
            for s in ("left", "right")]
    steps = np.arange(0.0, MAX_REACH * length, 1.0)
    for k, s in enumerate(BACK_STATIONS):
        start = hip + s * axis
        pts = start[None, :] + steps[:, None] * behind[None, :]
        xi, yi = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
        inside_frame = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if not inside_frame[0]:
            continue
        values = np.zeros(len(steps))
        values[inside_frame] = mask[yi[inside_frame], xi[inside_frame]]
        if values[0] < MASK_LEVEL:  # the line itself is outside the body: the mask is not this person
            continue
        gone = np.flatnonzero(values < MASK_LEVEL)
        if not len(gone):
            continue  # still the body at the reach limit
        i = int(gone[0])
        if not inside_frame[i]:
            continue  # the back runs off the picture: its edge is not seen
        # Between the last body pixel and the first one past it, where the mask crosses the level.
        a, b = values[i - 1], values[i]
        d = steps[i - 1] + (a - MASK_LEVEL) / (a - b) if a != b else steps[i]
        edge = start + d * behind
        near_arm = min(min(_segment_distance(edge, sh_, el), _segment_distance(edge, el, wr))
                       for sh_, el, wr in arms)
        if near_arm < ARM_CLEARANCE * length:
            continue
        out[k] = d / length
    return out


def back_bend(outline: np.ndarray) -> np.ndarray:
    """The back's bend in degrees from outlines (N, len(BACK_STATIONS)): positive rounded.

    A straight line is fitted through each half of the back's outline (the
    stations below and above the middle, which both use); the bend is the
    angle between the two lines. NaN where a half has under MIN_STATIONS
    stations read."""
    outline = np.atleast_2d(np.asarray(outline, dtype=float))
    s = np.asarray(BACK_STATIONS)

    def slope(half: np.ndarray) -> np.ndarray:
        # Least-squares slope of each row's read stations in this half, all rows at once.
        ok = np.isfinite(outline) & half[None, :]
        n = ok.sum(axis=1)
        x = np.where(ok, s[None, :], 0.0)
        y = np.where(ok, outline, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = x.sum(axis=1) / n, y.sum(axis=1) / n
            dx = np.where(ok, s[None, :] - mx[:, None], 0.0)
            b = (dx * (y - my[:, None])).sum(axis=1) / (dx * dx).sum(axis=1)
        return np.where(n >= MIN_STATIONS, b, np.nan)

    # Offsets grow away from the body, so a back bowed out behind rises then
    # falls: the lower half's slope is above the upper half's.
    return np.degrees(np.arctan(slope(s <= 0.5)) - np.arctan(slope(s >= 0.5)))


def hinge_angle(shoulder: np.ndarray, hip: np.ndarray, forward: int) -> np.ndarray:
    """The hinge (Kinematics.lean) in degrees, per frame, from (N, 2) shoulder and hip pixels."""
    return np.degrees(np.arctan2(forward * (shoulder[:, 0] - hip[:, 0]), hip[:, 1] - shoulder[:, 1]))


def neck_angle(shoulder: np.ndarray, ear: np.ndarray, lean: np.ndarray, forward: int) -> np.ndarray:
    """The neck angle in degrees, per frame, from (N, 2) shoulder and ear pixels and the torso's lean."""
    head = np.degrees(np.arctan2(forward * (ear[:, 0] - shoulder[:, 0]), shoulder[:, 1] - ear[:, 1]))
    return head - lean


def _at(x: np.ndarray, i: int) -> float | None:
    v = float(x[i])
    return round(v, 1) if math.isfinite(v) else None


def _most(x: np.ndarray, start: int, stop: int, pick) -> float | None:
    part = x[start : stop + 1]
    if not np.any(np.isfinite(part)):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return round(float(pick(part)), 1)


def stroke_posture(k, catch: int, finish: int, next_catch: int) -> dict:
    """One stroke's posture: the three measures at its catch and finish, and their extremes over the
    whole stroke (catch to the next catch). None where the body part was not seen."""
    out = {}
    for name, i in (("catch", catch), ("finish", finish)):
        out[name] = {"hinge": _at(k.lean, i), "neck": _at(k.neck, i), "back": _at(k.back, i)}
    out["hinge_forward_most"] = _most(k.lean, catch, next_catch, np.nanmax)
    out["hinge_back_most"] = _most(k.lean, catch, next_catch, np.nanmin)
    out["neck_forward_most"] = _most(k.neck, catch, next_catch, np.nanmax)
    out["back_roundest"] = _most(k.back, catch, next_catch, np.nanmax)
    return out


def near_side(landmarks: np.ndarray) -> str:
    """The body side nearer the camera in one picture, "left" or "right": the side the model places best.

    MediaPipe's world depth says it (a smaller z is nearer); its visibility often reads 1.0 on both sides of
    a side-on body, so it only breaks a tie in depth. RTMPose gives no depth, so its scores decide, and they
    name the far side in 4-19% of the Navy video's pictures (so Recording counts the pictures' calls)."""
    def mean(side: str, column: int, joints: tuple) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a side not seen at all
            return float(np.nanmean(landmarks[[JOINT_NAMES.index(f"{side}_{j}") for j in joints], column]))

    left, right = mean("left", 5, ("shoulder", "hip")), mean("right", 5, ("shoulder", "hip"))
    if math.isfinite(left) and math.isfinite(right) and left != right:
        return "left" if left < right else "right"
    joints = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    return "left" if mean("left", 2, joints) >= mean("right", 2, joints) else "right"


def frame_posture(landmarks: np.ndarray | None, side: str | None = None) -> dict | None:
    """The hinge of one picture, for the live views. They read no outline, so no back curve, and no neck:
    each stroke's neck is read after the row by RTMPose whole-body (rowform.head), and the live model's
    head points can put it elsewhere (on the Navy video, up to 12° at a catch). The given side is read, else
    the side nearer the camera in this picture, as Kinematics reads the side facing it. None when nobody is
    seen or it cannot tell which way the body faces."""
    if landmarks is None:
        return None
    forward = facing(landmarks)
    if forward == 0:
        return None
    side = side or near_side(landmarks)
    sh, hip = (_j(landmarks, f"{side}_{j}")[None, :] for j in ("shoulder", "hip"))
    return {"hinge": _at(hinge_angle(sh, hip, forward), 0)}
