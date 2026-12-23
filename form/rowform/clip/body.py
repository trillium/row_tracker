"""The rower as the pose draws them: lines along the limbs, the handle between the wrists."""

from __future__ import annotations

import cv2
import numpy as np

from ..track import JOINT_NAMES

J = {n: i for i, n in enumerate(JOINT_NAMES)}
TORSO_PX = 220.0  # a torso's length in the front camera's picture, where the pose does not give one

# (from, to, thickness as a share of the torso's length)
ARMS_AND_TRUNK = (
    ("right_shoulder", "right_elbow", 0.30), ("left_shoulder", "left_elbow", 0.30),
    ("right_elbow", "right_wrist", 0.24), ("left_elbow", "left_wrist", 0.24),
    ("right_shoulder", "right_hip", 0.45), ("left_shoulder", "left_hip", 0.45),
    ("right_shoulder", "left_shoulder", 0.40), ("right_hip", "left_hip", 0.50),
    ("nose", "right_shoulder", 0.35), ("nose", "left_shoulder", 0.35),
    ("right_ear", "right_shoulder", 0.30), ("left_ear", "left_shoulder", 0.30))
THIGHS_AND_SHINS = (
    ("right_hip", "right_knee", 0.46), ("left_hip", "left_knee", 0.46),
    ("right_knee", "right_ankle", 0.32), ("left_knee", "left_ankle", 0.32))
FEET = (
    ("right_ankle", "right_foot_index", 0.22), ("left_ankle", "left_foot_index", 0.22),
    ("right_ankle", "right_heel", 0.22), ("left_ankle", "left_heel", 0.22))


def torso_px(points: np.ndarray) -> float:
    shoulders = (points[J["right_shoulder"], :2] + points[J["left_shoulder"], :2]) / 2
    hips = (points[J["right_hip"], :2] + points[J["left_hip"], :2]) / 2
    length = float(np.linalg.norm(shoulders - hips))
    return length if length > 20 else TORSO_PX


def limbs(points: np.ndarray, shape, lines, scale: float = 1.0, confidence: float = 0.2) -> np.ndarray:
    """A 0/1 mask of the limbs both of whose ends the pose is at least `confidence` sure of."""
    mask = np.zeros(shape, np.uint8)
    torso = torso_px(points)
    for a, b, share in lines:
        pa, pb = points[J[a]], points[J[b]]
        if pa[2] >= confidence and pb[2] >= confidence:
            cv2.line(mask, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), 1, max(6, int(scale * share * torso)))
    return mask


def drawn(points: np.ndarray, shape) -> np.ndarray:
    """The whole body, roughly: every limb and a disc on the head."""
    mask = limbs(points, shape, ARMS_AND_TRUNK + THIGHS_AND_SHINS + FEET)
    for name in ("nose", "right_ear", "left_ear"):
        p = points[J[name]]
        if p[2] >= 0.2:
            cv2.circle(mask, (int(p[0]), int(p[1])), int(0.4 * torso_px(points)), 1, -1)
    return mask


def wrists(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The handle's two ends; both the one wrist the pose is sure of when it is sure of only one."""
    both = [points[J[n]] for n in ("left_wrist", "right_wrist")]
    sure = [w[:2] for w in both if w[2] >= 0.3]
    if not sure:
        return None
    return (sure[0], sure[0]) if len(sure) == 1 else (both[0][:2], both[1][:2])


def handle_point(points: np.ndarray) -> np.ndarray | None:
    ends = wrists(points)
    return None if ends is None else (ends[0] + ends[1]) / 2


def handle_bar(points: np.ndarray, shape) -> np.ndarray:
    """A 0/1 mask of the handle: a bar between the wrists, reaching 30% past each."""
    mask = np.zeros(shape, np.uint8)
    ends = wrists(points)
    if ends is None:
        return mask
    p, q = ends
    thickness = int(max(16, 0.14 * torso_px(points)))
    along = q - p
    if np.linalg.norm(along) > 5:
        cv2.line(mask, tuple(int(v) for v in p - 0.3 * along), tuple(int(v) for v in q + 0.3 * along), 1, thickness)
    else:
        cv2.circle(mask, (int(p[0]), int(p[1])), thickness, 1, -1)
    return mask
