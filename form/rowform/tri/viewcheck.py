"""Tells whether a camera still looks at the room it was calibrated on.

Two cameras at about the same height make epipolar lines nearly horizontal, so a laptop that is turned
sideways moves every joint along its own epipolar line: the two views stay consistent with each other and
the 3D points are still wrong. The epipolar miss in `angles.drift_px` sees only the shifts that leave that
line. This check looks at each camera alone instead: the room behind the rower, matched between a picture
taken at calibration and the first picture of a row. Features on the rower, who sits differently, are
thrown out as outliers by the fit, and the median shift of those that agree is the camera's move.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAX_FEATURES = 800
MIN_INLIERS = 20  # fewer room features than this agree: the check says it cannot tell, never "moved"
SHIFT_PX = 6.0  # at 1280 wide, about a third of a degree: enough to bend a 3D angle by a degree or two
REFERENCE_FILE = "rig-reference.npz"


@dataclass
class Reference:
    xy: np.ndarray  # (n, 2) feature positions at calibration
    desc: np.ndarray  # (n, 32) ORB descriptors
    size: tuple[int, int]


@dataclass
class ViewShift:
    shift_px: float | None  # None: too few room features matched to tell
    inliers: int

    @property
    def moved(self) -> bool:
        return self.shift_px is not None and self.shift_px > SHIFT_PX

    def to_dict(self) -> dict:
        return {"shift_px": None if self.shift_px is None else round(self.shift_px, 1), "inliers": self.inliers,
                "moved": self.moved}


def _orb():
    return cv2.ORB_create(MAX_FEATURES)


def reference_from(img: np.ndarray) -> Reference | None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    kp, desc = _orb().detectAndCompute(gray, None)
    if desc is None or len(kp) < MIN_INLIERS:
        return None
    return Reference(np.array([k.pt for k in kp]), desc, (gray.shape[1], gray.shape[0]))


def measure(ref: Reference, img: np.ndarray) -> ViewShift:
    """How far the room has moved in `img` against the reference picture: the median shift of the features
    that agree on one similarity transform (a pan, a tilt or a twist all show up as a shift of every point)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if (gray.shape[1], gray.shape[0]) != ref.size:
        return ViewShift(None, 0)
    kp, desc = _orb().detectAndCompute(gray, None)
    if desc is None or len(kp) < MIN_INLIERS:
        return ViewShift(None, 0)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(ref.desc, desc)
    if len(matches) < MIN_INLIERS:
        return ViewShift(None, len(matches))
    a = ref.xy[[m.queryIdx for m in matches]].astype(np.float32)
    b = np.array([kp[m.trainIdx].pt for m in matches], dtype=np.float32)
    M, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        return ViewShift(None, 0 if inliers is None else int(inliers.sum()))
    keep = inliers.reshape(-1).astype(bool)
    moved = b[keep] - a[keep]
    return ViewShift(float(np.median(np.linalg.norm(moved, axis=1))), int(keep.sum()))


def save_references(path: str | Path, refs: dict[str, Reference]) -> None:
    path = Path(path)
    data = {}
    for view, r in refs.items():
        data[f"{view}_xy"], data[f"{view}_desc"], data[f"{view}_size"] = r.xy, r.desc, np.array(r.size)
    tmp = path.with_name(path.name + ".part.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def load_references(path: str | Path) -> dict[str, Reference]:
    path = Path(path)
    if not path.exists():
        return {}
    with np.load(path) as z:
        views = {k[:-3] for k in z.files if k.endswith("_xy")}
        return {v: Reference(z[f"{v}_xy"], z[f"{v}_desc"], (int(z[f"{v}_size"][0]), int(z[f"{v}_size"][1])))
                for v in views}
