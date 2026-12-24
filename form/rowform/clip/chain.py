"""The chain: in each picture the best straight line from the handle toward the flywheel, past the left edge."""

from __future__ import annotations

import warnings

import cv2
import numpy as np

ANGLES = np.deg2rad(np.arange(150, 186.01, 0.5))  # where the chain can point in the front camera's picture
OFFSETS = np.arange(-20, 20.01, 4.0)  # the wrists' midpoint sits a little off the chain's end
SEEN_CONTRAST = 6.0  # how far the best line must beat the median line to count as the chain
START_PX = 45  # the hands cover the chain's first pixels
USUAL_ANGLE = np.deg2rad(166.0)


def find(differences: np.ndarray, handle: np.ndarray) -> tuple[float, float, float] | None:
    """(offset, angle, contrast) of the line from `handle` that differs most from the room, or None."""
    h, w = differences.shape
    r = np.arange(START_PX, 1600, dtype=np.float32)
    subs = np.arange(-2, 3, dtype=np.float32)
    offsets = (OFFSETS[:, None] + subs[None, :]).ravel()
    scores = np.full((len(OFFSETS), len(ANGLES)), np.nan)
    for j, a in enumerate(ANGLES):
        x = handle[0] + r[None, :] * np.cos(a) - offsets[:, None] * np.sin(a)
        y = handle[1] + r[None, :] * np.sin(a) + offsets[:, None] * np.cos(a)
        inside = (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
        values = differences[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]
        values = np.where(inside, np.clip(values, 0, 60), np.nan).reshape(len(OFFSETS), len(subs), -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a line off the picture has nothing to average
            best = np.nanmax(values, axis=1)
            mean = np.nanmean(best, axis=1)
        scores[:, j] = np.where(np.isfinite(best).sum(axis=1) >= 40, mean, np.nan)
    if np.isfinite(scores).sum() <= 10:
        return None
    o, a = np.unravel_index(int(np.nanargmax(scores)), scores.shape)
    return float(OFFSETS[o]), float(ANGLES[a]), float(scores[o, a] - np.nanmedian(scores))


def smooth(found: list[tuple[float, float, float] | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(offset, angle, seen) per picture: seen lines take the median of their neighbours within two pictures,
    the others follow linearly from the nearest seen ones."""
    n = len(found)
    seen = np.array([f is not None and f[2] > SEEN_CONTRAST for f in found])
    ks = np.flatnonzero(seen)
    if not len(ks):
        return np.zeros(n), np.full(n, USUAL_ANGLE), seen
    offset, angle = np.zeros(n), np.zeros(n)
    for k in ks:
        near = [found[m] for m in ks if abs(m - k) <= 2]
        offset[k] = np.median([f[0] for f in near])
        angle[k] = np.median([f[1] for f in near])
    return np.interp(np.arange(n), ks, offset[ks]), np.interp(np.arange(n), ks, angle[ks]), seen


def line(handle: np.ndarray, offset: float, angle: float, shape) -> tuple[np.ndarray, np.ndarray]:
    """The line's two ends: beside the handle, and where it leaves the picture."""
    h, w = shape
    start = handle + offset * np.array([-np.sin(angle), np.cos(angle)])
    d = np.array([np.cos(angle), np.sin(angle)])
    reaches = [(limit - start[axis]) / d[axis] for limit, axis in ((w - 1, 0), (0, 0), (h - 1, 1), (0, 1))
               if abs(d[axis]) > 1e-6]
    return start, start + d * min((t for t in reaches if t > 0), default=0)


def band(shape, start, end, width: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.line(mask, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), 255, width, cv2.LINE_AA)
    return mask.astype(np.float32) / 255.0
