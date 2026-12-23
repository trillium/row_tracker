"""Where two cameras' lines of sight to one joint meet, in the side camera's frame, and the hip rule.

This is the plain triangulation: any one thing seen by both cameras becomes a point in space, a skeleton to draw
or a hand to find. The rules do not read it. A joint one camera guesses wrong bends its point, which the built side
view (`sideview`) avoids by asking all four sightings of a pair of joints at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..join.offsets import absolute_times
from ..kinematics import Kinematics
from ..rules import Check, RuleResult, Thresholds
from ..strokes import Stroke
from ..track import JOINT_NAMES, PoseTrack
from .body import MAX_BRACKET_S, MIN_VISIBILITY
from .calibrate import Rig, check_sizes

THREE_D_RULES = [(11, "hip_hinge", "Hip hinge (3D)")]


@dataclass
class Joints3D:
    xyz: np.ndarray  # (N, J, 3) metres in the side camera's frame, N the side track's frames; NaN where unseen
    epi_px: np.ndarray  # (N, J) how far the two views' rays miss each other, in pixels; NaN where unseen
    paired_frames: int


def triangulate_points(rig: Rig, side_xy: np.ndarray, front_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the two cameras' lines of sight to one thing meet: `side_xy` and `front_xy` are (M, 2) pixels of the
    same M things at the same instant. Gives (M, 3) points in the side camera's frame, in metres by the rig's ruler
    (x right, y down, z away from the camera), and (M,) how far each pair of lines misses, in pixels. A point that
    is NaN in either view, or would lie behind a camera, is NaN in both."""
    a, b = np.asarray(side_xy, dtype=float).reshape(-1, 2), np.asarray(front_xy, dtype=float).reshape(-1, 2)
    pts, px = np.full((len(a), 3), np.nan), np.full(len(a), np.nan)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if not ok.any():
        return pts, px
    pa = cv2.undistortPoints(a[ok].reshape(-1, 1, 2), rig.K["side"], None).reshape(-1, 2)
    pb = cv2.undistortPoints(b[ok].reshape(-1, 1, 2), rig.K["front45"], None).reshape(-1, 2)
    h = cv2.triangulatePoints(rig.projection("side"), rig.projection("front45"), pa.T, pb.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (h[:3] / h[3]).T
    # The epipolar (Sampson) distance of the two normalised observations, scaled to pixels by the focal length.
    e = _essential(rig)
    xa, xb = np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))]
    ex_a, etx_b = xa @ e.T, xb @ e
    num = np.sum(xb * ex_a, axis=1) ** 2
    den = ex_a[:, 0] ** 2 + ex_a[:, 1] ** 2 + etx_b[:, 0] ** 2 + etx_b[:, 1] ** 2
    miss = np.sqrt(num / np.maximum(den, 1e-18)) * 0.5 * (rig.K["side"][0, 0] + rig.K["front45"][0, 0])
    good = np.isfinite(p).all(1) & (p[:, 2] > 0) & ((p @ rig.R.T + rig.T.reshape(1, 3))[:, 2] > 0)
    pts[ok], px[ok] = np.where(good[:, None], p, np.nan), np.where(good, miss, np.nan)
    return pts, px


def triangulate(rig: Rig, side: PoseTrack, front: PoseTrack, offset_s: float) -> Joints3D:
    check_sizes(rig, side, front)
    n, nj = len(side), len(JOINT_NAMES)
    xyz = np.full((n, nj, 3), np.nan)
    epi = np.full((n, nj), np.nan)
    # The cameras free-run, so a front frame is up to half a frame off the side frame it pairs with, and a knee
    # moves centimetres in that time: the front joints are read at the side frame's own instant.
    if len(front) < 2 or len(side) == 0:
        return Joints3D(xyz, epi, 0)
    t_front = absolute_times(front) - offset_s
    t_side = absolute_times(side)
    right = np.searchsorted(t_front, t_side).clip(1, max(len(t_front) - 1, 1))
    left = right - 1
    span = t_front[right] - t_front[left]
    si = np.nonzero((t_side >= t_front[left]) & (t_side <= t_front[right]) & (span <= MAX_BRACKET_S))[0]
    pairs = si
    if not len(si):
        return Joints3D(xyz, epi, 0)
    w = ((t_side[si] - t_front[left[si]]) / np.maximum(span[si], 1e-9))[:, None, None]
    fl, fr = left[si], right[si]
    a = side.xy[si]  # (P, J, 2)
    b = front.xy[fl] * (1 - w) + front.xy[fr] * w
    front_vis = np.minimum(front.vis[fl], front.vis[fr])
    ok = np.isfinite(a).all(-1) & np.isfinite(b).all(-1) \
        & (side.vis[si] >= MIN_VISIBILITY) & (front_vis >= MIN_VISIBILITY)
    pts, px = triangulate_points(rig, a[ok], b[ok])
    rows, cols = np.nonzero(ok)
    xyz[si[rows], cols] = pts
    epi[si[rows], cols] = px
    return Joints3D(xyz, epi, len(pairs))


def _essential(rig: Rig) -> np.ndarray:
    t = rig.T.reshape(3)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return tx @ rig.R


def rule_hip(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    number, key, title = THREE_D_RULES[0]
    c, f = s.catch, s.finish
    hip_c, hip_f = float(k.hip[c]), float(k.hip[f])
    checks = [
        Check("hip angle at the catch", round(hip_c, 1) if np.isfinite(hip_c) else hip_c,
              f"<= {th.catch_hip_max:g} deg", hip_c <= th.catch_hip_max),
        Check("hip angle at the finish", round(hip_f, 1) if np.isfinite(hip_f) else hip_f,
              f">= {th.finish_hip_min:g} deg", hip_f >= th.finish_hip_min),
    ]
    unseen = [x.name for x in checks if x.unseen]
    if unseen:
        for x in checks:
            if x.unseen:
                x.value = None
        return RuleResult(number, key, title, "skip", checks, "not visible: " + ", ".join(unseen))
    return RuleResult(number, key, title, "pass" if all(x.ok for x in checks) else "fail", checks)
