"""Pairs two views' 2D joints into 3D and measures knee, hip and elbow angles in space.

A flat angle shrinks when the limb turns away from the camera (a knee seen from 45 degrees off
reads straighter or more bent than it is). With both cameras calibrated, each joint seen in both
becomes one point in the side camera's frame, in metres, and the angle between two limb segments is
the true one. Angles between segments need no up direction, so the rig never has to find the floor.

The 3D angles replace the flat knee and elbow in the side view's rules; the hip angle (shoulder,
hip, knee) is new and judged by rule 11. Anything the two views cannot both see stays NaN, which
the rules treat as not visible rather than as a fault.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..join.offsets import absolute_times
from ..kinematics import SMOOTH_SECONDS, Kinematics, _fill_gaps, smooth
from ..rules import Check, RuleResult, Thresholds
from ..strokes import Stroke
from ..track import JOINT_NAMES, PoseTrack
from .calibrate import Rig

MIN_VISIBILITY = 0.3  # both views' own confidence in the joint
MAX_EPI_PX = 12.0  # a pair whose rays pass this far apart (as image distance) is two different guesses
MAX_BRACKET_S = 0.1  # the page's model skips frames while busy: a joint is read between front frames this far apart
THREE_D_RULES = [(11, "hip_hinge", "Hip hinge (3D)")]


class RigMismatch(ValueError):
    """The rig was calibrated on pictures of another size than the tracks."""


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
    for view, track in (("side", side), ("front45", front)):
        if (track.width, track.height) != tuple(rig.size[view]):
            raise RigMismatch(f"the {view} view's pictures are {track.width}x{track.height} but the rig was "
                              f"calibrated at {rig.size[view][0]}x{rig.size[view][1]}")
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


def angle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b in degrees for (N, 3) point arrays."""
    u, w = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * w, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def body_angles(j: Joints3D, side: str) -> dict[str, np.ndarray]:
    """Knee, hip and elbow angles of one body side, per side-track frame, from joints seen by both views
    and whose two rays agree (`MAX_EPI_PX`)."""
    def pt(name: str) -> np.ndarray:
        i = JOINT_NAMES.index(f"{side}_{name}")
        p = j.xyz[:, i].copy()
        p[~(j.epi_px[:, i] <= MAX_EPI_PX)] = np.nan
        return p

    sh, el, wr, hip, kn, an = (pt(n) for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
    return {"knee": angle3(hip, kn, an), "hip": angle3(sh, hip, kn), "elbow": angle3(sh, el, wr)}


def with_3d(k: Kinematics, angles: dict[str, np.ndarray]) -> Kinematics:
    """`k` with the knee, elbow and hip named in `angles` swapped for the 3D ones. Short gaps are bridged and
    the signal smoothed exactly as the flat ones were, so every rule reads them the same way."""
    window = max(1, int(round(SMOOTH_SECONDS * k.fps)) | 1)
    prepared = {name: smooth(_fill_gaps(x, k.t), window) for name, x in angles.items()}
    return replace(k, **prepared)


def drift_px(j: Joints3D) -> float:
    """The median epipolar miss over the row's confident joints: a rig that still fits keeps this at the pose
    model's own noise, and a camera that has moved since calibration raises it for every joint at once."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = j.epi_px[np.isfinite(j.epi_px)]
    return float(np.median(v)) if len(v) >= 30 else float("nan")


def drift_warning(px: float, th: Thresholds) -> str | None:
    if np.isfinite(px) and px > th.rig_drift_px:
        return (f"A camera's view has shifted since the last calibration: the two views' joints miss each other by "
                f"{px:.1f} px (more than {th.rig_drift_px:g} px). Hold the calibration board up again, and press "
                "Calibrate on a camera page.")
    return None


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
