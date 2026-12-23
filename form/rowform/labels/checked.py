"""Which of one camera's joints the other camera confirms, and where those joints fall in the picture.

For each picture of one camera, the other camera's joints are read at the same instant and the two lines of sight
met in space (`tri.angles.triangulate_points`; not `tri.body.places`, which would force a wrong sighting onto a
symmetric body instead of exposing it). A joint is kept when that point falls within MEET_PX of what both cameras
read, and the limbs it belongs to are as long as they usually are. The label is the point seen from this camera.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..join.offsets import absolute_times
from ..track import JOINT_NAMES, MIN_VISIBILITY, PoseTrack
from ..tri.angles import triangulate_points
from ..tri.body import at_times, trust
from ..tri.calibrate import VIEWS, Rig

MEET_PX = 5.0  # in a 1280x720 picture: how far the met point may fall from either camera's own reading
LIMB_OFF_SHARE = 0.10  # a limb is steady within this share of its usual length,
LIMB_OFF_M = 0.03  # or this many metres, whichever is more: a short limb's share is under the triangulation's noise
MIN_LIMB_MOMENTS = 30  # fewer met moments than this say nothing about a limb's usual length

LIMBS = tuple(
    (f"{a}_{x}", f"{b}_{y}")
    for a, b in (("left", "left"), ("right", "right"))
    for x, y in (("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
                 ("ankle", "heel"), ("ankle", "foot_index"), ("heel", "foot_index"))
) + (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"), ("nose", "left_ear"), ("nose", "right_ear"))

# Why a joint the camera's own teacher track was sure of got no label, in the order the reasons are tried.
LEFT_OUT = ("feet_cut_off", "cameras_not_placed", "one_camera", "views_apart", "limb_not_steady")


@dataclass
class Checked:
    xy: np.ndarray  # (N, J, 2) the kept joints as this camera sees the met points, NaN where not kept
    seen: np.ndarray  # (N, J) the joints this camera's own track was sure of
    why: dict[str, int]  # LEFT_OUT -> how many of those got no label

    @property
    def kept(self) -> np.ndarray:
        return np.isfinite(self.xy[..., 0])


def _project(rig: Rig, view: str, points: np.ndarray) -> np.ndarray:
    P = rig.projection(view)
    p = points @ P[:, :3].T + P[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        return p[..., :2] / p[..., 2:] * np.diag(rig.K[view])[:2] + rig.K[view][:2, 2]


def _met(rig: Rig, view: str, own: PoseTrack, other: PoseTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One stretch of `view`'s pictures against the other camera under one rig: ((N, J, 3) met points,
    (N, J) both cameras sure of the joint, (N, J) the point's miss in pixels in the worse of the two views)."""
    other_view = VIEWS[1 - VIEWS.index(view)]
    # The front view stamps an instant `lag_s` later than the side view does.
    lag = rig.lag_s if view == "side" else -rig.lag_s
    xy, vis = at_times(other, absolute_times(own) + lag)
    both = (trust(own.xy, own.vis, rig.size[view]) > 0) & (trust(xy, vis, rig.size[other_view]) > 0)
    read = {view: own.xy, other_view: xy}
    points = np.full((*both.shape, 3), np.nan)
    points[both] = triangulate_points(rig, read["side"][both], read["front45"][both])[0]
    miss = np.maximum(*(np.linalg.norm(_project(rig, v, points) - read[v], axis=-1) for v in VIEWS))
    return points, both, miss


def _steady(points: np.ndarray) -> np.ndarray:
    """(N, J): which of the met points' limbs vouch for them. A joint needs a steady limb, and no more unsteady
    ones than steady: with one wrong wrist the elbow keeps its steady upper arm and the wrist has nothing."""
    good, bad = np.zeros(points.shape[:2], dtype=int), np.zeros(points.shape[:2], dtype=int)
    for one, two in LIMBS:
        i, j = JOINT_NAMES.index(one), JOINT_NAMES.index(two)
        length = np.linalg.norm(points[:, i] - points[:, j], axis=1)
        measured = np.isfinite(length)
        if measured.sum() < MIN_LIMB_MOMENTS:
            continue
        usual = np.median(length[measured])
        ok = np.abs(length - usual) <= max(LIMB_OFF_SHARE * usual, LIMB_OFF_M)
        for joint in (i, j):
            good[:, joint] += measured & ok
            bad[:, joint] += measured & ~ok
    return (good > 0) & (good >= bad)


def check_view(view: str, own: PoseTrack, other: PoseTrack, stretches: list[tuple[slice, Rig | None]],
               cut_off: tuple[str, ...] = ()) -> Checked:
    """`view`'s whole track against the other camera. `stretches` cuts `own` into the runs of pictures each rig
    holds for, None where the cameras could not be placed. `cut_off` names joints no label may claim."""
    seen = (np.nan_to_num(own.vis) >= MIN_VISIBILITY) & np.isfinite(own.xy).all(-1)
    xy = np.full(own.xy.shape, np.nan)
    why: Counter = Counter()
    allowed = np.array([name not in cut_off for name in JOINT_NAMES])
    for run, rig in stretches:
        here = seen[run]
        why["feet_cut_off"] += int((here & ~allowed).sum())
        here = here & allowed
        if rig is None:
            why["cameras_not_placed"] += int(here.sum())
            continue
        points, both, miss = _met(rig, view, own.slice(run.start, run.stop), other)
        label = _project(rig, view, points)
        with np.errstate(invalid="ignore"):
            inside = ((label >= 0) & (label < np.array([own.width, own.height]))).all(-1)
            meets = both & allowed & (miss <= MEET_PX) & inside
        points = np.where(meets[..., None], points, np.nan)
        kept = here & meets & _steady(points)
        why["one_camera"] += int((here & ~both).sum())
        why["views_apart"] += int((here & both & ~meets).sum())
        why["limb_not_steady"] += int((here & meets & ~kept).sum())
        xy[run] = np.where(kept[..., None], label, np.nan)
    return Checked(xy, seen, {reason: why[reason] for reason in LEFT_OUT})
