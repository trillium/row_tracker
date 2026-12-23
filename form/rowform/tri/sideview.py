"""The side view as a camera square to the rower would see it, worked out from two cameras that are not.

The seven rules, the stroke finder and the posture measures all read one flat picture taken square from the side.
The two cameras together place every pair of joints along the rail and above it (`body.places`), and this hands
those places back as an ordinary side-view PoseTrack, so `kinematics.compute` and everything after it read the
built view exactly as they read the side camera's. It has no perspective either: a side camera a metre away sees the
near arm larger than the far one and the ends of the stroke at a slant, which the built view does not.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..join.offsets import absolute_times
from ..track import JOINT_NAMES, PoseTrack
from .body import WIDTHS, Sightings, at_times, places, rays, trust
from .calibrate import VIEWS, Rig

PX_PER_M = 500.0  # the built picture's scale: a torso is 240 px, about what the side camera's shows
MIN_COUNTED = 0.05  # a sighting that counted for less than this in the fit was as good as left out
MIN_SIGHTINGS = 2  # of a pair's four: one alone would only repeat that camera's guess


class RigMismatch(ValueError):
    """The rig was fitted on pictures of another size than the tracks."""


def check_sizes(rig: Rig, side: PoseTrack, front: PoseTrack) -> None:
    for view, track in zip(VIEWS, (side, front)):
        if (track.width, track.height) != tuple(rig.size[view]):
            raise RigMismatch(f"the {view} view's pictures are {track.width}x{track.height} but the rig was "
                              f"fitted at {rig.size[view][0]}x{rig.size[view][1]}")


def build_side_view(rig: Rig, side: PoseTrack, front: PoseTrack, lag_s: float) -> PoseTrack:
    """The square side view on the side track's own frames, the feet to the right. A pair of joints too few
    sightings agree on is NaN with no confidence, as an unseen joint is in any track."""
    check_sizes(rig, side, front)
    front_xy, front_vis = at_times(front, absolute_times(side) + lag_s)
    seen = {"side": (rays(side.xy, rig.K["side"]), trust(side.xy, side.vis, rig.size["side"])),
            "front45": (rays(front_xy, rig.K["front45"], rig.R), trust(front_xy, front_vis, rig.size["front45"]))}
    centre = np.stack([np.zeros(3)] * 2 + [-rig.R.T @ rig.T.reshape(3)] * 2)
    focal = np.array([rig.K[v][0, 0] for v in VIEWS for _ in range(2)])
    xy, vis = np.full(side.xy.shape, np.nan), np.zeros(side.vis.shape)
    for joint, (_, spread) in WIDTHS.items():
        pair = [JOINT_NAMES.index(f"{half}_{joint}") for half in ("left", "right")]
        s = Sightings(centre, np.stack([seen[v][0][:, i] for v in VIEWS for i in pair]), focal,
                      np.stack([seen[v][1][:, i] for v in VIEWS for i in pair]))
        at, _, counted = places(s, rig.axes, rig.middle_m, np.full(len(side), rig.half_m[joint]),
                                np.full(len(side), spread))
        ok = (counted > MIN_COUNTED).sum(0) >= MIN_SIGHTINGS
        flat = np.where(ok[:, None], np.stack([at[:, 0], -at[:, 1]], 1) * PX_PER_M, np.nan)
        for i in pair:
            xy[:, i], vis[:, i] = flat, np.where(ok, np.sqrt(counted.max(0)), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a stretch in which nobody was seen is all NaN
        xy += np.array([side.width, side.height]) / 2 - np.nanmedian(xy.reshape(-1, 2), axis=0)
    return PoseTrack(side.t, xy, vis, np.full(side.world.shape, np.nan), side.width, side.height,
                     {**side.meta, "built_from": "+".join(VIEWS)})
