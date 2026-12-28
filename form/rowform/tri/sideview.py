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
from .calibrate import VIEWS, Rig, check_sizes

PX_PER_M = 500.0  # the built picture's scale: a torso is 240 px, about what the side camera's shows
MIN_COUNTED = 0.05  # a sighting that counted for less than this in the fit was as good as left out
MIN_SIGHTINGS = 2  # of a pair's four: one alone would only repeat that camera's guess


def fit_pairs(rig: Rig, side: PoseTrack, front: PoseTrack, lag_s: float) -> dict[str, tuple[np.ndarray, ...]]:
    """Where each pair of joints is in every frame of the side track, from both cameras' sightings at that instant
    (`body.places`): per joint name, (N, 4) forward, up, half the pair's width and the middle's place to the left,
    all in metres in the rower's axes; (N,) whether enough sightings agree to say so; (N,) how much the best of
    them counted. Not ok means too few sightings counted, or only one of the cameras saw the rower at all: one
    camera alone reads the stroke's timing up to half a second off."""
    check_sizes(rig, side, front)
    front_xy, front_vis = at_times(front, absolute_times(side) + lag_s)
    both = (front_vis > 0).any(1)
    seen = {"side": (rays(side.xy, rig.K["side"]), trust(side.xy, side.vis, rig.size["side"])),
            "front45": (rays(front_xy, rig.K["front45"], rig.R), trust(front_xy, front_vis, rig.size["front45"]))}
    centre = np.stack([np.zeros(3)] * 2 + [-rig.R.T @ rig.T.reshape(3)] * 2)
    focal = np.array([rig.K[v][0, 0] for v in VIEWS for _ in range(2)])
    fitted = {}
    for joint, (_, spread) in WIDTHS.items():
        pair = [JOINT_NAMES.index(f"{half}_{joint}") for half in ("left", "right")]
        s = Sightings(centre, np.stack([seen[v][0][:, i] for v in VIEWS for i in pair]), focal,
                      np.stack([seen[v][1][:, i] for v in VIEWS for i in pair]))
        at, _, counted = places(s, rig.axes, rig.middle_m, np.full(len(side), rig.half_m[joint]),
                                np.full(len(side), spread))
        ok = both & ((counted > MIN_COUNTED).sum(0) >= MIN_SIGHTINGS)
        fitted[joint] = (at, ok, np.where(ok, np.sqrt(counted.max(0)), 0.0))
    return fitted


def build_side_view(rig: Rig, side: PoseTrack, front: PoseTrack, lag_s: float) -> PoseTrack:
    """The square side view on the side track's own frames, the feet to the right. A pair of joints too few
    sightings agree on is NaN with no confidence, as an unseen joint is in any track, and so is everything in a
    moment only one of the cameras saw the rower in."""
    xy, vis = np.full(side.xy.shape, np.nan), np.zeros(side.vis.shape)
    for joint, (at, ok, confidence) in fit_pairs(rig, side, front, lag_s).items():
        flat = np.where(ok[:, None], np.stack([at[:, 0], -at[:, 1]], 1) * PX_PER_M, np.nan)
        for half in ("left", "right"):
            i = JOINT_NAMES.index(f"{half}_{joint}")
            xy[:, i], vis[:, i] = flat, confidence
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a stretch in which nobody was seen is all NaN
        xy += np.array([side.width, side.height]) / 2 - np.nanmedian(xy.reshape(-1, 2), axis=0)
    return PoseTrack(side.t, xy, vis, np.full(side.world.shape, np.nan), side.width, side.height,
                     {**side.meta, "built_from": "+".join(VIEWS)})
