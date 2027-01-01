"""The live 3D body for the bridge's /strokes page: the two views' newest moment as one set of joints in space.

The joints are placed by the same fit that builds the side view (`rowform.tri.sideview.fit_pairs`): both cameras'
four sightings of each left and right pair of joints are fitted together to one body that shares its place along
the rail and its height between left and right, so a sighting that is wrong is outvoted by the others instead of
dropping or bending the joint, as it does where two lines of sight are simply met. The pair is drawn with its left
joint at the pair's middle plus half its width and its right at the middle minus. Only the newest `FIT_S` of the
`WINDOW_S` each view hands over is fitted, and the newest frame in it that places enough joints is the body. The
nose has no pair, so it is the plain meeting of its two lines of sight (`angles.triangulate`), drawn only where
they meet. The points come in the rower's own axes, which the rig found while placing the cameras (`Rig.axes`), so
the page draws the same figure however the laptops stand: f along the rail toward the feet, l to the rower's left,
u up, in metres.

`LiveBody.message()` is what goes up the bridge feed, `{"type": "body3d", "state": ..., "pts": ...}`. The live
back reading of the same moment (rowform.hub.backlive) joins an ok body as `spine`, its nine points put in the
same axes by `to_rower(xyz, body.axes)`, and `back`, the back's bend and whether it warns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..tri.angles import triangulate
from ..tri.calibrate import Rig, RigMismatch
from ..tri.sideview import fit_pairs
from ..track import JOINT_NAMES, PoseTrack
from .pipeline import PREVIEW_JOINTS

WINDOW_S = 3.0  # each view's last seconds that are paired: the hub's own model can read a view a second or two late
MIN_JOINTS = 6  # a moment with fewer joints seen by both views is not drawn
MAX_EPI_PX = 12.0  # the nose, which has no pair to fit: its two rays passing this far apart (as picture distance) are two guesses
FIT_S = 0.4  # the newest of the window that is fitted: the body drawn is the newest frame, and a fit costs per frame

# The states the page is told. learning: no rig fits the cameras yet (the hub has not worked out where they stand
# from this row's rowing, or a laptop moved since the last row). unseen: the two views do not both see the body now.
# A laptop moved during a row is not told apart: turned round the rower, both views' rays still meet, only in the
# wrong place, so the body is drawn from the old rig until the hub places the cameras again, within a minute.
OK, LEARNING, UNSEEN = "ok", "learning", "unseen"

@dataclass
class LiveBody:
    state: str
    pts: dict[str, np.ndarray] | None = None  # joint name -> (f, l, u) metres in the rower's axes
    axes: np.ndarray | None = None  # rows f, l, u, in the side camera's frame
    t: float | None = None  # when the drawn frame was taken, seconds since the epoch on the hub's clock

    def message(self, spine: np.ndarray | None = None, back: dict | None = None) -> dict:
        """`spine`, the back reading's points at this moment (BackLive.spine_at), (9, 3) in the side camera's
        frame, and `back` (BackLive.now()) join an ok body; the page draws the body without them."""
        message = {"type": "body3d", "state": self.state, "pts": None}
        if self.state != OK:
            return message
        message["pts"] = {name: _rounded(p) for name, p in self.pts.items()}
        if spine is not None:
            message["spine"] = [_rounded(p) for p in to_rower(spine, self.axes)]
        if back is not None:
            message["back"] = back
        return message


def _rounded(point: np.ndarray) -> list[float]:
    return [round(float(v), 3) for v in point]


def to_rower(xyz: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Points in the side camera's frame, (..., 3) metres, in the rower's axes f, l, u."""
    return np.asarray(xyz) @ axes.T


def rower_axes(rig: Rig) -> np.ndarray:
    """Rows f, l, u in the side camera's frame. The rig holds them as columns forward, up, left."""
    return rig.axes[:, [0, 2, 1]].T


def paired_joints(fitted: dict) -> dict[str, np.ndarray]:
    """`fit_pairs`' result as joint name -> (N, 3) in the rower's axes f, l, u, NaN where not placed; the pair's
    left joint is its middle plus half its width, the right its middle minus."""
    placed = {}
    for joint, (at, ok, _) in fitted.items():
        for half, sign in (("left", 1.0), ("right", -1.0)):
            name = f"{half}_{joint}"
            if name in PREVIEW_JOINTS:
                placed[name] = np.where(ok[:, None], np.stack([at[:, 0], at[:, 3] + sign * at[:, 2], at[:, 1]], 1), np.nan)
    return placed


def live_body(rig: Rig | None, side: PoseTrack | None, front: PoseTrack | None,
              offset_s: float | None) -> LiveBody | None:
    """The newest moment both views saw, from the last `WINDOW_S` of the side and front-left views.

    None while neither view has a pose: the page then shows no 3D figure, as it shows no flat one. `offset_s` is
    how much later the front view stamps an instant (`LiveJoin.offset_s`); until the row has taught it, the views
    are paired as stamped, a few hundredths of a second apart, which the rays' agreement check absorbs."""
    if side is None and front is None:
        return None
    if rig is None:
        return LiveBody(LEARNING)
    if side is None or front is None:
        return LiveBody(UNSEEN)
    lag = 0.0 if offset_s is None else offset_s
    newest = side.slice(int(np.searchsorted(side.t, side.t[-1] - FIT_S)), len(side)) if len(side) else side
    try:
        fitted = fit_pairs(rig, newest, front, lag)
        met = triangulate(rig, newest, front, lag)
    except RigMismatch:  # the pictures' size changed since the rig was worked out
        return LiveBody(LEARNING)
    placed = paired_joints(fitted)
    nose = JOINT_NAMES.index("nose")
    with np.errstate(invalid="ignore"):
        placed["nose"] = np.where((met.epi_px[:, nose] <= MAX_EPI_PX)[:, None],
                                  to_rower(met.xyz[:, nose], rower_axes(rig)), np.nan)
    count = np.isfinite(np.stack(list(placed.values()))[..., 0]).sum(0)
    frames = np.nonzero(count >= MIN_JOINTS)[0]
    if not len(frames):
        return LiveBody(UNSEEN)
    frame = int(frames[-1])
    pts = {name: placed[name][frame] for name in PREVIEW_JOINTS if name in placed and np.isfinite(placed[name][frame]).all()}
    t0 = side.meta.get("t0")  # a hub track's own start; a track without one cannot be matched to other readings
    return LiveBody(OK, pts, rower_axes(rig), None if t0 is None else float(t0) + float(newest.t[frame]))
