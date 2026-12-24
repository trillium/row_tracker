"""The live 3D body for the bridge's /strokes page: the two views' newest moment as one set of joints in space.

Each view's last seconds go through the plain triangulation (`rowform.tri.angles.triangulate`), and the newest
frame of the side view that the front-left view's frames bracket becomes the body. Its points are turned from the
side camera's frame into the rower's own axes, which the rig found while placing the cameras (`Rig.axes`), so the
page draws the same figure however the laptops stand: f along the rail toward the feet, l to the rower's left, u
up, in metres.

`LiveBody.message()` is what goes up the bridge feed, `{"type": "body3d", "state": ..., "pts": ...}`. The live
back reading of the same moment (rowform.hub.backlive) joins an ok body as `spine`, its nine points put in the
same axes by `to_rower(xyz, body.axes)`, and `back`, the back's bend and whether it warns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..tri.angles import Joints3D, triangulate
from ..tri.calibrate import Rig, RigMismatch
from ..track import JOINT_NAMES, PoseTrack
from .pipeline import PREVIEW_JOINTS

WINDOW_S = 3.0  # each view's last seconds that are paired: the hub's own model can read a view a second or two late
MIN_JOINTS = 6  # a moment with fewer joints seen by both views is not drawn
MAX_EPI_PX = 12.0  # a joint whose two rays pass this far apart (as picture distance) is two different guesses

# The states the page is told. learning: no rig fits the cameras yet (the hub has not worked out where they stand
# from this row's rowing, or a laptop moved since the last row). unseen: the two views do not both see the body now.
# A laptop moved during a row is not told apart: turned round the rower, both views' rays still meet, only in the
# wrong place, so the body is drawn from the old rig until the hub places the cameras again, within a minute.
OK, LEARNING, UNSEEN = "ok", "learning", "unseen"

_SHOWN = [JOINT_NAMES.index(name) for name in PREVIEW_JOINTS]


@dataclass
class LiveBody:
    state: str
    joints: Joints3D | None = None
    frame: int | None = None  # the side view's frame that is drawn
    axes: np.ndarray | None = None  # rows f, l, u, in the side camera's frame
    t: float | None = None  # when the drawn frame was taken, seconds since the epoch on the hub's clock

    def message(self, spine: np.ndarray | None = None, back: dict | None = None) -> dict:
        """`spine`, the back reading's points at this moment (BackLive.spine_at), (9, 3) in the side camera's
        frame, and `back` (BackLive.now()) join an ok body; the page draws the body without them."""
        message = {"type": "body3d", "state": self.state, "pts": None}
        if self.state != OK:
            return message
        seen = _agreed(self.joints)[self.frame]
        xyz = to_rower(self.joints.xyz[self.frame], self.axes)
        message["pts"] = {name: _rounded(xyz[i]) for name, i in zip(PREVIEW_JOINTS, _SHOWN) if seen[i]}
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


def _agreed(j: Joints3D) -> np.ndarray:
    """(N, J): a joint both views saw and whose two rays agree."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(j.xyz).all(-1) & (j.epi_px <= MAX_EPI_PX)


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
    try:
        j = triangulate(rig, side, front, 0.0 if offset_s is None else offset_s)
    except RigMismatch:  # the pictures' size changed since the rig was worked out
        return LiveBody(LEARNING)
    frames = np.nonzero(_agreed(j)[:, _SHOWN].sum(1) >= MIN_JOINTS)[0]
    if not len(frames):
        return LiveBody(UNSEEN)
    frame = int(frames[-1])
    t0 = side.meta.get("t0")  # a hub track's own start; a track without one cannot be matched to other readings
    return LiveBody(OK, j, frame, rower_axes(rig), None if t0 is None else float(t0) + float(side.t[frame]))
