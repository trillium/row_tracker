"""Where the rower's left and right halves are from the front-left camera alone, once the cameras are placed.

Seen from 45 degrees the near hand is larger and lower in the picture than the far one, and how much changes as they
come closer: a level handle looks tilted, and two arms that move as one seem to move one after the other. But each
half of the body stays in an upright plane of its own along the rail, as far to the side as the body is wide there, so
the line of sight to one of its joints meets that plane in one place: how far forward and how high the joint is, in
metres, which compares with the other half's.

It holds for joints that keep their distance from the middle, as hands on a handle do. An elbow flares by a hand's
width as it bends, and from 45 degrees that reads as the same distance forward or back.
"""

from __future__ import annotations

import numpy as np

from ..track import PoseTrack
from .body import rays
from .calibrate import Rig

VIEW = "front45"


def on_its_plane(rig: Rig, front: PoseTrack, name: str) -> np.ndarray:
    """(N, 2) metres forward and up of the front-left view's joint `name`, such as "left_wrist"; NaN where unread."""
    half, _, joint = name.partition("_")
    xy = front.joint(name)
    ray = rays(xy, rig.K[VIEW], rig.R) @ rig.axes
    centre = (-rig.R.T @ rig.T.reshape(3)) @ rig.axes
    plane = rig.middle_m + (1 if half == "left" else -1) * rig.half_m[joint]
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (plane - centre[2]) / ray[:, 2]
        at = centre[:2] + along[:, None] * ray[:, :2]
        ok = np.isfinite(xy).all(1) & (along > 0)
    return np.where(ok[:, None], at, np.nan)
