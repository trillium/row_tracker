"""Short repositioning hints for a camera whose picture cannot show what its checks need.

The side view needs the whole body side-on, the back included (its outline
is read for the back's curve); the front-left view needs the whole body.
From the live pose of each picture this names the one change that would help
most, worded for the person moving the camera, and None when the view is good:

  nobody seen                      "No one in view"
  the body runs off an edge        "Turn the camera left" / "right", "Tilt the camera up" / "down"
  it runs off opposite edges       "Move the camera back"
  it fills under SMALL of the picture  "Move the camera closer"
  side view, body turned to it     "Turn the camera square to your side"

Left and right are as the picture shows them, which is the camera's own left
and right for a picture that is not mirrored (the camera page shows it so).
A hint shows once it has held for HOLD_S, and clears once the view has been
good for HOLD_S, so it does not flicker while the rower moves.
"""

from __future__ import annotations

import numpy as np

from .track import JOINT_NAMES

# Joints each view must see, by name without the side; both sides are checked.
NEEDS = {
    "side": ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ear"),
    "front45": ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"),
}
# A joint this close to an edge, as a share of the picture, counts as cut off:
# the body part around the joint runs past it.
EDGE = 0.02
# The body (its joints' box) taller and wider than this share of the picture is close enough.
SMALL = 0.4
# Shoulder width over the hip-to-shoulder line's length; the same limit the
# side view's session warning uses (session.SIDE_ON_WARN).
SIDE_ON = 0.35
HOLD_S = 1.0

NOBODY = "No one in view"
LEFT, RIGHT = "Turn the camera left", "Turn the camera right"
UP, DOWN = "Tilt the camera up", "Tilt the camera down"
BACK, CLOSER = "Move the camera back", "Move the camera closer"
SQUARE = "Turn the camera square to your side"


def _joints(view: str) -> list[int]:
    names = [n for j in NEEDS[view] for n in (f"left_{j}", f"right_{j}")]
    return [JOINT_NAMES.index(n) for n in names]


def hint(view: str, landmarks: np.ndarray | None, shape: tuple) -> str | None:
    """The hint for one picture: landmarks (J, 6) in pixels as rowform.pose reads them, shape its (h, w)."""
    if landmarks is None:
        return NOBODY
    h, w = shape[:2]
    pts = landmarks[_joints(view), 0:2] / np.array([w, h], dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return NOBODY
    left, right = bool(np.any(pts[:, 0] < EDGE)), bool(np.any(pts[:, 0] > 1 - EDGE))
    top, bottom = bool(np.any(pts[:, 1] < EDGE)), bool(np.any(pts[:, 1] > 1 - EDGE))
    if (left and right) or (top and bottom):
        return BACK
    if left or right or top or bottom:
        return LEFT if left else RIGHT if right else UP if top else DOWN
    span = pts.max(axis=0) - pts.min(axis=0)
    if span[0] < SMALL and span[1] < SMALL:
        return CLOSER
    if view == "side":
        j = JOINT_NAMES.index
        sh = landmarks[[j("left_shoulder"), j("right_shoulder")], 0:2]
        hip = landmarks[[j("left_hip"), j("right_hip")], 0:2]
        torso = np.linalg.norm(sh.mean(axis=0) - hip.mean(axis=0))
        if torso > 0 and np.linalg.norm(sh[0] - sh[1]) / torso > SIDE_ON:
            return SQUARE
    return None


_NOTHING = object()  # no change waiting; None is itself a change (to no hint)


class Framing:
    """The hint one camera shows: `update` with each live picture, `shown` is what to draw."""

    def __init__(self, view: str):
        if view not in NEEDS:
            raise ValueError(f"view must be one of {tuple(NEEDS)}")
        self.view = view
        self.shown: str | None = None
        self._pending: object = _NOTHING
        self._since = 0.0

    def update(self, t: float, landmarks: np.ndarray | None, shape: tuple) -> str | None:
        """t in seconds, increasing. Returns the hint to show now."""
        now = hint(self.view, landmarks, shape)
        if now == self.shown:
            self._pending = _NOTHING
            return self.shown
        if now != self._pending:
            self._pending, self._since = now, t
        if t - self._since >= HOLD_S:
            self.shown, self._pending = now, _NOTHING
        return self.shown
