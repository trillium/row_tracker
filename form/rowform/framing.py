"""Short repositioning hints for a camera whose picture cannot show what its checks need.

Both views need the whole body. Neither has to stand at any exact angle: where
the cameras are is worked out from the rowing (rowform.tri).
From the live pose of each picture this names the one change that would help
most, worded for the person moving the camera, and None when the view is good:

  the picture is black             BLACK: the laptop's lid is closed or its camera covered
  nobody seen                      "No one in view"
  the body runs off an edge        "Turn the camera left" / "right", "Tilt the camera up" / "down"
  it runs off opposite edges       "Move the camera back"
  it fills under SMALL of the picture  "Move the camera closer"

Left and right are as the picture shows them, which is the camera's own left
and right for a picture that is not mirrored (the camera page shows it so).
One stroke moves the body through much of the picture, so a body cut off at one
end of the stroke can be whole at the other, and the model's guess at a cut-off
joint strays in and out of the picture. A hint therefore answers for the last
STROKE_S together: it shows once pictures worth SHOW_S of that time asked for
it, and stays until fewer than CLEAR_S did.
"""

from __future__ import annotations

from collections import Counter, deque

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
STROKE_S = 3.0  # a stroke at 20 a minute
SHOW_S = 1.0
CLEAR_S = 0.5  # under SHOW_S, or a hint asked for in about a third of each stroke would come and go with it

NOBODY = "No one in view"
LEFT, RIGHT = "Turn the camera left", "Turn the camera right"
UP, DOWN = "Tilt the camera up", "Tilt the camera down"
BACK, CLOSER = "Move the camera back", "Move the camera closer"
BLACK = "The picture is black: open this laptop's lid or uncover its camera"

# A black picture is one whose brightest 1% of pixels, by their brightest channel, stay under DARK of 255. On three
# rows of Dec 25-27, 2026 the side laptop filmed with its lid shut: every pixel of the kept videos read about
# (R, G, B) = (0, 7, 0), the brightest 1% at 4 at most, while rows filmed in the same room in daylight and lamplight
# read 217 and over. A dim room still has a lamp, a window or a wall in light; only a closed lid or a covered lens
# leaves nothing.
DARK = 24
SAMPLE = 8  # every 8th pixel each way: about 14,000 of a 1280x720 picture, read in well under a millisecond


def black(image: np.ndarray) -> bool:
    """Whether a camera picture (H, W, 3) shows nothing at all."""
    brightest = image[::SAMPLE, ::SAMPLE].max(axis=2)
    return float(np.percentile(brightest, 99)) < DARK


def _joints(view: str) -> list[int]:
    names = [n for j in NEEDS[view] for n in (f"left_{j}", f"right_{j}")]
    return [JOINT_NAMES.index(n) for n in names]


def shoulder_share(landmarks: np.ndarray) -> float:
    """How far apart the shoulders look in one picture, over the hip-to-shoulder line's length: near 0 from
    square to the rower's side, over session.TURNED from farther round. NaN where they are not seen."""
    j = JOINT_NAMES.index
    sh = landmarks[[j("left_shoulder"), j("right_shoulder")], 0:2]
    hip = landmarks[[j("left_hip"), j("right_hip")], 0:2]
    torso = np.linalg.norm(sh.mean(axis=0) - hip.mean(axis=0))
    return float(np.linalg.norm(sh[0] - sh[1]) / torso) if torso > 0 else float("nan")


def hint(view: str, landmarks: np.ndarray | None, shape: tuple, dark: bool = False) -> str | None:
    """The hint for one picture: landmarks (J, 6) in pixels as rowform.pose reads them, shape its (h, w), and
    whether the picture was black (`black`), which no move of the camera mends."""
    if dark:
        return BLACK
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
    return None


class Framing:
    """The hint one camera shows: `update` with each live picture, `shown` is what to draw."""

    def __init__(self, view: str):
        if view not in NEEDS:
            raise ValueError(f"view must be one of {tuple(NEEDS)}")
        self.view = view
        self.shown: str | None = None
        self._recent: deque[tuple[float, str | None]] = deque()  # each picture's time and own hint, STROKE_S of them

    def update(self, t: float, landmarks: np.ndarray | None, shape: tuple, dark: bool = False) -> str | None:
        """t in seconds, increasing. Returns the hint to show now."""
        self._recent.append((t, hint(self.view, landmarks, shape, dark)))
        while t - self._recent[0][0] > STROKE_S:
            self._recent.popleft()
        each_s = (t - self._recent[0][0]) / len(self._recent)
        asked = Counter(h for _, h in self._recent if h is not None)
        if self.shown is not None and asked[self.shown] * each_s >= CLEAR_S:
            return self.shown
        most, pictures = asked.most_common(1)[0] if asked else (None, 0)
        self.shown = most if pictures * each_s >= SHOW_S else None
        return self.shown
