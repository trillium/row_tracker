"""Which laptop is the side camera: the one standing nearer square to the rower's side.

Both laptops open the same camera page, and the hub gives each a place as it joins (`side` or `front45`). No two
laptops can stand in the same spot, so what each one sees tells them apart: the hub hands the side place to the one
whose picture is nearer a square side view, and the two trade places mid-row when the first hand-out was wrong. A
first guess comes from each picture alone, within seconds; the placing of both cameras (`calibrate.place`) settles it.
"""

from __future__ import annotations

import numpy as np

from ..track import PoseTrack
from .calibrate import Rig, seen_from

# The placing finds a camera's direction within about 3 degrees. Two laptops nearly as far from square gain little
# from trading places, and must not trade back and forth from one placing to the next.
SWAP_MARGIN_DEG = 10.0
# One picture tells a camera's direction within about 25 degrees (`calibrate.seen_from`).
GUESS_MARGIN_DEG = 25.0
GUESS_FRAMES = 90  # three seconds of poses: fewer say little about how far apart the shoulders look


def off_square_deg(facing_deg: float) -> float:
    """How far round from a square side view a camera facing this way stands, 0 to 90, on either side."""
    return float(np.degrees(np.arcsin(min(1.0, abs(np.sin(np.radians(facing_deg)))))))


def crossed(side_deg: float, front_deg: float, margin_deg: float) -> bool:
    """Whether the camera in the front45 place stands nearer square than the one in the side place, by the margin."""
    return off_square_deg(front_deg) + margin_deg < off_square_deg(side_deg)


def rig_crossed(rig: Rig) -> bool:
    return crossed(rig.facing_deg("side"), rig.facing_deg("front45"), SWAP_MARGIN_DEG)


def picture_facing_deg(track: PoseTrack | None) -> float | None:
    """Roughly which way a camera faces, from its own last seconds of poses; None while they say too little."""
    if track is None or len(track) < GUESS_FRAMES:
        return None
    ways = seen_from(track)
    return ways[0][0] if ways else None


def guess_crossed(side: PoseTrack | None, front: PoseTrack | None) -> bool:
    """The first guess, before the cameras are placed: each picture alone says how far round its camera stands."""
    a, b = picture_facing_deg(side), picture_facing_deg(front)
    return a is not None and b is not None and crossed(a, b, GUESS_MARGIN_DEG)
