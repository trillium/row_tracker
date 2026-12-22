"""Splits a session into strokes from the handle's travel.

The handle (wrist) is closest to the feet at the catch and farthest at the
finish, so the catch and finish are the turning points of handle_cm. A
turning point counts only once the handle has moved back by REVERSAL_CM, which
ignores the small wobbles of a hesitant recovery and confirms each stroke as
soon as the next one is under way (what the live view needs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A real stroke moves the handle 100-160 cm; the wobbles to ignore are under 15 cm.
REVERSAL_CM = 30.0
# A drive shorter than this is no stroke: between pieces the hands also move
# when the rower drinks, wipes their face or puts the handle down.
MIN_DRIVE_CM = 65.0


@dataclass(frozen=True)
class Stroke:
    catch: int  # frame index of the catch
    finish: int  # frame index of the finish
    next_catch: int  # frame index of the next catch, which ends the recovery


def turning_points(x: np.ndarray, threshold: float) -> list[tuple[int, str]]:
    """Alternating ("min"/"max") extremes that the signal reversed from by threshold."""
    idx = np.flatnonzero(np.isfinite(x))
    if len(idx) < 2:
        return []
    points: list[tuple[int, str]] = []
    lo = hi = ext = int(idx[0])
    mode = None
    for i in idx[1:]:
        i = int(i)
        if mode is None:
            if x[i] > x[hi]:
                hi = i
            if x[i] < x[lo]:
                lo = i
            if x[hi] - x[lo] >= threshold:
                if hi > lo:
                    points.append((lo, "min"))
                    mode, ext = "up", hi
                else:
                    points.append((hi, "max"))
                    mode, ext = "down", lo
        elif mode == "up":
            if x[i] > x[ext]:
                ext = i
            elif x[ext] - x[i] >= threshold:
                points.append((ext, "max"))
                mode, ext = "down", i
        else:
            if x[i] < x[ext]:
                ext = i
            elif x[i] - x[ext] >= threshold:
                points.append((ext, "min"))
                mode, ext = "up", i
    # A recording that starts mid-stroke makes its first frame look like an
    # extreme; it is not a real catch or finish.
    if points and points[0][0] == int(idx[0]):
        points = points[1:]
    return points


def segment(handle_cm: np.ndarray, threshold: float = REVERSAL_CM) -> list[Stroke]:
    """Complete strokes: catch -> finish -> next catch, with a drive of at least MIN_DRIVE_CM."""
    pts = turning_points(handle_cm, threshold)
    strokes = []
    for k in range(len(pts) - 2):
        (c, kc), (f, kf), (n, kn) = pts[k], pts[k + 1], pts[k + 2]
        if (kc, kf, kn) == ("min", "max", "min") and handle_cm[f] - handle_cm[c] >= MIN_DRIVE_CM:
            strokes.append(Stroke(c, f, n))
    return strokes
