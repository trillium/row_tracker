"""Pairs each camera stroke with its PM5 stroke by time, and learns the lag between them.

The PM5 counts a stroke at some point in the cycle that depends on the machine
and the bridge, and the camera adds its own delay. Nothing here assumes where:
the lag is `PM5 time - camera event time`, learned as the median over the row,
once for the catch and once for the finish. The event whose lag is nearer zero
is the one the PM5 marks closer to, so it does the pairing: a lag larger than
half a stroke is the same lag as a smaller one a stroke earlier, and only the
nearer event can tell which stroke is meant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_PAIRS = 3
TOLERANCE_PERIODS = 0.3  # a pair further than this many strokes from the median lag is not a pair
TIE_S = 0.05  # anchors whose lags differ by less than this are the same: the catch is used


@dataclass(frozen=True)
class CameraStroke:
    catch: float  # epoch seconds on the hub's clock
    finish: float
    next_catch: float


@dataclass(frozen=True)
class Match:
    anchor: str  # "catch" or "finish": the event the pairing followed
    lag_catch_s: float  # median of PM5 time minus camera catch
    lag_finish_s: float
    spread_s: float  # median distance of a pair's lag from the median lag, on the anchor
    pairs: tuple[tuple[int, int], ...]  # (camera index, PM5 index)

    def to_dict(self) -> dict:
        return {"anchor": self.anchor, "lag_catch_s": round(self.lag_catch_s, 3),
                "lag_finish_s": round(self.lag_finish_s, 3), "spread_s": round(self.spread_s, 3),
                "matched": len(self.pairs)}


def _pair(events: np.ndarray, pm5: np.ndarray, lag: float, tolerance: float) -> list[tuple[int, int]]:
    """Each camera event with the PM5 stroke nearest `event + lag`, within tolerance, nearest first."""
    shifted = events + lag
    order = np.argsort(pm5)
    sorted_pm5 = pm5[order]
    right = np.searchsorted(sorted_pm5, shifted).clip(1, len(pm5) - 1)
    candidates = []
    for i, x in enumerate(shifted):
        for j in (right[i] - 1, right[i]):
            gap = abs(sorted_pm5[j] - x)
            if gap <= tolerance:
                candidates.append((gap, i, int(order[j])))
    used_i, used_j, pairs = set(), set(), []
    for gap, i, j in sorted(candidates):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def _follow(events: np.ndarray, pm5: np.ndarray, period: float) -> tuple[float, list[tuple[int, int]]] | None:
    """The lag within half a stroke that lines the events up with the PM5 strokes, and the pairs it makes."""
    tolerance = TOLERANCE_PERIODS * period
    sorted_pm5 = np.sort(pm5)
    best = None
    for lag in np.arange(-period / 2, period / 2, 0.01):
        right = np.searchsorted(sorted_pm5, events + lag).clip(1, len(pm5) - 1)
        gap = np.minimum(np.abs(sorted_pm5[right] - events - lag), np.abs(sorted_pm5[right - 1] - events - lag))
        # A camera stroke the PM5 never counted (or the reverse) must not drag the fit: its cost is capped.
        cost = float(np.sum(np.minimum(gap, tolerance) ** 2))
        if best is None or cost < best[0]:
            best = (cost, float(lag))
    lag = best[1]
    pairs: list[tuple[int, int]] = []
    for _ in range(5):
        pairs = _pair(events, pm5, lag, tolerance)
        if len(pairs) < MIN_PAIRS:
            return None
        refined = float(np.median([pm5[j] - events[i] for i, j in pairs]))
        if abs(refined - lag) < 1e-4:
            break
        lag = refined
    return lag, pairs


def match_strokes(camera: list[CameraStroke], pm5_times: list[float]) -> Match | None:
    """None where fewer than MIN_PAIRS strokes pair up: the row is then not joined."""
    if len(camera) < MIN_PAIRS or len(pm5_times) < MIN_PAIRS:
        return None
    pm5 = np.asarray(pm5_times, dtype=float)
    period = float(np.median(np.diff(np.sort(pm5))))
    if not np.isfinite(period) or period <= 0:
        return None
    found = {}
    for anchor in ("catch", "finish"):
        events = np.asarray([getattr(c, anchor) for c in camera], dtype=float)
        result = _follow(events, pm5, period)
        if result is not None:
            found[anchor] = result
    if not found:
        return None
    if len(found) == 2 and abs(found["finish"][0]) + TIE_S < abs(found["catch"][0]):
        anchor = "finish"
    elif "catch" in found:
        anchor = "catch"
    else:
        anchor = "finish"
    lag, pairs = found[anchor]
    lags = {name: float(np.median([pm5[j] - getattr(camera[i], name) for i, j in pairs]))
            for name in ("catch", "finish")}
    spread = float(np.median([abs(pm5[j] - getattr(camera[i], anchor) - lag) for i, j in pairs]))
    return Match(anchor, lags["catch"], lags["finish"], spread, tuple(pairs))
