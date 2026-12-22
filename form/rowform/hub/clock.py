"""Maps a camera page's clock onto the hub's clock.

A page pings the hub and reports, for each round trip, when it sent the ping
(c0), when the hub answered (s, hub time) and when the answer arrived (c1), all
in milliseconds since the epoch. The hub clock reading `s` was taken somewhere
inside the round trip, so the estimate `s - (c0 + c1) / 2` is wrong by at most
half the round trip. The round trip with the lowest delay among the last
`window` therefore has the smallest possible error, which is why only that one
is used instead of an average that a slow Wi-Fi hop would pull off.
"""

from __future__ import annotations

from collections import deque

WINDOW = 20  # samples kept: 20 pings at one per 5 s is the last 100 s


class ClockSync:
    def __init__(self, window: int = WINDOW):
        self._samples: deque[tuple[float, float]] = deque(maxlen=window)  # (rtt, offset)
        self._estimates: deque[float] = deque(maxlen=window)

    def add(self, c0: float, s: float, c1: float) -> None:
        rtt = c1 - c0
        if rtt < 0:  # the page's clock stepped backwards mid-ping; the sample means nothing
            return
        self._samples.append((rtt, s - (c0 + c1) / 2.0))
        self._estimates.append(self.offset_ms)

    @property
    def ready(self) -> bool:
        return bool(self._samples)

    @property
    def offset_ms(self) -> float:
        """Add this to a page time to get hub time."""
        if not self._samples:
            raise ValueError("no ping answered yet")
        return min(self._samples, key=lambda sample: sample[0])[1]

    @property
    def rtt_ms(self) -> float:
        return min(self._samples, key=lambda sample: sample[0])[0] if self._samples else float("nan")

    @property
    def jitter_ms(self) -> float:
        """How far the estimate has wandered over the last `window` pings."""
        if len(self._estimates) < 2:
            return 0.0
        return max(self._estimates) - min(self._estimates)

    def to_hub(self, page_ms: float) -> float:
        return page_ms + self.offset_ms
