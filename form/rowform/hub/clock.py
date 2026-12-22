"""Maps a camera page's clock onto the hub's clock.

A page pings the hub and reports, for each round trip, when it sent the ping
(c0), when the hub answered (s, hub time) and when the answer arrived (c1), all
in milliseconds since the epoch. The hub clock reading `s` was taken somewhere
inside the round trip, so the estimate `s - (c0 + c1) / 2` is wrong by at most
half the round trip. The estimate used is therefore the one ping with the
smallest possible error, instead of an average that a slow Wi-Fi hop would pull
off.

That error grows as the ping ages, by as much as the two clocks can drift
apart, so a newer ping takes over once it is no worse. Drift is small against a
stalled network's round trips: while every ping is slow the last quick one
stays, and frames keep their place in time.
"""

from __future__ import annotations

from collections import deque

WINDOW = 20  # estimates behind jitter_ms: 20 pings at one per 5 s is the last 100 s
# How far the two clocks may drift apart, in ms per ms: NTP's own allowance (PHI, RFC 5905). The laptops'
# pages were measured at 3 millionths against the hub's computer. A larger one lets ordinary slower
# pings take over sooner, and the estimate then wanders past the hub's 5 ms jitter limit.
DRIFT = 15e-6
# A slower ping could place frames more than half a second off, and correcting that later would
# step their stamps as far, so it never sets the clock: a page is placed in time by its first quicker one.
MAX_RTT_MS = 1000.0


class ClockSync:
    def __init__(self, window: int = WINDOW):
        self._held: tuple[float, float, float] | None = None  # (rtt, offset, c1) of the ping in use
        self._estimates: deque[float] = deque(maxlen=window)

    def add(self, c0: float, s: float, c1: float) -> None:
        rtt = c1 - c0
        if not 0 <= rtt <= MAX_RTT_MS:  # negative: the page's clock stepped backwards mid-ping
            return
        offset = s - (c0 + c1) / 2.0
        if self._held is None or self._no_worse(rtt, offset, c1):
            self._held = (rtt, offset, c1)
        self._estimates.append(self.offset_ms)

    def _no_worse(self, rtt: float, offset: float, now: float) -> bool:
        held_rtt, held_offset, held_at = self._held
        if rtt / 2.0 <= held_rtt / 2.0 + DRIFT * (now - held_at):
            return True
        # The truth is within rtt / 2 of the new estimate, so a held one a whole round trip away is at least
        # rtt / 2 off, as after a clock was set or the laptop slept.
        return abs(offset - held_offset) >= rtt

    @property
    def ready(self) -> bool:
        return self._held is not None

    @property
    def offset_ms(self) -> float:
        """Add this to a page time to get hub time."""
        if self._held is None:
            raise ValueError("no ping quick enough to set the clock yet")
        return self._held[1]

    @property
    def rtt_ms(self) -> float:
        """The round trip of the ping in use."""
        return self._held[0] if self._held else float("nan")

    @property
    def jitter_ms(self) -> float:
        """How far the estimate has wandered over the last `window` pings."""
        if len(self._estimates) < 2:
            return 0.0
        return max(self._estimates) - min(self._estimates)

    def to_hub(self, page_ms: float) -> float:
        return page_ms + self.offset_ms
