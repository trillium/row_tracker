"""Whether the back's curve at the catch can be trusted yet, and whether a catch rounded.

A reading earns trust inside each row. The back's curve must be read at STEADY_CATCHES catches in a row, and
change from one catch to the next by no more than STEADY_STEP_DEG (the median change over those catches). A
steady rower's back changes little between catches, so a reading that jumps is the reading's own noise (on a
real side-camera row the body mask's flat outline jumped between catches by more than a rounding back adds).
Until a reading is steady no warning is given, and when it stops being steady (a camera knocked, the body
hidden) the warning stops with it.

The first steady run also sets the row's own catch, its median, since each body has its own resting curve.
That run must hold one level as well (no more than BASELINE_SPREAD_DEG from its median, as a median absolute
deviation): a run that changed level partway, which the median change alone lets through, is no start. The
warning compares each catch with the rower's own from the start of the row, so a back that rounds as the row
tires is caught even when it rounds a little more each stroke, which keeps the change from one catch to the
next small. A catch is rounded when it reads at least ROUND_MARGIN_DEG rounder than that, or three of the
start's own standard deviations where the start was noisier. It warns from the second rounded catch in a
row, so one odd reading never warns.

All the numbers are starting points, like the rules': no recording of the rower's own back has tuned them yet.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

STEADY_CATCHES = 6
STEADY_STEP_DEG = 3.0
BASELINE_SPREAD_DEG = 2.0
ROUND_MARGIN_DEG = 8.0
MAD_PER_SD = 1.4826  # a normal spread's standard deviation, in median absolute deviations
ROUNDED_IN_A_ROW = 2
LEARNING, UNSTEADY, STEADY = "learning", "unsteady", "steady"


@dataclass
class CatchCheck:
    """One catch as the watch judged it. `state`: learning (fewer than STEADY_CATCHES read catches in a row),
    unsteady (enough, but jumping, or no level start yet) or steady, the reading trusted."""

    t: float
    deg: float | None
    state: str
    run: int  # read catches in a row, this one included
    step: float | None  # the median change between the last STEADY_CATCHES catches, once there are as many
    baseline: float | None  # the row's own catch, from its first steady run
    over: float | None  # how much rounder than the baseline this catch read
    rounded: bool
    warn: bool

    def to_dict(self) -> dict:
        def r(x):
            return None if x is None else round(float(x), 1)

        return {"t": round(float(self.t), 3), "deg": r(self.deg), "state": self.state, "run": self.run,
                "need": STEADY_CATCHES, "step": r(self.step), "baseline": r(self.baseline), "over": r(self.over),
                "rounded": self.rounded, "warn": self.warn}


@dataclass
class BackWatch:
    """One row's catches, in order (BackWatch.add)."""

    baseline: float | None = None
    margin: float | None = None
    _run: list[float] = field(default_factory=list)
    _rounded: int = 0

    def add(self, t: float, deg: float | None) -> CatchCheck:
        """The next catch, with its reading: None where the catch was not read, which starts the run again."""
        if deg is None:
            self._run, self._rounded = [], 0
            return CatchCheck(t, None, LEARNING, 0, None, self.baseline, None, False, False)
        self._run = (self._run + [deg])[-STEADY_CATCHES:]
        if len(self._run) < STEADY_CATCHES:
            return self._judge(t, deg, LEARNING, None)
        step = statistics.median(abs(b - a) for a, b in zip(self._run, self._run[1:]))
        if step > STEADY_STEP_DEG:
            return self._judge(t, deg, UNSTEADY, step)
        if self.baseline is None:
            level = statistics.median(self._run)
            spread = statistics.median(abs(x - level) for x in self._run)
            if spread > BASELINE_SPREAD_DEG:
                return self._judge(t, deg, UNSTEADY, step)
            self.baseline, self.margin = level, max(ROUND_MARGIN_DEG, 3 * MAD_PER_SD * spread)
        return self._judge(t, deg, STEADY, step)

    def _judge(self, t: float, deg: float, state: str, step: float | None) -> CatchCheck:
        over = None if self.baseline is None else deg - self.baseline
        rounded = state == STEADY and over >= self.margin
        self._rounded = self._rounded + 1 if rounded else 0
        return CatchCheck(t, deg, state, len(self._run), step, self.baseline, over, rounded,
                          self._rounded >= ROUNDED_IN_A_ROW)
