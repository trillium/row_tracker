"""The bridge's `{"type": "stroke"}` messages, and the PM5's time on the hub computer's clock.

A message's `t` is the bridge's clock when the stroke was counted, which is the
hub's clock because the two run on one computer, but it carries Bluetooth and
scheduling delay that varies by stroke. `elapsed_s` is the PM5's own piece
time: steady, but on a clock of its own that restarts with each piece. The two
join as the bridge's session id says: within one piece, `t - elapsed_s` is the
same offset plus a non-negative delay, so its smallest value over the row is the
offset with the least delay, and `elapsed_s + that` is each stroke's time with
the delay gone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DETAIL_KEYS = ("drive_time_s", "recovery_time_s", "drive_length_m", "peak_force_lbf", "avg_force_lbf")


@dataclass(frozen=True)
class PM5Stroke:
    session: int | None  # the bridge's database id of the piece
    stroke: int  # the PM5's stroke count
    t: float  # epoch seconds on the bridge's (and hub's) clock when it was counted
    elapsed_s: float | None
    detail: tuple[tuple[str, float | None], ...] = ()
    flags: tuple[str, ...] | None = None  # the force curve's flags; None when the curve was not a drive

    @classmethod
    def from_message(cls, msg: dict) -> "PM5Stroke | None":
        if msg.get("type") != "stroke":
            return None
        stroke, t = msg.get("stroke"), msg.get("t")
        if not isinstance(stroke, int) or isinstance(stroke, bool) or not isinstance(t, (int, float)):
            return None
        elapsed = msg.get("elapsed_s")
        session = msg.get("session")
        flags = msg.get("flags")
        return cls(
            session if isinstance(session, int) and not isinstance(session, bool) else None,
            stroke, float(t),
            float(elapsed) if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) else None,
            tuple((k, msg.get(k)) for k in DETAIL_KEYS),
            tuple(flags) if isinstance(flags, list) else None,
        )

    def to_dict(self) -> dict:
        return {"session": self.session, "stroke": self.stroke, "t": self.t, "elapsed_s": self.elapsed_s,
                **dict(self.detail), "flags": None if self.flags is None else list(self.flags)}


def read_strokes(path: str | Path) -> list[PM5Stroke]:
    """The stroke messages of a JSON-lines file (other message types and damaged lines are skipped).
    A stroke the bridge sent twice is kept once, as first seen."""
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        try:
            stroke = PM5Stroke.from_message(json.loads(line))
        except ValueError:
            continue
        if stroke is not None and (stroke.session, stroke.stroke) not in seen:
            seen.add((stroke.session, stroke.stroke))
            out.append(stroke)
    return out


def arrival_offsets(strokes: list[PM5Stroke]) -> dict[int | None, float]:
    """Per piece, the smallest `t - elapsed_s` over its strokes: the hub-clock time of elapsed 0."""
    best: dict[int | None, float] = {}
    for s in strokes:
        if s.elapsed_s is not None:
            gap = s.t - s.elapsed_s
            if s.session not in best or gap < best[s.session]:
                best[s.session] = gap
    return best


def hub_times(strokes: list[PM5Stroke]) -> list[float]:
    """Each stroke's time on the hub's clock. A stroke with no elapsed time keeps its arrival time."""
    offsets = arrival_offsets(strokes)
    return [s.elapsed_s + offsets[s.session] if s.elapsed_s is not None else s.t for s in strokes]
