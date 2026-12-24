"""The bridge's `{"type": "stroke"}` messages, and the PM5's time on the hub computer's clock.

A message's `t` is the bridge's clock when the stroke was counted, which is the
hub's clock because the two run on one computer, but it carries Bluetooth and
scheduling delay that varies by stroke. `elapsed_s` is the PM5's own piece
time, on a clock of its own that restarts with each piece. It is steady while
the rower rows, but stops in a rest: the PM5 runs it on for about 8 s after the
last stroke, then holds it until the next (on one 52-minute piece it fell 23
minutes behind the wall clock that way). So `t - elapsed_s` is one offset plus
a non-negative delay only between rests. A piece is cut into runs wherever two
strokes arrived more than REST_GAP_S apart; within a run the smallest
`t - elapsed_s` is the offset with the least delay, and `elapsed_s + that` is a
stroke's time with the delay gone. A cut where the clock did not stop costs
only samples; a missed stop would misplace every stroke after it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..rules import Rest, Timing

# The shortest gap seen to stop the PM5's clock was 6.9 s, on a real row; strokes come 2-4 s apart.
REST_GAP_S = 5.0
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


def arrival_offsets(strokes: list[PM5Stroke]) -> list[float | None]:
    """Per stroke, the hub-clock time its piece's elapsed clock would read 0 at, taken over its run:
    the smallest `t - elapsed_s` there. None for a stroke with no elapsed time."""
    pieces: dict[int | None, list[int]] = {}
    for i, s in enumerate(strokes):
        if s.elapsed_s is not None:
            pieces.setdefault(s.session, []).append(i)
    out: list[float | None] = [None] * len(strokes)
    for members in pieces.values():
        members.sort(key=lambda i: strokes[i].elapsed_s)
        runs, run = [], [members[0]]
        for prev, i in zip(members, members[1:]):
            if strokes[i].t - strokes[prev].t > REST_GAP_S:
                runs.append(run)
                run = []
            run.append(i)
        runs.append(run)
        for run in runs:
            offset = min(strokes[i].t - strokes[i].elapsed_s for i in run)
            for i in run:
                out[i] = offset
    return out


def hub_times(strokes: list[PM5Stroke]) -> list[float]:
    """Each stroke's time on the hub's clock. A stroke with no elapsed time keeps its arrival time."""
    offsets = arrival_offsets(strokes)
    return [s.t if o is None else s.elapsed_s + o for s, o in zip(strokes, offsets)]


def own_timings(strokes: list[PM5Stroke]) -> dict[tuple[int | None, int], Timing]:
    """The PM5's drive of each stroke and the recovery after it, by (piece, stroke count).

    A stroke's message carries its own drive but the recovery before it: on one 827-stroke row, 824 messages hold
    the recovery the bridge's database keeps for the stroke before, and on four rows the camera's recovery agrees
    with the next message's to 0.06-0.10 s (median), with its own message's to 0.13-0.19 s. So the recovery comes
    from the next count's message. A stroke with no next count within REST_GAP_S has none: across a rest that
    message's recovery is not the rest (a 16.9 s rest in tests/fixtures/pm5-rest-strokes.jsonl reads 1.52 s)."""
    by_count = {(s.session, s.stroke): s for s in strokes}
    out = {}
    for s in strokes:
        after = by_count.get((s.session, s.stroke + 1))
        if after is None or after.t - s.t > REST_GAP_S:
            continue
        drive, recovery = dict(s.detail).get("drive_time_s"), dict(after.detail).get("recovery_time_s")
        if isinstance(drive, (int, float)) and isinstance(recovery, (int, float)) and drive > 0 and recovery > 0:
            out[(s.session, s.stroke)] = Timing(float(drive), float(recovery), "PM5")
    return out


def rests_after(strokes: list[PM5Stroke]) -> dict[tuple[int | None, int], Rest]:
    """The strokes the rower rested after, by (piece, stroke count): the PM5 counted the next more than REST_GAP_S
    later. Where the log holds no next count (the last stroke of a piece or a row, a lost message, a dropped link)
    the PM5 does not say, and the camera decides (rowform.rules.rule_rhythm)."""
    by_count = {(s.session, s.stroke): s for s in strokes}
    out = {}
    for s in strokes:
        after = by_count.get((s.session, s.stroke + 1))
        if after is not None and after.t - s.t > REST_GAP_S:
            out[(s.session, s.stroke)] = Rest(after.t - s.t, "PM5")
    return out


def rhythm_readings(strokes: list[PM5Stroke]) -> dict[tuple[int | None, int], Timing | Rest]:
    """What the PM5 says of each stroke's rhythm: its own times (own_timings) or a rest after it (rests_after), never
    both, since own_timings leaves out a stroke whose next count came more than REST_GAP_S later."""
    return {**own_timings(strokes), **rests_after(strokes)}
