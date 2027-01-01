"""Keeps a row's PM5 strokes whole on the hub: which strokes the bridge feed skipped, what to ask the bridge
for again, and why a stroke the hub could not get is lost.

The bridge's socket queue never drops a stroke message (`pm5_sendq` in pm5-ha-bridge); an older bridge let
the status messages of a backlog of PM5 frames push stroke messages out. The hub still checks, for a stroke
missed some other way. The bridge keeps its open piece's newest stroke messages and sends those numbered
above N to a feed that opens with `?strokes_after=N`. So a stroke is missing when a later stroke of
the same piece comes first, or when the PM5's own count, which the bridge's status messages carry, had run
past the newest logged stroke by the time the PM5 left the piece. The hub then opens the feed again, asking
from the first missing stroke.

A piece's first strokes can be counted by the PM5 and never exist on the bridge. Its link comes up while the rower
is already rowing, most often during stroke 3 or 4. Or the link is up and the PM5's count rises while the distance
the bridge holds is still 0 m: the bridge makes no stroke of a count it first reads there (pm5_db's observe), though
its status messages carry that count once the distance is above 0. So the counts on the feed do not say which
stroke the bridge made first: on three of seven real rows they ran one below it. The feed connection says it. The
bridge sends a piece's strokes in order and drops none from an open socket, so on a connection that has shown the
PM5 before the bridge made a stroke of the piece (in no piece, at a count of 0, or at a count that then started
over), the piece's first stroke message is the first stroke the bridge made. The hub names the strokes below it,
and never asks for them. On a connection that opened with the piece under way the bridge may have sent earlier
strokes to no one, so the hub asks for every stroke below the first. A piece first read past stroke 4 or 30 s in,
which the bridge itself scores as joined midway, names every stroke below its first logged one and asks for none.

The cameras can go off and on again inside one piece, as when the bridge feed stalls past the gate's grace; each
stretch gets a stroke log of its own, and the strokes the bridge counted between them reach neither. So a log whose
first stroke is of the piece the log before it ended on counts that piece on from the earlier log's newest stroke,
and names none of the strokes before it as unread or joined midway: they are the earlier log's.
"""

from __future__ import annotations

import logging

from ..join.pm5 import PM5Stroke

log = logging.getLogger("rowform.hub.gaps")

BRIDGE_KEEPS = 30  # pm5_obs.STROKE_REPLAY: how many of its open piece's newest stroke messages the bridge sends again
# Asks for one stroke before it counts as lost. The second covers a replay lost with a socket that ended first.
ASKS = 2

# pm5_db.FRESH_MAX_COUNT and FRESH_MAX_ELAPSED_S: the bridge scores a piece it first read at or below this stroke,
# this early in the PM5's piece time, as one rowed from stroke 1. A later first reading is a join midway through it.
FRESH_COUNT = 4
FRESH_S = 30.0

UNREAD = "counted by the PM5 before the bridge's first stroke of the piece"
JOINED = "counted by the PM5 before the bridge or the hub joined the piece midway"
REFUSED = "the bridge did not send it again when asked: it never had the stroke, or no longer kept it"
GONE = f"the bridge keeps only its piece's newest {BRIDGE_KEEPS} strokes to send again"
NEXT_PIECE = "the bridge began the next piece before sending it again"
ROW_ENDED = "the row ended before the hub could ask the bridge for it"


def spans(numbers) -> str:
    """Stroke numbers as runs: 165, 166, 167, 341 reads "165-167, 341"."""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs)


def named(numbers) -> str:
    """"stroke 341" or "strokes 165-167, 341"."""
    numbers = list(numbers)
    return ("stroke " if len(numbers) == 1 else "strokes ") + spans(numbers)


class FeedWatch:
    """Whether the bridge feed's current connection has shown the PM5 before the bridge made a stroke of the piece
    to come. The hub keeps one for its feed and each row's stroke log reads it, since a connection's first messages
    come before the row's log exists."""

    def __init__(self) -> None:
        self.before_piece = False
        self._count: int | None = None

    def opened(self) -> None:
        """A new connection: what the one before it showed says nothing of this one."""
        self.before_piece, self._count = False, None

    def counted(self, count: int | None) -> None:
        """The PM5's own count as the bridge's status messages carry it; None while the PM5 is in no piece."""
        # The bridge makes a stroke only of a count above its last one, read at a distance above 0, and the feed
        # carries no count at 0 m. So at each of these the bridge had made no stroke of the piece to come.
        if count is None or count < 1 or (self._count is not None and count < self._count):
            self.before_piece = True
        self._count = count


class StrokeGaps:
    """The newest piece's stroke numbers as one stroke log has them. `took` and `heard` follow the stroke
    messages, `counted` the PM5's count, `params` is what a new feed connection asks the bridge for, and
    `wants_replay` says once when the feed should open again for it. Each stroke of the piece below the newest is
    logged, missing (asked for), lost, or unsent: counted before the bridge, or this log, reached the piece."""

    def __init__(self, name: str, after: tuple[int, int] | None = None, feed: FeedWatch | None = None):
        self.name = name  # the stroke log's file, for the hub's log lines
        self._after = after  # the bridge piece the stroke log before this one ended on, and its newest stroke there
        self._feed = feed or FeedWatch()  # without the hub's, nothing is known of the connection
        self.session: int | None = None  # the bridge's id of the newest piece, once a message has carried it
        self.newest: int | None = None  # the highest stroke of that piece logged
        self.missing: dict[int, int] = {}  # stroke -> times a replay has come without it
        self.lost: dict[int, str] = {}  # stroke of this piece -> why the hub could not get it
        # Strokes of this piece counted before its first logged one that the bridge never sent -> why. Kept apart from
        # `lost`: none of them comes later, so a stroke 1 without the bridge's id starts the next piece.
        self.unsent: dict[int, str] = {}
        self.recovered: list[int] = []
        self._ended: list[tuple[list[int], str]] = []  # earlier pieces' lost strokes, for the row's summary
        self._pm5_count: int | None = None
        # The last ask: the highest stroke it is answered by (the newest logged then, or a later one it asked for), and
        # the strokes it asked for.
        self._asked: tuple[int, frozenset[int]] | None = None
        self._ever_asked: set[int] = set()
        self._want = False

    def took(self, stroke: PM5Stroke, quiet: bool = False) -> None:
        """A stroke message the log has just kept: each stroke once. `quiet` for a reopened log's own lines."""
        n = stroke.stroke
        if self.newest is None and self._after is not None:
            (session, newest), self._after = self._after, None
            if stroke.session == session and n > newest:
                self.session, self.newest = session, newest
                if not quiet:
                    log.info("%s: piece %d goes on from stroke %d, the newest in the stroke log before this one",
                             self.name, session, newest)
        if self.newest is None or self._new_piece(stroke):
            self._end_piece()
            self.session, self.newest = stroke.session, n
            # A reopened log's own first stroke was judged, and asked about, when it first came.
            self._before_first(stroke, self._feed.before_piece or quiet, quiet)
            return
        if stroke.session is not None:
            self.session = stroke.session
        self.unsent.pop(n, None)
        if n in self.missing or n in self.lost:
            self.missing.pop(n, None)
            self.lost.pop(n, None)
            self.recovered.append(n)
            if not quiet:
                log.info("%s: stroke %d came when the bridge was asked again", self.name, n)
        elif skipped := [k for k in range(self.newest + 1, n) if k not in self.missing and k not in self.lost]:
            for k in skipped:
                self.missing[k] = 0
            self._want = True
            if not quiet:
                log.warning("%s: %s did not come on the bridge feed (stroke %d came next); asking the bridge to "
                            "send again", self.name, named(skipped), n)
        self.newest = max(self.newest, n)

    def heard(self, stroke: PM5Stroke) -> None:
        """Any stroke message, kept or already logged. The bridge sends a replay oldest first and ahead of its live
        messages, so one numbered at or past both the newest stroke logged at the last ask and every stroke it asked
        for comes after all that replay held."""
        if self._asked is None or not self._same_piece(stroke) or stroke.stroke < self._asked[0]:
            return
        asked, self._asked = self._asked[1], None
        for k in asked & self.missing.keys():
            self.missing[k] += 1
        self._prune()
        if self.missing:
            self._want = True

    def counted(self, count: int | None) -> None:
        """The PM5's own count as the bridge's status messages carry it; None once the PM5 has left the piece."""
        if self.newest is None:
            return
        if count is not None and count >= self.newest:
            self._pm5_count = count
            return
        # The PM5 let go, or its count started over for a new piece: every stroke it counted is sent by now.
        pm5, self._pm5_count = self._pm5_count, None
        if pm5 is None or pm5 <= self.newest:
            return
        due = [k for k in range(self.newest + 1, pm5 + 1) if k not in self.missing and k not in self.lost]
        if due:
            for k in due:
                self.missing[k] = 0
            self._want = True
            log.warning("%s: the PM5 counted to stroke %d, but the bridge feed brought them only to %d; asking the "
                        "bridge for %s", self.name, pm5, self.newest, named(due))

    def params(self) -> dict:
        """What a new feed connection asks the bridge for: from the first missing stroke, else after the newest."""
        if self.newest is None:
            return {}
        self._want = False  # this connection asks for every stroke still missing
        self._prune()
        if not self.missing:
            self._asked = None
            return {"strokes_after": str(self.newest)}
        self._asked = (max(self.newest, *self.missing), frozenset(self.missing))
        self._ever_asked.update(self.missing)
        return {"strokes_after": str(min(self.missing) - 1)}

    def wants_replay(self) -> bool:
        """True once each time the feed should open again for strokes still missing and still kept by the bridge."""
        want, self._want = self._want, False
        if want:
            self._prune()
        return want and bool(self.missing)

    def close(self) -> None:
        """The row is over: logs every stroke it never got, with the reason, and the ones asking brought."""
        for k in list(self.missing):
            self._lose([k], REFUSED if k in self._ever_asked else ROW_ENDED, quiet=True)
        lost = self._ended + self._by_reason()
        if self.recovered:
            log.info("%s: %d strokes the feed skipped came when the bridge was asked again (%s)", self.name,
                     len(self.recovered), spans(self.recovered))
        if lost:
            # Most rows miss the strokes rowed while the bridge connected; only a stroke lost another way warns.
            level = logging.INFO if all(reason == UNREAD for _, reason in lost) else logging.WARNING
            log.log(level, "%s misses %d of the PM5's strokes: %s", self.name, sum(len(s) for s, _ in lost),
                    "; ".join(f"{spans(s)}: {reason}" for s, reason in lost))

    def _before_first(self, stroke: PM5Stroke, watched: bool, quiet: bool) -> None:
        """The strokes a piece counted before its first logged one. On a feed connection that `watched` the piece
        from before its first stroke none of them exists on the bridge, so they are named; on one that opened with
        the piece under way they are asked for."""
        first = stroke.stroke
        fresh = first <= FRESH_COUNT and (stroke.elapsed_s is None or stroke.elapsed_s <= FRESH_S)
        # Not fresh is joined midway: the bridge keeps no message of its first reading then (pm5_db's observe), and
        # the strokes before this log's first were rowed before its cameras came on. Nothing is asked for.
        read = first if watched or not fresh else 1
        unsent = range(1, read)
        for k in unsent:
            self.unsent[k] = UNREAD if fresh else JOINED
        if unsent and not quiet:
            log.info("%s: the piece's first stroke on the bridge feed is %d; %s: %s", self.name, read, named(unsent),
                     UNREAD if fresh else JOINED)
        skipped = list(range(read, first))
        if skipped:
            for k in skipped:
                self.missing[k] = 0
            self._want = True
            if not quiet:
                log.warning("%s: the bridge feed opened with the piece under way and brought stroke %d first; "
                            "asking the bridge for %s", self.name, first, named(skipped))

    def _same_piece(self, stroke: PM5Stroke) -> bool:
        return stroke.session is None or self.session is None or stroke.session == self.session

    def _new_piece(self, stroke: PM5Stroke) -> bool:
        if stroke.session is not None and self.session is not None:
            return stroke.session != self.session
        # The first messages of a piece can come before the bridge has its id: a count that starts over tells.
        return stroke.stroke <= self.newest and stroke.stroke not in self.missing and stroke.stroke not in self.lost

    def _prune(self) -> None:
        refused = [k for k, asks in self.missing.items() if asks >= ASKS]
        gone = [k for k in self.missing if k not in refused and self.newest - k >= BRIDGE_KEEPS]
        self._lose(refused, REFUSED)
        self._lose(gone, GONE)

    def _lose(self, strokes: list[int], reason: str, quiet: bool = False) -> None:
        if not strokes:
            return
        for k in strokes:
            self.missing.pop(k, None)
            self.lost[k] = reason
        if not quiet:
            log.warning("%s: %s %s lost: %s", self.name, named(strokes), "is" if len(strokes) == 1 else "are", reason)

    def _end_piece(self) -> None:
        if self.newest is not None:
            tail = range(self.newest + 1, self._pm5_count + 1) if self._pm5_count is not None else range(0)
            self._lose(sorted(set(self.missing) | {k for k in tail if k not in self.lost}), NEXT_PIECE)
            self._ended += self._by_reason()
        self.missing, self.lost, self.unsent, self._asked, self._pm5_count = {}, {}, {}, None, None
        self._ever_asked = set()

    def _by_reason(self) -> list[tuple[list[int], str]]:
        reasons: dict[str, list[int]] = {}
        for k, reason in sorted({**self.unsent, **self.lost}.items()):
            reasons.setdefault(reason, []).append(k)
        return [(strokes, reason) for reason, strokes in reasons.items()]
