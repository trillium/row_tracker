"""Every stroke the PM5 counts in a row reaches the hub's stroke log, or the hub's log says why it cannot. On one
real row the bridge counted strokes 165 to 167, 341 and 347 of 466 and the hub never got their messages; the
bridge's socket queue drops its oldest message when full, and it keeps its piece's newest 30 strokes to send
again. On the same row the bridge's link to the PM5 came up during stroke 3, so strokes 1 and 2 never existed on
the bridge. On later rows the link was up and the feed carried a PM5 count the bridge made no stroke of, as it
does for a count it first reads at 0 m. These tests run the hub's real feed reader against a bridge-shaped feed
that sends again as the real one does (`/obs/ws?strokes_after=N`)."""

import asyncio
import json
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from rowform.hub import server
from rowform.hub.gate import CaptureGate
from rowform.hub.gaps import BRIDGE_KEEPS, JOINED, REFUSED, UNREAD, FeedWatch
from rowform.hub.rowjoin import StrokeLog, earlier_piece
from rowform.hub.server import Hub

from conftest import FIXTURES
from test_hub_server import FakeProc, until

# Ten stroke messages of one real piece (session 38, strokes 230-239), which the bridge joined midway.
STROKES = [json.loads(line) for line in (FIXTURES / "pm5-strokes.jsonl").read_text().splitlines()]
JOINED_230 = f"misses 229 of the PM5's strokes: 1-229: {JOINED}"
# The Dec 22 row's first strokes as the bridge's rowing.db has them (session 42): stroke, bridge time, PM5 piece time.
DEC22 = [(3, 1797999580.732, 9.73), (4, 1797999583.546, 11.74), (5, 1797999589.642, 17.77),
         (6, 1797999592.078, 20.83), (7, 1797999594.598, 22.85), (8, 1797999597.476, 25.87)]
LAST_PIECE_COUNT = 466  # the count the bridge's status messages repeat from the last piece until its first Stroke Data
# Two rows rowed with the bridge's link up, as rowing.db has them: the Dec 27 morning row (session 48) begins at
# stroke 2, the Dec 25 row (session 45) at stroke 3. On each the feed carried the PM5's count one below that before
# the first stroke message, and the bridge had made no stroke of it.
DEC27 = [(2, 1798394342.950, 6.73), (3, 1798394345.651, 9.77), (4, 1798394348.170, 12.81), (5, 1798394350.780, 14.84)]
DEC25 = [(3, 1798258518.512, 8.12), (4, 1798258587.209, 15.62), (5, 1798258590.899, 19.64), (6, 1798258593.329, 21.67)]


def numbered(n, session=38):
    """A stroke message of the fixture's shape, numbered `n`."""
    base = STROKES[n % len(STROKES)]
    return dict(base, session=session, stroke=n, t=base["t"] + 2.8 * (n - 230))


def rowed(row, n, session):
    """Stroke `n` of `row` as the bridge sent it."""
    _, t, elapsed = next(s for s in row if s[0] == n)
    return dict(STROKES[0], session=session, stroke=n, t=t, elapsed_s=elapsed)


def dec22(n, session=42):
    """Stroke `n` of the Dec 22 row as the bridge sent it."""
    return rowed(DEC22, n, session)


def feed_that_showed(*counts) -> FeedWatch:
    """The hub's feed after status messages carrying `counts`."""
    feed = FeedWatch()
    for count in counts:
        feed.counted(count)
    return feed


def logged(log: StrokeLog) -> list[int]:
    return [m["stroke"] for m in log.messages()]


def summary(caplog) -> logging.LogRecord:
    """The row's end-of-row line naming the strokes its log misses."""
    (line,) = [r for r in caplog.records if " misses " in r.getMessage()]
    return line


class ReplayBridge:
    """A bridge-shaped /obs/ws. Each connection gets a strokes greeting, then the kept stroke messages numbered
    above its `strokes_after`, then live messages, as the real bridge sends them. A stroke rowed with
    `skipped` is kept but never reaches the open sockets, as one the real bridge's full queue pushed out.
    `stall` drops the open sockets and holds new ones until `go_on`, as a bridge whose loop gets no turn."""

    def __init__(self):
        self.asked: list[dict] = []
        self.kept: list[dict] = []
        self.count: int | None = None
        self.connected = True
        self._open: set[web.WebSocketResponse] = set()
        self._turn = asyncio.Lock()  # a replay goes out whole, ahead of any live message
        self._going = asyncio.Event()
        self._going.set()

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/obs/ws", self._feed)
        self.server = TestServer(app)
        await self.server.start_server()
        return f"ws://127.0.0.1:{self.server.port}/obs/ws"

    async def _feed(self, request):
        await self._going.wait()
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async with self._turn:
            self.asked.append(dict(request.query))
            await ws.send_json({"type": "strokes", "connected": self.connected, "stroke_count": self.count})
            after = request.query.get("strokes_after")
            for msg in self.kept[-BRIDGE_KEEPS:] if after is not None else []:
                if msg["stroke"] > int(after):
                    await ws.send_json(msg)
            self._open.add(ws)
        try:
            async for _ in ws:
                pass
        finally:
            self._open.discard(ws)
        return ws

    async def _send(self, msg: dict) -> None:
        for ws in list(self._open):
            if not ws.closed:
                await ws.send_json(msg)

    async def row(self, msg: dict, skipped: bool = False, kept: bool = True) -> None:
        """The PM5 counts the stroke (a status message carries the count), then its message goes out."""
        async with self._turn:
            self.count = msg["stroke"]
            await self._send({"type": "stats", "connected": True, "strokes": {"stroke_count": self.count}})
            if kept:
                self.kept.append(msg)
            if not skipped:
                await self._send(msg)
        await asyncio.sleep(0.03)

    async def status(self, count: int | None) -> None:
        """A status message alone, as the bridge sends one for each PM5 frame."""
        async with self._turn:
            self.count = count
            await self._send({"type": "stats", "connected": True, "strokes": {"stroke_count": count}})

    async def let_go(self) -> None:
        async with self._turn:
            self.connected, self.count = False, None
            await self._send({"type": "strokes", "connected": False, "stroke_count": None})

    async def stall(self) -> None:
        self._going.clear()
        for ws in list(self._open):
            await ws.close()

    def go_on(self) -> None:
        self._going.set()


async def watched(tmp_path, bridge: ReplayBridge):
    """A hub whose feed reads `bridge`, wired as serve() wires it, filming once the greeting says the PM5 is on."""
    url = await bridge.start()
    hub = Hub(tmp_path, gate=CaptureGate(grace_s=60.0), rescorer=lambda *a: FakeProc(),
              exporter=lambda *a: FakeProc(), camera_url=None)
    watcher = server.watch_bridge(hub, url)
    await watcher.start()
    await until(lambda: hub._stroke_log is not None)
    return hub, watcher


async def row_over(hub: Hub) -> None:
    hub.gate.update(False)
    hub.gate.resume(61.0)  # the PM5 has been gone past the grace
    await hub.on_gate(False)


async def test_strokes_the_feed_skipped_are_asked_for_again_and_logged_once(tmp_path, caplog):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    row_log = hub._stroke_log
    for msg in STROKES:
        await bridge.row(msg, skipped=msg["stroke"] in (233, 234))
    await until(lambda: sorted(logged(row_log)) == list(range(230, 240)))

    assert sorted(logged(row_log)) == list(range(230, 240))
    assert len(logged(row_log)) == 10  # the replay's other strokes are not logged twice
    assert bridge.asked == [{}, {"strokes_after": "232"}]  # from the stroke before the first one skipped
    assert hub._stroke_log is row_log and hub.gate.on  # the same row, filmed on: the cameras did not stop
    assert "strokes 233-234 did not come on the bridge feed (stroke 235 came next)" in caplog.text
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        await row_over(hub)
    assert summary(caplog).getMessage().endswith(JOINED_230)  # nothing from stroke 230 on
    await watcher.stop()
    await bridge.server.close()


async def test_a_stroke_the_bridge_cannot_send_again_is_logged_lost_with_why_and_asked_for_no_more(tmp_path, caplog):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    for msg in STROKES[:6]:
        await bridge.row(msg, skipped=msg["stroke"] in (233, 234), kept=msg["stroke"] != 234)
    await until(lambda: len(bridge.asked) == 3 and 233 in logged(hub._stroke_log))
    for msg in STROKES[6:]:
        await bridge.row(msg)
    await until(lambda: 239 in logged(hub._stroke_log))
    await asyncio.sleep(0.2)

    # Asked twice for 234 (the second ask covers a replay the bridge's queue pushed out), then never again.
    assert bridge.asked == [{}, {"strokes_after": "232"}, {"strokes_after": "233"}]
    assert sorted(logged(hub._stroke_log)) == [230, 231, 232, 233, 235, 236, 237, 238, 239]
    assert "stroke 234 is lost: the bridge did not send it again when asked" in caplog.text
    assert hub.feed_params() == {"strokes_after": "239"}
    caplog.clear()
    await row_over(hub)
    assert summary(caplog).getMessage().endswith(
        f"misses 230 of the PM5's strokes: 1-229: {JOINED}; 234: the bridge did not send it again when asked: it "
        "never had the stroke, or no longer kept it")
    await watcher.stop()
    await bridge.server.close()


async def test_strokes_the_pm5_counted_past_the_last_message_are_asked_for_once_it_lets_go(tmp_path, caplog):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    for msg in STROKES:
        await bridge.row(msg, skipped=msg["stroke"] >= 238)  # the row's last two: no later stroke reveals them
    await until(lambda: 237 in logged(hub._stroke_log))
    await asyncio.sleep(0.1)
    assert bridge.asked == [{}]
    await bridge.let_go()
    await until(lambda: 239 in logged(hub._stroke_log))

    assert sorted(logged(hub._stroke_log)) == list(range(230, 240))
    assert bridge.asked == [{}, {"strokes_after": "237"}]
    assert "the PM5 counted to stroke 239, but the bridge feed brought them only to 237" in caplog.text
    await watcher.stop()
    await bridge.server.close()


def test_a_stroke_older_than_the_bridge_keeps_is_lost_at_once_and_not_asked_for(tmp_path, caplog):
    log = StrokeLog(tmp_path, 1.0)
    log.add(numbered(230))
    log.add(numbered(232))  # 231 skipped
    for n in range(233, 233 + BRIDGE_KEEPS):  # the feed did not open again before 231 left the bridge's keep
        log.add(numbered(n))
    assert log.gaps.params() == {"strokes_after": str(232 + BRIDGE_KEEPS)}
    assert "stroke 231 is lost: the bridge keeps only its piece's newest 30 strokes to send again" in caplog.text
    assert not log.gaps.wants_replay()


def test_a_reopened_log_with_a_gap_asks_the_bridge_for_it(tmp_path):
    first = StrokeLog(tmp_path, 1.0)
    for n in (230, 231, 234, 235):
        first.add(numbered(n))
    again = StrokeLog(tmp_path, 1.0)  # a hub restarted mid-row
    assert again.last_stroke == 235
    assert again.gaps.params() == {"strokes_after": "231"}
    for n in range(232, 236):  # the bridge's replay
        again.add(numbered(n))
    assert sorted(logged(again)) == list(range(230, 236)) and again.gaps.missing == {}
    assert again.gaps.params() == {"strokes_after": "235"}


async def test_a_row_the_bridge_first_read_at_stroke_3_names_strokes_1_and_2_without_asking_for_them(tmp_path, caplog):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    for _ in range(3):  # the link is up, and the PM5's first Stroke Data is still to come
        await bridge.status(LAST_PIECE_COUNT)
    for n, _, _ in DEC22:
        await bridge.row(dec22(n))
    await until(lambda: 8 in logged(hub._stroke_log))
    await asyncio.sleep(0.2)

    assert logged(hub._stroke_log) == [3, 4, 5, 6, 7, 8]
    assert bridge.asked == [{}]  # the feed never opened again for strokes the bridge never had
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rowform.hub.gaps"):
        await row_over(hub)
    line = summary(caplog)
    assert line.getMessage().endswith(f"misses 2 of the PM5's strokes: 1-2: {UNREAD}")
    assert line.levelno == logging.INFO  # as on most rows: nothing went wrong
    await watcher.stop()
    await bridge.server.close()


@pytest.mark.parametrize("session, row, misses", [(48, DEC27, "misses 1 of the PM5's strokes: 1"),
                                                  (45, DEC25, "misses 2 of the PM5's strokes: 1-2")])
async def test_a_count_the_feed_carried_with_no_stroke_of_it_is_named_without_asking(
        tmp_path, caplog, session, row, misses):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    await bridge.status(None)  # the link is up and the PM5 waits at 0 m
    await bridge.status(row[0][0] - 1)  # a count the bridge made no stroke of
    for n, _, _ in row:
        await bridge.row(rowed(row, n, session))
    await until(lambda: row[-1][0] in logged(hub._stroke_log))
    await asyncio.sleep(0.2)

    assert logged(hub._stroke_log) == [n for n, _, _ in row]
    assert bridge.asked == [{}]  # the feed never opened again for a stroke the bridge never made
    assert "asking the bridge" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rowform.hub.gaps"):
        await row_over(hub)
    line = summary(caplog)
    assert line.getMessage().endswith(f"{misses}: {UNREAD}")
    assert line.levelno == logging.INFO
    await watcher.stop()
    await bridge.server.close()


async def test_a_feed_that_opens_with_the_piece_under_way_asks_for_every_stroke_below_its_first(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="rowform.hub")
    bridge = ReplayBridge()
    bridge.kept, bridge.count = [rowed(DEC27, 2, 48)], 2  # rowed before the hub's feed opened; the bridge made no 1
    hub, watcher = await watched(tmp_path, bridge)
    await bridge.row(rowed(DEC27, 3, 48))
    await until(lambda: len(bridge.asked) == 3 and 2 in logged(hub._stroke_log))

    assert sorted(logged(hub._stroke_log)) == [2, 3]
    assert bridge.asked == [{}, {"strokes_after": "0"}, {"strokes_after": "0"}]
    assert ("the bridge feed opened with the piece under way and brought stroke 3 first; asking the bridge for "
            "strokes 1-2") in caplog.text
    assert "stroke 2 came when the bridge was asked again" in caplog.text
    caplog.clear()
    await row_over(hub)
    line = summary(caplog)
    assert line.getMessage().endswith(f"misses 1 of the PM5's strokes: 1: {REFUSED}")
    assert line.levelno == logging.WARNING
    await watcher.stop()
    await bridge.server.close()


def test_a_count_that_starts_over_shows_the_feed_was_open_before_the_piece(tmp_path, caplog):
    # The link came up mid-stroke with the bridge still holding the last piece's count, on a feed not seen idle.
    log = StrokeLog(tmp_path, 1.0, feed=feed_that_showed(LAST_PIECE_COUNT, 3))
    for n in (3, 4, 5):
        log.add(dec22(n))
    assert log.gaps.missing == {} and not log.gaps.wants_replay()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rowform.hub.gaps"):
        log.close()
    assert summary(caplog).getMessage().endswith(f"misses 2 of the PM5's strokes: 1-2: {UNREAD}")


async def test_what_one_feed_connection_showed_says_nothing_of_the_next(tmp_path):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)  # its greeting shows the PM5 in no piece
    await bridge.stall()
    bridge.kept, bridge.count = [rowed(DEC27, 2, 48)], 2  # rowed while no socket reached the bridge
    bridge.go_on()
    await until(lambda: len(bridge.asked) == 2)
    await bridge.row(rowed(DEC27, 3, 48))
    await until(lambda: 2 in logged(hub._stroke_log))

    assert sorted(logged(hub._stroke_log)) == [2, 3]
    assert bridge.asked[:3] == [{}, {}, {"strokes_after": "0"}]
    await watcher.stop()
    await bridge.server.close()


async def test_a_piece_joined_midway_names_every_stroke_before_it_and_asks_for_none(tmp_path, caplog):
    bridge = ReplayBridge()
    hub, watcher = await watched(tmp_path, bridge)
    await bridge.status(114)  # session 38 on Dec 21: the bridge first read the PM5 398 s into the piece
    for n, elapsed in ((115, 398.72), (116, 406.4), (117, 408.96)):
        await bridge.row(dict(STROKES[0], stroke=n, elapsed_s=elapsed))
    await until(lambda: 117 in logged(hub._stroke_log))
    await asyncio.sleep(0.2)

    assert bridge.asked == [{}]
    caplog.clear()
    await row_over(hub)
    line = summary(caplog)
    assert line.getMessage().endswith(f"misses 114 of the PM5's strokes: 1-114: {JOINED}")
    assert line.levelno == logging.WARNING
    await watcher.stop()
    await bridge.server.close()


def test_a_reopened_log_names_the_strokes_before_the_bridge_and_asks_for_none(tmp_path, caplog):
    first = StrokeLog(tmp_path, 1.0, feed=feed_that_showed(None))
    for n in (3, 4, 5):
        first.add(dec22(n))
    again = StrokeLog(tmp_path, 1.0)  # a hub restarted mid-row: its feed opens with the piece under way
    assert again.gaps.params() == {"strokes_after": "5"} and not again.gaps.wants_replay()
    for n in (6, 7):
        again.add(dec22(n))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rowform.hub.gaps"):
        again.close()
    assert summary(caplog).getMessage().endswith(f"misses 2 of the PM5's strokes: 1-2: {UNREAD}")


def test_the_next_piece_read_from_its_first_stroke_names_nothing_of_its_own(tmp_path, caplog):
    feed = feed_that_showed(None, 3)
    log = StrokeLog(tmp_path, 1.0, feed=feed)
    log.gaps.counted(3)
    for n in (3, 4, 5):
        log.add(dec22(n))
    for count in (None, 0, 1):  # the PM5 starts the next piece with the bridge's link up
        feed.counted(count)
        log.gaps.counted(count)
    log.add(dict(dec22(3), session=None, stroke=1, elapsed_s=2.1))
    log.gaps.counted(2)
    log.add(dict(dec22(4), session=43, stroke=2, elapsed_s=4.6))
    assert log.gaps.newest == 2 and log.gaps.missing == {} and not log.gaps.wants_replay()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rowform.hub.gaps"):
        log.close()
    assert summary(caplog).getMessage().endswith(f"misses 2 of the PM5's strokes: 1-2: {UNREAD}")


def test_a_new_piece_ends_the_last_ones_gaps_and_numbers_from_its_own_first_stroke(tmp_path, caplog):
    log = StrokeLog(tmp_path, 1.0)
    for n in (230, 231, 233):
        log.add(numbered(n))
    log.gaps.wants_replay()
    log.add(numbered(1, session=None))  # the next piece, before the bridge has its id
    for n in (2, 3):
        log.add(numbered(n, session=39))
    assert log.gaps.missing == {} and log.gaps.newest == 3
    assert log.gaps.params() == {"strokes_after": "3"}
    assert "stroke 232 is lost: the bridge began the next piece before sending it again" in caplog.text
    caplog.clear()
    log.close()
    # The first piece's strokes 1-229 were never sent, so a stroke 1 without the bridge's id is the next piece's.
    assert summary(caplog).getMessage().endswith(
        f"misses 230 of the PM5's strokes: 1-229: {JOINED}; 232: the bridge began the next piece before sending it again")


async def test_strokes_rowed_while_the_cameras_were_off_inside_one_piece_are_asked_for_or_named(tmp_path, caplog):
    # On a real row the bridge stalled for two minutes: the cameras went off and on again inside one piece, and the
    # 31 strokes it counted between the two stroke logs were in neither, with no line in the hub's log about them.
    caplog.set_level(logging.INFO, logger="rowform.hub")
    bridge = ReplayBridge()
    url = await bridge.start()
    hub = Hub(tmp_path, gate=CaptureGate(grace_s=0.3), rescorer=lambda *a: FakeProc(),
              exporter=lambda *a: FakeProc(), camera_url=None)
    watcher = server.watch_bridge(hub, url)
    watcher.tick_s = 0.05
    await watcher.start()
    await until(lambda: hub._stroke_log is not None)
    first = hub._stroke_log
    for n in range(230, 236):
        await bridge.row(numbered(n))
    await until(lambda: logged(first) == list(range(230, 236)))
    await bridge.stall()
    await until(lambda: hub._stroke_log is None)  # the feed is gone past the grace: cameras off
    for n in range(236, 276):  # counted on the bridge while no socket reached it; it keeps the newest 30
        await bridge.row(numbered(n))
    bridge.go_on()
    await until(lambda: hub._stroke_log is not None)  # its greeting says the PM5 is on: the cameras come on again
    second = hub._stroke_log
    await bridge.row(numbered(276))
    await until(lambda: 275 in logged(second))

    assert logged(first) == list(range(230, 236))
    assert sorted(logged(second)) == list(range(247, 277))  # what the bridge still kept, asked for from the gap
    assert bridge.asked[-1] == {"strokes_after": "246"}
    assert "piece 38 goes on from stroke 235, the newest in the stroke log before this one" in caplog.text
    assert "strokes 236-275 did not come on the bridge feed (stroke 276 came next)" in caplog.text
    assert "strokes 236-246 are lost: the bridge keeps only its piece's newest 30 strokes to send again" in caplog.text
    caplog.clear()
    await row_over(hub)
    # The second log counts on from the first one's newest stroke, so it names nothing before 236 as joined midway.
    assert summary(caplog).getMessage().endswith(
        "misses 11 of the PM5's strokes: 236-246: the bridge keeps only its piece's newest 30 strokes to send again")
    await watcher.stop()
    await bridge.server.close()


def test_a_log_that_follows_another_of_the_same_piece_counts_on_from_it(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="rowform.hub")
    first = StrokeLog(tmp_path, 1000.0)
    for n in range(230, 236):
        first.add(numbered(n))
    assert earlier_piece(tmp_path, 1000.0) is None
    assert earlier_piece(tmp_path, 5000.0) == (38, 235)
    second = StrokeLog(tmp_path, 5000.0, after=earlier_piece(tmp_path, 5000.0))
    second.add(numbered(240))
    assert second.gaps.missing == {k: 0 for k in range(236, 240)}
    assert second.gaps.params() == {"strokes_after": "235"}
    assert "strokes 236-239 did not come on the bridge feed (stroke 240 came next)" in caplog.text
    caplog.clear()
    again = StrokeLog(tmp_path, 5000.0, after=earlier_piece(tmp_path, 5000.0))  # a hub restarted during the second
    assert again.gaps.missing == {k: 0 for k in range(236, 240)}
    assert "the reopened log misses strokes 236-239" in caplog.text


def test_a_log_of_the_next_piece_numbers_from_its_own_first_stroke(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="rowform.hub")
    first = StrokeLog(tmp_path, 1000.0)
    for n in range(230, 236):
        first.add(numbered(n))
    second = StrokeLog(tmp_path, 5000.0, after=earlier_piece(tmp_path, 5000.0), feed=feed_that_showed(None))
    for n in range(3, 6):  # the next piece, read first at its third stroke
        second.add(dec22(n, session=39))
    assert second.gaps.session == 39 and second.gaps.newest == 5 and second.gaps.missing == {}
    caplog.clear()
    second.close()
    assert "did not come" not in caplog.text and "goes on from" not in caplog.text
    assert summary(caplog).getMessage().endswith(f"misses 2 of the PM5's strokes: 1-2: {UNREAD}")
