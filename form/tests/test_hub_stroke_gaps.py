"""Every stroke the PM5 counts in a row reaches the hub's stroke log, or the hub's log says why it cannot. On one
real row the bridge counted strokes 165 to 167, 341 and 347 of 466 and the hub never got their messages; the
bridge's socket queue drops its oldest message when full, and it keeps its piece's newest 30 strokes to send
again. These tests run the hub's real feed reader against a bridge-shaped feed that sends again as the real
one does (`/obs/ws?strokes_after=N`)."""

import asyncio
import json
import logging

from aiohttp import web
from aiohttp.test_utils import TestServer

from rowform.hub import server
from rowform.hub.gate import CaptureGate
from rowform.hub.gaps import BRIDGE_KEEPS
from rowform.hub.rowjoin import StrokeLog
from rowform.hub.server import Hub

from conftest import FIXTURES
from test_hub_server import FakeProc, until

# Ten stroke messages of one real piece (session 38, strokes 230-239).
STROKES = [json.loads(line) for line in (FIXTURES / "pm5-strokes.jsonl").read_text().splitlines()]


def numbered(n, session=38):
    """A stroke message of the fixture's shape, numbered `n`."""
    base = STROKES[n % len(STROKES)]
    return dict(base, session=session, stroke=n, t=base["t"] + 2.8 * (n - 230))


def logged(log: StrokeLog) -> list[int]:
    return [m["stroke"] for m in log.messages()]


class ReplayBridge:
    """A bridge-shaped /obs/ws. Each connection gets a strokes greeting, then the kept stroke messages numbered
    above its `strokes_after`, then live messages, as the real bridge sends them. A stroke rowed with
    `skipped` is kept but never reaches the open sockets, as one the real bridge's full queue pushed out."""

    def __init__(self):
        self.asked: list[dict] = []
        self.kept: list[dict] = []
        self.count: int | None = None
        self.connected = True
        self._open: set[web.WebSocketResponse] = set()
        self._turn = asyncio.Lock()  # a replay goes out whole, ahead of any live message

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/obs/ws", self._feed)
        self.server = TestServer(app)
        await self.server.start_server()
        return f"ws://127.0.0.1:{self.server.port}/obs/ws"

    async def _feed(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async with self._turn:
            self.asked.append(dict(request.query))
            await ws.send_json({"type": "strokes", "connected": self.connected, "stroke_count": self.count})
            after = request.query.get("strokes_after")
            for msg in self.kept if after is not None else []:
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

    async def let_go(self) -> None:
        async with self._turn:
            self.connected, self.count = False, None
            await self._send({"type": "strokes", "connected": False, "stroke_count": None})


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
    assert "misses" not in caplog.text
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
    assert ("misses 1 of the PM5's strokes: 234: the bridge did not send it again when asked: it never had the "
            "stroke, or no longer kept it") in caplog.text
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


def test_a_row_that_starts_at_the_third_stroke_misses_nothing(tmp_path, caplog):
    log = StrokeLog(tmp_path, 1.0)
    for n in range(3, 9):  # the bridge read the piece first at stroke 3
        log.add(numbered(n, session=41))
    log.gaps.counted(8)
    log.gaps.counted(None)
    log.close()
    assert log.gaps.params() == {"strokes_after": "8"} and not log.gaps.wants_replay()
    assert "misses" not in caplog.text and "did not come" not in caplog.text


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
    assert "misses 1 of the PM5's strokes: 232: the bridge began the next piece" in caplog.text
