"""Decides when the cameras may run: only while the PM5 is connected.

The bridge's /obs/ws feed carries `connected: bool` in its `stats` and `strokes` messages. The
cameras stay on for `grace_s` after the PM5 drops, so a Bluetooth reconnect in
the middle of a row does not cut the film in two. A feed the hub cannot reach
says nothing about the PM5, so it never turns the cameras on.

The same socket carries the live poses the other way, up to the bridge, which
draws them on its tailnet /strokes page (`BridgeWatcher.send_latest`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable

log = logging.getLogger("rowform.hub.gate")

GRACE_S = 60.0


class CaptureGate:
    def __init__(self, grace_s: float = GRACE_S, clock: Callable[[], float] = time.monotonic):
        self.grace_s = grace_s
        self._clock = clock
        self._last_connected: float | None = None
        self._connected = False

    def update(self, connected: bool) -> None:
        # The grace runs from the last moment the PM5 was known connected,
        # which for a drop is now, not the last message that said so.
        if connected or self._connected:
            self._last_connected = self._clock()
        self._connected = connected

    def resume(self, age_s: float) -> None:
        """A restarted hub's row was last filmed `age_s` ago: the grace runs on from then."""
        self._last_connected = self._clock() - age_s

    def lost_feed(self) -> None:
        """The bridge feed dropped: the PM5's state is unknown, so count it as disconnected."""
        self.update(False)

    @property
    def on(self) -> bool:
        if self._connected:
            return True
        return self._last_connected is not None and self._clock() - self._last_connected < self.grace_s


class BridgeWatcher:
    """Reads the bridge's /obs/ws feed and keeps `gate` current; calls `on_change` when `gate.on` flips.

    `on_stroke` takes each stroke message and `on_count` the PM5's stroke count the status messages carry
    (None while it is in no piece). `send_latest` sends messages up the same socket while it is open.
    `params` gives each connection's query; once `replay` says so, the feed opens again at once, so the
    bridge sends what that query asks for. `shown` is what the hub already holds the cameras to be."""

    def __init__(self, gate: CaptureGate, url: str, on_change: Callable[[bool], object],
                 tick_s: float = 1.0, on_stroke: Callable[[dict], object] | None = None,
                 params: Callable[[], dict] = dict, shown: bool | None = None,
                 on_count: Callable[[int | None], object] | None = None, replay: Callable[[], bool] = lambda: False):
        self.gate, self.url, self.on_change, self.tick_s = gate, url, on_change, tick_s
        self.on_stroke, self.on_count, self.params, self.replay = on_stroke, on_count, params, replay
        self._shown = gate.on if shown is None else shown
        self._tasks: list[asyncio.Task] = []
        self._outbox: dict[str, dict] = {}
        self._out_ready = asyncio.Event()

    def send_latest(self, key: str, message: dict) -> None:
        """Queues `message` for the bridge, replacing any message under `key` not yet sent.

        A live pose is only worth its newest reading: a slow link drops the older ones rather than
        falling behind, and nothing is kept for a feed that is down."""
        self._outbox[key] = message
        self._out_ready.set()

    async def start(self) -> None:
        self._tasks = [asyncio.create_task(self._listen()), asyncio.create_task(self._tick())]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _notify(self) -> None:
        if self.gate.on != self._shown:
            self._shown = self.gate.on
            result = self.on_change(self._shown)
            if asyncio.iscoroutine(result):
                await result

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(self.tick_s)
            await self._notify()

    async def _listen(self) -> None:
        import aiohttp

        delay = 1.0
        while True:
            reopen = False
            try:
                async with aiohttp.ClientSession() as http, http.ws_connect(self.url, heartbeat=20, params=self.params()) as ws:
                    delay = 1.0
                    self._outbox.clear()
                    sender = asyncio.create_task(self._send(ws))
                    try:
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            try:
                                data = json.loads(msg.data)
                            except ValueError:
                                continue
                            kind = data.get("type") if isinstance(data, dict) else None
                            # `strokes` carries the same link flag as `stats`; reading it too lets the hub learn
                            # the idle state from the bridge's greeting after a bridge restart.
                            if kind in ("stats", "strokes") and isinstance(data.get("connected"), bool):
                                self.gate.update(data["connected"])
                                await self._notify()
                            try:  # a message the hub cannot use must not drop the feed
                                if kind in ("stats", "strokes"):
                                    self._take_count(data if kind == "strokes" else data.get("strokes"))
                                elif kind == "stroke" and self.on_stroke is not None:
                                    self.on_stroke(data)
                                reopen = self.replay()
                            except Exception:
                                log.exception("could not take the bridge's %s message", kind)
                            if reopen:
                                break
                    finally:
                        sender.cancel()
                        await asyncio.gather(sender, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.info("bridge feed %s: %s", self.url, exc)
            if reopen:  # the PM5's state is still known: the cameras keep it, and the feed opens again at once
                log.info("opening the bridge feed again to ask for the strokes it skipped")
                continue
            self.gate.lost_feed()
            await self._notify()
            if self.gate.on:  # a row is being filmed: its strokes are waiting on the bridge
                delay = 1.0
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15.0)

    def _take_count(self, doc) -> None:
        """The PM5's count from a strokes document, `stats` carrying one under "strokes"; a document without
        one, or with a count that is not a whole number, says nothing."""
        if self.on_count is None or not isinstance(doc, dict) or "stroke_count" not in doc:
            return
        count = doc["stroke_count"]
        if count is None or (isinstance(count, int) and not isinstance(count, bool)):
            self.on_count(count)

    async def _send(self, ws) -> None:
        while True:
            await self._out_ready.wait()
            self._out_ready.clear()
            out, self._outbox = self._outbox, {}
            try:
                for message in out.values():
                    await ws.send_str(json.dumps(message, separators=(",", ":")))
            except (ConnectionError, RuntimeError) as exc:  # the feed is closing; the read loop reconnects
                log.info("could not send to the bridge: %s", exc)
                return
