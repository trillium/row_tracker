"""Decides when the cameras may run: only while the PM5 is connected.

The bridge's /obs/ws feed carries `connected: bool` in its `stats` and `strokes` messages. The
cameras stay on for `grace_s` after the PM5 drops, so a Bluetooth reconnect in
the middle of a row does not cut the film in two. A feed the hub cannot reach
says nothing about the PM5, so it never turns the cameras on.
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

    def lost_feed(self) -> None:
        """The bridge feed dropped: the PM5's state is unknown, so count it as disconnected."""
        self.update(False)

    @property
    def on(self) -> bool:
        if self._connected:
            return True
        return self._last_connected is not None and self._clock() - self._last_connected < self.grace_s


class BridgeWatcher:
    """Reads the bridge's /obs/ws feed and keeps `gate` current; calls `on_change` when `gate.on` flips."""

    def __init__(self, gate: CaptureGate, url: str, on_change: Callable[[bool], object],
                 tick_s: float = 1.0):
        self.gate, self.url, self.on_change, self.tick_s = gate, url, on_change, tick_s
        self._shown = gate.on
        self._tasks: list[asyncio.Task] = []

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
            try:
                async with aiohttp.ClientSession() as http, http.ws_connect(self.url, heartbeat=20) as ws:
                    delay = 1.0
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            data = json.loads(msg.data)
                        except ValueError:
                            continue
                        # `strokes` carries the same link flag as `stats`; reading it too lets the hub learn
                        # the idle state from the bridge's greeting after a bridge restart.
                        if data.get("type") in ("stats", "strokes") and isinstance(data.get("connected"), bool):
                            self.gate.update(data["connected"])
                            await self._notify()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.info("bridge feed %s: %s", self.url, exc)
            self.gate.lost_feed()
            await self._notify()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15.0)
