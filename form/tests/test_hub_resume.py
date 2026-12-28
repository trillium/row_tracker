"""A hub restarted mid-row films on the same row. The intent under every test here is the captain's ask (Dec
22): new versions reach them while they row, "without losing my stroke count, the row's data or splitting the
row"."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from rowform.hub import server
from rowform.hub.gate import BridgeWatcher, CaptureGate
from rowform.hub.pipeline import Recording
from rowform.hub.protocol import JPEG, Frame, pack
from rowform.hub.rowjoin import StrokeLog
from rowform.hub.server import Hub
from rowform.hub.spool import read_meta, read_spool, stamp

from conftest import FIXTURES
from test_hub_server import FakeProc, next_of, page_now, sync_clock, until

PICTURE = (FIXTURES / "navy-finish.jpg").read_bytes()
# 30 capture stamps the hub gave one real row's front-left frames, as steps from the first.
STAMPS = json.loads((FIXTURES / "hub-frame-stamps.json").read_text())["front45-steady"]
STEPS = [t - STAMPS[0] for t in STAMPS]
STROKES = [json.loads(line) for line in (FIXTURES / "pm5-strokes.jsonl").read_text().splitlines()]


def frames_from(start_ms, count=10):
    return [Frame(JPEG, start_ms + step, PICTURE) for step in STEPS[:count]]


class Rescores(list):
    """Stands in for the re-score process: keeps which streams it was asked for."""

    def __call__(self, meta_path, sessions_dir, keep):
        self.append(meta_path)
        return FakeProc()


@pytest.fixture
def joins(monkeypatch):
    done = []
    monkeypatch.setattr(server, "run_join", done.append)
    return done


def a_hub(tmp_path, grace_s=60.0, rescores=None, voice=None):
    return Hub(tmp_path, gate=CaptureGate(grace_s=grace_s), rescorer=rescores if rescores is not None else Rescores(),
               exporter=lambda *a: FakeProc(), camera_url=None, voice=voice)


async def filmed_row_then_stopped(tmp_path, ago_s, strokes=6):
    """A hub films both views and six strokes of a row, the last frame `ago_s` ago, then stops."""
    hub = a_hub(tmp_path)
    await hub.start()
    hub.gate.update(True)
    await hub.on_gate(True)
    start_ms = time.time() * 1000.0 - ago_s * 1000.0 - STEPS[9]
    for view in ("side", "front45"):
        rec = hub._recording_for(server.Client(view, ws=None), start_ms)
        for frame in frames_from(start_ms):
            rec.feed(frame, live=False)  # no pose model: the files are what a restart must keep
    for msg in STROKES[:strokes]:
        hub.on_stroke(msg)
    await hub.stop()
    return start_ms


def metas(tmp_path):
    return sorted((tmp_path / ".spool").glob("*.json"))


async def test_a_restart_mid_row_films_on_into_the_same_spools_and_stroke_log_and_joins_once(tmp_path, joins):
    start_ms = await filmed_row_then_stopped(tmp_path, ago_s=2.0)
    assert [read_meta(m)["state"] for m in metas(tmp_path)] == ["interrupted", "interrupted"]
    spools = sorted((tmp_path / ".spool").glob("*.spool"))
    with spools[0].open("ab") as f:
        f.write(spools[0].read_bytes()[:500])  # the stop cut a frame short

    rescores = Rescores()
    hub = a_hub(tmp_path, rescores=rescores)
    await hub.start()
    assert hub.gate.on and sorted(hub.recordings) == ["front45", "side"]
    assert hub.feed_params() == {"strokes_after": "235"}
    await asyncio.sleep(0.2)
    assert rescores == []  # the row is still being rowed
    for rec in hub.recordings.values():
        assert rec.frames == 10
        rec.feed(Frame(JPEG, start_ms + STEPS[10], PICTURE), live=False)
    for msg in STROKES[3:]:  # the bridge sends some again
        hub.on_stroke(msg)

    hub.gate.update(False)
    hub.gate.resume(61.0)  # the PM5 has been gone past the grace
    await hub.on_gate(False)
    await until(lambda: joins)

    assert sorted((tmp_path / ".spool").glob("*.spool")) == spools
    for spool in spools:
        assert [f.capture_ms for f in read_spool(spool)] == pytest.approx([start_ms + s for s in STEPS[:11]], abs=0.01)
    (log,) = tmp_path.glob("*.strokes.jsonl")
    assert [json.loads(line)["stroke"] for line in log.read_text().splitlines()] == list(range(230, 240))
    assert sorted(rescores) == metas(tmp_path)
    (job,) = joins
    assert sorted(job.metas.values()) == metas(tmp_path) and job.strokes == log
    await hub.stop()


async def test_laptops_that_trade_places_mid_row_keep_one_camera_to_a_stream_through_a_restart(tmp_path, joins):
    """Intent (the rower, 2026-12-27): both laptops open one link and the hub works out which one is the side
    camera, moving them mid-row when it was wrong. Each stream must still hold one laptop's pictures only, under its
    new place's name, also when a restart comes after the move."""
    mirrored = cv2.imencode(".jpg", cv2.flip(cv2.imdecode(np.frombuffer(PICTURE, np.uint8), cv2.IMREAD_COLOR), 1))[1]
    sees = {"x": PICTURE, "y": mirrored.tobytes()}  # what each laptop's camera shows, so its frames can be told apart
    hub = a_hub(tmp_path)
    await hub.start()
    hub.gate.update(True)
    await hub.on_gate(True)
    start_ms = time.time() * 1000.0 - 2000.0 - STEPS[9]

    def film(rec, laptop, steps):
        for step in steps:
            rec.feed(Frame(JPEG, start_ms + step, sees[laptop]), live=False)

    for view, laptop in (("side", "x"), ("front45", "y")):
        film(hub._recording_for(server.Client(view, ws=None), start_ms), laptop, STEPS[:4])
    await hub._swap_places("laptop y stands square")
    for view, laptop in (("side", "y"), ("front45", "x")):
        film(hub.recordings[view], laptop, STEPS[4:8])
    await hub.stop()

    hub = a_hub(tmp_path)
    await hub.start()
    assert sorted(hub.recordings) == ["front45", "side"]
    for view, laptop in (("side", "y"), ("front45", "x")):
        film(hub.recordings[view], laptop, STEPS[8:10])
    hub.gate.update(False)
    hub.gate.resume(61.0)  # the PM5 has been gone past the grace
    await hub.on_gate(False)
    await until(lambda: joins)
    for view, laptop in (("side", "y"), ("front45", "x")):
        (meta,) = (tmp_path / ".spool").glob(f"*-hub-{view}.json")
        assert read_meta(meta)["view"] == view
        assert [f.payload == sees[laptop] for f in read_spool(meta.with_suffix(".spool"))] == [True] * 10
    assert not list((tmp_path / ".spool").glob("*.swap"))
    await hub.stop()


async def test_a_row_a_restart_came_into_is_asked_for_once_it_ends(tmp_path, joins, monkeypatch):
    """Intent (the README's Voice section; a bug fixed): a hub restarted early in a row still copies the row's
    recordings about 70 s after it ends. The restart put the row's first copy a whole interval off, and a row
    ending before that copy was listed nowhere, so it was never asked for."""
    monkeypatch.setattr(server, "VOICE_AFTER_S", 0.05)
    asked = []

    def copy(row, sessions_dir):
        asked.append(row)
        return FakeProc()

    await filmed_row_then_stopped(tmp_path, ago_s=2.0)  # by a hub with no copier, so the one filming on lists it
    hub = a_hub(tmp_path, voice=copy)
    hub.voice_every_s, hub.export_poll_s = 100.0, 0.01
    await hub.start()
    assert sorted(hub.recordings) == ["front45", "side"]
    row = stamp(hub._row_ms)
    await asyncio.sleep(0.1)
    assert asked == [row]  # a start's first copy comes VOICE_AFTER_S in, with a row it films on too
    hub.gate.update(False)
    hub.gate.resume(61.0)  # the PM5 has been gone past the grace
    await hub.on_gate(False)
    await asyncio.sleep(0.15)
    assert asked == [row, row]
    await hub.stop()


async def test_a_row_the_hub_was_down_too_long_for_is_rescored_and_joined_from_its_start(tmp_path, joins):
    await filmed_row_then_stopped(tmp_path, ago_s=61.0)
    rescores = Rescores()
    hub = a_hub(tmp_path, rescores=rescores)
    await hub.start()
    await until(lambda: joins)
    assert not hub.gate.on and hub.recordings == {}
    assert sorted(rescores) == metas(tmp_path)
    (job,) = joins
    assert sorted(job.metas.values()) == metas(tmp_path) and job.strokes.name.endswith("-hub-pm5.strokes.jsonl")
    await hub.stop()


async def test_a_resumed_row_ends_when_the_bridge_never_comes_back(tmp_path, joins):
    await filmed_row_then_stopped(tmp_path, ago_s=59.0)
    hub = a_hub(tmp_path)
    await hub.start()
    assert hub.rowing()
    await until(lambda: not hub.gate.on, seconds=4.0)  # a slow start: the grace is over before the feed opens
    watcher = BridgeWatcher(hub.gate, "ws://127.0.0.1:9/obs/ws", hub.on_gate, tick_s=0.05, shown=hub.rowing())
    await watcher.start()
    await until(lambda: joins, seconds=4.0)
    await watcher.stop()
    assert len(joins) == 1 and hub.recordings == {}
    await hub.stop()


async def test_a_reopened_stroke_log_keeps_each_stroke_once_past_a_half_written_line(tmp_path):
    first = StrokeLog(tmp_path, STAMPS[0])
    for msg in STROKES[:6]:
        first.add(msg)
    with first.path.open("a") as f:
        f.write(json.dumps(STROKES[6])[:40])  # the hub died while writing it
    again = StrokeLog(tmp_path, STAMPS[0])
    assert (again.last_stroke, len(again)) == (235, 6)
    for msg in STROKES[4:]:
        again.add(msg)
    assert [m["stroke"] for m in again.messages()] == list(range(230, 240))
    assert len(again) == 10


async def test_frames_a_page_held_while_the_hub_was_away_land_when_they_were_filmed(tmp_path, monkeypatch):
    monkeypatch.delitem(server.HUB_MODELS, "side")  # read by its page: no pose model starts for it
    hub = a_hub(tmp_path)
    c = TestClient(TestServer(hub.app()))
    await c.start_server()
    await hub.start()
    hub.gate.update(True)
    await hub.on_gate(True)
    ws = await c.ws_connect("/ws?view=side")
    await ws.send_str(json.dumps({"type": "pose_source", "source": "browser"}))
    for _ in range(server.OPENING_PINGS):
        c0 = page_now()
        await ws.send_str(json.dumps({"type": "ping", "c0": c0}))
        pong = await next_of(ws, "pong")
        await ws.send_str(json.dumps({"type": "sample", "c0": c0, "s": pong["s"], "c1": page_now()}))
    await next_of(ws, "clock")  # the hub says when it can place the page's stamps
    filmed_ms = time.time() * 1000.0 - 20_000.0
    await ws.send_bytes(pack(JPEG, filmed_ms + 500.0, PICTURE))  # this page's clock runs 500 ms ahead
    await until(lambda: hub.recordings and hub.recordings["side"].frames)
    assert hub.recordings["side"].last_ms == pytest.approx(filmed_ms, abs=5.0)
    await ws.close()
    await hub.stop()
    await c.close()


async def test_the_bridge_is_asked_for_missed_strokes_and_retried_every_second_while_filming(tmp_path):
    asked = []

    async def feed(request):
        asked.append(dict(request.query))
        raise web.HTTPServiceUnavailable()  # the bridge is restarting

    app = web.Application()
    app.router.add_get("/obs/ws", feed)
    bridge = TestServer(app)
    await bridge.start_server()
    gate = CaptureGate()
    gate.update(True)
    watcher = BridgeWatcher(gate, f"ws://127.0.0.1:{bridge.port}/obs/ws", lambda on: None,
                            params=lambda: {"strokes_after": "235"})
    await watcher.start()
    await asyncio.sleep(3.5)  # a second apart: four tries; doubling from one would make three
    await watcher.stop()
    await bridge.close()
    assert len(asked) >= 4
    assert asked[0] == {"strokes_after": "235"}


# The hub as launchd runs it, with no model to download and the side view read by its page.
HUB_PROCESS = """
import asyncio, sys
from pathlib import Path
from rowform.hub import server, webpose
from rowform import rtmpose
webpose.ensure = rtmpose.model_file = lambda: None
del server.HUB_MODELS["side"]
hub = server.Hub(Path(sys.argv[1]), camera_url=None)
asyncio.run(server.serve(hub, sys.argv[2], int(sys.argv[3]), 0, True))
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_sigterm_leaves_the_row_resumable_and_exits_while_pages_are_connected(tmp_path):
    async def feed(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "stats", "connected": True})
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_get("/obs/ws", feed)
    bridge = TestServer(app)
    await bridge.start_server()
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-c", HUB_PROCESS, str(tmp_path),
                             f"ws://127.0.0.1:{bridge.port}/obs/ws", str(port)],
                            env={**os.environ, "PYTHONPATH": str(Path(server.__file__).parents[2])})
    try:
        async with ClientSession() as http:
            for _ in range(600):
                try:
                    ws = await http.ws_connect(f"http://127.0.0.1:{port}/ws?view=side")
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            while not (await next_of(ws, "capture"))["on"]:
                pass
            await ws.send_str(json.dumps({"type": "pose_source", "source": "browser"}))
            await sync_clock(ws)
            await ws.send_bytes(pack(JPEG, page_now(), PICTURE))
            await until(lambda: list(tmp_path.glob(".spool/*.spool")), seconds=10)
            await asyncio.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            while (msg := await ws.receive(timeout=10.0)).type.name == "TEXT":
                pass
            assert msg.data == 1012  # "service restart": the page's cue to hold its frames
            assert await asyncio.to_thread(proc.wait, 10) == 0
    finally:
        proc.kill()
        await bridge.close()
    (meta,) = metas(tmp_path)
    assert read_meta(meta)["state"] == "interrupted"
    assert [f.payload for f in read_spool(meta.with_suffix(".spool"))] == [PICTURE]
