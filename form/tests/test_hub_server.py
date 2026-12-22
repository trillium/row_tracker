"""The hub over real WebSockets: two pages on one hub, each frame placed on the hub's clock to under
5 ms, cameras on only while the PM5 is connected."""

import asyncio
import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from rowform.hub.gate import BridgeWatcher, CaptureGate
from rowform.hub.protocol import H264_KEY, pack
from rowform.hub.server import Hub

PAGE_AHEAD_MS = 500.0  # this page's clock runs half a second ahead of the hub's


class FakeRecording:
    """Stands in for the pose process (that has its own tests); keeps what the hub fed it."""

    made = []

    def __init__(self, view, started_ms, sessions_dir, on_pose=None):
        self.view, self.fed, self.on_pose = view, [], on_pose
        self.paths = type("P", (), {"meta": sessions_dir / f"{view}.json"})()
        self.finished = False
        self.dropped = 0
        self.live_error = None
        self.live_stats = None
        self.fail_finish = False
        FakeRecording.made.append(self)

    def feed(self, frame):
        self.fed.append(frame)

    @property
    def frames(self):  # a count, as the real one's
        return len(self.fed)

    def feed_reset(self):
        pass

    def drain(self):
        pass

    def finish(self):
        if self.fail_finish:
            raise RuntimeError("the pose process would not stop")
        if self.on_pose:  # the real one drains the live process, which can hand over a preview pose
            self.on_pose({"nose": [0.5, 0.5]}, time.time() * 1000.0)
        self.finished = True
        return True


class FakeProc:
    def wait(self):
        return 0


@pytest.fixture
def hub(tmp_path):
    FakeRecording.made.clear()
    gate = CaptureGate(grace_s=0.3)
    gate.update(True)
    return Hub(tmp_path, gate=gate, recording_factory=FakeRecording, rescorer=lambda *a: FakeProc())


@pytest.fixture
async def client(hub):
    c = TestClient(TestServer(hub.app()))
    await c.start_server()
    await hub.start()
    yield c
    await hub.stop()
    await c.close()


def page_now():
    return time.time() * 1000.0 + PAGE_AHEAD_MS


async def sync_clock(ws, pings=6):
    """What the page does: ping, then report the round trip."""
    for _ in range(pings):
        c0 = page_now()
        await ws.send_str(json.dumps({"type": "ping", "c0": c0}))
        while True:
            msg = json.loads((await ws.receive()).data)
            if msg["type"] == "pong":
                break
        await ws.send_str(json.dumps({"type": "sample", "c0": msg["c0"], "s": msg["s"], "c1": page_now()}))
    await asyncio.sleep(0.05)


async def test_page_needs_a_known_view(client):
    assert (await client.get("/camera?view=side")).status == 200
    assert (await client.get("/camera?view=front45")).status == 200
    assert (await client.get("/camera?view=top")).status == 400
    assert (await client.get("/camera")).status == 400


async def test_frames_land_on_hub_time_within_five_milliseconds(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    assert json.loads((await ws.receive()).data) == {"type": "capture", "on": True}
    await sync_clock(ws)
    real_ms = time.time() * 1000.0
    await ws.send_bytes(pack(H264_KEY, real_ms + PAGE_AHEAD_MS, b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    (rec,) = FakeRecording.made
    assert rec.view == "side"
    assert abs(rec.fed[0].capture_ms - real_ms) < 5.0
    await ws.close()


async def test_two_views_get_one_recording_each(client, hub):
    a, b = await client.ws_connect("/ws?view=side"), await client.ws_connect("/ws?view=front45")
    for ws in (a, b):
        await ws.receive()
        await sync_clock(ws)
        await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    assert sorted(r.view for r in FakeRecording.made) == ["front45", "side"]
    await a.close()
    await b.close()


async def test_frames_before_the_clock_is_known_are_not_filmed(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    assert FakeRecording.made == []
    await ws.close()


async def test_gate_off_tells_pages_and_closes_the_recording(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await sync_clock(ws)
    await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    await hub.on_gate(False)
    assert json.loads((await ws.receive()).data) == {"type": "capture", "on": False}
    assert FakeRecording.made[0].finished
    assert hub.recordings == {}
    hub.gate.update(False)
    await asyncio.sleep(0.4)
    await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))  # a late frame after "off"
    await asyncio.sleep(0.1)
    assert len(FakeRecording.made) == 1
    await ws.close()


async def test_a_page_from_another_site_is_refused(client):
    resp = await client.get("/ws?view=side", headers={"Origin": "https://evil.example"})
    assert resp.status == 403


async def test_a_second_page_for_a_view_replaces_the_first(client, hub):
    first = await client.ws_connect("/ws?view=side")
    await first.receive()
    second = await client.ws_connect("/ws?view=side")
    msg = await first.receive()
    assert msg.type.name == "CLOSE"
    await second.receive()
    await asyncio.sleep(0.1)  # the first page's handler has ended
    status = await (await client.get("/api/status")).json()
    assert status["views"]["side"]["connected"]  # the view belongs to the second page now
    await sync_clock(second)
    await second.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    assert len(FakeRecording.made[0].fed) == 1  # the new page's frame is the one that was filmed
    await second.close()


async def test_status_reports_clock_and_load(client, hub):
    ws = await client.ws_connect("/ws?view=front45")
    await ws.receive()
    await sync_clock(ws)
    status = await (await client.get("/api/status")).json()
    side, front = status["views"]["side"], status["views"]["front45"]
    assert not side["connected"]
    assert front["connected"] and front["clock_ok"] and front["clock_jitter_ms"] < 5
    assert len(status["load_average"]) == 3
    await ws.close()


async def test_status_shows_each_views_frame_size_bytes_and_transit(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await sync_clock(ws)
    await ws.send_str(json.dumps({"type": "hello", "codec": "h264", "width": 1280, "height": 720}))
    await ws.send_bytes(pack(H264_KEY, page_now() - 40.0, b"\x00\x00\x00\x01" + bytes(996)))  # stamped 40 ms ago
    await asyncio.sleep(0.1)
    side = (await (await client.get("/api/status")).json())["views"]["side"]
    assert side["frame_size"] == "1280x720" and side["frame_bytes"] == 1000
    assert 35 < side["transit_ms"] < 60  # 40 ms, give or take the clock estimate and local delivery
    await ws.close()


async def test_a_pose_tells_the_page_how_far_behind_the_camera_it_is(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await sync_clock(ws)
    await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    FakeRecording.made[0].on_pose({"nose": [0.5, 0.5]}, time.time() * 1000.0 - 120.0)  # a picture stamped 120 ms ago
    msg = json.loads((await ws.receive()).data)
    assert msg["type"] == "pose" and msg["pts"] == {"nose": [0.5, 0.5]}
    assert 120 <= msg["lag_ms"] < 170
    await ws.close()


# -- the bridge feed -----------------------------------------------------------
async def fake_bridge(script, kind="stats"):
    """A bridge-shaped /obs/ws: `script` is a list of (seconds to wait, connected) it sends."""
    async def feed(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        for wait, connected in script:
            await asyncio.sleep(wait)
            await ws.send_json({"type": kind, "connected": connected, "watts": 0})
        await asyncio.sleep(5)
        return ws

    app = web.Application()
    app.router.add_get("/obs/ws", feed)
    server = TestServer(app)
    await server.start_server()
    return server


async def test_cameras_follow_the_bridge_and_drop_after_the_grace():
    bridge = await fake_bridge([(0.05, True), (0.3, False)])
    gate, changes = CaptureGate(grace_s=0.4), []
    watcher = BridgeWatcher(gate, f"ws://127.0.0.1:{bridge.port}/obs/ws", changes.append, tick_s=0.05)
    await watcher.start()
    await asyncio.sleep(0.25)
    assert gate.on and changes == [True]
    await asyncio.sleep(0.3)  # the PM5 has dropped; still inside the grace
    assert gate.on and changes == [True]
    await asyncio.sleep(0.5)
    assert not gate.on and changes == [True, False]
    await watcher.stop()
    await bridge.close()


async def test_a_bridge_that_is_down_leaves_the_cameras_off_and_the_hub_up():
    gate, changes = CaptureGate(grace_s=0.4), []
    watcher = BridgeWatcher(gate, "ws://127.0.0.1:9/obs/ws", changes.append, tick_s=0.05)
    await watcher.start()
    await asyncio.sleep(0.3)
    assert not gate.on and changes == []
    await watcher.stop()


async def test_a_view_that_cannot_finish_does_not_strand_the_other(client, hub):
    a, b = await client.ws_connect("/ws?view=side"), await client.ws_connect("/ws?view=front45")
    for ws in (a, b):
        await ws.receive()
        await sync_clock(ws)
        await ws.send_bytes(pack(H264_KEY, page_now(), b"\x00\x00\x00\x01x"))
    await asyncio.sleep(0.1)
    first, second = FakeRecording.made
    first.fail_finish = True
    await hub.on_gate(False)
    assert second.finished  # finished although the first one raised
    assert hub.recordings == {}
    assert hub._rescore_queue.qsize() == 1  # the one that finished is queued for its re-score
    await a.close()
    await b.close()


async def test_the_page_reports_its_capture_delay_and_status_shows_it(client, hub):
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await ws.send_str(json.dumps({"type": "delay", "ms": 41.5, "basis": "frame"}))
    await asyncio.sleep(0.05)
    status = await (await client.get("/api/status")).json()
    assert status["views"]["side"]["capture_delay"] == {"ms": 41.5, "basis": "frame"}
    await ws.send_str(json.dumps({"type": "delay", "ms": None, "basis": "arrival"}))
    await asyncio.sleep(0.05)
    status = await (await client.get("/api/status")).json()
    assert status["views"]["side"]["capture_delay"] == {"ms": None, "basis": "arrival"}  # not measured, not zero
    await ws.send_str(json.dumps({"type": "delay", "ms": None, "basis": "arrival", "encode_ms": 6.5}))
    await asyncio.sleep(0.05)
    status = await (await client.get("/api/status")).json()
    assert status["views"]["side"]["capture_delay"]["encode_ms"] == 6.5  # the page's own encoder time
    await ws.close()


async def test_the_link_flag_in_a_strokes_message_also_drives_the_cameras():
    """A `strokes` message carries the link flag too, e.g. the bridge's greeting while the PM5 is idle."""
    bridge = await fake_bridge([(0.05, True)], kind="strokes")
    gate, changes = CaptureGate(grace_s=0.4), []
    watcher = BridgeWatcher(gate, f"ws://127.0.0.1:{bridge.port}/obs/ws", changes.append, tick_s=0.05)
    await watcher.start()
    await asyncio.sleep(0.25)
    assert gate.on and changes == [True]
    await watcher.stop()
    await bridge.close()
