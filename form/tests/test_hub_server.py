"""The hub over real WebSockets: two pages on one hub, each frame placed on the hub's clock to under
5 ms, cameras on only while the PM5 is connected, and each view's pose read by its page's own browser
with the hub's model as that view's fallback."""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from rowform import framing
from rowform.hub import server, webpose
from rowform.hub.spool import stamp
from rowform.hub.gate import BridgeWatcher, CaptureGate
from rowform.hub.pipeline import PREVIEW_JOINTS, PoseMeter, Recording, preview_pose
from rowform.hub.protocol import H264_KEY, pack
from rowform.hub.server import Hub
from rowform.track import JOINTS, read_csv

from conftest import FIXTURES
from spinefixtures import navy_in_3d

PAGE_AHEAD_MS = 500.0  # this page's clock runs half a second ahead of the hub's
# Landmark messages a camera page sent while Chrome read the Navy rowing video (fixtures/README.md).
KP = [json.loads(line) for line in (Path(__file__).parent / "fixtures" / "navy-browser-kp.jsonl").read_text().splitlines()]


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
        self.live = []  # for each frame fed: whether the hub's own model was to read it
        self.poses = []  # (capture_ms, shape, landmarks) read by the page's browser
        self.look = None  # the real one's reading of its newest pose; nothing to tell the page here
        self.meter = PoseMeter()
        FakeRecording.made.append(self)

    def feed(self, frame, live=True):
        self.fed.append(frame)
        self.live.append(live)

    @property
    def frames(self):  # a count, as the real one's
        return len(self.fed)

    def add_pose(self, capture_ms, shape, landmarks, source="browser"):
        self.poses.append((capture_ms, shape, landmarks))
        self.meter.add(time.time() * 1000.0 - capture_ms)

    def feed_reset(self):
        pass

    def park(self):
        pass

    def rename(self, view):  # the real one moves its files with it
        self.view = view
        self.paths.meta = self.paths.meta.with_name(f"{view}.json")

    def tail(self, seconds):
        return None

    def drain(self):
        pass

    def suspend(self):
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

    def poll(self):
        return 0


@pytest.fixture
def hub(tmp_path):
    FakeRecording.made.clear()
    gate = CaptureGate(grace_s=0.3)
    gate.update(True)
    return Hub(tmp_path, gate=gate, recording_factory=FakeRecording, rescorer=lambda *a: FakeProc(),
               exporter=lambda *a: FakeProc())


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


async def next_of(ws, kind):
    """The next message of one kind, past the others the hub sends a page."""
    while True:
        msg = json.loads((await ws.receive(timeout=2.0)).data)
        if msg["type"] == kind:
            return msg


@pytest.fixture
def front_page_reads_itself(monkeypatch):
    """The hub reads both views. A view left out of HUB_MODELS is read by its own page, with the hub as fallback."""
    monkeypatch.delitem(server.HUB_MODELS, "front45")


async def browser_page(client, view):
    """A page whose own browser reads its pose, with its clock synced."""
    ws = await client.ws_connect(f"/ws?view={view}")
    await ws.receive()
    await ws.send_str(json.dumps({"type": "pose_source", "source": "browser"}))
    await sync_clock(ws)
    return ws


async def send_frame(ws, stamp, landmarks=None):
    await ws.send_bytes(pack(H264_KEY, stamp, b"\x00\x00\x00\x01x"))
    if landmarks is not None:
        await ws.send_str(json.dumps({**landmarks, "t": stamp}))


async def test_both_laptops_open_one_link_and_an_unknown_view_is_refused(client):
    # The rower, 2026-12-27: "allow both cameras to load the same link and determine their own viewing angle".
    root = await client.get("/", allow_redirects=False)
    assert root.status == 302 and root.headers["Location"] == "/camera"
    assert (await client.get("/camera")).status == 200
    assert (await client.get("/camera?view=side")).status == 200  # a link from before still opens
    assert (await client.get("/camera?view=top")).status == 400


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
    assert await next_of(ws, "capture") == {"type": "capture", "on": False}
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
    while msg.type.name == "TEXT":  # what the hub said to the first page before the second came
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
    msg = await next_of(ws, "pose")
    assert msg["pts"] == {"nose": [0.5, 0.5]}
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
    # the one that finished is queued for its re-score, and the row's join waits behind it
    assert hub._rescore_queue.qsize() == 2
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


# -- the pose read in the page's own browser ------------------------------------
async def test_a_page_reading_its_own_pose_leaves_the_hubs_model_idle(client, hub, front_page_reads_itself):
    """The ask: the laptop's browser shares the pose work. Its frames are still filmed, for the re-score
    after the row, but the hub's model reads none of them, and its landmarks land on the hub's clock."""
    ws = await browser_page(client, "front45")
    real_ms = time.time() * 1000.0
    for i in range(3):
        await send_frame(ws, real_ms + i * 33.3 + PAGE_AHEAD_MS, KP[i])
    await asyncio.sleep(0.1)
    (rec,) = FakeRecording.made
    assert rec.live == [False, False, False]
    assert len(rec.poses) == 3
    assert abs(rec.poses[0][0] - real_ms) < 5.0
    assert rec.poses[0][1] == (720, 1280)
    await ws.close()


async def test_a_page_that_says_nothing_of_its_pose_is_read_by_the_hub(client, hub):
    """A page from before the browser could read the pose keeps the hub's model, as it had."""
    ws = await client.ws_connect("/ws?view=front45")
    await ws.receive()
    await sync_clock(ws)
    await send_frame(ws, page_now())
    await asyncio.sleep(0.1)
    assert FakeRecording.made[0].live == [True]
    await ws.close()


async def test_the_hub_reads_a_view_whose_page_stops_sending_landmarks(client, hub, monkeypatch, front_page_reads_itself):
    """The hub is the fallback of a view its page reads: one page's landmarks stop, so the hub reads that
    view and tells that page; the other page keeps reading its own."""
    monkeypatch.delitem(server.HUB_MODELS, "side")  # two views read by their pages, to tell one from the other
    monkeypatch.setattr(server, "POSE_STALL_S", 0.3)
    side, front = await browser_page(client, "side"), await browser_page(client, "front45")
    await send_frame(side, page_now(), KP[0])
    await send_frame(front, page_now(), KP[0])
    await asyncio.sleep(0.4)
    await front.send_str(json.dumps({**KP[1], "t": page_now()}))  # the front page's model is still answering
    await send_frame(front, page_now())
    await send_frame(side, page_now())
    assert await next_of(side, "pose_source") == {"type": "pose_source", "source": "browser"}
    assert await next_of(side, "pose_source") == {"type": "pose_source", "source": "hub"}
    by_view = {rec.view: rec for rec in FakeRecording.made}
    assert by_view["side"].live == [False, True]
    assert by_view["front45"].live == [False, False]
    await side.close()
    await front.close()


async def test_the_side_view_is_the_hubs_whatever_its_page_says(client, hub):
    """From the side the browser's model finds the rower in under half the pictures, so the hub reads that view.
    A page opened before that was so may still read it: its landmarks never reach the track or the bridge."""
    sent = []
    hub.pose_out = lambda view, message: sent.append(view)
    ws = await browser_page(client, "side")
    for i in range(3):
        await send_frame(ws, page_now(), KP[i])
    assert (await next_of(ws, "pose_source"))["source"] == "hub"
    await asyncio.sleep(0.1)
    (rec,) = FakeRecording.made
    assert rec.live == [True, True, True] and rec.poses == [] and sent == []
    assert (await (await client.get("/api/status")).json())["views"]["side"]["pose_source"] == "hub"
    await ws.close()


async def test_each_page_is_told_that_the_hub_reads_its_view(client):
    """Neither page then loads a model of its own, and each can say which one reads it. The one link both laptops
    open does not know its place yet: the hub reads both places with the same model."""
    for link in ("/camera", "/camera?view=side", "/camera?view=front45"):
        assert "const HUB_MODEL = 'rtmpose-m';" in await (await client.get(link)).text()


async def test_a_page_loading_its_model_gets_a_grace_then_the_hub_reads_it(client, hub, monkeypatch, front_page_reads_itself):
    monkeypatch.setattr(server, "POSE_LOAD_GRACE_S", 0.3)
    ws = await browser_page(client, "front45")
    await send_frame(ws, page_now())  # no landmarks yet: the page's model is still loading
    await asyncio.sleep(0.4)
    await send_frame(ws, page_now())
    await asyncio.sleep(0.1)
    assert FakeRecording.made[0].live == [False, True]
    await ws.close()


async def test_the_hubs_pose_reaches_the_page_on_the_pages_own_clock(client, hub):
    """The page measures how late a pose is drawn, so the hub's pose comes back with the frame's own stamp."""
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await sync_clock(ws)
    stamp = page_now()
    await send_frame(ws, stamp)
    await asyncio.sleep(0.1)
    (rec,) = FakeRecording.made
    rec.on_pose({"nose": [0.5, 0.25]}, rec.fed[0].capture_ms)
    msg = await next_of(ws, "pose")
    assert msg["pts"] == {"nose": [0.5, 0.25]}
    assert abs(msg["t"] - stamp) < 5.0
    await ws.close()


async def test_the_hubs_pose_brings_its_hint_and_posture_to_the_page(client, hub):
    """The captain: "the camera could also give suggestions about repositioning, directly in the view". While
    the hub's own model reads this view, the hint and the posture of its newest picture come with its pose,
    and the posture goes up the bridge feed beside the joints."""
    bridge, watcher, got = await watched_bridge(hub)
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await ws.send_str(json.dumps({"type": "hello", "codec": "h264", "width": 1920, "height": 1080}))
    await sync_clock(ws)
    await send_frame(ws, page_now())
    await until(lambda: FakeRecording.made and FakeRecording.made[0].fed)
    (rec,) = FakeRecording.made
    look = {"hint": framing.BACK, "posture": {"hinge": 31.0}}
    rec.on_pose({"nose": [0.5, 0.25]}, rec.fed[0].capture_ms, look)
    assert await next_of(ws, "look") == {"type": "look", **look}
    await until(lambda: got)
    assert got[0]["posture"] == {"hinge": 31.0, "back": None}  # no row, so no back reading
    await ws.close()
    await watcher.stop()
    await bridge.close()


# The side camera square to the rower, and turned 45 degrees, where the flat hinge is left out (Recording.look) but the
# back, read from both cameras, still holds.
@pytest.mark.parametrize("posture, hinge", [({"hinge": 31.0}, 31.0), (None, None)], ids=["square", "turned"])
async def test_the_side_poses_posture_carries_the_live_back_reading_up_the_bridge_feed(client, hub, posture, hinge):
    """The captain: "I want that reading and I want that monitoring to render". While a row is filmed the side
    view's posture on the bridge feed carries the back's curve now, and whether it is trusted and warning
    (rowform.hub.backlive), beside the hinge; /api/status shows how the back is read."""
    await hub.on_gate(True)
    bridge, watcher, got = await watched_bridge(hub)
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await ws.send_str(json.dumps({"type": "hello", "codec": "h264", "width": 1920, "height": 1080}))
    await sync_clock(ws)
    await send_frame(ws, page_now())
    await until(lambda: FakeRecording.made and FakeRecording.made[0].fed)
    now = time.time()
    hub.back.clock = lambda: now
    clip = navy_in_3d("navy-demo-stroke")
    for t, pts in clip:  # a stroke's readings, the last of them just now
        hub.back.add(now - clip[-1][0] + t, pts)
    (rec,) = FakeRecording.made
    rec.on_pose({"nose": [0.5, 0.25]}, rec.fed[0].capture_ms, {"hint": None, "posture": posture})
    await until(lambda: got)
    back = got[0]["posture"]["back"]
    assert got[0]["posture"]["hinge"] == hinge and set(back) == {"deg", "trusted", "warn"}
    assert isinstance(back["deg"], float) and back["trusted"] is False and back["warn"] is False
    status = (await (await client.get("/api/status")).json())["back"]
    assert status["rig"] is False and status["running"] is False and status["now"] == back
    await ws.close()
    await watcher.stop()
    await bridge.close()


async def test_a_page_reading_its_own_pose_is_told_what_its_newest_pose_says(tmp_path, front_page_reads_itself):
    """The same for a page whose browser reads its pose: the hub reads the landmarks the page sent and answers
    with the camera's hint. Only the side view has a posture, so neither the page nor the bridge feed gets one here."""
    gate = CaptureGate(grace_s=0.3)
    gate.update(True)
    real = Hub(tmp_path, gate=gate, recording_factory=Recording, rescorer=lambda *a: FakeProc(),
               exporter=lambda *a: FakeProc())
    c = TestClient(TestServer(real.app()))
    await c.start_server()
    await real.start()
    bridge, watcher, got = await watched_bridge(real)
    try:
        ws = await browser_page(c, "front45")
        await send_frame(ws, page_now(), KP[0])
        look = await next_of(ws, "look")
        assert look == {"type": "look", **real.recordings["front45"].look} == {"type": "look", "hint": None}
        await until(lambda: got)
        assert got[0]["pts"] and "posture" not in got[0]
        await ws.close()
    finally:
        await watcher.stop()
        await bridge.close()
        await real.stop()
        await c.close()


async def test_status_shows_who_reads_each_view_and_how_fast(client, hub, front_page_reads_itself):
    ws = await browser_page(client, "front45")
    for i in range(3):
        await send_frame(ws, page_now(), KP[i])
    report = {"type": "posestats", "source": "browser", "delegate": "GPU", "per_second": 29.8, "latency_ms": 9,
              "latency_p95_ms": 11, "infer_ms": 9}
    await ws.send_str(json.dumps(report))
    await asyncio.sleep(0.1)
    front = (await (await client.get("/api/status")).json())["views"]["front45"]
    assert front["pose_source"] == "browser"
    assert front["pose"]["per_second"] == 0.6  # three landmark sets in the last five seconds
    assert front["page_pose"] == {k: v for k, v in report.items() if k != "type"}
    await ws.close()


async def test_the_served_page_names_the_version_the_socket_names(client):
    """A page compares the two and reloads itself when the hub serves a newer page."""
    html = await (await client.get("/camera?view=side")).text()
    ws = await client.ws_connect("/ws?view=side")
    version = (await next_of(ws, "page"))["version"]
    assert f"const PAGE_VERSION = '{version}';" in html
    assert f"new URL('/pose/{webpose.VERSION}/'" in html
    await ws.close()


async def kinds_within(ws, seconds):
    """The kinds of message the hub sends a page in the next few seconds."""
    kinds = []
    try:
        while True:
            kinds.append(json.loads((await ws.receive(timeout=seconds)).data)["type"])
    except asyncio.TimeoutError:
        return kinds


@pytest.fixture
async def page_on_disk(hub, tmp_path, monkeypatch):
    """A hub serving its own copy of the camera page, read every 20 ms; yields the copy and a test client."""
    page = tmp_path / "camera.html"
    page.write_bytes(server.PAGE.read_bytes())
    monkeypatch.setattr(server, "PAGE", page)
    hub.page_watch_s = 0.02
    c = TestClient(TestServer(hub.app()))
    await c.start_server()
    await hub.start()
    yield page, c
    await hub.stop()
    await c.close()


def edit(page):
    page.write_bytes(page.read_bytes().replace(b"</body>", b"<!-- a newer page -->\n</body>"))


async def test_an_edit_to_the_camera_page_tells_each_open_page_its_new_version(hub, page_on_disk):
    """The captain's ask (Dec 22): when the page code changes, every open camera page reloads to it, without
    waiting for the hub to restart."""
    page, c = page_on_disk
    hub.gate = CaptureGate()  # the PM5 is not connected: nobody is rowing
    pages = [await c.ws_connect(f"/ws?view={view}") for view in ("side", "front45")]
    old = [(await next_of(ws, "page"))["version"] for ws in pages]
    old_html = await (await c.get("/camera?view=side")).text()
    edit(page)
    new = [(await next_of(ws, "page"))["version"] for ws in pages]
    new_html = await (await c.get("/camera?view=side")).text()
    assert old[0] == old[1] != new[0] == new[1]
    assert f"const PAGE_VERSION = '{old[0]}';" in old_html
    assert f"const PAGE_VERSION = '{new[0]}';" in new_html  # the reloaded page names the version it was told
    for ws in pages:
        await ws.close()


async def test_a_changed_page_reaches_the_open_pages_mid_row(hub, page_on_disk):
    """The captain's ask (Dec 22): "the times that I'm interested in seeing the new tech are when I'm rowing"."""
    page, c = page_on_disk
    ws = await c.ws_connect("/ws?view=side")
    old = (await next_of(ws, "page"))["version"]
    edit(page)
    assert (await next_of(ws, "page"))["version"] != old
    assert hub.gate.on  # still filming
    await ws.close()


async def test_the_pose_files_come_only_from_the_checked_copy(client, tmp_path, monkeypatch):
    monkeypatch.setenv("ROWFORM_MODEL_DIR", str(tmp_path))
    folder = webpose.cache_dir()
    folder.mkdir(parents=True)
    (folder / "vision_wasm_module_internal.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    resp = await client.get(f"/pose/{webpose.VERSION}/vision_wasm_module_internal.wasm")
    assert resp.status == 200
    assert resp.headers["Content-Type"] == "application/wasm"  # browsers compile a .wasm only under this type
    assert (await client.get("/pose/0.0.1/vision_wasm_module_internal.wasm")).status == 404
    assert (await client.get(f"/pose/{webpose.VERSION}/vision_bundle.mjs")).status == 404  # not fetched yet
    assert (await client.get(f"/pose/{webpose.VERSION}/..%2F..%2Fsecret")).status == 404
# -- live poses up to the bridge's /strokes page ---------------------------------
async def listening_bridge():
    """A bridge-shaped /obs/ws that says the PM5 is connected and keeps every message sent up to it."""
    got = []

    async def feed(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "stats", "connected": True})
        async for msg in ws:
            got.append(json.loads(msg.data))
        return ws

    app = web.Application()
    app.router.add_get("/obs/ws", feed)
    server = TestServer(app)
    await server.start_server()
    return server, got


def navy_pose(frame):
    """One frame of the Navy rowing video's track (1920x1080) as the live model hands it to the hub."""
    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    landmarks = np.column_stack([track.xy[frame], track.vis[frame]])
    return preview_pose(landmarks, (track.height, track.width))


async def until(check, seconds=2.0):
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)


async def watched_bridge(hub):
    """A listening bridge with the hub's feed to it open, as serve() wires them."""
    bridge, got = await listening_bridge()
    watcher = BridgeWatcher(hub.gate, f"ws://127.0.0.1:{bridge.port}/obs/ws", lambda on: None, tick_s=0.05)
    hub.pose_out = watcher.send_latest
    await watcher.start()
    return bridge, watcher, got


async def test_the_hubs_own_pose_goes_to_the_bridge_with_its_picture_size(client, hub):
    """The captain's ask: the pose model itself on the rowing page, which the bridge serves. A pose the
    hub's model read goes up the hub's bridge feed with the picture's size, so the page can keep the
    body's proportions, and still to the camera's own page."""
    bridge, watcher, got = await watched_bridge(hub)
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    await ws.send_str(json.dumps({"type": "hello", "codec": "h264", "width": 1920, "height": 1080}))
    await sync_clock(ws)
    await send_frame(ws, page_now())
    await until(lambda: FakeRecording.made and FakeRecording.made[0].fed)
    (rec,) = FakeRecording.made
    pose = navy_pose(40)
    rec.on_pose(pose, rec.fed[0].capture_ms)
    await until(lambda: got)
    assert got == [{"type": "pose", "view": "side", "w": 1920, "h": 1080, "pts": pose}]
    assert (await next_of(ws, "pose"))["pts"] == pose
    await ws.close()
    await watcher.stop()
    await bridge.close()


async def test_a_black_picture_is_named_on_the_other_page_up_the_bridge_feed_and_in_status(client, hub, monkeypatch):
    """On three rows of Dec 25-27, 2026 the side laptop filmed with its lid shut, which shows nobody its own page,
    and /strokes took the empty figure for an empty room. Once the side camera's hint says its picture is black, the
    other camera's page is told, a page that opens later too, the side pose up the bridge feed says so, and so does
    /api/status, until the picture comes back or the cameras go off."""
    monkeypatch.setattr(server, "POSE_OUT_HZ", 1e6)  # each pose below goes up the bridge feed
    bridge, watcher, got = await watched_bridge(hub)
    side = await client.ws_connect("/ws?view=side")
    await side.receive()
    await side.send_str(json.dumps({"type": "hello", "codec": "h264", "width": 1280, "height": 720}))
    await sync_clock(side)
    front = await client.ws_connect("/ws?view=front45")
    await send_frame(side, page_now())
    await until(lambda: FakeRecording.made and FakeRecording.made[0].fed)
    (rec,) = FakeRecording.made
    shut = {"hint": framing.BLACK, "posture": None}

    async def views_black():
        return {v: s["black"] for v, s in (await (await client.get("/api/status")).json())["views"].items()}

    rec.on_pose(None, rec.fed[0].capture_ms, shut)
    assert (await next_of(front, "pictures"))["black"] == ["side"]
    await until(lambda: got)
    assert got[0] == {"type": "pose", "view": "side", "w": 1280, "h": 720, "pts": None, "picture": "black",
                      "posture": {"hinge": None, "back": None}}
    assert await views_black() == {"side": True, "front45": False}
    later = await client.ws_connect("/ws?view=front45")
    assert (await next_of(later, "pictures"))["black"] == ["side"]
    rec.on_pose(navy_pose(40), rec.fed[0].capture_ms, {"hint": None, "posture": None})  # the lid opened
    assert (await next_of(later, "pictures"))["black"] == []
    await until(lambda: len(got) > 1)
    assert "picture" not in got[-1] and got[-1]["pts"] == navy_pose(40)
    assert await views_black() == {"side": False, "front45": False}
    rec.on_pose(None, rec.fed[0].capture_ms, shut)
    assert (await next_of(later, "pictures"))["black"] == ["side"]
    await hub.on_gate(False)
    assert (await next_of(later, "pictures"))["black"] == []
    for ws in (side, front, later):
        await ws.close()
    await watcher.stop()
    await bridge.close()


async def test_a_pose_the_page_read_itself_goes_to_the_bridge(client, hub, front_page_reads_itself):
    """The same for a page whose own browser reads the pose: the hub sends the bridge the model's
    joints of the landmarks the page sent, as shares of the page's picture, with its size."""
    bridge, watcher, got = await watched_bridge(hub)
    ws = await browser_page(client, "front45")
    await send_frame(ws, page_now(), KP[0])
    await until(lambda: got)
    (msg,) = got
    assert {k: msg[k] for k in ("type", "view", "w", "h")} == {"type": "pose", "view": "front45", "w": 1280, "h": 720}
    lm = KP[0]["lm"]  # 33 landmarks of x, y (shares of the picture), z, visibility
    want = {name: lm[4 * JOINTS[name]:4 * JOINTS[name] + 2] for name in PREVIEW_JOINTS if lm[4 * JOINTS[name] + 3] > 0.3}
    assert msg["pts"].keys() == want.keys()
    for name, (x, y) in want.items():
        assert msg["pts"][name] == pytest.approx([x, y], abs=6e-4)
    await ws.close()
    await watcher.stop()
    await bridge.close()


async def test_a_pose_not_yet_sent_is_replaced_by_the_newer_one():
    """Live means the newest reading: a pose still waiting to go is replaced, never queued behind."""
    bridge, got = await listening_bridge()
    watcher = BridgeWatcher(CaptureGate(), f"ws://127.0.0.1:{bridge.port}/obs/ws", lambda on: None, tick_s=0.05)
    await watcher.start()
    await asyncio.sleep(0.2)  # the feed is open
    older, newer = navy_pose(40), navy_pose(41)
    watcher.send_latest("side", {"type": "pose", "view": "side", "w": 1920, "h": 1080, "pts": older})
    watcher.send_latest("side", {"type": "pose", "view": "side", "w": 1920, "h": 1080, "pts": newer})
    await until(lambda: got)
    await asyncio.sleep(0.1)
    assert [m["pts"] for m in got] == [newer]
    await watcher.stop()
    await bridge.close()


# -- the after-row question about the back ------------------------------------
def kept_moment(sessions_dir):
    """What a re-score leaves after a row with one hand-to-back moment: the moments file and its GIF."""
    from rowform.moments import Moment, MomentsFile

    gif = sessions_dir / "20261222T070500-hub-side.moment-01.gif"
    gif.write_bytes(b"GIF89a")
    MomentsFile("20261222T070500-hub-side.pose.csv", 1_797_951_900.0,
                [Moment(1, 754.2, 757.6, "right", 14.0, 9.5, gif.name)]
                ).write(sessions_dir / "20261222T070500-hub-side.moments.json")


async def test_after_a_row_the_pages_point_to_the_back_check(client, hub, tmp_path):
    # The captain: "after the rowing session is over, it can ask me". The re-score is what finds the
    # moments, so its end tells the open camera pages how many wait.
    ws = await client.ws_connect("/ws?view=side")
    await next_of(ws, "page")
    kept_moment(tmp_path)
    hub.gate.update(False)  # the PM5 is gone; once its grace is over, so is the row, and its re-score may start
    await until(lambda: not hub.rowing())
    await hub._rescore_queue.put(tmp_path / "side.json")
    assert await next_of(ws, "moments") == {"type": "moments", "waiting": 1}
    late = await client.ws_connect("/ws?view=front45")  # a page opened later is told at once
    assert await next_of(late, "moments") == {"type": "moments", "waiting": 1}
    page = await client.get("/back")
    assert page.status == 200 and "Was your back hurting then?" in await page.text()
    await ws.close()
    await late.close()


async def test_the_back_check_lists_each_moment_with_its_gif_and_keeps_the_answer(client, hub, tmp_path):
    kept_moment(tmp_path)
    rows = (await (await client.get("/api/moments")).json())["rows"]
    assert [(r["file"], [m["start"] for m in r["moments"]]) for r in rows] == \
        [("20261222T070500-hub-side.moments.json", [754.2])]
    gif = await client.get("/back/gif/" + rows[0]["moments"][0]["gif"])
    assert gif.status == 200 and await gif.read() == b"GIF89a"

    resp = await client.post("/api/moments/answer", json={"file": rows[0]["file"], "number": 1, "answer": "no"})
    assert resp.status == 200 and (await resp.json())["answer"] == "no"
    rows = (await (await client.get("/api/moments")).json())["rows"]
    assert rows[0]["moments"][0]["answer"] == "no"


async def test_the_back_check_serves_only_the_moments_gifs_and_answers_only_from_its_own_page(client, tmp_path):
    kept_moment(tmp_path)
    (tmp_path / "20261222T070500-hub-side.pose.csv").write_text("t\n")
    assert (await client.get("/back/gif/20261222T070500-hub-side.pose.csv")).status == 404
    assert (await client.get("/back/gif/..%2F20261222T070500-hub-side.moment-01.gif")).status == 404
    answer = {"file": "20261222T070500-hub-side.moments.json", "number": 1, "answer": "yes"}
    assert (await client.post("/api/moments/answer", json=answer,
                              headers={"Origin": "https://evil.example"})).status == 403
    assert (await client.post("/api/moments/answer", json={**answer, "answer": "sometimes"})).status == 400
    rows = (await (await client.get("/api/moments")).json())["rows"]
    assert rows[0]["moments"][0]["answer"] is None


# -- what was said during a row (rowform.voice) ------------------------------


async def test_a_rows_recordings_are_asked_for_while_it_films_and_once_after(tmp_path, monkeypatch):
    """Intent (approved plan): the hub copies a row's recordings every few minutes while it films, since
    Handy's log rolls over, and again when the row ends."""
    monkeypatch.setattr(server, "VOICE_AFTER_S", 0.05)
    FakeRecording.made.clear()
    asked = []

    def copy(row, sessions_dir):
        asked.append(row)
        return FakeProc()

    gate = CaptureGate(grace_s=0.3)
    hub = Hub(tmp_path, gate=gate, recording_factory=FakeRecording, rescorer=lambda *a: FakeProc(),
              exporter=lambda *a: FakeProc(), voice=copy)
    hub.voice_every_s, hub.export_poll_s = 0.1, 0.01
    hub._voice_due = time.monotonic()
    await hub.start()
    try:
        await hub.on_gate(True)
        row = stamp(hub._row_ms)
        await asyncio.sleep(0.35)
        assert len(asked) >= 2 and set(asked) == {row}
        folder = tmp_path / "voice" / row  # what the copy leaves until it has everything
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"files": {}, "complete": False, "asked_at": time.time()}))
        hub.voice_every_s = 100.0  # from here only the row's end can ask again soon
        await asyncio.sleep(0.15)
        asked.clear()
        await hub.on_gate(False)
        await asyncio.sleep(0.09)
        assert asked == [row]
    finally:
        await hub.stop()


def copying_hub(tmp_path, monkeypatch):
    """A hub whose copy of a row's recordings only notes the row it was asked for. VOICE_AFTER_S is cut to 50 ms
    and the in-row copies set 100 s apart, so within a test only a row's end or the hub's start asks."""
    monkeypatch.setattr(server, "VOICE_AFTER_S", 0.05)
    FakeRecording.made.clear()
    asked = []

    def copy(row, sessions_dir):
        asked.append(row)
        return FakeProc()

    hub = Hub(tmp_path, gate=CaptureGate(grace_s=0.3), recording_factory=FakeRecording,
              rescorer=lambda *a: FakeProc(), exporter=lambda *a: FakeProc(), voice=copy)
    hub.voice_every_s, hub.export_poll_s = 100.0, 0.01
    return hub, asked


async def film(hub):
    """The cameras come on and a page's first frame starts the row's recording. Returns the row's stamp."""
    await hub.on_gate(True)
    hub._recording_for(server.Client("side", ws=None), time.time() * 1000.0)
    return stamp(hub._row_ms)


async def test_a_row_shorter_than_the_copy_interval_is_asked_for_once_it_ends(tmp_path, monkeypatch):
    """Intent (the README's Voice section; a bug fixed): every row's recordings are copied about 70 s after it
    ends. A row that ended before its first copy while filming was listed nowhere, so it was never asked for."""
    hub, asked = copying_hub(tmp_path, monkeypatch)
    await hub.start()
    try:
        await asyncio.sleep(0.1)  # past the start's own copy, which finds no row
        row = await film(hub)
        await asyncio.sleep(0.1)
        assert asked == []
        await hub.on_gate(False)
        await asyncio.sleep(0.15)
        assert asked == [row]
    finally:
        await hub.stop()


async def test_a_row_is_asked_for_once_it_ends_though_the_next_row_has_begun(tmp_path, monkeypatch):
    """Intent (the README's Voice section; a bug fixed): the copy about 70 s after a row ends comes though the
    next row begins within those 70 s, whose start used to put it off by a whole copy interval."""
    hub, asked = copying_hub(tmp_path, monkeypatch)
    await hub.start()
    try:
        await asyncio.sleep(0.1)
        first = await film(hub)
        await asyncio.sleep(1.01 - time.time() % 1)  # into the next second: a row's stamp is its start's second
        await hub.on_gate(False)
        second = await film(hub)
        await asyncio.sleep(0.15)
        assert asked == [second, first]  # the row being filmed goes first
    finally:
        await hub.stop()
