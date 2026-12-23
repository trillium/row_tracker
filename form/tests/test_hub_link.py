"""A camera page that talks to the hub over plain requests: what it sends is filmed as if over a WebSocket, and it
hears what a WebSocket page hears."""

import asyncio
import json
import struct
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer
from test_hub_server import FakeProc, FakeRecording

from rowform.hub import link as links
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import H264_KEY, pack
from rowform.hub.server import Hub

AHEAD_MS = 500.0  # the page's clock runs this far ahead of the hub's


@pytest.fixture
async def rowing(tmp_path):
    FakeRecording.made.clear()
    gate = CaptureGate(grace_s=0.3)
    gate.update(True)
    hub = Hub(tmp_path, gate=gate, recording_factory=FakeRecording, rescorer=lambda *a: FakeProc(), exporter=lambda *a: FakeProc())
    client = TestClient(TestServer(hub.app()))
    await client.start_server()
    await hub.start()
    yield hub, client
    await hub.stop()
    await client.close()


def body(*messages):
    data = [m if isinstance(m, bytes) else json.dumps(m).encode() for m in messages]
    return b"".join(struct.pack("<BI", isinstance(m, bytes), len(d)) + d for m, d in zip(messages, data))


async def post(client, page, *messages, view="side", attempt=1, opening=False, **kwargs):
    where = f"/link?view={view}&page={page}&attempt={attempt}{'&open=1' if opening else ''}"
    r = await client.post(where, data=body(*messages), **kwargs)
    if r.status != 200:
        return r.status
    answer = await r.json()
    return [json.loads(m) for m in answer["messages"]], answer["closed"]


def page_now():
    return time.time() * 1000.0 + AHEAD_MS


async def opened(client, key, view="side"):
    """A page on a link with its clock synced; returns what it heard on opening."""
    heard, _ = await post(client, key, view=view, opening=True)
    for _ in range(6):
        (pong,), _ = await post(client, key, {"type": "ping", "c0": page_now()}, view=view)
        await post(client, key, {"type": "sample", "c0": pong["c0"], "s": pong["s"], "c1": page_now()}, view=view)
    return heard


async def test_frames_posted_together_are_each_filmed_at_their_own_time(rowing):
    hub, client = rowing
    heard = await opened(client, "a")
    assert {"type": "capture", "on": True} in heard and any(m["type"] == "page" for m in heard)
    filmed = [page_now() + i * 33.0 for i in range(3)]
    await post(client, "a", *(pack(H264_KEY, t, b"\x00\x00\x00\x01x") for t in filmed))
    (rec,) = FakeRecording.made
    assert [f.capture_ms for f in rec.fed] == pytest.approx([t - AHEAD_MS for t in filmed], abs=5)
    status = (await (await client.get("/api/status")).json())["views"]
    assert (status["side"]["link"], status["front45"]["link"]) == ("requests", None)


async def test_the_page_hears_the_row_end_on_its_next_post(rowing):
    hub, client = rowing
    await opened(client, "a")
    await hub.on_gate(False)
    heard, closed = await post(client, "a")
    assert {"type": "capture", "on": False} in heard and closed is None


async def test_another_page_taking_the_view_closes_the_link_and_says_why(rowing):
    hub, client = rowing
    await opened(client, "a")
    ws = await client.ws_connect("/ws?view=side")
    await ws.receive()
    assert (await post(client, "a"))[1] == "another page took this view"
    assert await post(client, "a") == 410
    assert (await (await client.get("/api/status")).json())["views"]["side"]["link"] == "websocket"
    await ws.close()


async def test_a_restarted_hub_tells_the_page_to_open_a_new_link(rowing):
    hub, client = rowing
    assert await post(client, "from-before-the-restart", {"type": "ping", "c0": page_now()}) == 410


async def test_a_page_that_stops_posting_gives_up_its_view(rowing, monkeypatch):
    hub, client = rowing
    await opened(client, "a")
    monkeypatch.setattr(links, "SILENT_S", 0.2)
    await asyncio.sleep(1.5)
    assert hub.clients == {}


async def test_a_page_from_another_site_cannot_post(rowing):
    hub, client = rowing
    assert await post(client, "a", opening=True, headers={"Origin": "https://elsewhere.example"}) == 403
    assert hub.clients == {}


@pytest.mark.parametrize("cut", [3, 9])
async def test_a_post_cut_short_keeps_the_link(rowing, cut):
    hub, client = rowing
    await opened(client, "a")
    r = await client.post("/link?view=side&page=a&attempt=1", data=body({"type": "ping", "c0": page_now()})[:cut])
    assert r.status == 200
    assert (await post(client, "a", {"type": "ping", "c0": page_now()}))[0][0]["type"] == "pong"


async def test_an_attempt_the_page_gave_up_on_cannot_take_the_view_back(rowing):
    """A busy hub can handle a page's abandoned WebSocket after the link that took its place. Told that another page
    took its view, the page would stop for good."""
    hub, client = rowing
    await post(client, "a", attempt=2, opening=True)
    late = await client.ws_connect("/ws?view=side&page=a&attempt=1")
    assert (await late.receive()).type.name in ("CLOSE", "CLOSING", "CLOSED")
    assert (await post(client, "a", {"type": "ping", "c0": page_now()}, attempt=2))[1] is None
    assert (await (await client.get("/api/status")).json())["views"]["side"]["link"] == "requests"


async def test_a_pages_newer_attempt_replaces_its_older_one_without_calling_it_another_page(rowing):
    hub, client = rowing
    old = await client.ws_connect("/ws?view=side&page=a&attempt=1")
    await post(client, "a", attempt=2, opening=True)
    while (msg := await old.receive()).type.name == "TEXT":
        pass
    assert msg.type.name == "CLOSE" and "another page" not in (msg.extra or "")
    assert (await post(client, "a", attempt=2))[1] is None


async def test_held_frames_wait_for_the_best_of_the_opening_pings(rowing):
    """The first pings to reach a hub that is still starting are answered late; frames released on them would be
    stamped hundreds of ms off."""
    hub, client = rowing
    await post(client, "a", opening=True)
    heard = []
    for late in (640.0, 420.0, 200.0, 60.0, 10.0, 10.0):  # ms the hub took to read each ping
        c0 = page_now()
        answer, _ = await post(client, "a", {"type": "sample", "c0": c0, "s": c0 - AHEAD_MS + late, "c1": c0 + late + 5.0})
        heard.append([m["type"] for m in answer])
        released_ms = hub.clients["side"].clock.offset_ms
    assert heard == [[], [], [], [], [], ["clock"]]
    assert released_ms == pytest.approx(-AHEAD_MS, abs=5)
