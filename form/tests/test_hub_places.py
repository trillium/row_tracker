"""Intent (the rower, 2026-12-27): "allow both cameras to load the same link and determine their own viewing angle
because no two machines can physically occupy the same space", with "the Z index in there as well, not just the
radians". Both pages open one link; the hub gives each laptop a place and moves them when what they see says the
side one stands farther round. Real WebSockets; the poses are tririg's rower filmed from typed spots."""

import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FIXTURES
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import JPEG, pack
from rowform.hub.server import Hub
from test_hub_server import FakeProc, FakeRecording, client, hub, next_of, page_now, sync_clock  # noqa: F401
from tririg import FRONT_LEFT, SQUARE, depth_of, film, rower

ROOM = (FIXTURES / "navy-finish.jpg").read_bytes()


async def joined(client, device, last=""):
    """A laptop's page opens the one link: its socket and the place the hub gave it."""
    ws = await client.ws_connect(f"/ws?device={device}&view={last}")
    return ws, (await next_of(ws, "view"))["view"]


async def closed_why(ws):
    while (msg := await ws.receive(timeout=2.0)).type.name == "TEXT":
        pass
    return msg.extra


async def test_two_laptops_on_one_link_get_a_place_each_and_a_third_waits(client, hub):
    x, x_place = await joined(client, "laptop-x")
    y, y_place = await joined(client, "laptop-y")
    assert {x_place, y_place} == {"side", "front45"}
    again, again_place = await joined(client, "laptop-x")  # a second tab on the same laptop
    assert again_place == x_place and await closed_why(x) == "another page took this view"
    third = await client.ws_connect("/ws?device=laptop-z&view=")
    assert await closed_why(third) == "both camera places are taken"
    await y.close()
    await asyncio.sleep(0.1)
    _, z_place = await joined(client, "laptop-z")
    assert z_place == y_place


async def test_after_a_restart_each_laptop_asks_for_the_place_it_last_had(client, hub):
    # A fresh hub knows no laptop; their pages name where they last stood, which a row filmed on must keep.
    _, y_place = await joined(client, "laptop-y", last="front45")
    assert y_place == "front45"
    _, x_place = await joined(client, "laptop-x", last="front45")  # a page that missed being moved
    assert x_place == "side"


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def films(body):
    """The laptop that joins first stands at the rower's front left, the second square at their right."""
    return {"x": film(body, FRONT_LEFT, "side", 2.5), "y": film(body, SQUARE, "front45", 2.5, seed=2)}


class Filmed(FakeRecording):
    """A stream bound to the laptop that filmed it, whatever place it is moved to."""

    cameras: dict = {}
    rowed_s = 60.0

    def __init__(self, view, *args, **kwargs):
        super().__init__(view, *args, **kwargs)
        self.camera = self.cameras[view]

    def tail(self, seconds):
        return self.camera.slice(0, int(np.searchsorted(self.camera.t, self.rowed_s)))


async def moved_from(ws, place, seconds):
    """What a page is told once the hub moves it out of `place`, past messages that repeat that place."""
    async with asyncio.timeout(seconds):
        while True:
            msg = json.loads((await ws.receive()).data)
            if msg["type"] == "view" and msg["view"] != place:
                return msg


@pytest.mark.parametrize("rowed_s", [60.0, 10.0], ids=["by the placing", "by each picture before the placing"])
async def test_the_laptop_that_stands_square_takes_the_side_place_mid_row(tmp_path, films, body, rowed_s):
    FakeRecording.made.clear()
    Filmed.cameras, Filmed.rowed_s = {"side": films["x"], "front45": films["y"]}, rowed_s
    hub = Hub(tmp_path, gate=CaptureGate(grace_s=0.3), recording_factory=Filmed, rescorer=lambda *a: FakeProc(),
              exporter=lambda *a: FakeProc(), camera_url=None, place_try_s=0.05, placer=ThreadPoolExecutor(1))
    client = TestClient(TestServer(hub.app()))
    await client.start_server()
    await hub.start()
    try:
        x, x_place = await joined(client, "x")
        y, y_place = await joined(client, "y")
        assert (x_place, y_place) == ("side", "front45")
        for ws in (x, y):
            await sync_clock(ws)
        hub.gate.update(True)
        await hub.on_gate(True)
        for ws in (x, y):
            await ws.send_bytes(pack(JPEG, page_now(), ROOM))
        told_x, told_y = await moved_from(x, "side", 60.0), await moved_from(y, "front45", 5.0)
        assert (told_x["view"], told_y["view"]) == ("front45", "side")
        assert hub.recordings["side"].camera is films["y"] and hub.recordings["front45"].camera is films["x"]
        await y.send_bytes(pack(JPEG, page_now(), ROOM))  # the square laptop's next picture
        await asyncio.sleep(0.1)
        assert len(hub.recordings["side"].fed) == 2
        status = (await (await client.get("/api/status")).json())["rig"]
        assert status["swaps"] == 1
        if rowed_s < 15:  # too little rowing to place the cameras: nothing is said of where they stand
            assert told_y["angle_rad"] is None and status["cameras"]["side"]["z_m"] is None
            return
        for place, laptop, told in (("side", SQUARE, told_y), ("front45", FRONT_LEFT, told_x)):
            camera = status["cameras"][place]
            assert camera["angle_rad"] == pytest.approx(math.radians(laptop.facing), abs=0.07)
            assert camera["z_m"] == pytest.approx(depth_of(body, laptop), abs=0.05)
            assert (told["angle_rad"], told["z_m"]) == (camera["angle_rad"], camera["z_m"])
    finally:
        await hub.stop()
        await client.close()
