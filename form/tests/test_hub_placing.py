"""Intent (the rower, 2026-12-22): "I don't really want to have to deal with calibrating the camera." While a row is
filmed the hub works out where the two laptops stand, tells the pages, and keeps it for the next row, unless a laptop
was moved in between. Real WebSockets and pictures of a real room; the poses are tririg's rower seen from 45 degrees."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FIXTURES
from rowform.hub import server
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import JPEG, pack
from rowform.hub.server import Hub
from rowform.tri import viewcheck
from rowform.tri.calibrate import RIG_FILE, Rig
from test_hub_server import FakeProc, FakeRecording, page_now, sync_clock, until
from tririg import FRONT_LEFT, FRONT_RIGHT, SQUARE, Laptop, film, rower, true_rig

UNREADY = "Working out where the laptops stand: keep rowing, about half a minute."
READY = "Your side view is worked out from both laptops together."


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def tracks(body):
    return {"side": film(body, FRONT_RIGHT, "side", 2.5), "front45": film(body, FRONT_LEFT, "front45", 2.5, seed=2)}


@pytest.fixture(scope="module")
def room():
    return cv2.imread(str(FIXTURES / "navy-finish.jpg"))


def moved(picture, px):
    return cv2.warpAffine(picture, np.float32([[1, 0, px], [0, 1, 0]]), picture.shape[1::-1],
                          borderMode=cv2.BORDER_REFLECT)


@pytest.fixture
async def rowing(tmp_path, tracks):
    """A hub whose cameras have filmed the eight strokes, its bridge told nothing: (client, hub)."""
    class Filmed(FakeRecording):
        rowed_s = 60.0  # how much of the strokes the cameras have filmed so far

        def tail(self, seconds):
            track = tracks[self.view]
            return track.slice(0, int(np.searchsorted(track.t, self.rowed_s)))

    FakeRecording.made.clear()
    hub = Hub(tmp_path, gate=CaptureGate(grace_s=0.3), recording_factory=Filmed, rescorer=lambda *a: FakeProc(),
              exporter=lambda *a: FakeProc(), camera_url="http://127.0.0.1:9/", place_try_s=0.05,
              placer=ThreadPoolExecutor(1))
    client = TestClient(TestServer(hub.app()))
    await client.start_server()
    await hub.start()
    yield client, hub
    await hub.stop()
    await client.close()


async def begin(client, hub, pictures):
    """The PM5 connects and each laptop's page sends its first picture: the two sockets."""
    pages = {}
    for view, picture in pictures.items():
        pages[view] = await client.ws_connect(f"/ws?view={view}")
        await sync_clock(pages[view])
    hub.gate.update(True)
    await hub.on_gate(True)
    await show(pages, pictures)
    return pages


async def show(pages, pictures):
    for view, picture in pictures.items():
        jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        await pages[view].send_bytes(pack(JPEG, page_now(), jpeg))


def rowed(hub, seconds):
    hub._recording_factory.rowed_s = seconds


async def told(ws, seconds):
    """The next thing a page is told within so long of where the laptops stand, past the empty line that shows nothing."""
    async with asyncio.timeout(seconds):
        while True:
            msg = json.loads((await ws.receive()).data)
            if msg["type"] == "rig" and msg["text"]:
                return msg


async def told_ready(ws, seconds):
    """What a page shows once its view is judged again, however often it is told before that it is not."""
    async with asyncio.timeout(seconds):
        while True:
            msg = json.loads((await ws.receive()).data)
            if msg["type"] == "rig" and msg["ready"]:
                return msg["text"]


async def test_rowing_alone_places_the_laptops_and_the_page_says_so(rowing, room, tmp_path):
    client, hub = rowing
    rowed(hub, 12.0)  # too few strokes to tell yet
    pages = await begin(client, hub, {"side": room, "front45": room})
    assert await told(pages["side"], 10.0) == {"type": "rig", "ready": False, "text": UNREADY}
    assert hub.live.rig is None
    rowed(hub, 60.0)
    assert await told(pages["side"], 60.0) == {"type": "rig", "ready": True, "text": READY}
    status = (await (await client.get("/api/status")).json())["rig"]
    assert status["side_deg"] == pytest.approx(-45.0, abs=4.0)
    assert status["front45_deg"] == pytest.approx(-135.0, abs=4.0)
    await show(pages, {"side": room, "front45": room})  # the next picture of each keeps the room this rig belongs to
    await until(lambda: (tmp_path / RIG_FILE).exists())
    assert Rig.load(tmp_path / RIG_FILE).facing_deg("side") == pytest.approx(status["side_deg"], abs=0.1)
    assert set(viewcheck.load_references(tmp_path / viewcheck.REFERENCE_FILE)) == {"side", "front45"}


@pytest.mark.parametrize("side, front, move", [
    (FRONT_RIGHT, Laptop(-65.0), "move one of them farther round"),
    (SQUARE, Laptop(180.0), "move one of them a foot or two to the side"),  # its own picture is judged all the same
], ids=["same side", "face to face"])
async def test_a_page_says_what_to_move_where_the_two_views_cannot_be_read_together(
        rowing, tracks, body, room, monkeypatch, side, front, move):
    # The rower, 2026-12-24: the laptops may stand wherever they want, so a pair of spots that cannot work must say so.
    monkeypatch.setitem(tracks, "side", film(body, side, "side", 2.5))
    monkeypatch.setitem(tracks, "front45", film(body, front, "front45", 2.5, seed=2))
    client, hub = rowing
    pages = await begin(client, hub, {"side": room, "front45": room})
    async with asyncio.timeout(40.0):
        while (said := await told(pages["side"], 40.0))["text"] == UNREADY:
            pass
    assert said["ready"] is False and move in said["text"]
    # One is moved to where they work: the page takes it back.
    monkeypatch.setitem(tracks, "front45", film(body, FRONT_LEFT, "front45", 2.5, seed=2))
    assert await told_ready(pages["side"], 40.0) == (READY if side is FRONT_RIGHT else "")


@pytest.mark.parametrize("front_moved_px, used", [(0, True), (30, False)])
async def test_the_last_rows_placing_is_used_from_the_first_stroke_only_if_neither_laptop_was_moved(
        rowing, body, room, tmp_path, front_moved_px, used):
    client, hub = rowing
    rowed(hub, 0.0)  # nothing yet from this row: only what the last one left
    last = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    last.save(tmp_path / RIG_FILE)
    viewcheck.save_references(tmp_path / viewcheck.REFERENCE_FILE,
                              {v: viewcheck.reference_from(room) for v in ("side", "front45")})
    await begin(client, hub, {"side": room, "front45": moved(room, front_moved_px)})
    await until(lambda: len(hub.view_checks) == 2, 10.0)
    assert hub.view_checks["side"]["moved"] is False
    assert hub.view_checks["front45"]["moved"] is (front_moved_px > 0)
    await asyncio.sleep(0.1)
    assert (hub.live.rig is not None) is used


async def test_pictures_that_cannot_tell_whether_a_laptop_moved_do_not_bring_back_the_last_placing(
        rowing, body, room, tmp_path):
    client, hub = rowing
    rowed(hub, 0.0)  # nothing yet from this row: only what the last one left
    true_rig(body, FRONT_RIGHT, FRONT_LEFT).save(tmp_path / RIG_FILE)
    viewcheck.save_references(tmp_path / viewcheck.REFERENCE_FILE,
                              {v: viewcheck.reference_from(room) for v in ("side", "front45")})
    dark = np.full_like(room, 20)
    pages = await begin(client, hub, {"side": dark, "front45": dark})
    for _ in range(5):
        await asyncio.sleep(0.1)
        await show(pages, {"front45": dark})
    await until(lambda: "front45" in hub.view_checks, 10.0)
    await show(pages, {"side": room})  # the other laptop is seen not to have moved
    await until(lambda: "side" in hub.view_checks, 10.0)
    assert hub.view_checks["front45"]["shift_px"] is None and hub.view_checks["side"]["moved"] is False
    assert hub.live.rig is None


async def test_the_row_is_joined_starting_from_where_its_live_verdicts_had_the_laptops(rowing, body, room, monkeypatch):
    client, hub = rowing
    rowed(hub, 0.0)
    joins = []
    monkeypatch.setattr(server, "run_join", joins.append)
    await begin(client, hub, {"side": room, "front45": room})
    await until(lambda: len(FakeRecording.made) == 2)
    found = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    hub.live.use(found, placed=True)
    hub.gate.update(False)  # the PM5 is gone
    await until(lambda: not hub.gate.on)  # its grace is over: the row is over, as the bridge watcher then says
    await hub.on_gate(False)
    await until(lambda: joins)
    assert joins[0].rig is found
