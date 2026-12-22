"""Intent (ROT-27, captain's 3D answer): the captain holds the printed board for about 30 seconds, from an on-page
prompt on the camera pages, once and again after a laptop moves; the hub then writes the rig and, on each row, notices
a camera that has moved. Real WebSockets and JPEG pictures of the real board page and of a real Navy video frame."""

import asyncio
import json
import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FIXTURES
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import JPEG, pack
from rowform.hub.server import Hub
from rowform.tri import viewcheck
from rowform.tri.calibrate import RIG_FILE, Rig
from test_hub_server import FakeProc, FakeRecording, next_of, page_now, sync_clock
from tririg import BOARD_CENTRE, make_rig, board_views


def jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


@pytest.fixture
def idle_hub(tmp_path):
    FakeRecording.made.clear()
    return Hub(tmp_path, gate=CaptureGate(grace_s=0.3), recording_factory=FakeRecording,
               rescorer=lambda *a: FakeProc(), calibration_s=2.0)


@pytest.fixture
async def idle(idle_hub):
    c = TestClient(TestServer(idle_hub.app()))
    await c.start_server()
    await idle_hub.start()
    yield c
    await idle_hub.stop()
    await c.close()


async def open_page(client, view):
    ws = await client.ws_connect(f"/ws?view={view}")
    await sync_clock(ws)
    return ws


async def test_a_page_can_start_a_calibration_and_the_hub_saves_the_rig_both_cameras_saw_the_board_for(idle, idle_hub, tmp_path):
    side, front = await open_page(idle, "side"), await open_page(idle, "front45")
    await side.send_str(json.dumps({"type": "calibrate"}))
    for ws in (side, front):
        assert (await next_of(ws, "capture"))["on"] is True
        assert (await next_of(ws, "calibration"))["state"] == "running"
    stamp = page_now()
    for i, (a, b) in enumerate(board_views(70.0, 16)):
        for repeat in (0, 1):  # a board held still for a moment: the same picture twice, 120 ms apart
            for ws, img in ((side, a), (front, b)):
                await ws.send_bytes(pack(JPEG, stamp + 240.0 * i + 120.0 * repeat, jpeg(img)))
    done = None
    while done is None:
        msg = await next_of(side, "calibration")
        if msg["state"] in ("done", "failed"):
            done = msg
    assert done["state"] == "done", done["message"]
    assert done["shared"] >= 6
    rig = Rig.load(tmp_path / RIG_FILE)
    truth = make_rig(70.0, BOARD_CENTRE)
    assert rig.baseline_m == pytest.approx(truth.baseline_m, rel=0.05)
    assert (await next_of(front, "capture"))["on"] is False  # the cameras go off again: no row is on
    assert idle_hub.calibration.state == "done"


async def test_a_calibration_that_saw_no_board_says_what_to_change_and_saves_no_rig(idle, tmp_path):
    side, front = await open_page(idle, "side"), await open_page(idle, "front45")
    await side.send_str(json.dumps({"type": "calibrate"}))
    blank = np.full((720, 1280, 3), 200, np.uint8)
    for i in range(10):
        for ws in (side, front):
            await ws.send_bytes(pack(JPEG, page_now() + 120.0 * i, jpeg(blank)))
    while True:
        msg = await next_of(front, "calibration")
        if msg["state"] in ("done", "failed"):
            break
    assert msg["state"] == "failed" and "saw the board 0 times" in msg["message"]
    assert not (tmp_path / RIG_FILE).exists()


async def test_calibration_is_refused_while_the_pm5_is_connected(idle, idle_hub):
    side, _front = await open_page(idle, "side"), await open_page(idle, "front45")
    idle_hub.gate.update(True)
    await side.send_str(json.dumps({"type": "calibrate"}))
    refused = await next_of(side, "calibration")
    assert refused["state"] == "refused" and "row is being filmed" in refused["message"]
    assert not idle_hub._calibrating()


async def test_calibration_is_refused_until_both_camera_pages_are_open(idle, idle_hub):
    side = await open_page(idle, "side")
    await side.send_str(json.dumps({"type": "calibrate"}))
    refused = await next_of(side, "calibration")
    assert refused["state"] == "refused" and "front45" in refused["message"]


async def test_the_pm5_connecting_mid_calibration_hands_the_cameras_back_to_the_row(idle, idle_hub):
    side, front = await open_page(idle, "side"), await open_page(idle, "front45")
    await side.send_str(json.dumps({"type": "calibrate"}))
    await next_of(front, "calibration")
    idle_hub.gate.update(True)
    await idle_hub.on_gate(True)
    stopped = await next_of(front, "calibration")
    assert stopped["state"] == "failed" and "PM5 connected" in stopped["message"]
    assert (await next_of(front, "capture"))["on"] is True


async def test_a_camera_moved_since_calibration_is_noticed_on_the_first_picture_of_a_row(idle, idle_hub, tmp_path):
    room = cv2.imread(str(FIXTURES / "navy-finish.jpg"))
    make_rig(135.0).save(tmp_path / RIG_FILE)
    viewcheck.save_references(tmp_path / viewcheck.REFERENCE_FILE,
                              {v: viewcheck.reference_from(room) for v in ("side", "front45")})
    moved = cv2.warpAffine(room, np.float32([[1, 0, 24], [0, 1, 18]]), (room.shape[1], room.shape[0]),
                           borderMode=cv2.BORDER_REFLECT)
    side, front = await open_page(idle, "side"), await open_page(idle, "front45")
    idle_hub.gate.update(True)
    await idle_hub.on_gate(True)
    await side.send_bytes(pack(JPEG, page_now(), jpeg(room)))
    await front.send_bytes(pack(JPEG, page_now(), jpeg(moved)))
    for _ in range(50):
        if len(idle_hub.view_checks) == 2:
            break
        await asyncio.sleep(0.1)
    assert idle_hub.view_checks["side"]["moved"] is False
    assert idle_hub.view_checks["front45"]["moved"] is True
    assert idle_hub.view_checks["front45"]["shift_px"] == pytest.approx(30.0, abs=1.5)  # typed: hypotenuse of 24 and 18
    status = await (await idle.get("/api/status")).json()
    assert status["rig"]["recalibrate_due"] is True and "front-left camera" in status["rig"]["note"]
    assert idle_hub.live.view_shift["front45"]["moved"] is True
    told = await next_of(front, "rig")
    while not told["recalibrate"]:  # the side camera's check, which found nothing, was announced first
        told = await next_of(front, "rig")
    assert "front-left camera" in told["text"]


async def test_a_hub_with_no_rig_tells_its_pages_it_is_not_calibrated(idle):
    ws = await idle.ws_connect("/ws?view=side")
    rig = await next_of(ws, "rig")
    assert rig["created"] is None and "Not calibrated" in rig["text"] and rig["recalibrate"] is False
