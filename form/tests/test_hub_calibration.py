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


async def test_a_page_can_start_a_calibration_and_the_hub_saves_the_rig_both_cameras_saw_the_board_for(idle, idle_hub, tmp_path, monkeypatch):
    monkeypatch.setattr("rowform.hub.server.CALIBRATION_TICK_S", 0.05)
    idle_hub.calibration_s = 600.0  # the test ends the run itself, once both workers hold every picture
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
    for _ in range(600):
        if all(w.frames == 32 for w in idle_hub.calibration.workers.values()):
            break
        await asyncio.sleep(0.05)
    assert all(w.frames == 32 for w in idle_hub.calibration.workers.values())
    idle_hub.calibration.duration_s = 0.0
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


def test_a_worker_that_dies_fails_the_run_instead_of_hanging_it(tmp_path):
    from rowform.hub.calibration import CalibrationRun
    from rowform.hub.protocol import Frame

    run = CalibrationRun(tmp_path, duration_s=0.0)
    for w in run.workers.values():
        w.decoder.decode = lambda *a: (_ for _ in ()).throw(RuntimeError("decoder broke"))
    for view in ("side", "front45"):
        run.feed(view, Frame(JPEG, 1.0, b"x"))
    done = run.finish()
    assert done["state"] == "failed" and "could not be read" in done["message"]


def test_stopping_a_run_whose_queues_are_full_does_not_block(tmp_path):
    from rowform.hub.calibration import QUEUE, CalibrationRun
    from rowform.hub.protocol import Frame

    import threading

    held, entered = threading.Event(), threading.Event()  # a decoder that is behind: it holds its frame while the queue fills

    def stuck(*_):
        entered.set()
        held.wait(5)
        return []

    run = CalibrationRun(tmp_path)
    for w in run.workers.values():
        w.decoder.decode = stuck
        w.feed(Frame(JPEG, 1.0, b"x"))
        assert entered.wait(5)  # the worker holds that frame, so nothing leaves the queue from here
        entered.clear()
        for _ in range(QUEUE + 1):
            w.feed(Frame(JPEG, 1.0, b"x"))
        assert w.inbox.full()
    stopper = threading.Thread(target=run.abort, daemon=True)
    stopper.start()
    stopper.join(1.0)  # a blocking put on a full queue would never return
    stopped_in_time = not stopper.is_alive()
    held.set()
    assert stopped_in_time and run.state == "failed"


def test_a_run_that_is_solving_says_so_and_takes_no_more_pictures(tmp_path, monkeypatch):
    from rowform.hub import calibration as module
    from rowform.hub.protocol import Frame

    run = module.CalibrationRun(tmp_path, duration_s=0.0)
    seen = {}

    def spy(side, front):
        seen["state"] = run.state
        run.feed("side", Frame(JPEG, 1.0, b"x"))
        seen["fed"] = run.workers["side"].inbox.qsize()
        return []

    monkeypatch.setattr(module, "pair_detections", spy)
    run.finish()
    assert seen == {"state": "solving", "fed": 0}


async def test_a_page_from_another_site_cannot_start_a_calibration(idle, idle_hub):
    await open_page(idle, "side"), await open_page(idle, "front45")
    refused = await idle.post("/api/calibration", headers={"Origin": "https://evil.example"})
    assert refused.status == 403 and not idle_hub._calibrating()
    allowed = await idle.post("/api/calibration")  # curl and the hub's own pages send no foreign Origin
    assert allowed.status == 200 and idle_hub._calibrating()


async def test_a_row_started_while_a_calibration_solves_keeps_its_own_room_checks(idle, idle_hub, monkeypatch):
    import threading

    monkeypatch.setattr("rowform.hub.server.CALIBRATION_TICK_S", 0.05)
    release, solving = threading.Event(), threading.Event()

    class Solving:
        state, due, message = "running", True, ""

        def status(self):
            return {"type": "calibration", "state": self.state}

        def finish(self):
            self.state = "solving"
            solving.set()
            release.wait(10)
            self.state = "done"
            return self.status()

    await open_page(idle, "side"), await open_page(idle, "front45")
    idle_hub.calibration = Solving()
    for _ in range(200):
        if solving.is_set():
            break
        await asyncio.sleep(0.05)
    assert idle_hub.calibration.state == "solving"
    idle_hub.gate.update(True)
    await idle_hub.on_gate(True)  # a PM5 connects mid-solve: the run is not aborted
    assert idle_hub.calibration.state == "solving"
    row_checks = idle_hub.view_checks
    row_checks["side"] = {"shift_px": 1.0, "inliers": 100, "moved": False}
    release.set()
    for _ in range(200):
        if idle_hub.calibration.state == "done":
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)  # the loop's tick that follows the solve
    assert idle_hub.view_checks is row_checks and "side" in row_checks


async def test_a_row_is_joined_with_the_rig_it_started_with_not_one_calibrated_after_it(idle_hub, tmp_path):
    from rowform.hub.rowjoin import JoinJob

    make_rig(135.0).save(tmp_path / RIG_FILE)
    idle_hub.gate.update(True)
    await idle_hub.on_gate(True)
    started_with = idle_hub._row_rig
    make_rig(70.0).save(tmp_path / RIG_FILE)  # recalibrated between the row and its join
    idle_hub.recordings = {"side": FakeRecording("side", 0.0, tmp_path)}
    await idle_hub.close_recordings()
    jobs = []
    while not idle_hub._rescore_queue.empty():
        jobs.append(idle_hub._rescore_queue.get_nowait())
    job = next(j for j in jobs if isinstance(j, JoinJob))
    assert job.rig is started_with and job.rig.created == make_rig(135.0).created
    assert np.allclose(job.rig.R, make_rig(135.0).R) and not np.allclose(job.rig.R, make_rig(70.0).R)


async def test_five_room_checks_that_cannot_tell_are_recorded_as_a_check_that_did_not_run(idle, idle_hub, tmp_path):
    room = cv2.imread(str(FIXTURES / "navy-finish.jpg"))
    make_rig(135.0).save(tmp_path / RIG_FILE)
    viewcheck.save_references(tmp_path / viewcheck.REFERENCE_FILE,
                              {v: viewcheck.reference_from(room) for v in ("side", "front45")})
    blank = np.full((720, 1280, 3), 128, np.uint8)  # no features to match: the check cannot tell
    side, _front = await open_page(idle, "side"), await open_page(idle, "front45")
    idle_hub.gate.update(True)
    await idle_hub.on_gate(True)
    for i in range(6):
        await side.send_bytes(pack(JPEG, page_now() + 100.0 * i, jpeg(blank)))
        await asyncio.sleep(0.15)
    for _ in range(50):
        if "side" in idle_hub.view_checks:
            break
        await asyncio.sleep(0.1)
    assert idle_hub.view_checks["side"] == {"shift_px": None, "inliers": 0, "moved": False}
