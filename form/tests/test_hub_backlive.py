"""The live back curve (rowform.hub.backlive): which pictures it reads together, where it finds the catches, what
it makes of an instant's points in space, and that it does nothing at all until the cameras have a rig.

The Navy rower's real SpinePose readings stand in for the two cameras' (spinefixtures.navy_in_3d); the reading
process itself is measured against the hub's pose reader in the README (Live back curve)."""

import json
import multiprocessing as mp
import time
from collections import deque
from functools import partial

import numpy as np
import pytest

from conftest import FIXTURES
from rowform import spine
from rowform.backwatch import LEARNING
from rowform.hub import server
from rowform.hub.backlive import FRESH_S, PAIR_MS, BackLive, CatchFinder, newest_pair, points_3d
from rowform.hub.body3d import live_body
from rowform.hub.protocol import H264_DELTA, H264_KEY, Frame
from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.track import JOINT_NAMES, read_csv
from spinefixtures import bends, navy_in_3d, navy_on_the_rail
from test_hub_body3d import filming_hub, last_seconds, stop
from test_hub_resume import a_hub, frames_from, joins  # noqa: F401 (joins is a fixture)
from test_hub_server import until
from tririg import FRONT_LEFT, FRONT_RIGHT, H, SQUARE, W, film, middle_of, rower, true_rig

T0 = 1_766_000_000.0  # the hub's clock, epoch seconds, where the clip starts


def test_the_newest_side_picture_is_read_with_the_45_degree_picture_of_the_same_instant():
    # Two free-running 30 fps cameras: the 45-degree one's clock runs 40 ms ahead and its pictures fall 12 ms
    # after the side camera's. Its third picture (1118.6 - 40 = 1078.6) pairs the side's third (1066.6); the
    # side's newest (1099.9) has no 45-degree picture within half a frame yet.
    side = deque((1000 + 33.3 * i, f"side {i}") for i in range(4))
    front = deque((1052 + 33.3 * i, f"front {i}") for i in range(3))
    (ts, s), (tf, f) = newest_pair(side, front, 40.0, after_ms=0.0)
    assert (s, f) == ("side 2", "front 2") and abs(tf - 40.0 - ts) <= PAIR_MS
    assert newest_pair(side, front, 40.0, after_ms=ts) is None  # read already, and the newer one has no partner


def test_the_catches_are_where_the_strokes_are_from_readings_ten_times_a_second():
    # The Navy instructor's two lunging strokes as points in space at the live reader's pace; where the strokes
    # are is rowform.strokes' reading of the side track's own handle.
    k = compute(read_csv(FIXTURES / "navy-lunge.pose.csv"))
    strokes = segment(k.handle_cm)
    moments = [k.t[s.catch] for s in strokes] + [k.t[strokes[-1].next_catch]]
    finder = CatchFinder()
    found = [c for t, pts in navy_in_3d("navy-lunge") for c in finder.add(t, pts, None)]
    assert len(strokes) == 2
    for s in strokes:
        assert any(abs(t - k.t[s.catch]) <= 0.15 for t, _ in found)
    assert all(min(abs(t - m) for m in moments) <= 0.15 for t, _ in found)  # and none elsewhere


def test_an_instants_points_in_space_give_the_back_now_the_spine_and_the_rows_record(tmp_path):
    # The captain: "measure my back curve live while I row ... and draw the back's curve on the combined 3D
    # figure". The Navy demonstration stroke, as two cameras through a rig would give its points.
    back = BackLive(tmp_path, T0 * 1000.0, worker=None)
    clip = navy_in_3d("navy-demo-stroke")
    for t, pts in clip:
        back.add(T0 + t, pts)
    last_t = T0 + clip[-1][0]
    back.clock = lambda: last_t
    now = back.now()
    assert isinstance(now["deg"], float) and now["trusted"] is False and now["warn"] is False
    back.clock = lambda: last_t + 2 * FRESH_S
    assert back.now() is None  # no fresh reading is no reading
    drawn = back.spine_at(last_t)
    assert drawn.shape == (9, 3)
    assert np.allclose(drawn, [clip[-1][1][n] for n in spine.SPINE_NAMES])
    assert back.spine_at(last_t + 1.0) is None
    lines = [json.loads(line) for line in back.path.read_text().splitlines()]
    reads = [r for r in lines if r["type"] == "read"]
    assert len(reads) == len(clip) and set(reads[0]["pts"]) <= set(spine.POINT_NAMES)
    k = compute(read_csv(FIXTURES / "navy-demo-stroke.pose.csv"))
    catches = [r for r in lines if r["type"] == "catch"]
    assert catches and all(c["state"] == LEARNING for c in catches)
    assert any(abs(c["t"] - T0 - k.t[s.catch]) <= 0.15 for c in catches for s in segment(k.handle_cm))
    back.finish()


def waiting_reader(inq, outq) -> None:
    """Stands in for the reading process: takes pictures until it is stopped, and reads none."""
    while inq.get()[0] != "stop":
        pass


async def test_a_hub_restarted_mid_row_reads_the_back_on_into_the_rows_record(tmp_path, joins, monkeypatch):
    # The rower's ask behind a restart mid-row (README, Restarting mid-row): a new version goes live while they row
    # without splitting the row. The first hub's reading process stops with it, and the next hub reads the back on
    # into the same record. The Navy demonstration stroke's points stand in for both hubs' readings.
    monkeypatch.setattr(server, "BackLive", partial(BackLive, worker=waiting_reader))
    clip = navy_in_3d("navy-demo-stroke")
    half = len(clip) // 2
    hub = a_hub(tmp_path)
    await hub.start()
    hub.gate.update(True)
    await hub.on_gate(True)
    start_ms = time.time() * 1000.0
    for view in ("side", "front45"):
        rec = hub._recording_for(server.Client(view, ws=None), start_ms)
        for picture in frames_from(start_ms):
            rec.feed(picture, live=False)
    readers_before = set(mp.active_children())
    hub.back.set_geometry("a rig", None)
    hub.back.feed("side", frame(H264_KEY))
    (reader,) = set(mp.active_children()) - readers_before
    for t, pts in clip[:half]:
        hub.back.add(T0 + t, pts)
    record = hub.back.path
    await hub.stop()
    assert not reader.is_alive()

    hub = a_hub(tmp_path)
    await hub.start()
    assert hub.back is not None and hub.back.path == record
    for t, pts in clip[half:]:
        hub.back.add(T0 + t, pts)
    hub.gate.update(False)
    hub.gate.resume(61.0)  # the PM5 has been gone past the grace
    await hub.on_gate(False)
    reads = [r for r in map(json.loads, record.read_text().splitlines()) if r["type"] == "read"]
    assert [r["t"] for r in reads] == [round(T0 + t, 3) for t, _ in clip]
    await hub.stop()


def frame(kind: int) -> Frame:
    return Frame(kind=kind, capture_ms=T0 * 1000.0, payload=b"\x00\x00\x00\x01")


@pytest.mark.parametrize("rig", [None, "a rig"])
def test_no_reading_process_starts_without_a_rig_or_before_a_keyframe(tmp_path, rig):
    # The brief: "Whatever it does live must not slow the camera hub's existing pose reading". Until the row's
    # rig places the cameras there is no 3D, so the hub decodes nothing more and starts no model.
    back = BackLive(tmp_path, T0 * 1000.0)
    back.set_geometry(rig, None)
    back.feed("side", frame(H264_DELTA))  # a picture the decoder cannot start on
    assert not back.running
    if rig is None:
        back.feed("side", frame(H264_KEY))
        assert not back.running and back.status()["rig"] is False
    back.finish()


async def test_the_3d_body_carries_the_spine_of_its_own_moment_and_the_back_now(tmp_path):
    # The captain: "I want that monitoring to render in the 3D render thing". The body the hub sends up its bridge
    # feed (rowform.hub.body3d) carries the back reading of the same moment as nine points in the body's own axes,
    # so the page draws the back's line over the body, and the back's bend now beside it. The body and both
    # laptops are tririg's, filmed as test_hub_body3d's hub films them.
    body = rower()
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    side = film(body, FRONT_RIGHT, "side", noise_px=1.0)
    drawn = live_body(rig, last_seconds(side), last_seconds(film(body, FRONT_LEFT, "front45", noise_px=1.0, seed=2)),
                      0.0)
    moment = body[int(np.searchsorted(side.t, drawn.t - float(side.meta["t0"])))]
    R, C = FRONT_RIGHT.pose(middle_of(body))  # the back reading's points are in the side camera's frame
    joint = {n: (moment[JOINT_NAMES.index(n)] - C) @ R.T for n in spine.POINT_NAMES
             if n in JOINT_NAMES and np.isfinite(moment[JOINT_NAMES.index(n)]).all()}
    pelvis = (joint["left_hip"] + joint["right_hip"]) / 2
    neck = (joint["left_shoulder"] + joint["right_shoulder"]) / 2
    # The spine as a straight line from the body's own pelvis to its neck, and on above it to the top of the neck.
    chain = [pelvis + (neck - pelvis) * k / 6 for k in range(len(spine.SPINE_NAMES))]
    reading = {**joint, **dict(zip(spine.SPINE_NAMES, chain))}
    hub, bridge, watcher, got, _ = await filming_hub(tmp_path, body, rig)
    # The body is drawn a few tenths of a second late: the back has been read since, 0.3 s on and 20 cm away.
    hub.back = BackLive(tmp_path, drawn.t * 1000.0, worker=None, clock=lambda: drawn.t + 0.3)
    hub.back.add(drawn.t, reading)
    hub.back.add(drawn.t + 0.3, {n: p + [0.0, 0.2, 0.0] for n, p in reading.items()})
    await until(lambda: any("spine" in m for m in got if m["type"] == "body3d"))
    msg = next(m for m in got if m["type"] == "body3d" and "spine" in m)
    pts = msg["pts"]
    assert len(msg["spine"]) == len(spine.SPINE_NAMES)
    hips = (np.asarray(pts["left_hip"]) + np.asarray(pts["right_hip"])) / 2
    shoulders = (np.asarray(pts["left_shoulder"]) + np.asarray(pts["right_shoulder"])) / 2
    assert np.linalg.norm(np.asarray(msg["spine"][0]) - hips) < 0.03  # metres: on the drawn body, not beside it
    assert np.linalg.norm(np.asarray(msg["spine"][6]) - shoulders) < 0.03
    assert msg["back"] == hub.back.now() and set(msg["back"]) == {"deg", "trusted", "warn"}
    await stop(hub, bridge, watcher)


def filmed(points: np.ndarray, laptop, noise_px: float, seed: int) -> np.ndarray:
    """(N, P, 2) pixels: where the laptop's camera sees each point, as tririg's laptops film a rower."""
    R, C = laptop.pose(middle_of(points))
    p = (points - C) @ R.T
    xy = p[..., :2] / p[..., 2:] * laptop.K[0, 0] + [W / 2, H / 2]
    return xy + np.random.default_rng(seed).normal(0, noise_px, xy.shape)


@pytest.mark.parametrize("side_camera", [SQUARE, FRONT_RIGHT], ids=["square-and-front-left", "both-at-45-degrees"])
def test_two_angled_cameras_read_the_back_a_square_side_camera_reads(side_camera):
    # The brief: "Both cameras may move to 45 degrees (row_tracker-66), and the current method needs a square side
    # view." The Navy demonstration stroke's real SpinePose points stand in space as the rower's side plane; two of
    # tririg's laptops film them, the rig's triangulation lays them back into 3D, and each picture's bend must be
    # the one the square side picture itself reads (spinefixtures.bends).
    clip = navy_on_the_rail("navy-demo-stroke")
    _, square = bends("navy-spinepose.json", "navy-demo-stroke")
    points = np.array([[pts.get(n, np.full(3, np.nan)) for n in spine.POINT_NAMES] for _, pts in clip])
    rig = true_rig(points, side_camera, FRONT_LEFT)
    side_xy, front_xy = filmed(points, side_camera, 0.5, 1), filmed(points, FRONT_LEFT, 0.5, 2)
    sure = np.full(len(spine.POINT_NAMES), 0.9)
    got = np.array([np.nan if (b := spine.back_bend_3d(points_3d(rig, s, sure, f, sure))) is None else b
                    for s, f in zip(side_xy, front_xy)])
    read = np.isfinite(square)
    assert read.mean() > 0.9 and np.array_equal(np.isfinite(got), read)
    assert np.median(np.abs(got[read] - square[read])) < 1.0  # degrees
    assert np.max(np.abs(got[read] - square[read])) < 3.0
