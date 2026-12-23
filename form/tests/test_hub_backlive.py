"""The live back curve (rowform.hub.backlive): which pictures it reads together, where it finds the catches, what
it makes of an instant's points in space, and that it does nothing at all until the cameras have a rig.

The Navy rower's real SpinePose readings stand in for the two cameras' (spinefixtures.navy_in_3d); the reading
process itself is measured against the hub's pose reader in the README (Live back curve)."""

import json
import time
from collections import deque

import numpy as np
import pytest

from conftest import FIXTURES
from rowform import spine
from rowform.backwatch import LEARNING
from rowform.hub.backlive import FRESH_S, PAIR_MS, BackLive, CatchFinder, newest_pair
from rowform.hub.protocol import H264_DELTA, H264_KEY, Frame
from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.hub.body3d import live_body
from rowform.track import JOINT_NAMES, read_csv
from rowfixtures import T0 as T0_NAVY, navy_row
from spinefixtures import navy_in_3d
from test_hub_body3d import filming_hub, last_seconds, stop
from test_hub_server import until
from tririg import body_tracks, make_rig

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
    # so the page draws the back's line over the body, and the back's bend now beside it.
    navy = navy_row()
    side, front, truth = body_tracks(navy, 135.0, noise_px=1.0)
    rig = make_rig(135.0)
    body = live_body(rig, last_seconds(side), last_seconds(front), 0.0)
    moment = truth[np.searchsorted(side.t, body.t - T0_NAVY)]
    joint = {n: moment[JOINT_NAMES.index(n)] for n in spine.POINT_NAMES if n in JOINT_NAMES}
    pelvis = (joint["left_hip"] + joint["right_hip"]) / 2
    neck = (joint["left_shoulder"] + joint["right_shoulder"]) / 2
    # The spine as a straight line from the body's own pelvis to its neck, and on toward the nose.
    chain = [pelvis + (neck - pelvis) * k / 6 for k in range(7)] + [neck + (joint["nose"] - neck) * k / 3 for k in (1, 2)]
    hub, bridge, watcher, got, _ = await filming_hub(tmp_path, navy, rig)
    hub.back = BackLive(tmp_path, body.t * 1000.0, worker=None, clock=lambda: body.t)
    hub.back.add(body.t, {**joint, **dict(zip(spine.SPINE_NAMES, chain))})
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
