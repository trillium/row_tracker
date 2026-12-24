"""Intent (ROT-26): send live verdicts to the bridge's PUT on the tailnet address (never 127.0.0.1:8765, the
voice server on m1studio1), one per matched stroke per view, within the bridge's field limits, and never let a
failed PUT stop the hub; the bridge's stroke messages reach the join and are kept beside the row's tracks.
Intent (ROT-130): the live rhythm verdict is the one the PM5's own drive and recovery times give wherever a stroke
has them, and the camera's elsewhere. Intent (ROT-132): live, rhythm does not judge a stroke the rower rested after."""

import asyncio
import json
import re

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from rowfixtures import catches_of, counted_catches, navy_row, pm5_messages, second_camera, symmetric_front
from rowform.hub import CAMERA_URL, server
from rowform.hub.gate import BridgeWatcher, CaptureGate
from rowform.hub.server import Hub
from rowform.join.live import LiveJoin, flags_for
from rowform.join.pm5 import REST_GAP_S
from rowform.rules import Check, RuleResult, Thresholds
from rowform.track import JOINT_NAMES, PoseTrack

# The bridge's own limits (pm5_camera.py in pm5-ha-bridge: VIEWS, MAX_FLAGS, MAX_TITLE, MAX_NOTE, FLAG_ID);
# a verdict outside them is refused with 400, so a stand-in for the bridge applies the same ones.
BRIDGE_VIEWS = ("side", "front45")
FLAG_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")


def bridge_accepts(body: dict) -> bool:
    flags = body.get("flags")
    return (body.get("view") in BRIDGE_VIEWS and isinstance(body.get("stroke"), int) and body["stroke"] >= 0
            and (body.get("session") is None or isinstance(body["session"], int))
            and isinstance(flags, list) and len(flags) <= 6
            and all(FLAG_ID.match(f["id"]) and 1 <= len(f["title"]) <= 24 and 1 <= len(f["note"]) <= 50
                    for f in flags))


def until(track: PoseTrack, now: float, window: float = 25.0) -> PoseTrack:
    keep = (track.t <= now) & (track.t > now - window)
    return PoseTrack(track.t[keep], track.xy[keep], track.vis[keep], track.world[keep], track.width, track.height,
                     track.meta)


def row():
    side = navy_row()
    front = second_camera(symmetric_front(side), 0.123)
    return side, front, pm5_messages(counted_catches(side), 0.45)


def test_the_bridges_flag_limits_hold_for_a_long_failure():
    long_check = Check("an extraordinarily long measurement name here", 12.34, "between 20 and 30 degrees", False)
    failing = [RuleResult(1, f"rule_{i}", "A rule with a rather long title indeed", "fail", [long_check])
               for i in range(9)]
    flags = flags_for(failing + [RuleResult(2, "fine", "Fine", "pass", [])])
    assert len(flags) == 6
    assert all(bridge_accepts({"view": "side", "stroke": 1, "session": None, "flags": [f]}) for f in flags)
    assert flags[0]["id"] == "rule-0"
    assert flags[0]["note"].endswith("…") and len(flags[0]["note"]) == 50


def test_each_stroke_gets_one_verdict_per_view_once_it_can_be_paired_with_its_pm5_stroke():
    side, front, messages = row()
    live, sent, pending = LiveJoin(), [], list(messages)
    t0 = float(side.meta["t0"])
    for now in np.arange(8.0, side.t[-1] + 1.0, 1.0):
        while pending and pending[0]["t"] - t0 <= now:
            live.add_stroke(pending.pop(0))
        sent += live.poll(until(side, now), until(front, now))
    sides = [b for b in sent if b["view"] == "side"]
    fronts = [b for b in sent if b["view"] == "front45"]
    assert [b["stroke"] for b in sides] == list(range(100, 108))
    assert [b["stroke"] for b in fronts] == list(range(100, 108))
    assert all(bridge_accepts(b) for b in sent)
    assert all(b["session"] == 38 for b in sent)
    assert all(f["id"] for b in sides for f in b["flags"]) and all(b["flags"] for b in sides)  # the Navy clips err
    assert not any(b["flags"] for b in fronts)  # the symmetric body is clean


def test_a_side_verdict_waits_for_the_pm5s_next_count_and_without_one_is_judged_on_the_camera_s_times():
    """The PM5's next count brings a stroke's recovery (rowform.join.pm5.own_timings). Here the bridge's link to the
    PM5 drops after stroke 103, so no count brings 103's. The rhythm range is narrowed to 1.5-1.6 so that every
    stroke's rhythm verdict shows in its flags: 100 is judged on 230's drive 0.88 s and 231's recovery 1.62 s (lines
    1 and 2 of pm5-strokes.jsonl), 1.84; 101 on 0.89 s and 1.45 s, 1.63; 102 on 0.89 s and 1.46 s, 1.64."""
    side, front, _ = row()
    pending = pm5_messages(catches_of(side)[:4], 0.45)
    last_count = pending[-1]["t"]
    live, t0, heard, sent = LiveJoin(Thresholds(rhythm_ratio_max=1.6)), float(side.meta["t0"]), set(), {}
    for now in np.arange(8.0, side.t[-1] + 1.0, 1.0):
        while pending and pending[0]["t"] - t0 <= now:
            heard.add(pending[0]["stroke"])
            live.add_stroke(pending.pop(0))
        for body in live.poll(until(side, now), until(front, now)):
            if body["view"] == "side":
                sent[body["stroke"]] = (next(f["note"] for f in body["flags"] if f["id"] == "rhythm"), set(heard), now)
    assert {n: note for n, (note, _, _) in sent.items() if n < 103} == {
        100: "PM5 recovery / drive 1.84, want 1.5-1.6", 101: "PM5 recovery / drive 1.63, want 1.5-1.6",
        102: "PM5 recovery / drive 1.64, want 1.5-1.6"}
    assert all(n + 1 in before for n, (_, before, _) in sent.items() if n < 103)
    note, _, at = sent[103]
    assert note.startswith("camera recovery / drive ") and note.endswith(", want 1.5-1.6")
    assert t0 + at > last_count + REST_GAP_S
    assert sorted(sent) == [100, 101, 102, 103]


def test_a_stroke_the_pm5_shows_the_rower_rested_after_gets_no_rhythm_flag():
    """The rower rests 15 s in the third stroke's recovery (navy_row's rest_s), so the PM5 counts 103 more than 5 s
    after 102: on the camera's times 102 would fail rhythm with a recovery many times its drive. The camera's own
    rest limit is put out of reach, so only the PM5 can show the rest."""
    side = navy_row(rest_s=15.0)
    front = second_camera(symmetric_front(side), 0.123)
    pending = pm5_messages(counted_catches(side), 0.45)
    live, t0, sent = LiveJoin(Thresholds(rest_recovery_s=60.0)), float(side.meta["t0"]), {}
    for now in np.arange(8.0, side.t[-1] + 1.0, 1.0):
        while pending and pending[0]["t"] - t0 <= now:
            live.add_stroke(pending.pop(0))
        for body in live.poll(until(side, now), until(front, now)):
            if body["view"] == "side":
                sent[body["stroke"]] = [f["id"] for f in body["flags"]]
    assert sorted(sent) == list(range(100, 108))
    assert "rhythm" not in sent[102] and sent[102]  # the Navy clips err on other rules


def test_without_the_front_view_only_the_side_verdict_is_sent():
    side, _, messages = row()
    live = LiveJoin()
    for m in messages:
        live.add_stroke(m)
    sent = live.poll(side, None)
    assert sent and {b["view"] for b in sent} == {"side"}


def test_nothing_is_sent_before_there_are_strokes_to_pair_with():
    side, front, _ = row()
    assert LiveJoin().poll(side, front) == []


def test_the_verdict_address_is_the_bridges_tailnet_name_not_the_local_voice_server():
    assert CAMERA_URL == "http://studio.hippo-tilapia.ts.net:8765/api/form/camera"
    assert "127.0.0.1:8765" not in CAMERA_URL


class TailRecording:
    """A recording whose live track is a real one, as far as `now` has got."""

    def __init__(self, track, clock):
        self.track, self.clock = track, clock

    def tail(self, seconds):
        return until(self.track, self.clock[0], seconds)


async def fake_camera_bridge(status=200):
    received = []

    async def put(request):
        received.append((request.method, request.path, await request.json()))
        return web.Response(status=status, text="no" if status >= 300 else "ok")

    app = web.Application()
    app.router.add_put("/api/form/camera", put)
    srv = TestServer(app)
    await srv.start_server()
    return srv, received


@pytest.mark.parametrize("status", [200, 400])
async def test_the_hub_puts_verdicts_to_the_bridge_and_a_refusal_does_not_stop_it(tmp_path, monkeypatch, status):
    monkeypatch.setattr(server, "VERDICT_EVERY_S", 0.02)
    srv, received = await fake_camera_bridge(status)
    side, front, messages = row()
    gate = CaptureGate()
    gate.update(True)
    hub = Hub(tmp_path, gate=gate, camera_url=f"http://127.0.0.1:{srv.port}/api/form/camera")
    clock = [8.0]
    hub.recordings = {"side": TailRecording(side, clock), "front45": TailRecording(front, clock)}
    for m in messages:
        hub.live.add_stroke(m)
    task = asyncio.create_task(hub._verdict_loop())
    while clock[0] < side.t[-1] + 1.0:  # the row goes on, a second of it every 50 ms
        await asyncio.sleep(0.05)
        clock[0] += 1.0
    await asyncio.sleep(0.2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if hub._http is not None:
        await hub._http.close()
    await srv.close()
    assert received and {(m, p) for m, p, _ in received} == {("PUT", "/api/form/camera")}
    assert {b["view"] for _, _, b in received} == {"side", "front45"}
    assert len(received) == 16  # eight strokes, two views, each sent once even though the loop kept polling


async def test_the_hub_keeps_the_bridges_stroke_messages_beside_the_row_and_feeds_the_join(tmp_path):
    messages = pm5_messages([10.0, 12.5, 15.0], 0.2)

    async def feed(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "stats", "connected": True})
        for m in messages:
            await ws.send_json(m)
        await asyncio.sleep(0.3)
        return ws

    app = web.Application()
    app.add_routes([web.get("/obs/ws", feed)])
    srv = TestServer(app)
    await srv.start_server()
    hub = Hub(tmp_path, camera_url=None)
    watcher = BridgeWatcher(hub.gate, f"ws://127.0.0.1:{srv.port}/obs/ws", hub.on_gate, tick_s=0.02,
                            on_stroke=hub.on_stroke)
    await watcher.start()
    await asyncio.sleep(0.25)
    await watcher.stop()
    await srv.close()
    logs = list(tmp_path.glob("*-hub-pm5.strokes.jsonl"))
    assert len(logs) == 1
    kept = [json.loads(line) for line in logs[0].read_text().splitlines()]
    assert [m["stroke"] for m in kept] == [100, 101, 102]
    assert len(hub.live._pm5) == 3


def test_a_front_verdict_waits_until_the_front_track_has_reached_the_strokes_finish():
    side, front, messages = row()
    live = LiveJoin()
    for m in messages:
        live.add_stroke(m)
    # The front pose runs 9 s behind: its track ends at 17 s, so strokes finishing later are not yet judged there.
    behind = until(front, 17.0, 40.0)
    first = live.poll(side, behind)
    t0 = float(side.meta["t0"])
    finishes = {100 + i: c + 1.0 for i, c in enumerate(catches_of(side))}  # a drive is a second or so
    assert [b["stroke"] for b in first if b["view"] == "side"] == list(range(100, 108))  # side is never held
    sent_front = {b["stroke"] for b in first if b["view"] == "front45"}
    assert sent_front and max(sent_front) < 107
    assert all(finishes[n] - t0 <= 17.5 for n in sent_front)
    caught_up = live.poll(side, front)
    assert {b["stroke"] for b in caught_up} == set(range(100, 108)) - sent_front
    assert {b["view"] for b in caught_up} == {"front45"}  # the side verdicts are not sent twice


async def test_a_row_whose_side_view_saw_nobody_does_not_stop_the_hub(tmp_path):
    from rowfixtures import navy_row
    from rowform.hub.rowjoin import JoinJob, run_join
    from rowform.hub.spool import Paths
    from rowform.track import write_csv

    empty = navy_row()
    empty.xy = np.full_like(empty.xy, np.nan)
    meta = tmp_path / ".spool" / "20261222T010000-hub-side.json"
    meta.parent.mkdir()
    write_csv(empty, Paths.from_meta(tmp_path, meta).track)
    job = JoinJob(tmp_path, {"side": meta})
    with pytest.raises(ValueError, match="No body found"):  # not SystemExit, which no loop of the hub catches
        run_join(job)

    hub = Hub(tmp_path, camera_url=None)
    await hub.start()
    hub._rescore_queue.put_nowait(job)
    await asyncio.sleep(0.3)
    assert hub._rescore_queue.empty()
    assert not any(t.done() for t in hub._tasks)  # the re-score loop is still running
    await hub.stop()


async def test_a_pm5_reconnecting_while_a_recording_finishes_keeps_the_new_rows_stroke_log(tmp_path):
    import time
    from rowform.hub.rowjoin import JoinJob, StrokeLog

    class SlowFinish:
        view = "side"
        paths = type("P", (), {"meta": tmp_path / "side.json"})()

        def finish(self):
            time.sleep(0.2)

    hub = Hub(tmp_path, camera_url=None)
    old = StrokeLog(tmp_path, 1.0)
    old.add(pm5_messages([1.0], 0.1)[0])
    hub._stroke_log = old
    hub.recordings = {"side": SlowFinish()}
    closing = asyncio.create_task(hub.close_recordings())
    await asyncio.sleep(0.05)
    await hub.on_gate(True)  # the PM5 comes back and the next row begins
    new = hub._stroke_log
    await closing
    assert hub._stroke_log is new and new is not old
    job = hub._rescore_queue.get_nowait()
    job = job if isinstance(job, JoinJob) else hub._rescore_queue.get_nowait()
    assert job.strokes == old.path


def run_live(live, side, front, messages):
    sent, pending = [], list(messages)
    t0 = float(side.meta["t0"])
    for now in np.arange(8.0, side.t[-1] + 1.0, 1.0):
        while pending and pending[0]["t"] - t0 <= now:
            live.add_stroke(pending.pop(0))
        sent += live.poll(until(side, now), until(front, now))
    return sent


def at_45_degrees():
    """Both laptops at 45 degrees, one on each side (tririg), the front-left one stamping 0.12 s late."""
    from tririg import FRONT_LEFT, FRONT_RIGHT, film, rower, true_rig

    body = rower()
    return (film(body, FRONT_RIGHT, "side", 2.5), film(body, FRONT_LEFT, "front45", 2.5, delay_s=0.12, seed=2),
            true_rig(body, FRONT_RIGHT, FRONT_LEFT, 0.12))


def test_with_the_side_laptop_turned_no_side_verdict_is_sent_until_the_cameras_are_placed_then_every_strokes_is():
    """Intent (the rower, 2026-12-22): both laptops at 45 degrees. A verdict read off a turned picture is wrong, and an
    empty one would show as a clean stroke, so the first strokes' wait and are then sent, not dropped."""
    side, front, rig = at_45_degrees()
    live, sent, pending = LiveJoin(), {"before": [], "after": []}, pm5_messages(counted_catches(navy_row()), 0.45)
    t0 = float(side.meta["t0"])
    for now in np.arange(8.0, side.t[-1] + 1.0, 1.0):
        while pending and pending[0]["t"] - t0 <= now:
            live.add_stroke(pending.pop(0))
        if now == 20.0:
            live.use(rig, placed=True)
        sent["before" if now < 20.0 else "after"] += live.poll(until(side, now), until(front, now))
    assert {b["view"] for b in sent["before"]} == {"front45"}
    sides = [b for b in sent["after"] if b["view"] == "side"]
    assert [b["stroke"] for b in sides] == list(range(100, 108))
    assert all(bridge_accepts(b) for b in sides)
    assert live.source == "both cameras" and live.offset_s == 0.12


def test_a_square_side_cameras_live_verdicts_are_the_same_with_and_without_a_rig():
    """Intent: "keep the current 90-degree side view working until the 3D angles are proven against it"."""
    from tririg import FRONT_LEFT, SQUARE, film, rower, true_rig

    body = rower()
    side, front = film(body, SQUARE, "side", 2.5), film(body, FRONT_LEFT, "front45", 2.5, delay_s=0.12, seed=2)
    sent = {}
    for name, rig in (("rig", true_rig(body, SQUARE, FRONT_LEFT, 0.12)), ("none", None)):
        live = LiveJoin()
        if rig is not None:
            live.use(rig, placed=False)  # an earlier row's: its lag is not this row's, so it is still learned
        sent[name] = [b for b in run_live(live, side, front, pm5_messages(counted_catches(navy_row()), 0.45))
                      if b["view"] == "side"]
        assert live.offset_s == pytest.approx(0.12, abs=0.01)
    assert len(sent["rig"]) == 8 and {f["id"] for b in sent["rig"] for f in b["flags"]} > {"catch"}
    for ours, theirs in zip(sent["rig"], sent["none"]):
        assert [f for f in ours["flags"] if f["id"] != "hip-hinge"] == theirs["flags"]  # the one rule only a rig can judge


def test_a_left_arm_that_lags_is_flagged_live_once_the_cameras_are_placed():
    """Intent: the front-left checks judge the rower and not the angle they are filmed from (the first two-camera
    row, 2026-12-22), so left and right are compared only once it is known where the cameras stand."""
    from tririg import FRONT_LEFT, SQUARE, film, rower, true_rig

    body = rower()
    late = body.copy()
    for joint in ("left_elbow", "left_wrist"):
        j = JOINT_NAMES.index(joint)
        late[6:, j] = body[:-6, j]  # six pictures, a fifth of a second
    side, front = film(late, SQUARE, "side"), film(late, FRONT_LEFT, "front45", delay_s=0.12)
    flagged = {}
    for name in ("placed", "not placed"):
        live = LiveJoin()
        if name == "placed":
            live.use(true_rig(body, SQUARE, FRONT_LEFT, 0.12), placed=True)
        flagged[name] = ["lr-timing" in {f["id"] for f in b["flags"]}
                         for b in run_live(live, side, front, pm5_messages(catches_of(navy_row()), 0.45))
                         if b["view"] == "front45"]
    assert min(len(sent) for sent in flagged.values()) >= 7  # the first one may come before the views are lined up
    assert all(flagged["placed"]) and not any(flagged["not placed"])
