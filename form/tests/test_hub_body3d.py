"""Intent (the rower's ask, 2026-12-22): the rowing site shows, live, the joints both cameras see as one body in
space, beside the two flat camera figures. The hub sends the two views' newest moment up its bridge feed for the
/strokes page, and while no rig fits the cameras it says the rig is still being learned instead of drawing a wrong
body.

The body and the cameras are tririg's: every expected length and direction is the body's own, worked out before any
camera saw it. Its axes are forward, up and right of the rail; the message's are toward the feet, left and up."""

import numpy as np
import pytest

from rowform.hub import server
from rowform.hub.body3d import MAX_EPI_PX, WINDOW_S, live_body
from rowform.hub.gate import CaptureGate
from rowform.join.live import LiveJoin
from rowform.track import JOINT_NAMES
from rowform.tri.angles import triangulate
from rowform.tri.sideview import PX_PER_M, build_side_view
from test_hub_server import until, watched_bridge
from tririg import FRONT_LEFT, FRONT_RIGHT, SQUARE, H, W, film, rower, true_rig

JOINTS = [f"{half}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for half in ("left", "right")]


@pytest.fixture(scope="module")
def body():
    return rower()


def last_seconds(track, seconds=WINDOW_S):
    """What a recording's tail hands the hub: the track's last seconds."""
    return track.slice(int(np.searchsorted(track.t, track.t[-1] - seconds)), len(track))


def filmed(body, side=FRONT_RIGHT, front=FRONT_LEFT):
    """Both views' last seconds, and the body at the side view's newest picture (film stamps the side view at the
    body's own instants, the front view half a picture later)."""
    s, f = film(body, side, "side", noise_px=1.0), film(body, front, "front45", noise_px=1.0, seed=2)
    return last_seconds(s), last_seconds(f), body[len(s) - 1]


def rowers_axes(v):
    """A vector in tririg's forward, up, right as the message's toward the feet, left, up."""
    return np.array([v[0], -v[2], v[1]])


def at(truth, name):
    return truth[JOINT_NAMES.index(name)]


# Today's two laptops at 45 degrees on either side, and the square side camera with the front-left one before them.
@pytest.mark.parametrize("side", [FRONT_RIGHT, SQUARE], ids=["both-at-45", "square-side"])
def test_the_body_is_the_newest_moment_both_views_saw_with_its_joints_where_they_really_are(body, side):
    s, f, truth = filmed(body, side)
    msg = live_body(true_rig(body, side, FRONT_LEFT), s, f, 0.0).message()
    assert msg["type"] == "body3d" and msg["state"] == "ok"
    assert sorted(msg["pts"]) == sorted(JOINTS)  # the face and feet tririg's body does not have are not sent
    for i, a in enumerate(JOINTS):  # every joint's place from every other, along each of the rower's axes
        for b in JOINTS[i + 1:]:
            got = np.subtract(msg["pts"][a], msg["pts"][b])
            assert got == pytest.approx(rowers_axes(at(truth, a) - at(truth, b)), abs=0.03), (a, b)


def test_the_feet_are_ahead_the_left_is_left_and_the_shoulders_are_up(body):
    s, f, _ = filmed(body)
    pts = live_body(true_rig(body, FRONT_RIGHT, FRONT_LEFT), s, f, 0.0).message()["pts"]
    hip, ankle, shoulder = (np.asarray(pts[f"right_{j}"]) for j in ("hip", "ankle", "shoulder"))
    assert ankle[0] - hip[0] > 0.3  # toward the feet, along the rail
    assert pts["left_hip"][1] - pts["right_hip"][1] == pytest.approx(0.27, abs=0.03)  # tririg's hips, 13.5 cm each side
    assert shoulder[2] - hip[2] > 0.3


def test_one_wrong_sighting_of_a_wrist_is_outvoted_where_the_plain_meeting_of_two_rays_drops_it(body):
    # The rower's ask, 2026-12-27: show the 3D body accurately from the merged points. The front view's model puts
    # the right hand a hand's width low: its ray no longer meets the side view's, but the other three sightings of
    # the pair still say where both wrists are.
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    s, f, truth = filmed(body)
    f.xy[:, JOINT_NAMES.index("right_wrist"), 1] += 40.0
    meeting = triangulate(rig, s, f, 0.0)
    missed = meeting.epi_px[:, JOINT_NAMES.index("right_wrist")]
    assert np.nanmin(missed) > MAX_EPI_PX  # the plain meeting sees two different guesses and draws no wrist
    pts = live_body(rig, s, f, 0.0).message()["pts"]
    assert sorted(pts) == sorted(JOINTS)
    for name in ("left_wrist", "right_wrist"):
        assert pts[name] == pytest.approx(rowers_axes(at(truth, name) - at(truth, "right_hip")) + pts["right_hip"],
                                          abs=0.04), name


def test_the_live_body_is_the_fit_the_built_side_view_reads_for_the_same_moment(body):
    # The built side view (sideview.build_side_view) lays the fit's forward and up out as picture x and -y at
    # PX_PER_M, shifted as a whole: its distances between joints are the fit's, which the live body must repeat.
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    s, f, _ = filmed(body)
    f.xy[:, JOINT_NAMES.index("right_wrist"), 1] += 40.0
    live = live_body(rig, s, f, 0.0)
    pts = live.message()["pts"]
    built = build_side_view(rig, s, f, 0.0)
    frame = int(np.searchsorted(s.t, live.t - float(s.meta["t0"])))
    for a, b in (("right_wrist", "right_hip"), ("right_knee", "right_ankle"), ("left_elbow", "right_shoulder")):
        flat = (built.joint(a)[frame] - built.joint(b)[frame]) / PX_PER_M
        got = np.subtract(pts[a], pts[b])
        assert [got[0], got[2]] == pytest.approx([flat[0], -flat[1]], abs=1e-3), (a, b)


def test_with_no_rig_yet_the_page_is_told_the_rig_is_still_being_learned(body):
    s, f, _ = filmed(body)
    assert live_body(None, s, f, 0.0).message() == {"type": "body3d", "state": "learning", "pts": None}


def test_pictures_of_another_size_than_the_rig_was_found_on_are_learned_again_not_drawn_wrong(body):
    s, f, _ = filmed(body)
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    rig.size = {"side": (2 * W, 2 * H), "front45": (2 * W, 2 * H)}
    assert live_body(rig, s, f, 0.0).message()["state"] == "learning"


def test_one_camera_alone_draws_no_3d_body_and_no_camera_sends_nothing(body):
    s, f, _ = filmed(body)
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    assert live_body(rig, s, None, 0.0).message() == {"type": "body3d", "state": "unseen", "pts": None}
    f.vis[:] = 0.0  # the front camera has lost the rower
    assert live_body(rig, s, f, 0.0).message() == {"type": "body3d", "state": "unseen", "pts": None}
    assert live_body(rig, None, None, 0.0) is None


class Tail:
    """Stands in for a recording (pipeline.Recording has its own tests): hands the hub a real track's last seconds."""

    def __init__(self, track):
        self.track = track

    def tail(self, seconds):
        return last_seconds(self.track, seconds)

    def drain(self):
        pass


async def filming_hub(tmp_path, body, rig):
    gate = CaptureGate()
    gate.update(True)
    # Placing the cameras has its own tests: here the rig is known, or not yet found.
    hub = server.Hub(tmp_path, gate=gate, camera_url=None, place_try_s=3600.0)
    hub.live = LiveJoin()
    if rig is not None:
        hub.live.use(rig, placed=True)
    side, front = film(body, FRONT_RIGHT, "side", noise_px=1.0), film(body, FRONT_LEFT, "front45", noise_px=1.0, seed=2)
    hub.recordings = {"side": Tail(side), "front45": Tail(front)}
    await hub.start()
    bridge, watcher, got = await watched_bridge(hub)
    return hub, bridge, watcher, got, body[len(side) - 1]


async def stop(hub, bridge, watcher):
    hub.recordings = {}
    await watcher.stop()
    await bridge.close()
    await hub.stop()


async def test_while_both_cameras_film_the_hub_sends_the_3d_body_up_its_bridge_feed(tmp_path, body):
    hub, bridge, watcher, got, truth = await filming_hub(tmp_path, body, true_rig(body, FRONT_RIGHT, FRONT_LEFT))
    await until(lambda: any(m["type"] == "body3d" for m in got))
    msg = next(m for m in got if m["type"] == "body3d")
    assert msg["state"] == "ok" and sorted(msg["pts"]) == sorted(JOINTS)
    knee, ankle = (np.asarray(msg["pts"][n]) for n in ("right_knee", "right_ankle"))
    assert knee - ankle == pytest.approx(rowers_axes(at(truth, "right_knee") - at(truth, "right_ankle")), abs=0.03)
    await stop(hub, bridge, watcher)


async def test_before_the_rig_is_learned_the_hub_says_so_up_its_bridge_feed(tmp_path, body):
    hub, bridge, watcher, got, _ = await filming_hub(tmp_path, body, None)
    await until(lambda: any(m["type"] == "body3d" for m in got))
    assert next(m for m in got if m["type"] == "body3d") == {"type": "body3d", "state": "learning", "pts": None}
    await stop(hub, bridge, watcher)
