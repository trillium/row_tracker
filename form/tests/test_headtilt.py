"""Head tilt against the row's own level (the approved head-tilt line): the near-ear-to-nose angle below
level, each stroke's median, shown as the difference from this row's running median once about 20 strokes
have set it. Never a fixed angle, no warning, and no left or right turn. Synthetic tilts, plus the public
Navy stroke, whose points are the fixture's own."""

import math

import numpy as np
import pytest

from rowform.headtilt import (LEVEL_STROKES, MIN_SCORE, RowHead, frame_tilt, frame_tilts, pm5_windows,
                              readings_for_windows, with_head)
from rowform.hub.pipeline import Recording
from rowform.join.session import join_row
from rowform.track import JOINT_NAMES, read_csv
from rowfixtures import catches_of, navy_row, pm5_messages, second_camera, symmetric_front
from rowform.join.pm5 import PM5Stroke

from conftest import FIXTURES

NOSE, LEFT, RIGHT = (JOINT_NAMES.index(name) for name in ("nose", "left_ear", "right_ear"))


def picture(nose, left, right, nose_s=1.0, left_s=1.0, right_s=1.0):
    """One (J, 6) picture. Scores under 0.3 are not a reading."""
    lm = np.full((len(JOINT_NAMES), 6), np.nan)
    lm[NOSE, :3] = (*nose, nose_s)
    lm[LEFT, :3] = (*left, left_s)
    lm[RIGHT, :3] = (*right, right_s)
    return lm


def test_the_angle_is_how_far_the_nose_sits_below_the_near_ear():
    # 10 px right and 10 px down from the ear: 45 degrees below level. Image y grows downward.
    assert frame_tilt(picture((110, 110), (100, 100), (0, 0), right_s=0.0)) == pytest.approx(45.0)
    # The same distance above the ear is the nose higher, so the angle is negative.
    assert frame_tilt(picture((110, 90), (100, 100), (0, 0), right_s=0.0)) == pytest.approx(-45.0)


def test_the_near_ear_is_the_one_scored_higher_and_a_low_score_is_not_a_reading():
    # The left ear is 10 px above the nose; the right ear is level with it. The higher score decides.
    low_left = picture((100, 100), (90, 90), (90, 100), left_s=0.9, right_s=0.4)
    low_right = picture((100, 100), (90, 90), (90, 100), left_s=0.4, right_s=0.9)
    assert frame_tilt(low_left) == pytest.approx(45.0)
    assert frame_tilt(low_right) == pytest.approx(0.0)
    assert math.isnan(frame_tilt(picture((100, 100), (90, 100), (80, 100), nose_s=MIN_SCORE - 0.01)))
    assert math.isnan(frame_tilt(picture((100, 100), (90, 100), (80, 100), left_s=0.2, right_s=0.2)))
    assert frame_tilt(picture((100, 100), (90, 100), (80, 100), left_s=MIN_SCORE)) == pytest.approx(0.0)


def test_nothing_is_shown_until_about_20_strokes_have_set_the_rows_own_level():
    # Twenty strokes at 0 degrees set the level. The next, 20 degrees lower, is 20 degrees below that
    # level, not below a fixed angle. The strokes that set the level have no difference yet.
    windows = [(float(i), float(i) + 0.5) for i in range(LEVEL_STROKES + 1)]
    times = np.array([i + 0.1 * k for i in range(LEVEL_STROKES + 1) for k in range(4)])
    tilts = np.array([0.0] * (LEVEL_STROKES * 4) + [20.0] * 4)
    got = readings_for_windows(times, tilts, windows)
    assert all(h["diff"] is None and h["tilt"] == 0.0 for h in got[:LEVEL_STROKES])
    assert got[-1] == {"tilt": 20.0, "diff": 20.0}
    assert set(got[-1]) == {"tilt", "diff"}


def test_a_stroke_with_too_few_scored_pictures_does_not_move_the_level():
    times = np.array([0.1, 0.2, 0.3, 10.1, 10.2, 10.3, 10.4])
    tilts = np.array([5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    got = readings_for_windows(times, tilts, [(0.0, 1.0), (10.0, 11.0)])
    assert got[0] is None
    assert got[1]["tilt"] == 0.0 and got[1]["diff"] is None


def test_a_pause_between_pm5_strokes_is_not_a_stroke():
    assert pm5_windows([0.0, 2.0, 2.4, 12.0, 14.0]) == [(0.0, 2.0), (12.0, 14.0)]


def test_the_live_line_follows_the_stroke_in_progress_and_a_different_camera_starts_again():
    head = RowHead()
    head.use("front45")
    t = 1_000.0
    for n in range(LEVEL_STROKES + 1):
        for k in range(4):
            head.note(t + 0.2 * (k + 1), 0.0)
        t += 2.0
        head.stroke(t)
    assert head.reading(t + 0.1)["diff"] == 0.0
    for k in range(4):
        head.note(t + 0.2 * (k + 1), 20.0)
    assert head.reading(t + 1.0) == {"tilt": 20.0, "diff": 20.0}
    head.use("side")
    assert head.reading(t + 1.0) is None


def test_the_reading_goes_out_only_on_the_camera_that_read_it_and_beside_hinge_and_back():
    reading = {"tilt": 11.5, "diff": 19.8}
    side = {"type": "pose", "view": "side", "posture": {"hinge": -37.6, "back": {"deg": 9.4}}}
    front = {"type": "pose", "view": "front45"}
    with_head(side, "side", "front45", reading)
    with_head(front, "front45", "front45", reading)
    assert "head" not in side["posture"]
    assert front["posture"] == {"hinge": None, "head": reading}
    with_head(side, "side", "side", reading)
    assert side["posture"]["head"] == reading and side["posture"]["hinge"] == -37.6
    bare = {"type": "pose", "view": "front45"}
    with_head(bare, "front45", "front45", None)
    assert "posture" not in bare


def test_the_navy_strokes_near_ear_reads_the_same_angle_the_points_give():
    # Public fixture, not a row of the captain's. The expected angle is atan2 of this picture's own points.
    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    tilts = frame_tilts(track.xy, track.vis)
    i = int(np.flatnonzero(np.isfinite(tilts))[0])
    nose, ear_l, ear_r = track.xy[i, NOSE], track.xy[i, LEFT], track.xy[i, RIGHT]
    use_left = track.vis[i, LEFT] >= track.vis[i, RIGHT]
    ear = ear_l if use_left else ear_r
    expected = math.degrees(math.atan2(nose[1] - ear[1], abs(nose[0] - ear[0])))
    assert tilts[i] == pytest.approx(expected)
    assert track.vis[i, NOSE] >= MIN_SCORE and max(track.vis[i, LEFT], track.vis[i, RIGHT]) >= MIN_SCORE


def test_a_joined_row_keeps_each_strokes_tilt_and_shows_no_difference_before_the_level(tmp_path):
    side = navy_row()
    front = second_camera(symmetric_front(side), 0.123)
    pm5 = [PM5Stroke.from_message(m) for m in pm5_messages(catches_of(side), 0.45, session=1)]
    session = join_row(side, front, pm5)
    heads = [s.side.posture.get("head") for s in session.strokes]
    assert all(h and h["diff"] is None and isinstance(h["tilt"], float) for h in heads)
    assert all("head" not in {r.key for r in s.side.rules} for s in session.strokes)
    assert len(heads) < LEVEL_STROKES


def test_the_hub_sends_the_head_on_the_45_degree_pose_once_20_strokes_have_set_the_level(tmp_path):
    """The live pose message carries the difference beside hinge and back, and only from the camera that read it."""
    from rowform.hub.server import Hub

    hub = Hub(tmp_path, keep="none", recording_factory=lambda *a, **k: None,
              rescorer=lambda *a, **k: None, exporter=lambda *a, **k: None)
    sent = []
    hub.pose_out = lambda view, msg: sent.append((view, msg))
    t0 = 1_700_000_000.0
    frames = [(t0 + i * 2.0 + 0.2 * (k + 1), 0.0) for i in range(LEVEL_STROKES) for k in range(4)]
    frames += [(t0 + LEVEL_STROKES * 2.0 + 0.2 * (k + 1), 20.0) for k in range(4)]
    hub.recordings["front45"] = type("R", (), {"head_frames": frames})()
    for i in range(LEVEL_STROKES + 1):
        hub.on_stroke({"type": "stroke", "stroke": i + 1, "t": t0 + i * 2.0, "elapsed_s": i * 2.0, "session": 1})
    hub._to_bridge("front45", {"nose": [0.5, 0.2]}, 1280, 720, None)
    hub._to_bridge("side", {"nose": [0.5, 0.2]}, 1280, 720, {"posture": {"hinge": 1.0}})
    assert sent[0][1]["posture"] == {"hinge": None, "head": {"tilt": 20.0, "diff": 20.0}}
    assert sent[1][1]["posture"]["hinge"] == 1.0 and "head" not in sent[1][1]["posture"]
    # Only the side camera: the same line goes out on its pose, beside the hinge.
    hub.head.use(None)
    hub.recordings.pop("front45")
    hub.recordings["side"] = type("R", (), {"head_frames": frames})()
    hub._pose_out_at.clear()  # the side pose a moment ago was the 45-degree row's, before this camera was the source
    for i in range(LEVEL_STROKES + 1):
        hub.on_stroke({"type": "stroke", "stroke": i + 1, "t": t0 + i * 2.0, "elapsed_s": i * 2.0, "session": 1})
    hub._to_bridge("side", {"nose": [0.5, 0.2]}, 1280, 720, {"posture": {"hinge": -8.0}})
    assert sent[-1][1]["posture"]["head"] == {"tilt": 20.0, "diff": 20.0}
    assert sent[-1][1]["posture"]["hinge"] == -8.0


def test_a_live_picture_keeps_its_tilt_for_the_row(tmp_path):
    rec = Recording("front45", 1_700_000_000_000, tmp_path)
    rec.add_pose(1_700_000_000_000, (720, 1280), picture((110, 110), (100, 100), (0, 0), right_s=0.0))
    rec.add_pose(1_700_000_100, (720, 1280), picture((100, 100), (90, 100), (80, 100), left_s=0.1, right_s=0.1))
    assert rec.head_frames == [(1_700_000_000.0, pytest.approx(45.0))]
