"""Intent (ROT-26): the 45 degree front-left view gets starter checks (left and right timing, knees in
line, level hands) with their numbers in Thresholds; a check whose view is missing shows '-'.
Intent (the first two-camera row, 2026-12-22): left-right timing failed 420 of its 440 strokes and level hands 171,
while its video shows the handle square and level; the checks must judge the rower, not the angle they are filmed
from.

The rower is tririg's, whose left and right halves move as one, filmed from the front left where a test types it;
each failing case then changes one thing about that body."""

import numpy as np
import pytest

from rowfixtures import navy_row
from rowform.join.front import FRONT_RULES, score_stroke, signals, skipped
from rowform.kinematics import compute
from rowform.report import render
from rowform.rules import Thresholds
from rowform.strokes import segment
from rowform.track import JOINT_NAMES
from tririg import FRONT_LEFT, SQUARE, Laptop, film, rower, true_rig

from conftest import check

TH = Thresholds()
KNEE, HAND = "left knee late (% of drive)", "left hand late (% of drive)"
LEVEL = "hand height difference range (torso lengths)"


def drives():
    side = navy_row()
    k = compute(side)
    t0 = float(side.meta["t0"])
    return [(t0 + k.t[s.catch], t0 + k.t[s.finish]) for s in segment(k.handle_cm)]


def judged(body, laptop=FRONT_LEFT, th=TH, placed=True):
    front = film(body, laptop, "front45")
    rigs = [(0.0, true_rig(body, SQUARE, laptop))] if placed else []
    sig = signals(front, 0.0, np.ones(len(front), bool), rigs)
    return [score_stroke(sig, c, f, th) for c, f in drives()]


def held_back(body, joints, seconds):
    """The body with these joints where they were `seconds` before."""
    out, frames = body.copy(), round(seconds * 30)
    for name in joints:
        j = JOINT_NAMES.index(name)
        out[frames:, j] = body[:-frames, j]
    return out


# Where the front-left laptop stood on that row, and a little to either side of it.
@pytest.mark.parametrize("laptop", [Laptop(-132.0, away=1.4), FRONT_LEFT, Laptop(-125.0, away=2.0)])
def test_a_rower_whose_halves_move_as_one_passes_wherever_the_front_left_camera_stands(laptop):
    strokes = judged(rower(), laptop)
    assert len(strokes) == 8
    for stroke in strokes:
        assert [r.status for r in stroke.rules] == ["pass", "pass", "pass"]
        assert stroke.paired_frames >= TH.front_min_drive_frames
        assert check(stroke.rule("lr_timing"), HAND).value == pytest.approx(0.0, abs=1.0)
        assert check(stroke.rule("hands_level"), LEVEL).value == pytest.approx(0.0, abs=0.01)


# The rower, 2026-12-24, on where the laptops stand: "Allow it to be configurable based on whatever I want".
@pytest.mark.parametrize("facing, knees", [(-90.0, "pass"), (-135.0, "pass"), (-150.0, "skip"), (180.0, "skip"),
                                           (135.0, "pass"), (45.0, "pass")])
def test_a_rower_whose_knees_are_in_line_never_fails_for_where_the_laptop_stands(facing, knees):
    for stroke in judged(rower(), Laptop(facing, away=1.8)):
        assert [r.status for r in stroke.rules] == ["pass", knees, "pass"]


@pytest.mark.parametrize("joints, late, in_time", [
    (("left_knee", "left_hip", "left_ankle"), KNEE, HAND), (("left_wrist", "left_elbow"), HAND, KNEE)])
def test_a_leg_or_an_arm_a_fifth_of_a_second_late_fails_left_right_timing(joints, late, in_time):
    for stroke, (catch, finish) in zip(judged(held_back(rower(), joints, 0.2)), drives()):
        rule = stroke.rule("lr_timing")
        assert rule.status == "fail"
        # A late limb has not made its whole range by the drive's end, so its half-way point comes a little early.
        assert TH.lr_timing_pct < check(rule, late).value <= 100 * 0.2 / (finish - catch) + 1.0
        assert check(rule, in_time).ok


def test_left_knee_pulled_in_toward_the_other_fails_knees_in_line():
    body = rower()
    knee = JOINT_NAMES.index("left_knee")
    body[:, knee, 2] += 0.12  # its half of the 24 cm between the knees: over the rail
    for stroke in judged(body):
        assert stroke.rule("knees_in_line").status == "fail"
        assert check(stroke.rule("knees_in_line"), "knee spread / foot spread").value < TH.knee_line_ratio_min


def test_one_hand_sinking_10_cm_during_the_drive_fails_level_hands():
    body, t = rower(), navy_row().t
    wrist = JOINT_NAMES.index("left_wrist")
    t0 = float(navy_row().meta["t0"])
    for catch, finish in drives():
        share = np.clip((t + t0 - catch) / (finish - catch), 0, 1)
        body[:, wrist, 1] -= 0.10 * np.where((share > 0) & (share < 1), share, 0)
    for stroke in judged(body):
        assert stroke.rule("hands_level").status == "fail"
        # The middle 80% of the drive, less a tenth at either end of what is left: 64% of the 10 cm, over 48.
        assert check(stroke.rule("hands_level"), LEVEL).value == pytest.approx(0.64 * 10 / 48, abs=0.02)


def test_thresholds_not_the_code_decide_the_verdict():
    late = held_back(rower(), ("left_wrist", "left_elbow"), 0.2)
    assert all(s.rule("lr_timing").status == "fail" for s in judged(late))
    assert all(s.rule("lr_timing").status == "pass" for s in judged(late, th=Thresholds(lr_timing_pct=50.0)))


def test_left_and_right_are_not_compared_before_it_is_known_where_the_cameras_stand():
    for stroke in judged(rower(), placed=False):
        assert [r.status for r in stroke.rules] == ["skip", "pass", "skip"]
        assert "where the cameras stand" in stroke.rule("lr_timing").note


def test_each_stretch_of_a_row_is_read_from_where_the_laptop_stood_then():
    body = rower()
    before, after = film(body, FRONT_LEFT, "front45"), film(body, Laptop(-110.0), "front45")
    t0, half = float(before.meta["t0"]), len(before) // 2
    before.xy[half:] = after.xy[half:]
    rigs = [(t0, true_rig(body, SQUARE, FRONT_LEFT)), (t0 + before.t[half], true_rig(body, SQUARE, Laptop(-110.0)))]
    sig = signals(before, 0.0, np.ones(len(before), bool), rigs)
    whole = [d for d in drives() if not d[0] <= t0 + before.t[half] <= d[1]]
    assert len(whole) >= 7
    for catch, finish in whole:
        assert score_stroke(sig, catch, finish, TH).rule("hands_level").checks[0].value == pytest.approx(0.0, abs=0.01)


def test_a_drive_the_front_camera_barely_saw_is_not_judged():
    front = film(rower(), FRONT_LEFT, "front45")
    sig = signals(front, 0.0, np.zeros(len(front), bool))  # no frame has a side partner
    stroke = score_stroke(sig, *drives()[0], TH)
    assert [r.status for r in stroke.rules] == ["skip"] * 3
    assert "paired frames" in stroke.rules[0].note


def test_a_missing_view_shows_a_dash_in_the_report():
    from rowform.join.session import join_row

    session = join_row(navy_row(), None, [])
    data = session.to_dict()
    assert {r["status"] for s in data["strokes"] for r in s["views"]["front45"]["rules"]} == {"skip"}
    text = render(data)
    row = next(line for line in text.splitlines() if line.startswith("1 "))
    assert row.split()[-4:-1] == ["-", "-", "-"]
    assert [n for n, _, _ in FRONT_RULES] == [8, 9, 10]
    assert skipped("x").passed
