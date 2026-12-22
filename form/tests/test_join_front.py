"""Intent (ROT-26): the 45 degree front-left view gets starter checks (left and right timing, knees in
line, level hands) with their numbers in Thresholds; a check whose view is missing shows '-'.

The input is the Navy track's visible side copied across to make a symmetric body, so the movement
is real rowing and every check passes by construction; each failing case then breaks one thing."""

import numpy as np

from rowfixtures import navy_row, resample, symmetric_front
from rowform.join.front import FRONT_RULES, score_stroke, signals, skipped
from rowform.kinematics import compute
from rowform.report import render
from rowform.rules import Thresholds
from rowform.strokes import segment
from rowform.track import JOINT_NAMES

TH = Thresholds()


def drives(side):
    k = compute(side)
    t0 = float(side.meta["t0"])
    return [(t0 + k.t[s.catch], t0 + k.t[s.finish]) for s in segment(k.handle_cm)]


def judged(front, side, th=TH):
    sig = signals(front, 0.0, np.ones(len(front), bool))
    return [score_stroke(sig, c, f, th) for c, f in drives(side)]


def test_a_symmetric_body_passes_all_three_checks_in_every_drive():
    side = navy_row()
    for stroke in judged(symmetric_front(side), side):
        assert [r.status for r in stroke.rules] == ["pass", "pass", "pass"]
        assert stroke.paired_frames >= TH.front_min_drive_frames


def test_left_leg_a_fifth_of_a_second_late_fails_left_right_timing():
    side = navy_row()
    front = symmetric_front(side)
    for part in ("hip", "knee", "ankle"):
        j = JOINT_NAMES.index(f"left_{part}")
        late = resample(front, front.t - 0.2)  # the left leg's frames come from 0.2 s earlier
        front.xy[:, j, :] = late.xy[:, j, :]
    result = judged(front, side)
    failing = [s for s in result if s.rule("lr_timing").status == "fail"]
    assert len(failing) >= 5
    knee = next(c for c in failing[0].rule("lr_timing").checks if c.name.startswith("knee"))
    assert knee.value is not None and abs(knee.value) > TH.lr_timing_s


def test_left_knee_pulled_in_toward_the_other_fails_knees_in_line():
    side = navy_row()
    front = symmetric_front(side)
    j_knee, j_ankle = JOINT_NAMES.index("left_knee"), JOINT_NAMES.index("left_ankle")
    front.xy[:, j_knee, 0] = front.xy[:, j_ankle, 0] + 0.4 * (front.xy[:, j_knee, 0] - front.xy[:, j_ankle, 0]) + 25
    result = judged(front, side)
    assert any(s.rule("knees_in_line").status == "fail" for s in result)
    assert all(s.rule("knees_in_line").checks[0].value != 1.0 for s in result
               if s.rule("knees_in_line").status != "skip")


def test_one_hand_sinking_during_the_drive_fails_level_hands():
    side = navy_row()
    front = symmetric_front(side)
    j = JOINT_NAMES.index("left_wrist")
    front.xy[:, j, 1] += 60.0 * np.sin(np.pi * (front.t % 2.0) / 2.0)  # a 60 px dip every two seconds
    result = judged(front, side)
    assert any(s.rule("hands_level").status == "fail" for s in result)


def test_thresholds_not_the_code_decide_the_verdict():
    side = navy_row()
    front = symmetric_front(side)
    j = JOINT_NAMES.index("left_wrist")
    front.xy[:, j, 1] += 30.0 * np.sin(np.pi * (front.t % 2.0) / 2.0)
    strict = judged(front, side, Thresholds(hands_level_range=0.01))
    loose = judged(front, side, Thresholds(hands_level_range=5.0))
    assert all(s.rule("hands_level").status == "fail" for s in strict)
    assert all(s.rule("hands_level").status == "pass" for s in loose)


def test_a_drive_the_front_camera_barely_saw_is_not_judged():
    side = navy_row()
    front = symmetric_front(side)
    sig = signals(front, 0.0, np.zeros(len(front), bool))  # no frame has a side partner
    c, f = drives(side)[0]
    stroke = score_stroke(sig, c, f, TH)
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
