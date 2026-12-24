"""The seven starter rules, each on real strokes whose fault the source video
names or that can be seen in its frames (fixtures/README.md). Thresholds are the
rule set's own numbers, from rowform.rules.Thresholds."""

from dataclasses import replace

import numpy as np
import pytest

from rowform.kinematics import compute
from rowform.rules import Rest, Thresholds, Timing, _consistency_metrics, rule_consistency, score
from rowform.session import view_warnings
from rowform.strokes import segment
from rowform.track import JOINT_NAMES, read_csv

from conftest import FIXTURES, check

TH = Thresholds()


def test_rule1_catch_fails_a_lunge_on_torso_angle_only(scored):
    # "Lunging at the catch": the torso reaches far past the 20-30 deg band,
    # while the shins stay upright and the arms straight at the first catch.
    _, _, strokes = scored("navy-lunge")
    for s in strokes:
        rule = s.rule("catch")
        assert rule.status == "fail"
        torso = check(rule, "torso forward")
        assert not torso.ok and torso.value > TH.catch_lean_max
    first = strokes[0].rule("catch")
    assert check(first, "shin from vertical").ok
    assert check(first, "elbow").ok


def test_rule2_drive_order_fails_when_the_back_opens_with_knees_bent(scored):
    # "Opening the back early": by eye the torso is upright at 1.2 s while the
    # knees are still near 95 deg, far short of about 150.
    _, _, strokes = scored("navy-back-early")
    for s in strokes:
        rule = s.rule("drive_order")
        assert rule.status == "fail"
        opened = check(rule, "knee when torso swings back")
        assert not opened.ok
        assert opened.value < TH.drive_knee_at_torso_open - TH.about_tolerance


def test_rule3_finish_passes_flat_legs_and_hands_at_the_ribs_but_not_a_big_layback(scored):
    # The demonstration's finish: legs flat, hands at the lower chest, leaning
    # back about 45 deg, past the 20-30 deg band.
    _, _, strokes = scored("navy-demo-stroke")
    rule = strokes[0].rule("finish")
    assert check(rule, "knee").ok
    assert check(rule, "wrist height on torso").ok
    back = check(rule, "torso back")
    assert not back.ok and back.value > TH.finish_lean_max
    assert rule.status == "fail"


def test_rule4_recovery_order_fails_when_the_knees_bend_before_the_arms_are_out(scored):
    # "Bending knees too early": by eye the knees rise about half a second
    # after each finish, with the hands still near the body.
    _, _, strokes = scored("navy-knees-early")
    for s in strokes:
        rule = s.rule("recovery_order")
        assert rule.status == "fail"
        assert not check(rule, "arms straight (s after finish)").ok


def test_rule4_recovery_order_passes_arms_then_body_then_knees(scored):
    # After the first finish of the back-early clip the arms are out by 2.7 s
    # with the knees still near straight, and the body is over by 3.1 s.
    _, _, strokes = scored("navy-back-early")
    rule = strokes[0].rule("recovery_order")
    assert rule.status == "pass"


def test_rule5_rhythm_wants_a_recovery_1_5_to_2_5_times_the_drive(scored):
    # By eye: the knees-early strokes drive for about 1.1 s; the first recovers
    # for about 2.15 s (ratio ~1.9), the second for about 3.2 s (ratio ~2.8).
    _, _, strokes = scored("navy-knees-early")
    assert strokes[0].rule("rhythm").status == "pass"
    assert strokes[1].rule("rhythm").status == "fail"
    # The slow teaching stroke drives for 3.4 s and recovers in about the same.
    _, _, demo = scored("navy-demo-stroke")
    assert demo[0].rule("rhythm").status == "fail"


def test_rule5_rhythm_is_judged_on_the_pm5s_times_where_it_timed_the_stroke_and_names_who_timed_it(scored):
    # Intent (ROT-130): the verdict the PM5's own drive and recovery times give, else the camera's. The camera passes
    # the knees-early clip's first stroke and fails its second (the test above); the PM5 times given here are real
    # strokes (tests/fixtures): 797's drive 1.07 s with 798's recovery 1.52 s, 1.42, and 230's 0.88 s with 231's
    # 1.62 s, 1.84.
    k, strokes, by_camera = scored("navy-knees-early")
    first, second = (r.rule("rhythm") for r in score(k, strokes, TH, [Timing(1.07, 1.52, "PM5"),
                                                                       Timing(0.88, 1.62, "PM5")]))
    assert first.status == "fail" and check(first, "PM5 recovery / drive").value == 1.42
    assert second.status == "pass" and check(second, "PM5 recovery / drive").value == 1.84
    assert [c.name for s in by_camera for c in s.rule("rhythm").checks] == ["camera recovery / drive"] * 2


def test_rule5_rhythm_is_not_judged_on_a_stroke_the_rower_rested_after_and_says_why(scored):
    # Intent (ROT-132): a stroke's recovery that runs across a rest is no recovery, so rule 5 leaves it unjudged and
    # says why. The PM5 shows the rest where it counted the next stroke more than 5 s later (799 came 16.923 s after
    # 798 in tests/fixtures/pm5-rest-strokes.jsonl). Where the PM5 says nothing, a camera recovery over
    # rest_recovery_s is the rest: the knees-early clip's second stroke recovers for 3.2 s (the test above fails it),
    # which a limit of 3 s counts as a rest, unless the PM5 timed the stroke (230's 0.88 s and 231's 1.62 s).
    k, strokes, _ = scored("navy-knees-early")
    first, second = (r.rule("rhythm") for r in score(k, strokes, TH, [Rest(16.923, "PM5"), None]))
    assert (first.status, first.note) == ("skip", "rested after it: the PM5 counted the next stroke 16.9 s later")
    assert second.status == "fail"
    short = Thresholds(rest_recovery_s=3.0)
    first, second = (r.rule("rhythm") for r in score(k, strokes, short))
    assert first.status == "pass"
    assert (second.status, second.note) == ("skip", "rested after it: the camera's recovery ran 3.2 s")
    second = score(k, strokes, short, [None, Timing(0.88, 1.62, "PM5")])[1].rule("rhythm")
    assert second.status == "pass" and check(second, "PM5 recovery / drive").value == 1.84


def test_rule5_rhythm_is_not_judged_above_an_easy_rate(scored):
    k, strokes, _ = scored("navy-knees-early")
    # The first stroke is at about 18.5 spm; with easy rates capped below it,
    # the rule says nothing rather than failing the stroke.
    results = score(k, strokes, Thresholds(easy_rate_max_spm=15.0))
    assert results[0].rule("rhythm").status == "skip"


def test_rule6_handle_path_passes_a_level_pull(scored):
    # The demonstration pulls the handle level from catch to finish.
    _, _, strokes = scored("navy-demo-stroke")
    rule = strokes[0].rule("handle_path")
    assert rule.status == "pass"
    assert check(rule, "wrist height range in drive (cm)").value <= TH.handle_path_cm


def test_rule7_consistency_singles_out_the_strokes_unlike_the_rest():
    # Six strokes by one rower on one camera: the two lunges reach about 7 deg
    # further forward at the catch, and the two back-early strokes lie about
    # 6-10 deg further back at the finish, than the six strokes' median.
    metrics, labels = [], []
    for name in ("navy-knees-early", "navy-back-early", "navy-lunge"):
        k = compute(read_csv(FIXTURES / f"{name}.pose.csv"))
        for s in segment(k.handle_cm):
            metrics.append(_consistency_metrics(k, s))
            labels.append(name)
    assert len(metrics) == 6
    results = [rule_consistency(metrics, i, TH) for i in range(6)]
    for label, rule in zip(labels, results):
        if label == "navy-lunge":
            assert not check(rule, "catch torso vs session median (deg)").ok
        if label == "navy-back-early":
            assert not check(rule, "finish torso vs session median (deg)").ok
        else:
            assert check(rule, "finish torso vs session median (deg)").ok
    assert results[0].status == "pass"


def test_rule7_consistency_waits_for_enough_strokes(scored):
    _, _, strokes = scored("navy-knees-early")
    assert all(s.rule("consistency").status == "skip" for s in strokes)


def test_a_drive_out_of_sight_is_not_judged_rather_than_failed():
    # Someone walking past the camera hides the rower for most of one drive.
    # MediaPipe then finds nobody, which a track stores as an empty frame; the
    # drive order cannot be seen, which is not a fault in the stroke.
    track = read_csv(FIXTURES / "navy-knees-early.pose.csv")
    k = compute(track)
    first = segment(k.handle_cm)[0]
    hidden = slice(first.catch + 3, first.finish - 3)
    track.xy[hidden] = np.nan
    track.vis[hidden] = np.nan
    track.world[hidden] = np.nan

    k = compute(track)
    strokes = segment(k.handle_cm)
    results = score(k, strokes)
    assert len(results) == 2
    drive = results[0].rule("drive_order")
    assert drive.status == "skip"
    assert drive.note.startswith("not visible")
    # The stroke the passer-by did not hide is judged as before.
    assert results[1].rule("drive_order").status == "fail"


def test_rules_that_read_the_legs_are_not_judged_with_the_feet_below_the_picture(scored):
    # On the first two-camera row (2026-12-22) the side picture ended above the feet, and the model's guesses at
    # them failed nearly all of 440 strokes on rules 1 to 4 and 7. This is the demonstration cut the same way.
    k, _, strokes = scored("navy-feet-cut")
    assert len(strokes) == 1
    for key, unseen in (("catch", "shin"), ("drive_order", "knee"), ("finish", "knee"), ("recovery_order", "knee")):
        rule = strokes[0].rule(key)
        assert rule.status == "skip"
        assert rule.note.startswith("not visible: ") and unseen in rule.note
    assert check(strokes[0].rule("catch"), "torso forward").value is not None  # what was seen is still measured
    assert strokes[0].rule("handle_path").status != "skip"  # the hands stayed in the picture
    assert any("feet" in w for w in view_warnings(k, 1))


def test_an_arm_that_reaches_out_of_the_picture_at_the_catch_is_not_judged_there():
    # The demonstration in a picture that ends just short of the catch, where the wrist is at x = 1306 by eye. The
    # model holds a hand past the edge at the edge, as it did on that row.
    whole = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    cut = replace(whole, width=1290, xy=np.minimum(whole.xy, [1290, np.inf]))
    k = compute(cut)
    strokes = segment(k.handle_cm)
    rule = score(k, strokes)[0].rule("catch")
    assert (rule.status, rule.note) == ("skip", "not visible: elbow")
    assert check(rule, "shin from vertical").value is not None
    seen = compute(whole)
    s, = segment(seen.handle_cm)
    assert k.t[strokes[0].finish] == seen.t[s.finish]
    assert k.t[strokes[0].catch] == pytest.approx(seen.t[s.catch], abs=0.5)  # the hand still turns, at the edge
