"""Stroke splitting: the checker scores each stroke, from its catch through the
finish to the next catch (the ask: "scoring each stroke pass/fail"), and counts
only strokes: on a real row the side camera counted 88 where the rowing machine
counted 73, most of the extra ones in pauses, with the feet out of the picture."""

import numpy as np
import pytest

from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.track import PoseTrack, read_csv

from conftest import FIXTURES


def test_splits_the_knees_early_clip_into_its_two_complete_strokes(scored):
    k, strokes, _ = scored("navy-knees-early")
    # Read by eye at 0.25 s steps: catches near 0.5, 3.75 and 8.1 s, finishes
    # near 1.6 and 4.9 s. The clip ends just after the third catch.
    seen = [(k.t[s.catch], k.t[s.finish], k.t[s.next_catch]) for s in strokes]
    assert len(seen) == 2
    assert seen[0] == pytest.approx((0.5, 1.6, 3.75), abs=0.3)
    assert seen[1] == pytest.approx((3.75, 4.9, 8.1), abs=0.3)


def test_a_stroke_is_one_stroke_with_the_feet_below_the_picture(scored):
    # The demonstration cut at the hips: the ankles are the model's guesses
    # and wander by half the picture. By eye the catch is near 1.2 s, the
    # finish near 4.7 s and the next catch near 8.2 s.
    k, strokes, _ = scored("navy-feet-cut")
    assert len(strokes) == 1
    s = strokes[0]
    assert (k.t[s.catch], k.t[s.finish], k.t[s.next_catch]) == pytest.approx((1.2, 4.7, 8.2), abs=0.3)


def test_hands_that_go_part_way_out_and_back_are_not_a_stroke():
    # Between pieces the hands leave the body and come back, as for a drink.
    # Here the demonstration's own frames, from the finish until the hands are
    # half way out, are played back to the finish and out again.
    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    k = compute(track)
    finish = segment(k.handle_cm)[0].finish
    out = finish + int(np.argmax(k.handle_cm[finish:] < k.handle_cm[finish] - 50))
    order = np.r_[0:out, out:finish:-1, finish:len(track)]
    paused = PoseTrack(np.arange(len(order)) / k.fps, track.xy[order], track.vis[order], track.world[order],
                       track.width, track.height)
    k = compute(paused)
    strokes = segment(k.handle_cm)
    assert len(strokes) == 1
    assert k.t[strokes[0].finish] == pytest.approx(4.7, abs=0.3)
