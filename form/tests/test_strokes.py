"""Stroke splitting: the checker scores each stroke, from its catch through the
finish to the next catch (the ask: "scoring each stroke pass/fail")."""

import pytest


def test_splits_the_knees_early_clip_into_its_two_complete_strokes(scored):
    k, strokes, _ = scored("navy-knees-early")
    # Read by eye at 0.25 s steps: catches near 0.5, 3.75 and 8.1 s, finishes
    # near 1.6 and 4.9 s. The clip ends just after the third catch.
    seen = [(k.t[s.catch], k.t[s.finish], k.t[s.next_catch]) for s in strokes]
    assert len(seen) == 2
    assert seen[0] == pytest.approx((0.5, 1.6, 3.75), abs=0.3)
    assert seen[1] == pytest.approx((3.75, 4.9, 8.1), abs=0.3)
