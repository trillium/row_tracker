"""Repositioning hints (rowform.framing) on real pictures read with the live model: a body cut off at the
left or right edge, a body small in a wide picture, a person facing the camera instead of side-on, and
the framings the checker's own tests use, which need no hint (fixtures/README.md)."""

import numpy as np
import pytest

from rowform import framing
from rowform.framing import STROKE_S, Framing
from rowform.track import read_csv

from conftest import FIXTURES


def pictures(name: str):
    """(t, landmarks or None, picture shape) for each picture of a fixture, as the live model gives them."""
    track = read_csv(FIXTURES / f"{name}.pose.csv")
    lm = np.concatenate([track.xy, track.vis[:, :, None], track.world], axis=2)
    for i in range(len(track)):
        yield track.t[i], None if np.isnan(lm[i, :, 0]).all() else lm[i], (track.height, track.width)


def hints(name: str, view: str = "side") -> list:
    return [framing.hint(view, lm, shape) for _, lm, shape in pictures(name)]


def share(found: list, wanted) -> float:
    return sum(h == wanted for h in found) / len(found)


@pytest.mark.parametrize("name, wanted", [
    # The demonstration cropped 400 px from the left: the back and head run off the picture's left edge.
    ("framing-cut-left", framing.LEFT),
    # Cropped at 950 px: the feet run off the right edge.
    ("framing-cut-right", framing.RIGHT),
    # A mistake clip inside the whole 1920x1080 frame: the rower fills about a third of it.
    ("framing-far", framing.CLOSER),
])
def test_a_side_view_that_cannot_see_the_body_says_how_to_move_the_camera(name, wanted):
    # The captain: "the camera could also give suggestions about repositioning, directly in the view".
    assert share(hints(name), wanted) >= 0.9


def test_a_side_camera_turned_to_the_front_is_not_told_to_turn_back():
    # The rower, 2026-12-22: "I want both laptop cameras at about 45 degrees". Any angle that shows the body will do.
    assert set(hints("framing-front")) == {None}


@pytest.mark.parametrize("name", ["navy-demo-stroke", "navy-lunge", "navy-back-early", "navy-knees-early"])
def test_the_framings_the_rules_are_tested_on_show_no_hint(name):
    # The demonstration opens on under a second of a front-quarter shot before it cuts to the side, which
    # reads as turned to the camera picture by picture but is too short to show.
    f = Framing("side")
    assert {f.update(t, lm, shape) for t, lm, shape in pictures(name)} == {None}


def test_a_camera_that_cuts_off_the_feet_says_so_soon_and_through_the_whole_stroke():
    # The rower's goal, 2026-12-22: the leg rules work from two turned laptops, which takes both cameras seeing the
    # feet. On the next day's rows the side camera cut them off, and its page showed no hint for 51% and 97% of the
    # rowing: the model's guess at a cut-off ankle strays in and out of the picture within every stroke, so the same
    # hint hardly ever held for a full second.
    f = Framing("side")
    shown = [(t, f.update(t, lm, shape)) for t, lm, shape in pictures("navy-ankles-cut")]
    assert shown[-1][0] > 8.0  # two strokes
    assert {h for t, h in shown if t >= 2.0} == {framing.DOWN}


def test_a_hint_waits_a_second_to_show_and_clears_within_a_strokes_time():
    # The camera turned mid-row: cut off at the left for two seconds, then the whole body, side-on, from the
    # demonstration's cut to the side (1.0 s into its clip).
    f = Framing("side")
    shown = [(t, f.update(t, lm, shape)) for t, lm, shape in pictures("framing-cut-left")]
    switch = shown[-1][0] + 1 / 30
    shown += [(switch + t - 1.0, f.update(switch + t - 1.0, lm, shape))
              for t, lm, shape in pictures("navy-demo-stroke") if t >= 1.0]
    first = next(t for t, h in shown if h == framing.LEFT)
    cleared = next(t for t, h in shown if t > first and h is None)
    assert first == pytest.approx(1.0, abs=0.1)
    assert 0 < cleared - switch < STROKE_S
