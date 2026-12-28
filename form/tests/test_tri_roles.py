"""Intent (the rower, 2026-12-27): "allow both cameras to load the same link and determine their own viewing angle
because no two machines can physically occupy the same space". Which laptop is the side camera comes from what each
one sees; the laptops tririg films stand where each test types them, so every expected answer is typed."""

import numpy as np
import pytest

from rowform.tri.roles import guess_crossed, rig_crossed
from tririg import FRONT_LEFT, FRONT_RIGHT, SQUARE, Laptop, depth_of, film, rower, true_rig

NOISE_PX = 2.5  # how far a pose model's joints jitter on a 1280-pixel picture


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.mark.parametrize("one, other", [(FRONT_LEFT, SQUARE), (Laptop(150.0, away=2.4, above=0.6), FRONT_RIGHT)],
                         ids=["front left and square", "behind left on a table and front right"])
def test_the_rig_turned_round_is_the_same_two_laptops_seen_from_the_other(body, one, other):
    turned, expected = true_rig(body, one, other, 0.12).swapped(), true_rig(body, other, one, -0.12)
    assert np.allclose(turned.R, expected.R) and np.allclose(turned.T, expected.T)
    assert np.allclose(turned.axes, expected.axes)
    assert turned.middle_m == pytest.approx(expected.middle_m) and turned.lag_s == pytest.approx(-0.12)
    assert np.allclose(turned.hips_m, expected.hips_m)
    for view, laptop in (("side", other), ("front45", one)):
        assert turned.facing_deg(view) == pytest.approx(laptop.facing)
        assert turned.depth_m(view) == pytest.approx(depth_of(body, laptop))
        assert np.allclose(turned.K[view], laptop.K)


@pytest.mark.parametrize("side, front, crossed", [
    (FRONT_LEFT, SQUARE, True),  # the side place went to the laptop at 45 degrees
    (FRONT_RIGHT, Laptop(-160.0), True),  # nearly square on the rower's left side is the side camera too
    (SQUARE, FRONT_LEFT, False),
    (FRONT_RIGHT, FRONT_LEFT, False),  # both 45 degrees round: neither is the better side camera
    (FRONT_RIGHT, Laptop(-140.0), False),  # 5 degrees nearer square is no reason to trade
], ids=["crossed", "square on the left", "right", "both at 45", "nearly the same"])
def test_the_placing_says_when_the_laptops_hold_each_others_places(body, side, front, crossed):
    assert rig_crossed(true_rig(body, side, front)) is crossed


@pytest.mark.parametrize("side, front, crossed", [
    (FRONT_LEFT, SQUARE, True), (SQUARE, FRONT_LEFT, False), (FRONT_RIGHT, FRONT_LEFT, False),
], ids=["crossed", "right", "both at 45"])
def test_each_picture_alone_gives_a_first_guess_before_the_cameras_are_placed(body, side, front, crossed):
    seconds = 10  # under the 15 s of rowing the placing needs
    side_track, front_track = film(body, side, "side", NOISE_PX), film(body, front, "front45", NOISE_PX, seed=2)
    first = [t.slice(0, int(np.searchsorted(t.t, seconds))) for t in (side_track, front_track)]
    assert guess_crossed(*first) is crossed


def test_too_few_poses_guess_nothing(body):
    one, other = film(body, FRONT_LEFT, "side", NOISE_PX), film(body, SQUARE, "front45", NOISE_PX, seed=2)
    assert guess_crossed(one.slice(0, 30), other.slice(0, 30)) is False  # one second of each

