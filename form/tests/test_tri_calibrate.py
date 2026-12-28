"""Intent (the rower, 2026-12-22): "I don't really want to have to deal with calibrating the camera. We need to find
another way to do that." Where the two laptops stand is worked out from the rowing they filmed, again when one was
moved, and never from something that is not rowing. Expected directions and lags are the ones typed into tririg's cameras."""

import json
import math
import pickle

import numpy as np
import pytest

from rowform.tri.calibrate import CalibrationError, Rig, SpotsError, place
from tririg import FRONT_LEFT, FRONT_RIGHT, SQUARE, Laptop, depth_of, film, rower, true_rig

NOISE_PX = 2.5  # how far a pose model's joints jitter on a 1280-pixel picture


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def front(body):
    return film(body, FRONT_LEFT, "front45", NOISE_PX, delay_s=0.12, seed=2)


@pytest.mark.parametrize("side", [SQUARE, FRONT_RIGHT])
def test_half_a_minute_of_rowing_tells_which_way_both_laptops_face_and_how_late_the_front_one_stamps(body, front, side):
    rig = place(film(body, side, "side", NOISE_PX), front)
    assert rig.facing_deg("side") == pytest.approx(side.facing, abs=4.0)
    assert rig.facing_deg("front45") == pytest.approx(-135.0, abs=4.0)
    assert rig.lag_s == pytest.approx(0.12, abs=0.01)


@pytest.mark.parametrize("side, front", [
    (Laptop(60.0), Laptop(-105.0)),  # behind the rower on the right, and nearly square on the left
    (Laptop(-90.0), Laptop(-135.0)),  # straight ahead of the rower, where no stroke goes across the picture
    (Laptop(-45.0, above=0.6), Laptop(-135.0, above=0.6)),  # both on tables, looking down
    (Laptop(150.0, above=0.6), Laptop(-45.0, above=0.6)),  # the two swapped: this one behind on the left
], ids=["behind", "ahead", "on tables", "swapped"])
def test_the_laptops_are_found_wherever_the_rower_puts_them(body, side, front):
    # The rower, 2026-12-24, on where the two laptops stand: "Allow it to be configurable based on whatever I want".
    rig = place(film(body, side, "side", NOISE_PX), film(body, front, "front45", NOISE_PX, seed=2))
    assert rig.facing_deg("side") == pytest.approx(side.facing, abs=4.0)
    assert rig.facing_deg("front45") == pytest.approx(front.facing, abs=4.0)


def test_each_laptop_is_found_with_its_angle_in_radians_and_its_z(body):
    # The rower, 2026-12-27, on the place each laptop works out: "get the Z index in there as well, not just the
    # radians". z is how far in front of the laptop the rower's hips are, along its line of sight.
    side, front = Laptop(-30.0, away=1.6), Laptop(-130.0, away=2.3, above=0.5)
    rig = place(film(body, side, "side", NOISE_PX), film(body, front, "front45", NOISE_PX, seed=2))
    for view, laptop in (("side", side), ("front45", front)):
        assert math.radians(rig.facing_deg(view)) == pytest.approx(math.radians(laptop.facing), abs=0.07)
        assert rig.depth_m(view) == pytest.approx(depth_of(body, laptop), abs=0.05)


def test_a_laptop_moved_since_the_last_placing_is_found_where_it_stands_now(body, front):
    before = true_rig(body, SQUARE, FRONT_LEFT, 0.12)
    rig = place(film(body, FRONT_RIGHT, "side", NOISE_PX), front, near=before)
    assert rig.facing_deg("side") == pytest.approx(-45.0, abs=4.0)


def test_getting_off_and_walking_away_does_not_bend_where_the_laptops_are_found(body):
    # Eight strokes, then the rower stands a metre behind the machine and half a metre off the rail.
    off = np.repeat(body[:1] + [-1.0, 0.2, 0.5], 300, axis=0)
    both = np.concatenate([body, off])
    rig = place(film(both, FRONT_RIGHT, "side", NOISE_PX), film(both, FRONT_LEFT, "front45", NOISE_PX, seed=2))
    assert rig.facing_deg("side") == pytest.approx(-45.0, abs=4.0)
    assert rig.facing_deg("front45") == pytest.approx(-135.0, abs=4.0)


def test_someone_sitting_still_places_nothing(body):
    still = np.repeat(body[:1], len(body), axis=0)
    with pytest.raises(CalibrationError, match="less than 15 seconds of rowing"):
        place(film(still, SQUARE, "side", NOISE_PX), film(still, FRONT_LEFT, "front45", NOISE_PX))


@pytest.mark.parametrize("front, move", [(Laptop(-20.0), "farther round"), (Laptop(-175.0), "to the side")],
                         ids=["side by side", "face to face"])
def test_two_laptops_whose_views_cannot_be_read_together_say_which_way_to_move_one(body, front, move):
    with pytest.raises(SpotsError) as refused:
        place(film(body, SQUARE, "side", NOISE_PX), film(body, front, "front45", NOISE_PX, seed=2))
    # The hub reads the error on the far side of a process.
    assert move in pickle.loads(pickle.dumps(refused.value)).advice


def test_a_rig_saved_and_read_back_is_the_same_rig(body, tmp_path):
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT, 0.12)
    back = Rig.load(rig.save(tmp_path / "rig.json"))
    assert back.facing_deg("side") == pytest.approx(-45.0) and back.facing_deg("front45") == pytest.approx(-135.0)
    assert np.allclose(back.T, rig.T) and back.size == rig.size and back.lag_s == 0.12
    assert back.middle_m == rig.middle_m and back.half_m == rig.half_m and back.hips_m == rig.hips_m
    assert all(np.allclose(back.K[v], rig.K[v]) for v in ("side", "front45"))
    assert Rig.load(tmp_path / "missing.json") is None


def test_a_rig_saved_before_the_hips_were_kept_still_places_both_laptops(body, tmp_path):
    # The hub's computer holds such a rig, which the next row starts from when neither laptop has moved.
    saved = true_rig(body, FRONT_RIGHT, FRONT_LEFT, 0.12).to_dict()
    del saved["hips_m"]
    (tmp_path / "rig.json").write_text(json.dumps(saved))
    back = Rig.load(tmp_path / "rig.json")
    assert back.facing_deg("side") == pytest.approx(-45.0) and back.depth_m("side") is None
