"""Intent (the rower, 2026-12-22): "I want the math for the two side views": with a laptop at 45 degrees on each
side, both views together give the square side view the seven rules read. The body is tririg's; every expected angle
is worked out from its joints before a camera sees them."""

import numpy as np
import pytest

from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.tri.calibrate import RigMismatch, place
from rowform.tri.sideview import build_side_view
from rowform.track import JOINT_NAMES
from tririg import FRONT_LEFT, FRONT_RIGHT, angle_at, film, rower, true_rig

LAG = 0.12


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def views(body):
    return film(body, FRONT_RIGHT, "side", 2.5), film(body, FRONT_LEFT, "front45", 2.5, delay_s=LAG, seed=2)


def right(body, name):
    return body[:, JOINT_NAMES.index(f"right_{name}")]


def off_at_catch_and_finish(k, body):
    """How far each stroke's torso and knee at the catch and finish, and its length, are from the body's own."""
    strokes = segment(k.handle_cm)
    assert len(strokes) == 8
    c, f = [s.catch for s in strokes], [s.finish for s in strokes]
    back = right(body, "shoulder") - right(body, "hip")
    lean, knee = np.degrees(np.arctan2(back[:, 0], back[:, 1])), angle_at(body, "hip", "knee", "ankle")
    hands = right(body, "wrist")[:, 0] * 100
    return {"lean at the catch": k.lean[c] - lean[c], "lean at the finish": k.lean[f] - lean[f],
            "knee at the catch": k.knee[c] - knee[c], "knee at the finish": k.knee[f] - knee[f],
            "length": (np.abs(k.handle_cm[f] - k.handle_cm[c]) / np.abs(hands[f] - hands[c]) - 1) * 100}


def test_two_laptops_at_45_degrees_give_each_strokes_angles_and_length_which_the_side_one_alone_does_not(body, views):
    side, front = views
    rig = place(side, front)
    built = off_at_catch_and_finish(compute(build_side_view(rig, side, front, rig.lag_s)), body)
    for name, off in built.items():  # degrees, and per cent of the length
        assert abs(np.median(off)) < 3.0, name
    alone = off_at_catch_and_finish(compute(side), body)
    assert abs(np.median(alone["lean at the finish"])) > 10


def test_an_arm_the_front_left_laptop_cannot_see_is_still_read_from_the_other_three_sightings(body, views):
    side, front = views[0], film(body, FRONT_LEFT, "front45", 2.5, delay_s=LAG, seed=2)
    front.vis[:, JOINT_NAMES.index("right_wrist")] = 0.0  # behind the body
    k = compute(build_side_view(true_rig(body, FRONT_RIGHT, FRONT_LEFT), side, front, LAG))
    assert abs(np.median(off_at_catch_and_finish(k, body)["length"])) < 3.0


def test_moments_only_one_laptop_filmed_are_left_blank_not_guessed(body, views):
    side, front = views
    half = front.slice(0, len(front) // 2)
    built = build_side_view(true_rig(body, FRONT_RIGHT, FRONT_LEFT), side, half, LAG)
    hands = built.joint("right_wrist")[:, 0]
    seen = side.t < half.t[-1] - LAG - 0.05
    assert np.isfinite(hands[seen]).mean() > 0.95 and np.isnan(hands[side.t > half.t[-1] - LAG + 0.05]).all()


def test_a_rig_fitted_on_pictures_of_another_size_is_not_used(body, views):
    rig = true_rig(body, FRONT_RIGHT, FRONT_LEFT)
    rig.size["front45"] = (1920, 1080)
    with pytest.raises(RigMismatch, match="1920x1080"):
        build_side_view(rig, *views, LAG)
