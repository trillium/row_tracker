"""Intent (the rower, 2026-12-22): with the right-hand laptop turned to 45 degrees all seven rules keep working,
read from both views together; and "keep the current 90-degree side view working until the 3D angles are proven
against it". The body and the cameras are tririg's."""

import json
from dataclasses import replace

import numpy as np
import pytest

from rowfixtures import navy_row
from rowform.join.session import join_row
from rowform.rules import RULES
from rowform.track import JOINT_NAMES, PoseTrack
from rowform.tri import judge
from tririg import FRONT_LEFT, FRONT_RIGHT, H, SQUARE, W, Laptop, film, rower


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def front(body):
    return film(body, FRONT_LEFT, "front45", 2.5, delay_s=0.12, seed=2)


@pytest.fixture(scope="module")
def turned(body, front):
    return join_row(film(body, FRONT_RIGHT, "side", 2.5), front, []).to_dict()


@pytest.fixture(scope="module")
def square(body, front):
    return join_row(film(body, SQUARE, "side", 2.5), front, []).to_dict()


def true_side_view(body):
    """The body's own joints drawn flat, as a camera square to it and endlessly far away would see them."""
    t = film(body, SQUARE, "side").t
    xy = np.stack([body[: len(t), :, 0], -body[: len(t), :, 1]], -1) * 500
    xy = xy + [W / 2, H / 2] - np.nanmedian(xy.reshape(-1, 2), axis=0)
    return PoseTrack(t, xy, np.where(np.isfinite(xy[..., 0]), 0.9, 0.0), np.full(xy.shape[:2] + (3,), np.nan), W, H,
                     {"t0": "0", "view": "side"})


def verdicts(data):
    keys = [key for _, key, _ in RULES]
    return [[next(r["status"] for r in s["views"]["side"]["rules"] if r["key"] == key) for key in keys]
            for s in data["strokes"]]


def checks(data):
    """Every measured check of the seven rules, stroke by stroke: which it is, and whether the stroke met it."""
    keys = [key for _, key, _ in RULES]
    return {(s["number"], r["key"], c["name"]): c["ok"] for s in data["strokes"] for r in s["views"]["side"]["rules"]
            if r["key"] in keys for c in r["checks"] if c["value"] is not None}


def test_with_both_laptops_at_45_degrees_the_seven_rules_say_what_a_perfect_side_view_says(body, turned):
    assert turned["views"]["side"]["angles"]["angles"] == "both cameras"
    want, got = checks(join_row(true_side_view(body), None, []).to_dict()), checks(turned)
    assert {key for _, key, _ in want} == {key for _, key, _ in RULES}
    assert 0.3 < np.mean(list(want.values())) < 0.7  # the clips show mistakes and sound strokes: neither answer is free
    assert np.mean([got.get(which) == ok for which, ok in want.items()]) > 0.95
    json.dumps(turned)  # the page and the report read it as plain JSON


def test_a_square_side_camera_is_judged_from_its_own_picture_with_the_built_view_measured_beside_it(body, square):
    angles = square["views"]["side"]["angles"]
    assert angles["angles"] == "side camera"
    alone = join_row(film(body, SQUARE, "side", 2.5), None, []).to_dict()
    assert verdicts(square) == verdicts(alone)
    beside = angles["built_view"]
    assert beside["rules"]["catch"]["strokes"] == 8 and set(beside["rules"]) == {key for _, key, _ in RULES}
    lean = next(m for name, m in beside["measures"].items() if name.startswith("catch: torso"))
    assert lean["strokes"] == 8 and abs(lean["off"]) < 3.0


def test_the_hip_angle_is_judged_wherever_both_cameras_were_placed(turned, square):
    for data in (turned, square):
        hips = [r for s in data["strokes"] for r in s["views"]["side"]["rules"] if r["key"] == "hip_hinge"]
        assert len(hips) == 8 and "skip" not in {r["status"] for r in hips}


def test_a_joined_row_compares_left_and_right_from_where_it_found_the_cameras(turned, square):
    # The body's halves move as one; the first real two-camera row (2026-12-22) failed 420 of 440 strokes on timing.
    for data in (turned, square):
        by_key = [{r["key"]: r["status"] for r in s["views"]["front45"]["rules"]} for s in data["strokes"]]
        assert [(s["lr_timing"], s["hands_level"]) for s in by_key] == [("pass", "pass")] * 8


def test_a_turned_side_camera_with_no_second_view_is_not_judged_rather_than_judged_wrong(body):
    data = join_row(film(body, FRONT_RIGHT, "side", 2.5), None, []).to_dict()
    assert data["views"]["side"]["angles"]["angles"] == "not judged"
    body_rules = [v[:4] for v in verdicts(data)]  # rules 1 to 4 read the body's angles
    assert {status for row in body_rules for status in row} == {"skip"}
    assert any("stands at an angle" in w for w in data["warnings"])


def filmed_from_two_places(body, before, after, view):
    """The eight strokes twice over, the laptop moved between the two times."""
    first, then = film(body, before, view, 2.5, seed=len(view)), film(body, after, view, 2.5, seed=len(view))
    half = int(np.searchsorted(first.t, navy_row().t[-1]))
    return replace(first, xy=np.concatenate([first.xy[:half], then.xy[half:]]))


def test_laptops_moved_in_the_middle_of_a_row_are_read_from_where_they_stood_before_and_after(body, monkeypatch):
    monkeypatch.setattr(judge, "BLOCK_S", 26.5)  # the eight strokes' length; a real row's stretches are minutes
    twice, half = np.concatenate([body, body]), len(body)
    side = filmed_from_two_places(twice, SQUARE, FRONT_RIGHT, "side")
    reading = judge.read_row(side, filmed_from_two_places(twice, FRONT_LEFT, Laptop(-115.0), "front45"))
    assert reading.source == "both cameras"
    k, back = reading.kinematics, body[:, JOINT_NAMES.index("right_shoulder")] - body[:, JOINT_NAMES.index("right_hip")]
    lean = np.degrees(np.arctan2(back[:, 0], back[:, 1]))
    for start in (0, half):
        off = k.lean[start : start + half - 1] - lean[: half - 1]
        assert np.nanmedian(np.abs(off)) < 3.0


def test_backs_read_from_the_film_are_not_put_on_strokes_the_side_camera_did_not_judge(body, front, turned):
    kept = {s["views"]["side"]["t_catch"]: {"neck_catch": 12.0} for s in turned["strokes"]}
    data = join_row(film(body, FRONT_RIGHT, "side", 2.5), front, [], posture=kept).to_dict()
    assert all(s["views"]["side"]["posture"] != {"neck_catch": 12.0} for s in data["strokes"])
