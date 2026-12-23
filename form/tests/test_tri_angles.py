"""Intent: any one thing both laptops see becomes a point in space, for the 3D body on the rowing site and for the
hands. The body and the cameras are tririg's: every expected place and angle is the body's own."""

import json

import numpy as np
import pytest

from conftest import FIXTURES
from rowform.track import JOINT_NAMES
from rowform.tri.angles import triangulate, triangulate_points
from tririg import FRONT_LEFT, FRONT_RIGHT, H, W, film, middle_of, rower, true_rig

JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


@pytest.fixture(scope="module")
def body():
    return rower()


@pytest.fixture(scope="module")
def rig(body):
    return true_rig(body, FRONT_RIGHT, FRONT_LEFT)


def in_side_camera(body):
    R, C = FRONT_RIGHT.pose(middle_of(body))
    return (body - C) @ R.T


def test_a_thing_both_cameras_see_is_put_where_it_is(body, rig):
    where = in_side_camera(body)[::50, JOINT_NAMES.index("right_wrist")]
    pixels = []
    for laptop in (FRONT_RIGHT, FRONT_LEFT):
        R, C = laptop.pose(middle_of(body))
        p = (body[::50, JOINT_NAMES.index("right_wrist")] - C) @ R.T
        pixels.append(p[:, :2] / p[:, 2:] * laptop.K[0, 0] + laptop.K[:2, 2])
    pixels[1][0] = np.nan  # one the second camera did not see
    pixels[0][1], pixels[1][1] = [-600, H / 2], [W + 600, H / 2]  # one whose lines of sight meet behind the cameras
    xyz, miss = triangulate_points(rig, *pixels)
    assert np.isnan(xyz[:2]).all() and np.isnan(miss[:2]).all()
    assert np.allclose(xyz[2:], where[2:], atol=1e-3) and (miss[2:] < 0.01).all()


def test_a_skeleton_from_free_running_cameras_is_within_3_centimetres_joint_by_joint(body, rig):
    """The front laptop's stamps follow a camera page's own intervals (fixtures/navy-browser-kp.jsonl, 25 to 43 ms)
    with every thirtieth picture missing, as when its model was busy."""
    kept = [json.loads(line)["t"] for line in (FIXTURES / "navy-browser-kp.jsonl").read_text().splitlines()]
    gaps, stamps = np.diff(kept)[1:] / 1000.0, [0.01]
    side = film(body, FRONT_RIGHT, "side", noise_px=2.5)
    while stamps[-1] < side.t[-1]:
        i = len(stamps)
        stamps.append(stamps[-1] + gaps[i % len(gaps)] * (2 if i % 30 == 29 else 1))
    front = film(body, FRONT_LEFT, "front45", noise_px=2.5, delay_s=0.12, stamps=np.array(stamps[:-1]), seed=2)
    j = triangulate(rig, side, front, 0.12)
    truth = in_side_camera(body)[: len(side)]
    for name in JOINTS:
        i = JOINT_NAMES.index(f"right_{name}")
        off = np.linalg.norm(j.xyz[:, i] - truth[:, i], axis=1)
        assert np.isfinite(off).mean() > 0.9, name
        assert np.nanmedian(off) < 0.03, name
    assert np.isnan(j.xyz[:, JOINT_NAMES.index("nose")]).all()  # never seen, so nowhere
