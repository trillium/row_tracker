"""Intent (ROT-27, captain's 3D answer): triangulate both views' joints into 3D, judge true 3D knee, hip and
elbow angles in place of the flat ones, and warn when a camera's view shifts so a recalibration is due.
A second camera is made from the real Navy rowing readings (tririg.body_tracks): its expected angles are the
Navy body's own MediaPipe world-coordinate angles, read before any camera model touches them."""

import numpy as np
import pytest

from rowfixtures import navy_row
from rowform.join.session import join_row
from rowform.kinematics import _angle
from rowform.tri.angles import angle3, body_angles, drift_px, triangulate
from rowform.tri.calibrate import calibrate
from rowform.track import JOINT_NAMES
from test_tri_calibrate import detections
from tririg import BOARD_CENTRE, H, W, body_tracks, make_rig


def joint(a, name):
    return a[:, JOINT_NAMES.index(name)]


def true_angles(truth, side):
    return {"knee": angle3(joint(truth, f"{side}_hip"), joint(truth, f"{side}_knee"), joint(truth, f"{side}_ankle")),
            "hip": angle3(joint(truth, f"{side}_shoulder"), joint(truth, f"{side}_hip"), joint(truth, f"{side}_knee")),
            "elbow": angle3(joint(truth, f"{side}_shoulder"), joint(truth, f"{side}_elbow"), joint(truth, f"{side}_wrist"))}


@pytest.fixture(scope="module")
def navy():
    return navy_row()


def test_3d_knee_hip_and_elbow_match_the_bodys_own_angles_within_2_degrees(navy):
    rig = make_rig(135.0)
    side, front, truth = body_tracks(navy, 135.0, noise_px=1.0)
    j = triangulate(rig, side, front, 0.0)
    got, want = body_angles(j, "right"), true_angles(truth, "right")
    for name in ("knee", "hip", "elbow"):
        ok = np.isfinite(got[name])
        assert ok.mean() > 0.9
        assert np.median(np.abs(got[name][ok] - want[name][ok])) < 2.0, name


def test_a_flat_reading_from_the_45_degree_camera_is_far_off_where_3d_is_not(navy):
    rig = make_rig(135.0)
    side, front, truth = body_tracks(navy, 135.0)
    want = true_angles(truth, "right")["knee"]
    flat = _angle(front.joint("right_hip"), front.joint("right_knee"), front.joint("right_ankle"))
    assert np.nanmax(np.abs(flat - want)) > 8.0  # the picture the 3D angles replace
    got = body_angles(triangulate(rig, side, front, 0.0), "right")["knee"]
    assert np.nanmax(np.abs(got - want)) < 0.5


def test_a_rig_calibrated_from_board_pictures_gives_angles_good_to_4_degrees(navy):
    rig = calibrate(detections(70.0), {"side": (W, H), "front45": (W, H)})
    side, front, truth = body_tracks(navy, 70.0, noise_px=1.0, centre=BOARD_CENTRE)
    got, want = body_angles(triangulate(rig, side, front, 0.0), "right"), true_angles(truth, "right")
    for name in ("knee", "hip", "elbow"):
        ok = np.isfinite(got[name])
        assert np.median(np.abs(got[name][ok] - want[name][ok])) < 4.0, name


def test_the_joined_row_judges_with_3d_angles_and_adds_the_hip_rule(navy):
    rig = make_rig(135.0)
    side, front, truth = body_tracks(navy, 135.0, noise_px=1.0)
    session = join_row(side, front, [], rig=rig)
    data = session.to_dict()
    assert data["views"]["side"]["angles"]["angles"] == "3d"
    assert data["views"]["side"]["angles"]["drift_px"] < 3.0
    assert not [w for w in data["warnings"] if "shifted" in w]
    keys = [r["key"] for r in data["strokes"][0]["views"]["side"]["rules"]]
    assert keys[-1] == "hip_hinge" and len(keys) == 8
    assert data["summary"]["rules"]["hip_hinge"]["pass"] + data["summary"]["rules"]["hip_hinge"]["fail"] > 0
    finish = data["strokes"][0]["views"]["side"]
    knee = next(c for r in finish["rules"] if r["key"] == "finish" for c in r["checks"] if c["name"] == "knee")
    flat = join_row(side, front, [], rig=None).to_dict()["strokes"][0]["views"]["side"]
    flat_knee = next(c for r in flat["rules"] if r["key"] == "finish" for c in r["checks"] if c["name"] == "knee")
    assert knee["value"] != flat_knee["value"]  # the knee rule read the other angle
    assert "hip_hinge" not in [r["key"] for r in flat["rules"]]


def test_a_camera_pitched_3_degrees_after_calibration_warns_and_judges_flat(navy):
    rig = make_rig(135.0)
    side, front, _ = body_tracks(navy, 135.0, noise_px=1.0, tilt_deg=3.0)
    assert drift_px(triangulate(rig, side, front, 0.0)) > 20.0
    data = join_row(side, front, [], rig=rig).to_dict()
    info = data["views"]["side"]["angles"]
    assert info["angles"] == "flat" and info["recalibrate"] is True
    assert any("shifted since the last calibration" in w for w in data["warnings"])
    assert len(data["strokes"][0]["views"]["side"]["rules"]) == 7


def test_pose_noise_alone_does_not_raise_the_recalibration_warning(navy):
    rig = make_rig(135.0)
    side, front, _ = body_tracks(navy, 135.0, noise_px=4.0)
    assert drift_px(triangulate(rig, side, front, 0.0)) < 6.0
    assert not [w for w in join_row(side, front, [], rig=rig).to_dict()["warnings"] if "shifted" in w]


def test_a_rig_for_another_picture_size_is_not_used_and_says_so(navy):
    rig = make_rig(135.0)
    rig.size = {"side": (1920, 1080), "front45": (1920, 1080)}
    side, front, _ = body_tracks(navy, 135.0)
    data = join_row(side, front, [], rig=rig).to_dict()
    assert data["views"]["side"]["angles"]["angles"] == "flat"
    assert any("does not fit this row" in w and "1920x1080" in w for w in data["warnings"])


def test_a_row_with_no_rig_is_judged_flat_without_a_warning(navy):
    side, front, _ = body_tracks(navy, 135.0)
    data = join_row(side, front, []).to_dict()
    assert data["views"]["side"]["angles"] == {"angles": "flat", "reason": "no calibration"}
    assert not [w for w in data["warnings"] if "3D" in w or "calibrat" in w]
