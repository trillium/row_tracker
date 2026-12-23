"""Intent (ROT-27, captain's 3D answer): calibrate both cameras from a printed ChArUco board seen by both.
The rig is a typed one (tririg.py): its baseline and focal length are the expected values."""

import numpy as np
import pytest

from rowform.tri.calibrate import CalibrationError, Detection, Rig, calibrate, detect, mark_still
from tririg import BOARD_CENTRE, F, H, W, board_views, make_rig


def detections(around_deg: float, n: int = 30, noise: float = 2.0, still: bool = True, seed: int = 3):
    rng = np.random.default_rng(seed)
    out = {"side": [], "front45": []}
    for i, (a, b) in enumerate(board_views(around_deg, n, seed)):
        for view, img in (("side", a), ("front45", b)):
            noisy = np.clip(img.astype(float) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
            d = detect(noisy, 1000.0 + 100.0 * i)
            if d is not None:
                d.still = still
                out[view].append(d)
    return out


def test_two_cameras_70_degrees_apart_calibrate_to_their_true_baseline_and_focal_length():
    truth = make_rig(70.0, BOARD_CENTRE)
    rig = calibrate(detections(70.0), {"side": (W, H), "front45": (W, H)})
    assert rig.baseline_m == pytest.approx(truth.baseline_m, rel=0.03)
    for view in ("side", "front45"):
        assert rig.K[view][0, 0] == pytest.approx(F, rel=0.06)
        assert rig.rms_px[view] < 1.0
    assert rig.stereo_rms_px < 1.0
    assert np.allclose(rig.R, truth.R, atol=0.03)
    assert np.allclose(rig.T.reshape(3), truth.T.reshape(3), atol=0.05 * truth.baseline_m)


def test_a_rig_saved_and_read_back_is_the_same_rig(tmp_path):
    rig = make_rig(70.0)
    rig.dist = {"side": np.array([0.11, -0.07, 0.001, -0.002, 0.03]), "front45": np.array([-0.2, 0.05, 0.0, 0.004, 0.0])}
    rig.save(tmp_path / "rig.json")
    back = Rig.load(tmp_path / "rig.json")
    assert np.allclose(back.R, rig.R) and np.allclose(back.T, rig.T) and back.size == rig.size
    for view in ("side", "front45"):
        assert np.allclose(back.K[view], rig.K[view]) and np.allclose(back.dist[view], rig.dist[view])
    assert Rig.load(tmp_path / "missing.json") is None


def test_a_board_that_never_stops_moving_gives_no_rig_and_says_to_pause():
    moving = detections(70.0, n=12, still=False)
    with pytest.raises(CalibrationError, match="held still"):
        calibrate(moving, {"side": (W, H), "front45": (W, H)})


def test_one_camera_alone_seeing_the_board_gives_no_rig_and_names_the_camera():
    dets = detections(70.0, n=12)
    dets["front45"] = dets["front45"][:3]
    with pytest.raises(CalibrationError, match="front45 camera saw the board 3 times"):
        calibrate(dets, {"side": (W, H), "front45": (W, H)})


def test_a_view_counts_as_still_only_when_the_board_moved_under_2_5_px_since_its_last_detection():
    ids = np.arange(12)
    xy = np.random.default_rng(0).uniform(100, 600, (12, 2))
    first = Detection(0.0, ids, xy)
    mark_still(None, first)
    assert not first.still
    nudged = Detection(100.0, ids, xy + 1.0)
    mark_still(first, nudged)
    assert nudged.still
    jumped = Detection(200.0, ids, xy + 8.0)
    mark_still(nudged, jumped)
    assert not jumped.still

