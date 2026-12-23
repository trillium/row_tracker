"""Checked two-camera training labels from a kept row's teacher tracks.

What they are for: training data that improves the live model's accuracy. A joint is kept only where the two views meet
within a few pixels and its limbs keep their length, written back into each camera's pictures as COCO keypoints in
Halpe26 order with the picture times, and each row says per camera how many passed. Two rows' pictures cut off the
rower's feet, so nothing from the knee down counts as checked in those.

The body is the tririg rower (real Navy strokes) filmed by two virtual laptops; what a label should be is what the
same laptop sees with no noise at all."""

import json
from datetime import datetime

import numpy as np
import pytest

from rowform.hub.spool import stamp
from rowform.labels import job
from rowform.labels.checked import check_view
from rowform.track import JOINT_NAMES, write_csv
from tririg import FRONT_LEFT, SQUARE, film, rower, true_rig

DELAY_S = 0.12  # the front-left stamps run this much late
LAPTOPS = {"side": (SQUARE, 0.0), "front45": (FRONT_LEFT, DELAY_S)}
HURT = slice(200, 230)  # a second of side pictures
J = {name: i for i, name in enumerate(JOINT_NAMES)}


@pytest.fixture(scope="module")
def body():
    return rower()


def seen(body, view, noise=1.0, seed=1):
    laptop, delay = LAPTOPS[view]
    return film(body, laptop, view, noise, delay_s=delay, seed=seed)


def checked(body, side, front, view="side"):
    rig = true_rig(body, SQUARE, FRONT_LEFT, DELAY_S)
    own, other = (side, front) if view == "side" else (front, side)
    return check_view(view, own, other, [(slice(0, len(own)), rig)])


def test_labels_fall_where_each_camera_really_sees_the_joint(body):
    side, front = seen(body, "side"), seen(body, "front45", seed=2)
    for view in ("side", "front45"):
        got = checked(body, side, front, view)
        truth = seen(body, view, noise=0.0).xy
        off = np.linalg.norm(got.xy - truth, axis=-1)[got.kept]
        assert got.kept.sum() > 0.8 * got.seen.sum(), got.why
        assert np.median(off) < 1.5 and np.percentile(off, 99) < 4.0  # 1 px of typed noise an axis


def test_a_joint_one_camera_puts_elsewhere_is_left_out_of_both(body):
    side, front = seen(body, "side"), seen(body, "front45", seed=2)
    side.xy[HURT, J["right_wrist"]] += [0.0, 40.0]
    got = checked(body, side, front)
    assert not got.kept[HURT, J["right_wrist"]].any()
    assert got.kept[HURT, J["right_elbow"]].mean() > 0.9
    assert got.why["views_apart"] >= 30
    in_front = checked(body, side, front, "front45")
    assert not in_front.kept[205:225, J["right_wrist"]].any()


def test_a_limb_of_the_wrong_length_is_left_out_though_both_cameras_agree_on_it(body):
    long_arm = body.copy()
    wrist, elbow = J["right_wrist"], J["right_elbow"]
    long_arm[HURT, wrist] += 0.6 * (body[HURT, wrist] - body[HURT, elbow])  # a forearm 40 cm instead of 25
    got = checked(body, seen(long_arm, "side"), seen(long_arm, "front45", seed=2))
    healthy = checked(body, seen(body, "side"), seen(body, "front45", seed=2))
    assert not got.kept[205:225, wrist].any()
    assert got.kept[205:225, elbow].mean() > 0.9
    # The two cameras agree on the long arm as well as on the true one: only its length gives it away.
    assert got.why["views_apart"] <= healthy.why["views_apart"] + 3
    assert got.why["limb_not_steady"] >= healthy.why["limb_not_steady"] + 25


def re_read_row(sessions, body, started_ms, views=("side", "front45")):
    """A row as the re-read leaves it: each camera's teacher track, its kept video's stamps and the record."""
    row = stamp(started_ms)
    (sessions / "video").mkdir(parents=True)
    tracks, stamps = {}, {}
    for seed, view in enumerate(views, 1):
        track = seen(body, view, seed=seed)
        track.meta["t0"] = f"{started_ms / 1000.0:.3f}"
        name = f"{row}-hub-{view}"
        write_csv(track, sessions / f"{name}.teacher.pose.csv")
        tracks[view] = f"{name}.teacher.pose.csv"
        # The kept video holds every picture; the re-read takes every second one.
        every = np.sort(np.concatenate([track.t, track.t + 0.001])) * 1000.0 + started_ms
        (sessions / "video" / f"{name}.timestamps.txt").write_text("".join(f"{s:.3f}\n" for s in every))
        stamps[view] = every
    record = sessions / f"{row}-hub-teacher.json"
    record.write_text(json.dumps({"row": row, "tracks": tracks, "made_at": 1.0}))
    return record, row, stamps


def at(row_stamp):
    return datetime.strptime(row_stamp, "%Y%m%dT%H%M%S").timestamp() * 1000.0


def test_a_row_gets_coco_halpe26_labels_with_their_picture_times_and_a_count_per_camera(body, tmp_path):
    record, row, stamps = re_read_row(tmp_path, body, at("20261223T070000"))
    summary = json.loads(job.label_row(tmp_path, record).read_text())
    assert summary["why_not"] is None and summary["feet_cut_off"] is False
    for view in ("side", "front45"):
        labels = json.loads((tmp_path / "labels" / f"{row}-hub-labels-{view}.json").read_text())
        names = labels["categories"][0]["keypoints"]
        assert (len(names), names[5], names[9], names[13], names[18], names[20], names[24]) == (
            26, "left_shoulder", "left_wrist", "left_knee", "neck", "left_big_toe", "left_heel")
        counts = summary["cameras"][view]
        points = np.array([a["keypoints"] for a in labels["annotations"]]).reshape(-1, 26, 3)
        assert counts["pictures_labelled"] == len(labels["images"]) == len(points) > 100
        assert counts["joints_passed"] == int((points[..., 2] == 2).sum()) > 0.5 * counts["joints"]
        assert counts["joints"] == counts["joints_passed"] + sum(counts["left_out"].values())
        assert not points[:, [1, 2, 17, 18, 19, 22, 23]].any()  # nothing the teacher does not read
        truth = seen(body, view, noise=0.0)
        image, wrist = labels["images"][60], points[60, 9]
        assert image["video"] == f"{row}-hub-{view}.mp4"
        assert image["hub_ms"] == pytest.approx(stamps[view][image["picture"]], abs=0.001)
        i = int(np.argmin(np.abs(truth.t * 1000.0 + at("20261223T070000") - image["hub_ms"])))
        assert wrist[2] == 2
        assert wrist[:2] == pytest.approx(truth.xy[i, J["left_wrist"]], abs=4.0)
        x, y, w, h = labels["annotations"][60]["bbox"]
        assert x <= wrist[0] <= x + w and y <= wrist[1] <= y + h


@pytest.mark.parametrize("row_stamp", ["20261222T201936", "20261222T203505"])
def test_the_rows_that_cut_off_the_feet_get_no_knee_or_ankle_label(body, tmp_path, row_stamp):
    record, row, _ = re_read_row(tmp_path, body, at(row_stamp))
    summary = json.loads(job.label_row(tmp_path, record).read_text())
    assert summary["feet_cut_off"] is True
    for view in ("side", "front45"):
        labels = json.loads((tmp_path / "labels" / f"{row}-hub-labels-{view}.json").read_text())
        points = np.array([a["keypoints"] for a in labels["annotations"]]).reshape(-1, 26, 3)
        assert not points[:, [13, 14, 15, 16, 20, 21, 24, 25]].any()
        assert points[:, [5, 6, 9, 11, 12], 2].any(0).all()  # the body above the cut still counts
        assert summary["cameras"][view]["left_out"]["feet_cut_off"] > 0


def test_a_row_one_camera_filmed_is_counted_as_having_no_labels(body, tmp_path):
    record, row, _ = re_read_row(tmp_path, body, at("20261223T070000"), views=("side",))
    summary = json.loads(job.label_row(tmp_path, record).read_text())
    assert summary["why_not"] == "only one camera filmed this row" and summary["cameras"] == {}
    assert not (tmp_path / "labels").exists()
