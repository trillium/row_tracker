"""Moments a hand goes to the lower back (rowform.moments): never found while the hands are on the handle,
and the rower's answer kept with the moment it answers.

There is no public-domain recording of a hand on a lower back seen from the side to read here, so what a
real hold reads like is not tested; see form/README.md."""

import json

import cv2
import numpy as np
import pytest

from rowform import moments
from rowform.moments import GIF_FPS, GIF_WIDTH, Moment, MomentsFile
from rowform.track import read_csv

from conftest import FIXTURES

ROWING = ("navy-demo-stroke", "navy-lunge", "navy-back-early", "navy-knees-early")


@pytest.mark.parametrize("name", ROWING)
def test_rowing_never_reads_as_a_hand_on_the_back(name):
    # The brief: hand-to-back alone is noisy, so it must at least stay quiet through every stroke. At each
    # finish the elbows pass behind the body while the hands stay at the ribs, in front of it; the wrist
    # hidden behind the body, and the demonstration's first frames (the last of a front-on shot), each
    # stray behind it for a frame or two.
    assert moments.find(read_csv(FIXTURES / f"{name}.pose.csv")) == []


def test_a_row_without_moments_leaves_no_file(tmp_path):
    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    assert moments.save(tmp_path / "row.pose.csv", track, frames=None) is None
    assert not list(tmp_path.iterdir())


def _stored(tmp_path) -> MomentsFile:
    # What the hub keeps after a row with one moment: 12 min 34 s in, a GIF beside the file.
    data = MomentsFile("20261222T070500-hub-side.pose.csv", 1_797_951_900.0,
                       [Moment(1, 754.2, 757.6, "right", 14.0, 9.5, "20261222T070500-hub-side.moment-01.gif")])
    data.write(tmp_path / "20261222T070500-hub-side.moments.json")
    return data


def test_an_answer_is_kept_with_its_moment(tmp_path):
    # The captain: "after the rowing session is over, it can ask me if during this part ... I was
    # experiencing back pain", and the answer is stored with the event to use later.
    _stored(tmp_path)
    assert moments.waiting(tmp_path) == 1
    moments.answer(tmp_path, "20261222T070500-hub-side.moments.json", 1, "yes")
    kept = json.loads((tmp_path / "20261222T070500-hub-side.moments.json").read_text())
    assert kept["moments"][0]["answer"] == "yes" and kept["moments"][0]["answered_at"]
    assert kept["moments"][0]["start"] == 754.2  # the moment itself is untouched
    assert moments.waiting(tmp_path) == 0


@pytest.mark.parametrize("file_name, number, value", [
    ("20261222T070500-hub-side.moments.json", 1, "maybe"),
    ("20261222T070500-hub-side.moments.json", 2, "no"),
    ("../20261222T070500-hub-side.moments.json", 1, "no"),
    ("20261222T070500-hub-side.pose.csv", 1, "no"),
])
def test_an_answer_that_names_nothing_kept_is_refused(tmp_path, file_name, number, value):
    _stored(tmp_path)
    with pytest.raises(ValueError):
        moments.answer(tmp_path, file_name, number, value)
    assert moments.waiting(tmp_path) == 1


def picture(i: int) -> np.ndarray:
    """A rendered 640x360 picture, as the hub's pipeline tests draw them: a block moving right on a wall."""
    img = np.full((360, 640, 3), 200, np.uint8)
    x = 40 + i
    img[100:260, x : x + 60] = (40, 40, 160)
    return img


def test_a_moments_gif_shows_from_just_before_the_hand_arrives(tmp_path):
    # 2 s before the hand reached the back to 1 s after it left, 8 pictures a second, 360 wide.
    film = [(i / 30, picture(i)) for i in range(30 * 12)]
    m = Moment(1, 5.0, 7.5, "left", None, None)
    pictures = moments.clip_frames(iter(film), [m])[1]
    assert len(pictures) == pytest.approx((7.5 + 1.0 - (5.0 - 2.0)) * GIF_FPS, abs=1)
    assert moments.write_gif(pictures, tmp_path / "m.gif")
    ok, anim = cv2.imreadanimation(str(tmp_path / "m.gif"))
    assert ok and len(anim.frames) == len(pictures)
    assert anim.frames[0].shape[1] == GIF_WIDTH
