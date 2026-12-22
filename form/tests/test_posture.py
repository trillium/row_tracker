"""Posture from the side view (rowform.posture) on real pictures: the torso's hinge and the neck through the
Navy demonstration stroke and its lunge at the catch, and the back's curve where a lifting video holds the
back flat and then rounds it. Expected values were read by eye from the video frames (fixtures/README.md)."""

import cv2
import numpy as np

from rowform.posture import back_bend, back_outline, facing, frame_posture
from rowform.track import read_csv

from conftest import FIXTURES


def pictures(name: str) -> tuple:
    """(track, landmarks (N, J, 6) as the pose reader gives them, video seconds)."""
    track = read_csv(FIXTURES / f"{name}.pose.csv")
    lm = np.concatenate([track.xy, track.vis[:, :, None], track.world], axis=2)
    return track, lm, track.t + float(track.meta["start"])


def test_the_hinge_leans_forward_at_the_catch_and_back_at_the_finish(scored):
    # The captain: "my back hinges". By eye the torso leans about 30° toward the feet at the catch (101.2 s)
    # and about 40° back at the finish (104.6 s).
    p = scored("navy-demo-stroke")[2][0].posture
    assert 20 < p["catch"]["hinge"] < 45
    assert -60 < p["finish"]["hinge"] < -30


def test_lunging_at_the_catch_leans_further_forward_than_the_demonstration(scored):
    demo = scored("navy-demo-stroke")[2][0].posture["catch"]["hinge"]
    lunges = [r.posture["catch"]["hinge"] for r in scored("navy-lunge")[2]]
    assert len(lunges) == 2 and min(lunges) > demo + 3


def test_the_head_stays_up_while_the_torso_hinges(scored):
    # By eye the head stays near upright through the stroke: behind the torso's line at the catch, where the
    # torso leans forward, and well ahead of it at the finish, where the torso lies back.
    p = scored("navy-demo-stroke")[2][0].posture
    assert p["catch"]["neck"] < 0
    assert p["finish"]["neck"] > 40


def test_one_live_picture_reads_the_torso_lying_back_at_the_finish():
    # The live views show the newest picture's hinge and no neck, which RTMPose reads after the row (test_head):
    # MediaPipe's side-view ear point is too unsteady. By eye the torso lies about 40° back at 104.57 s.
    _, lm, seconds = pictures("navy-demo-stroke")
    finish = frame_posture(lm[int(np.argmin(np.abs(seconds - 104.57)))])
    assert finish.keys() == {"hinge"} and -60 < finish["hinge"] < -30


def test_a_body_bent_over_with_its_head_hanging_faces_the_way_it_does():
    # Bent over to lift, the woman faces right in every picture while her nose hangs below her ears. Read in x
    # alone, the nose fell behind the ears in 107 of 216 and the back's outline was looked for in
    # front of the body.
    _, lm, seconds = pictures("lifting-flat-then-rounded")
    assert {facing(lm[i]) for i in np.flatnonzero((seconds >= 31.5) & (seconds <= 40.5))} == {1}


def test_the_outline_of_a_rounded_back_bows_out_behind():
    # The video's "Don't do this" picture at 38.5 s: the body mask the model gave with it, and its landmarks.
    track, lm, seconds = pictures("lifting-flat-then-rounded")
    mask = cv2.imread(str(FIXTURES / "lifting-rounded-38.5s.mask.png"), cv2.IMREAD_GRAYSCALE) / 255.0
    outline = back_outline(mask, lm[int(np.argmin(np.abs(seconds - 38.5)))])
    assert np.isfinite(outline).sum() >= 7
    assert back_bend(outline)[0] > 10


def test_the_back_reads_rounder_where_the_lifting_video_rounds_it():
    # The captain: "This thing could potentially actually track my posture pretty well." The captions call the
    # back "neutral or flat" from 31.5 to 35.5 s and show it rounded from 36.5 to 40.5 s.
    track, _, seconds = pictures("lifting-flat-then-rounded")
    bend = back_bend(track.back)
    flat = np.nanmedian(bend[(seconds >= 31.5) & (seconds <= 35.5)])
    rounded = np.nanmedian(bend[(seconds >= 36.5) & (seconds <= 40.5)])
    assert rounded > 10 and rounded - flat > 15
