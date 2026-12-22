"""The neck read again by RTMPose whole-body after the row (rowform.head), on the Navy video's real pictures.

The side view's track comes from RTMPose's body model, whose head points move more than the whole-body
model's under a cap or in dim light, so the hub's record of each stroke's neck comes from the whole-body
model at a few pictures a stroke. fixtures/navy-rtmpose.json holds what it read at the pictures the hub asks
it for; here each picture of the film is stood in for by its time, which the reader looks the reading up by."""

import copy
import json

import numpy as np

from rowform import head
from rowform.track import read_csv

from conftest import FIXTURES


def film(name: str):
    """(track, pictures as the re-score gives them, a reader of RTMPose's recorded readings, the pictures it read)."""
    track = read_csv(FIXTURES / f"{name}.pose.csv")
    readings = {r["t"]: r for r in json.loads((FIXTURES / "navy-rtmpose.json").read_text())[name]}
    read_at = []

    def read(picture, box):
        read_at.append(picture)
        r = readings[picture]
        return np.array(r["points"]), np.array(r["scores"])

    return track, [(float(t), round(float(t), 3)) for t in track.t], read, read_at


def test_the_strokes_neck_comes_from_rtmpose_at_the_catch_and_the_finish(scored):
    k, strokes, results = scored("navy-demo-stroke")
    track, pictures, read, read_at = film("navy-demo-stroke")
    head.reread_necks(results, strokes, k, track, pictures, read)
    s = results[0]
    assert s.posture["neck_from"] == "rtmpose"
    assert {round(float(track.t[strokes[0].catch]), 3), round(float(track.t[strokes[0].finish]), 3)} <= set(read_at)
    # By eye the head stays near upright: behind the forward-leaning torso's line at the catch, well ahead of
    # the torso lying back at the finish (as test_posture reads the track's neck).
    assert s.posture["catch"]["neck"] < 0
    assert s.posture["finish"]["neck"] > 40
    assert s.posture["neck_forward_most"] >= s.posture["finish"]["neck"]


def test_rtmpose_reads_a_few_pictures_a_stroke(scored):
    # The whole-body model took about a third of a second a picture on the hub's computer: a few a stroke.
    k, strokes, results = scored("navy-lunge")
    track, pictures, read, read_at = film("navy-lunge")
    read_count = head.reread_necks(results, strokes, k, track, pictures, read)
    assert len(results) == 2
    assert read_count == len(read_at) == len(set(read_at)) <= 3 * len(results)
    assert all(r.posture["neck_from"] == "rtmpose" and r.posture["catch"]["neck"] is not None for r in results)


def test_a_film_without_the_pictures_keeps_the_tracks_necks(scored):
    # The re-score's film is gone or holds none of the strokes' pictures: the session keeps what it had.
    k, strokes, results = scored("navy-demo-stroke")
    before = copy.deepcopy(results[0].posture)
    track, _, read, _ = film("navy-demo-stroke")
    assert head.reread_necks(results, strokes, k, track, [], read) == 0
    assert results[0].posture == before
