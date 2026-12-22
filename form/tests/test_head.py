"""The neck read again by RTMPose after the row (rowform.head), on the Navy video's real pictures.

On the side camera MediaPipe's head points move under a cap (a median 11-13° a stroke with a cap painted
on), RTMPose whole-body's 3-4°, so the hub's record of each stroke's neck comes from RTMPose at a few pictures a
stroke. fixtures/navy-rtmpose.json holds what RTMPose read at the pictures the hub asks it for; here each
picture of the film is stood in for by its time, which the reader looks the reading up by."""

import copy
import json
import zipfile

import numpy as np
import pytest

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
    # the torso lying back at the finish (as test_posture reads MediaPipe's neck).
    assert s.posture["catch"]["neck"] < 0
    assert s.posture["finish"]["neck"] > 40
    assert s.posture["neck_forward_most"] >= s.posture["finish"]["neck"]


def test_rtmpose_reads_a_few_pictures_a_stroke(scored):
    # RTMPose took about a third of a second a picture on the hub's computer: a few a stroke, never the whole film.
    k, strokes, results = scored("navy-lunge")
    track, pictures, read, read_at = film("navy-lunge")
    read_count = head.reread_necks(results, strokes, k, track, pictures, read)
    assert len(results) == 2
    assert read_count == len(read_at) == len(set(read_at)) <= 3 * len(results)
    assert all(r.posture["neck_from"] == "rtmpose" and r.posture["catch"]["neck"] is not None for r in results)


def test_a_film_without_the_pictures_keeps_mediapipes_necks(scored):
    # The re-score's film is gone or holds none of the strokes' pictures: the session keeps what it had.
    k, strokes, results = scored("navy-demo-stroke")
    before = copy.deepcopy(results[0].posture)
    track, _, read, _ = film("navy-demo-stroke")
    assert head.reread_necks(results, strokes, k, track, [], read) == 0
    assert results[0].posture == before


def test_a_model_that_does_not_match_its_published_hash_is_refused(tmp_path):
    """The hub runs this file as a model on the rower's pictures, so an altered copy must never land."""
    altered = tmp_path / "rtmw.zip"
    with zipfile.ZipFile(altered, "w") as z:
        z.writestr(head.MODEL_MEMBER, b"not the published model")
    with pytest.raises(ValueError, match="sha256"):
        head.unpack(altered, tmp_path / "rtmw.onnx")
    assert not list(tmp_path.glob("rtmw.onnx*"))
