"""The back's curve from SpinePose's points along the spine (rowform.spine): its bend on a back of known shape,
from one camera and from two through any rig, on the public lifting video where the back is held flat and then
rounded, SpinePose's own reading of the Navy rower (fixtures/README.md), and the compiled model each start of the
hub's back reader runs."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import FIXTURES
from rowform import spine
from rowform.rtmpose import model_file
from rowform.track import read_csv
from spinefixtures import bends, pictures
from test_rtmpose import load, on_a_mac

TURN = 40.0  # degrees the back's direction turns from pelvis to the base of the neck


def arc(turn: float, rounded: bool = True) -> dict[str, np.ndarray]:
    """A back along a circular arc whose direction turns by `turn` degrees between the pelvis and the base of
    the neck, in a side plane's (up, front) coordinates, with the head above it and the nose in front. Each half
    of the back spans half the turn, and a straight line through evenly spaced points of an arc lies along the
    arc's chord, so the two halves' lines meet at half the turn."""
    a = np.radians(np.linspace(-turn / 2, turn / 2, len(spine.BACK)))
    side = 1.0 if rounded else -1.0
    pts = {n: 0.5 * np.array([np.sin(x), side * (1 - np.cos(x))]) for n, x in zip(spine.BACK, a)}
    top = pts["neck"]
    pts["neck_02"], pts["neck_03"] = top + [0.05, 0.0], top + [0.1, 0.0]
    pts["nose"] = top + [0.12, 0.1]
    return pts


def test_a_back_bowed_out_behind_reads_rounded_and_one_bowed_in_reads_arched():
    # The captain: "I want that reading". Positive is rounded, as the outline's bend was (rowform.posture).
    assert spine.back_bend_2d(arc(TURN)) == pytest.approx(TURN / 2)
    assert spine.back_bend_2d(arc(TURN, rounded=False)) == pytest.approx(-TURN / 2)


@pytest.mark.parametrize("sideways", [0.0, 0.3])
def test_two_cameras_read_the_same_bend_whichever_way_the_rig_lies_and_whatever_its_scale(sideways):
    # The captain: "I don't really want to have to deal with calibrating the camera". The rig is worked out from
    # the rowing, may have no real size, and stands wherever the laptops do: the bend must not depend on any.
    # A back also leaning to one side (its top `sideways` of the arc's radius further left than the pelvis, its
    # middle bowed that much again, as a rower reaching across) is no rounder for it: only the bend seen from the
    # side counts.
    rng = np.random.default_rng(7)
    turned, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    up, front, left = turned.T
    along = np.linspace(0.0, 1.0, len(spine.BACK))
    lean = dict(zip(spine.BACK, along + np.sin(np.pi * along)))
    for rounded, want in ((True, TURN / 2), (False, -TURN / 2)):
        flat = arc(TURN, rounded)
        pts = {n: 0.37 * (p[0] * up + p[1] * front + sideways * 0.5 * lean.get(n, 1.0) * left) + [3.0, -1.0, 4.0]
               for n, p in flat.items()}
        for joint, at, half in (("hip", "hip", 0.15), ("shoulder", "spine_05", 0.18)):
            pts[f"left_{joint}"] = pts[at] + 0.37 * half * left
            pts[f"right_{joint}"] = pts[at] - 0.37 * half * left
        assert spine.back_bend_3d(pts) == pytest.approx(want)


def test_the_back_reads_rounder_where_the_lifting_video_rounds_it():
    # The captions call the back "neutral or flat" from 31.5 to 35.5 s and show it rounded from 36.5 to 40.5 s,
    # as the outline's own test reads them (test_posture).
    seconds, bend = bends("lifting-spinepose.json", "lifting-flat-then-rounded")
    seconds = seconds + pictures("lifting-spinepose.json", "lifting-flat-then-rounded")[1]
    flat = np.nanmedian(bend[(seconds >= 31.5) & (seconds <= 35.5)])
    rounded = np.nanmedian(bend[(seconds >= 36.5) & (seconds <= 40.5)])
    assert rounded > 10 and rounded - flat > 15


def test_spinepose_lays_the_spine_down_the_rowers_back_from_hips_to_shoulders():
    # The Navy rower at the finish (navy-finish.jpg, at half size); the heavy MediaPipe track of the same picture
    # gives where the hips and shoulders are.
    import cv2

    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    i = int(np.argmin(np.abs(track.t - 4.8)))
    hips = (track.joint("left_hip")[i] + track.joint("right_hip")[i]) / 4
    shoulders = (track.joint("left_shoulder")[i] + track.joint("right_shoulder")[i]) / 4
    torso = float(np.linalg.norm(shoulders - hips))
    got = spine.SpineReader(spine.load()).process(0.0, cv2.imread(str(FIXTURES / "navy-finish.jpg")))
    assert got is not None
    assert np.linalg.norm(got.point("hip") - hips) < 0.2 * torso
    assert np.linalg.norm(got.point("neck") - shoulders) < 0.2 * torso
    along = [float((got.point(n) - hips) @ (shoulders - hips)) for n in spine.BACK]
    assert along == sorted(along)  # pelvis to the base of the neck, in order up the back


# -- the model macOS compiles ------------------------------------------------------
# One start of the hub's back reader (rowform.hub.backlive.back_worker), in a process of its own.
LOAD = """import sys
from pathlib import Path
from rowform import spine
spine.load(threads=2, gpu=True, model=Path(sys.argv[1]))
"""


def starting(model: Path, home: Path) -> subprocess.Popen:
    # CFFIXED_USER_HOME moves the folders macOS finds for a program, its Library/Caches among them, under `home`.
    return subprocess.Popen([sys.executable, "-c", LOAD, str(model)], stderr=subprocess.PIPE, text=True,
                            env={**os.environ, "CFFIXED_USER_HOME": str(home)})


def macos_kept(home: Path) -> list[str]:
    """The compiled models macOS keeps for good under `home`, one folder each."""
    return sorted(str(p) for p in home.glob("Library/Caches/*/com.apple.e5rt.e5bundlecache/*/*"))


@on_a_mac
def test_a_later_back_reader_start_leaves_macos_no_new_compiled_spinepose(tmp_path):
    """The hub starts the back reader for every row and after each restart, and each start left macOS another compiled
    copy of SpinePose, about 55 MB, under ~/Library/Caches."""
    # A model kept in a folder named from /private, as pytest's /private/var/folders is, gets three more copies at its
    # second load and none after; one named as the hub's ~/.cache/rowform is, or as /var/folders, gets none.
    tmp = Path("/", tmp_path.relative_to("/private")) if tmp_path.is_relative_to("/private") else tmp_path
    model = tmp / "models" / "spinepose.onnx"
    model.parent.mkdir()
    model.symlink_to(model_file(spine.MODEL_URL, spine.MODEL_SHA256))
    home = tmp / "home"
    load(starting(model, home))
    first = macos_kept(home)
    load(starting(model, home))
    assert first and macos_kept(home) == first


def test_a_back_with_a_hidden_point_still_reads_but_one_with_a_half_hidden_does_not():
    # The captain chose to "let a bend use partial points" after the back was read in only 16% of moments: a
    # point or two of a half of the back lost to one camera must not hide the back, and an arc read through its
    # remaining points is the same arc.
    full = arc(TURN)
    assert spine.back_bend_2d(full) == pytest.approx(TURN / 2)
    # A hidden point between read ones is put on their line, which flattens a bowed back a little: more of them
    # hidden, more so (4 degrees of 20 with three of seven gone).
    for hidden, tolerance in ((["spine_01"], 1.0), (["spine_01", "spine_05"], 1.5), (["spine_02", "spine_03", "spine_05"], 5.0)):
        got = {n: p for n, p in full.items() if n not in hidden}
        assert spine.back_bend_2d(got) == pytest.approx(TURN / 2, abs=tolerance)
    for hidden in (["spine_01", "spine_02", "spine_03"], ["spine_04", "spine_05", "neck"]):
        assert spine.back_bend_2d({n: p for n, p in full.items() if n not in hidden}) is None
