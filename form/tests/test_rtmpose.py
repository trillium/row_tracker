"""The side view's pose reader. A rower whose back runs off the picture's edge at the finish is still read,
where MediaPipe's full model reads nobody; an empty room is nobody; the track it makes has
centimetres, though RTMPose gives no world coordinates; and it reads the back's outline, though RTMPose
gives no body mask.

The picture is a frame of the Navy rowing video at the finish (fixtures/README.md). Its true points are the
heavy MediaPipe track of the same video, which sees the whole body."""

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from conftest import FIXTURES
from test_reread import attention_block
from rowform import rtmpose
from rowform.kinematics import compute
from rowform.reread.readers import coreml_file
from rowform.rtmpose import RTMPoseExtractor, body_box, model_file, search_boxes
from rowform.track import JOINT_NAMES, TrackBuilder, read_csv

FINISH_S = 4.8  # the picture's time in navy-demo-stroke, which is filmed at twice its size
NEAR = ["right_shoulder", "right_elbow", "right_wrist", "right_hip", "right_knee", "right_ankle"]


@pytest.fixture(scope="module")
def finish():
    import cv2

    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    return cv2.imread(str(FIXTURES / "navy-finish.jpg")), track.xy[np.argmin(np.abs(track.t - FINISH_S))] / 2


def off_by(row, truth, names, cut=0):
    """How far each point is from its true place, in pixels, in a picture whose left `cut` pixels are gone."""
    idx = [JOINT_NAMES.index(n) for n in names]
    return np.linalg.norm(row[idx, :2] + [cut, 0] - truth[idx], axis=1)


# -- the real model ---------------------------------------------------------------
def test_the_rower_is_read_with_the_back_at_the_pictures_edge(finish):
    image, truth = finish
    with RTMPoseExtractor() as reader:
        for cut in (0, 100, 150):  # the back starts at 105: at 150 it is out of the picture
            for i in range(3):  # the first picture is read whole, the next in a box around the body
                row = reader.process(cut + i / 30, image[:, cut:])
            assert off_by(row, truth, NEAR, cut).max() < 35, cut  # the torso is 145 pixels long
            assert off_by(row, truth, ["right_hip", "right_knee", "right_ankle"], cut).max() < 12, cut
            assert (row[[JOINT_NAMES.index(n) for n in NEAR], 2] > 0.6).all()


@pytest.mark.parametrize("mirrored", [False, True])
def test_the_first_picture_already_finds_the_rower_not_the_machine(finish, mirrored):
    """Read only as a whole, the first picture gave a hip on the machine for about half of these cuts, and
    from some of them the reader never came back to the rower."""
    image, truth = finish
    hip = JOINT_NAMES.index("left_hip" if mirrored else "right_hip")
    with RTMPoseExtractor() as reader:
        for i, cut in enumerate(range(0, 200, 20)):
            picture = image[:, cut:]
            x, y = truth[JOINT_NAMES.index("right_hip")] - [cut, 0]
            if mirrored:
                picture, x = np.ascontiguousarray(picture[:, ::-1]), picture.shape[1] - 1 - x
            for n in range(3):
                row = reader.process(i * 10 + n / 30, picture)  # ten seconds on, the last body is forgotten
                assert row[hip, :2] == pytest.approx([x, y], abs=30), (cut, n)


def test_the_back_outline_is_read_though_rtmpose_gives_no_body_mask(finish):
    """The captain asked for the back's rounding from the side view, which RTMPose reads. MediaPipe's heavy
    model reads the picture for its body mask, and RTMPose's points place the back on it: at this finish the
    elbows hide the upper back, and the lower back's edge lies where the heavy track's outline has it."""
    image, _ = finish
    heavy = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    want = heavy.back[np.argmin(np.abs(heavy.t - FINISH_S))]
    with RTMPoseExtractor(outline=True) as reader:
        for i in range(3):
            reader.process(i / 30, image)
        got = reader.back
    both = np.isfinite(want) & np.isfinite(got)
    assert both[:4].all()  # the lower back: 10 to 40% of the way from the hips to the shoulders
    # Offsets are shares of the torso's length, 145 pixels here: within 7 pixels.
    assert np.abs(got[both] - want[both]).max() < 0.05
    with RTMPoseExtractor() as reader:
        reader.process(0.0, image)
        assert reader.back is None  # the live view asks for no outline


def test_an_empty_room_is_nobody(finish):
    image, _ = finish
    with RTMPoseExtractor() as reader:
        assert reader.process(0.0, image[:300, 560:760]) is None  # wall and doors, no person
        assert reader.process(0.1, np.full((720, 1280, 3), 30, np.uint8)) is None


# -- the model macOS compiles ------------------------------------------------------
on_a_mac = pytest.mark.skipif("CoreMLExecutionProvider" not in ort.get_available_providers(),
                              reason="Core ML is on a Mac only")
# One load as the pose reader and the re-read make it, in a process of its own.
LOAD = """import sys
from pathlib import Path
from rowform.rtmpose import coreml_session
coreml_session(Path(sys.argv[1]), "CPUAndGPU", "batch_size")
"""


def loading(model: Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", LOAD, str(model)], stderr=subprocess.PIPE, text=True)


def load(*processes: subprocess.Popen) -> None:
    for process in processes:
        _, errors = process.communicate(timeout=120)
        assert process.returncode == 0, errors


def compiled(model: Path) -> list[tuple[str, int]]:
    """The compiled models kept beside `model`, each by its place and the file system's number for it."""
    return [(str(p), p.stat().st_ino) for p in sorted(model.parent.glob("coreml/**/compiled_model.mlmodelc"))]


@on_a_mac
def test_a_later_load_runs_the_compiled_model_the_first_one_kept(tmp_path):
    """Each row video re-read and pose reader start wrote a new compiled copy, gigabytes of them a day."""
    model = coreml_file(attention_block(tmp_path / "vit.onnx"))
    load(loading(model))
    first = compiled(model)
    load(loading(model))
    assert len(first) == 1 and compiled(model) == first


@on_a_mac
def test_a_load_cut_off_while_it_wrote_the_model_is_written_again(tmp_path):
    """A restart can kill the hub mid-load, and ONNX Runtime takes a half-written folder for a whole model."""
    model = coreml_file(attention_block(tmp_path / "vit.onnx"))
    load(loading(model))
    [(kept, _)] = compiled(model)
    cache = next((tmp_path / "coreml").glob("vit.*/"))
    (cache / "ready").unlink()
    shutil.rmtree(kept)
    (Path(kept).parent / "Manifest.json").write_text("{")
    load(loading(model))
    assert len(compiled(model)) == 1


@on_a_mac
def test_processes_that_load_a_new_model_at_once_all_get_it(tmp_path):
    """The hub's pose process and a re-score may both be first after a change of model or ONNX Runtime."""
    model = coreml_file(attention_block(tmp_path / "vit.onnx"))
    load(*[loading(model) for _ in range(6)])
    assert len(compiled(model)) == 1


# -- following the rower ----------------------------------------------------------
class FakeModel:
    """Answers with the points and scores it is given, and remembers the box of each picture."""

    def __init__(self):
        self.points = np.column_stack([np.linspace(300, 500, 26), np.linspace(200, 420, 26)])
        self.scores = np.full(26, 0.8)
        self.boxes = []

    def __call__(self, image, bboxes):
        self.boxes.append([[round(v) for v in box] for box in bboxes])
        return np.stack([self.points] * len(bboxes)), np.stack([self.scores] * len(bboxes))


PICTURE = np.zeros((720, 1280, 3), np.uint8)
EVERYWHERE = [[0, 0, 1280, 720], [0, 0, 540, 720], [247, 0, 787, 720], [493, 0, 1033, 720], [740, 0, 1280, 720]]


def test_a_lost_rower_is_looked_for_where_they_were_then_everywhere():
    model = FakeModel()
    reader = RTMPoseExtractor(read=model)
    body = [[300, 200, 500, 420]]
    assert reader.process(0.0, PICTURE) is not None
    assert reader.process(0.1, PICTURE) is not None
    model.scores = np.full(26, 0.1)  # a hand in front of the lens, or the finish out of the picture
    assert reader.process(0.2, PICTURE) is None
    assert reader.process(1.0, PICTURE) is None
    assert reader.process(1.3, PICTURE) is None
    model.scores = np.full(26, 0.8)
    assert reader.process(1.4, PICTURE) is not None
    assert reader.process(1.5, PICTURE) is not None
    assert model.boxes == [EVERYWHERE, body, body, body, EVERYWHERE, EVERYWHERE, body]


def test_a_tall_picture_is_searched_whole():
    assert search_boxes(540, 720) == [[0.0, 0.0, 540.0, 720.0]]


def test_the_box_keeps_legs_the_model_is_not_sure_of():
    """On the real side camera the shins score just under a sure point; a box without them cut the legs off."""
    points = np.column_stack([np.full(26, 100.0), np.arange(26) * 10.0])
    scores = np.where(np.arange(26) < 13, 0.7, 0.1)
    scores[15] = 0.25  # an ankle
    assert body_box(points, scores) == [100.0, 0.0, 100.0, 150.0]
    scores[5:] = 0.25  # only the face is sure: not a body
    assert body_box(points, scores) is None


def test_joints_are_the_models_points_of_the_same_name():
    model = FakeModel()
    row = RTMPoseExtractor(read=model).process(0.0, PICTURE)
    # Halpe26 numbers: left before right, body as in COCO, then big toes 20 and 21, heels 24 and 25.
    want = {"nose": 0, "left_shoulder": 5, "right_wrist": 10, "left_hip": 11, "right_ankle": 16,
            "left_foot_index": 20, "right_heel": 25}
    for name, i in want.items():
        assert row[JOINT_NAMES.index(name), :2] == pytest.approx(model.points[i])


def test_its_track_measures_like_mediapipes_without_world_coordinates():
    source = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    model = FakeModel()
    reader = RTMPoseExtractor(read=model)
    built = TrackBuilder(source.width, source.height)
    for i, t in enumerate(source.t):
        for j, name in enumerate(JOINT_NAMES):
            model.points[rtmpose.HALPE26[name]] = source.xy[i, j]
        built.add(t, reader.process(float(t), PICTURE))
    track = built.build()
    assert np.isnan(track.world).all()
    want, got = compute(source, "right"), compute(track, "right")
    assert np.isfinite(got.handle_cm).any()
    assert got.handle_cm == pytest.approx(want.handle_cm, abs=0.5, nan_ok=True)
    assert got.lean == pytest.approx(want.lean, abs=0.1, nan_ok=True)


# -- the model file ---------------------------------------------------------------
def published(tmp_path, data=b"weights"):
    """A model zip as OpenMMLab lays one out, a fetch that copies it, and its hash."""
    path = tmp_path / "published.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("20230831/some-model/deploy.json", "{}")
        z.writestr("20230831/some-model/end2end.onnx", data)
    fetched = []

    def fetch(url, to):
        fetched.append(url)
        to.write_bytes(path.read_bytes())

    return fetch, fetched, hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_model_is_fetched_once_and_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("ROWFORM_MODEL_DIR", str(tmp_path / "models"))
    fetch, fetched, sha = published(tmp_path)
    url = "https://example.org/sdk/some-model.zip"
    path = model_file(url, sha, fetch)
    assert path.read_bytes() == b"weights"
    assert model_file(url, sha, fetch) == path and fetched == [url]
    assert [p.name for p in path.parent.iterdir()] == ["some-model.onnx"]  # nothing half-written is left


def test_a_model_that_does_not_match_its_hash_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("ROWFORM_MODEL_DIR", str(tmp_path / "models"))
    fetch, _, _ = published(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        model_file("https://example.org/sdk/some-model.zip", "0" * 64, fetch)
    assert not list((tmp_path / "models").iterdir())


def test_a_bare_model_file_is_fetched_and_checked_too(tmp_path, monkeypatch):
    # SpinePose publishes its model as a bare .onnx file (rowform.spine), not in an OpenMMLab zip.
    monkeypatch.setenv("ROWFORM_MODEL_DIR", str(tmp_path / "models"))
    data, fetched = b"spine weights", []

    def fetch(url, to):
        fetched.append(url)
        to.write_bytes(data)

    url = "https://example.org/models/some-spine.onnx"
    path = model_file(url, hashlib.sha256(data).hexdigest(), fetch)
    assert path.read_bytes() == data
    assert model_file(url, hashlib.sha256(data).hexdigest(), fetch) == path and fetched == [url]
    with pytest.raises(ValueError, match="sha256"):
        model_file("https://example.org/models/another-spine.onnx", "0" * 64, fetch)
    assert [p.name for p in path.parent.iterdir()] == ["some-spine.onnx"]  # nothing half-written is left
