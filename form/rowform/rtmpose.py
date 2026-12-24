"""The side camera's body points, read by RTMPose instead of MediaPipe.

On the side camera's real rows MediaPipe loses the rower: its landmark model scores the body under its
own cut-off, and at the finish, where the back runs off the picture's edge, even the heavy model puts
the body in the wrong place. RTMPose (rtmlib, Apache-2.0) reads both. This reader takes the same
pictures and gives the same rows as `rowform.pose.PoseExtractor`, so everything after it is unchanged.

RTMPose has no world coordinates, so those columns stay empty. Centimetres do not need them: they come from
the torso's length in the picture (rowform.kinematics).
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .posture import back_outline
from .track import JOINT_NAMES

MODEL_NAME = "rtmpose-m"
MODEL_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip")
# The zip as OpenMMLab published it: another is refused before it is opened.
MODEL_SHA256 = "55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18"
MODEL_MEMBER = "end2end.onnx"
MODEL_INPUT = (192, 256)  # width, height: the model's name says 256x192, height first

# The model's points (Halpe26) by our joint names. Left and right are the rower's own, as in MediaPipe.
HALPE26 = {"nose": 0, "left_ear": 3, "right_ear": 4, "left_shoulder": 5, "right_shoulder": 6,
           "left_elbow": 7, "right_elbow": 8, "left_wrist": 9, "right_wrist": 10, "left_hip": 11,
           "right_hip": 12, "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
           "left_foot_index": 20, "right_foot_index": 21, "left_heel": 24, "right_heel": 25}
BODY = 17  # the first seventeen points are COCO's: face, then shoulders to ankles
MIN_SCORE = 0.3  # RTMPose's own score for a point; under it the point is a guess
# Sure points among BODY that make a body: about one side of a rower. An empty room gave none in 800
# pictures of the side camera, and a rower running off the picture's edge at the finish still gives them.
MIN_POINTS = 6
# The next picture's box also takes in points a little under MIN_SCORE: on the side camera the shins sit
# there, and a box without them cuts the legs off and loses the body a few pictures later.
BOX_SCORE = 0.2
KEEP_BOX_S = 1.0  # a lost body is looked for where it last was for this long, then all over the picture


def model_file(url: str = MODEL_URL, sha256: str = MODEL_SHA256,
               fetch: Callable[[str, Path], object] = urllib.request.urlretrieve) -> Path:
    """A published model in the model cache (ROWFORM_MODEL_DIR), downloaded and checked the first time: an
    OpenMMLab zip, whose model is taken out of it, or a bare .onnx file (rowform.spine)."""
    cache = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    path = cache / (Path(url).stem + ".onnx")
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    # Two processes may both be first (the live view and a re-score): each writes its own part files.
    download = path.with_suffix(f".{os.getpid()}{Path(url).suffix}.part")
    print(f"Downloading {Path(url).stem} to {path} ...", flush=True)
    try:
        fetch(url, download)
        _check(download, path, sha256)
        if Path(url).suffix == ".zip":
            _unpack(download, path)
        else:
            os.replace(download, path)
    finally:
        download.unlink(missing_ok=True)
    return path


def _check(download: Path, path: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with open(download, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{path.stem} does not match its published sha256")


def _unpack(zip_path: Path, path: Path) -> None:
    """Writes the model out of its published zip, whole or not at all."""
    tmp = path.with_suffix(f".{os.getpid()}.part")
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if Path(n).name == MODEL_MEMBER)
        with z.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    os.replace(tmp, path)


def _load(path: Path, input_size: tuple[int, int] = MODEL_INPUT, units: str = "CPUAndGPU"):
    """rtmlib's RTMPose, on the Mac's GPU (or `units`' other Core ML units) when there is one."""
    import onnxruntime as ort
    from rtmlib import RTMPose

    pose = RTMPose(str(path), model_input_size=input_size, backend="onnxruntime", device="cpu")
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        pose.session = coreml_session(path, units, "batch")
    return pose


def coreml_session(path: Path, units: str, batch: str, without: tuple[str, ...] = (), threads: int = 0):
    """An ONNX model run by Core ML on `units`, one picture at a time. `batch` is what the file calls its open batch
    dimension, `without` names ONNX Runtime's graph optimizers to leave out, and `threads`, unless 0, caps the CPU
    threads that run what Core ML leaves to ONNX Runtime."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    # Core ML takes the whole model only when its shape is fixed; the file leaves the batch open.
    options.add_free_dimension_override_by_name(batch, 1)
    # Without a cache folder every load writes the model out under a new name, and macOS keeps a compiled copy of
    # each under ~/Library/Caches for good. ONNX Runtime reuses what the folder holds without checking it, so the
    # folder is named for all that shapes the model, and only a load that finished marks it ready.
    stat = path.stat()
    made_from = repr((ort.__version__, stat.st_size, stat.st_mtime_ns, batch, without))
    cache = path.parent / "coreml" / f"{path.stem}-{hashlib.sha256(made_from.encode()).hexdigest()[:12]}"
    cache.parent.mkdir(exist_ok=True)
    ready = cache / "ready"
    with open(f"{cache}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # two processes may both be first: one writes, the other waits
        if not ready.exists():
            shutil.rmtree(cache, ignore_errors=True)
            cache.mkdir()
        # rtmlib's own Core ML setting uses the older NeuralNetwork format, which moved about a third of the
        # points on the side camera's pictures; MLProgram gives the CPU's own.
        session = ort.InferenceSession(str(path), options, disabled_optimizers=list(without), providers=[
            ("CoreMLExecutionProvider",
             {"ModelFormat": "MLProgram", "MLComputeUnits": units, "ModelCacheDirectory": str(cache)}),
            "CPUExecutionProvider"])
        ready.touch()
    return session


def body_box(points: np.ndarray, scores: np.ndarray) -> list[float] | None:
    """The box around one picture's body, as x0, y0, x1, y1 in pixels, or None when there is no body.
    rtmlib widens it by a quarter itself, which leaves room for a stroke's movement between pictures."""
    if (scores[:BODY] >= MIN_SCORE).sum() < MIN_POINTS:
        return None
    seen = points[scores >= BOX_SCORE]
    return [*seen.min(axis=0).tolist(), *seen.max(axis=0).tolist()]


def search_boxes(width: int, height: int) -> list[list[float]]:
    """Where to look for a body with no box yet: the whole picture, and windows of the model's own shape,
    as tall as the picture and half over each other. Squeezed whole into the model a wide picture leaves
    the rower so small that the best guess is often the rowing machine, and the next boxes then follow that."""
    tall = height * MODEL_INPUT[0] / MODEL_INPUT[1]
    boxes = [[0.0, 0.0, float(width), float(height)]]
    if width > tall:
        count = int(np.ceil((width - tall) / (tall / 2))) + 1
        boxes += [[float(x), 0.0, float(x + tall), float(height)] for x in np.linspace(0, width - tall, count)]
    return boxes


class RTMPoseExtractor:
    """Follows one rower through the pictures: each is read in the box around the body in the one before.

    With no body yet, or long after losing it, the picture is read in each of `search_boxes` and the reading
    the model scores best is kept, so no separate person detector runs.

    RTMPose gives no body mask. With `outline`, MediaPipe's heavy model reads each picture too, for its mask
    alone, and the back's outline is placed by RTMPose's points (rowform.posture.back_outline): `back` holds
    the outline of the picture `process` last read, None without one. Where MediaPipe finds nobody there is
    no outline; where it puts the body elsewhere, its mask misses RTMPose's hip-to-shoulder line and
    back_outline reads nothing."""

    def __init__(self, read: Callable | None = None, outline: bool = False, index: dict[str, int] = HALPE26):
        """`read(image, bboxes)` gives points (1, K, 2) and scores (1, K); without it the model is loaded.
        `index` says where the model keeps each joint of ours; a joint it has no point for stays unread."""
        self._read = read or _load(model_file())
        self._index = index
        self._box: list[float] | None = None
        self._seen_at = -np.inf
        self.back: np.ndarray | None = None
        self._masker = None
        if outline:
            from .pose import PoseExtractor

            self._masker = PoseExtractor("heavy", outline=True)

    def __enter__(self) -> "RTMPoseExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        # onnxruntime frees its session with the object; MediaPipe's landmarker must be closed.
        if self._masker is not None:
            self._masker.close()

    def process(self, t: float, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Landmarks for one frame as a (J, 6) array, or None when nobody is seen (see PoseExtractor)."""
        h, w = frame_bgr.shape[:2]
        self.back = None
        near = self._box is not None and t - self._seen_at <= KEEP_BOX_S
        points, scores = self._read(frame_bgr, bboxes=[self._box] if near else search_boxes(w, h))
        best = int(np.argmax(scores[:, :BODY].mean(axis=1)))
        points, scores = points[best], scores[best]
        box = body_box(points, scores)
        if box is None:
            return None
        self._box, self._seen_at = box, t
        out = np.full((len(JOINT_NAMES), 6), np.nan)
        for j, name in enumerate(JOINT_NAMES):
            if name in self._index:
                out[j, 0:2] = points[self._index[name]]
                out[j, 2] = np.clip(scores[self._index[name]], 0.0, 1.0)
            else:
                out[j, 2] = 0.0
        if self._masker is not None:
            self._masker.process(t, frame_bgr)
            if self._masker.mask is not None:
                self.back = back_outline(self._masker.mask, out)
        return out
