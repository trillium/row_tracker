"""The three slow pose models that re-read a kept row: RTMPose-x, RTMW-x and ViTPose-L.

None runs live: on m1studio1's GPU, which the hub's live model needs while it films, the two RTM models take 22 to 37 ms
a picture and ViTPose-L about 47, against the hub's 12. Each is wrapped in
`rowform.rtmpose.RTMPoseExtractor`, so a body is followed through the pictures and its points come out in our
joint order and track format exactly as the live reader's do.

The three name their points differently, so each carries its own index. RTMW-x scores a point 0 to 6 where the
others score 0 to 1; its scores are divided by RTMW_SCORE_DIVISOR so one cut-off (rtmpose.MIN_SCORE) keeps about
as many points from each.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..rtmpose import HALPE26, RTMPoseExtractor, _load, coreml_session, model_file

OPENMMLAB = "https://download.openmmlab.com/mmpose/v1/projects"

# RTMW-x's points are COCO-WholeBody's: the first 17 are COCO's, then the feet. Left and right are the rower's own.
WHOLEBODY = {"nose": 0, "left_ear": 3, "right_ear": 4, "left_shoulder": 5, "right_shoulder": 6,
             "left_elbow": 7, "right_elbow": 8, "left_wrist": 9, "right_wrist": 10, "left_hip": 11,
             "right_hip": 12, "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
             "left_foot_index": 17, "right_foot_index": 20, "left_heel": 19, "right_heel": 22}
# ViTPose-L is COCO-17: it has no heel or toe.
COCO = {name: i for name, i in WHOLEBODY.items() if i < 17}

RTMW_SCORE_DIVISOR = 6.0


@dataclass(frozen=True)
class Teacher:
    name: str
    url: str
    sha256: str  # of the file the url serves: another is refused before it is opened
    input_size: tuple[int, int]  # width, height
    index: dict[str, int]
    # Core ML compute units. On the GPU all three give the processor's own points. The Neural Engine took four times as
    # long over the RTM models and put ViTPose-L's points 3.6 px off.
    units: str
    zipped: bool = True


TEACHERS: dict[str, Teacher] = {t.name: t for t in (
    Teacher("rtmpose-x",
            f"{OPENMMLAB}/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip",
            "0c33d9ba030e7011686e6a7f48fd85df383378216f2f5765ae389c1828685e68", (288, 384), HALPE26, "CPUAndGPU"),
    Teacher("rtmw-x", f"{OPENMMLAB}/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
            "a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd", (288, 384), WHOLEBODY, "CPUAndGPU"),
    Teacher("vitpose-l", "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco/vitpose-l-coco.onnx",
            "c5bba9bd10c083d149062f3ce6d0bec90b8fa2c548a4396a66409d684a1c45a8", (192, 256), COCO, "CPUAndGPU",
            zipped=False),
)}


def plain_model_file(url: str, sha256: str, fetch: Callable[[str, Path], object] = urllib.request.urlretrieve) -> Path:
    """An ONNX file published as itself, in the model cache, downloaded and checked the first time."""
    cache = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    path = cache / Path(url).name
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.part")
    try:
        fetch(url, part)
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{path.name} does not match its published sha256")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


def crop_for(box: list[float], size: tuple[int, int], pad: float = 1.25) -> tuple[np.ndarray, float]:
    """The affine matrix taking a body's box to the model's input, and the factor between them. The box is widened
    by `pad` and grown on its short side to the input's shape, so the body is never squeezed."""
    w, h = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = (box[2] - box[0]) * pad, (box[3] - box[1]) * pad
    if bw > bh * w / h:
        bh = bw * h / w
    else:
        bw = bh * w / h
    scale = w / bw
    return np.array([[scale, 0, w / 2 - cx * scale], [0, scale, h / 2 - cy * scale]]), scale


class ViTPoseRead:
    """ViTPose's heatmap model as the `read(image, bboxes)` an RTMPoseExtractor takes: one body per box."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, session, size: tuple[int, int] = (192, 256)):
        self._session, self._size = session, size
        self._input = session.get_inputs()[0].name

    def __call__(self, image: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        points, scores = [], []
        for box in bboxes:
            matrix, scale = crop_for(box, self._size)
            crop = cv2.warpAffine(image, matrix, self._size, flags=cv2.INTER_LINEAR)
            rgb = (crop[:, :, ::-1].astype(np.float32) / 255.0 - self.MEAN) / self.STD
            heat = self._session.run(None, {self._input: rgb.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
            k, hh, hw = heat.shape
            flat = heat.reshape(k, -1)
            peak = flat.argmax(axis=1)
            py, px = np.divmod(peak, hw)
            x, y = px.astype(float), py.astype(float)
            for i in range(k):  # a quarter pixel toward the higher neighbour, as MMPose decodes a heatmap
                if 0 < px[i] < hw - 1:
                    x[i] += 0.25 * np.sign(heat[i, py[i], px[i] + 1] - heat[i, py[i], px[i] - 1])
                if 0 < py[i] < hh - 1:
                    y[i] += 0.25 * np.sign(heat[i, py[i] + 1, px[i]] - heat[i, py[i] - 1, px[i]])
            into_input = np.stack([x * self._size[0] / hw, y * self._size[1] / hh], axis=1)
            inverse = cv2.invertAffineTransform(matrix)
            points.append(into_input @ inverse[:, :2].T + inverse[:, 2])
            scores.append(flat.max(axis=1))
        return np.stack(points), np.stack(scores)


class RescaledRead:
    """A reader whose scores are divided down to 0-1."""

    def __init__(self, read: Callable, divisor: float):
        self._read, self._divisor = read, divisor

    def __call__(self, image: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        points, scores = self._read(image, bboxes=bboxes)
        return points, scores / self._divisor


def without_scalar_gathers(model):
    """The ONNX model with each scalar Gather from a five-dimensional tensor made a Gather of one and a Squeeze, which
    give the same numbers. ONNX Runtime's Core ML path (1.32) leaves such a Gather to the processor; ViTPose-L has three in
    each of its 24 attention blocks, so the model was cut into 25 pieces and took over three times as long."""
    from onnx import helper, numpy_helper

    graph = model.graph
    scalars = {n.output[0]: value for n in graph.node if n.op_type == "Constant" and n.attribute[0].name == "value"
               and (value := numpy_helper.to_array(n.attribute[0].t)).ndim == 0}
    five = {n.output[0] for n in graph.node if n.op_type == "Transpose" and len(n.attribute[0].ints) == 5}
    nodes = []
    for n in graph.node:
        if n.op_type != "Gather" or n.input[0] not in five or n.input[1] not in scalars:
            nodes.append(n)
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
        index, kept = f"{n.output[0]}/index", f"{n.output[0]}/kept"
        nodes += [helper.make_node("Constant", [], [index],
                                   value=numpy_helper.from_array(scalars[n.input[1]].reshape(1))),
                  helper.make_node("Gather", [n.input[0], index], [kept], axis=axis),
                  helper.make_node("Squeeze", [kept], [n.output[0]], axes=[axis])]
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def coreml_file(path: Path) -> Path:
    """ViTPose-L's file as Core ML takes it whole, written beside the published one the first time. A change to
    `without_scalar_gathers` needs another name here, or a computer keeps the file it has."""
    out = path.with_suffix(".gather1.onnx")
    if out.exists():
        return out
    import onnx

    part = out.with_suffix(f".{os.getpid()}.part")
    try:
        onnx.save(without_scalar_gathers(onnx.load(path)), part)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return out


def _vitpose_session(path: Path, units: str):
    import onnxruntime as ort

    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    # MatMulAddFusion makes ONNX Runtime write the weights into Core ML's program as text, over a gigabyte of it, which
    # had not loaded after 100 s (microsoft/onnxruntime#32212).
    return coreml_session(coreml_file(path), units, "batch_size", without=("MatMulAddFusion",))


def open_teacher(name: str) -> RTMPoseExtractor:
    """The reader of one teacher model, its file fetched and checked on first use."""
    spec = TEACHERS[name]
    if name == "vitpose-l":
        read: Callable = ViTPoseRead(_vitpose_session(plain_model_file(spec.url, spec.sha256), spec.units),
                                     spec.input_size)
    else:
        read = _load(model_file(spec.url, spec.sha256), spec.input_size, spec.units)
        if name == "rtmw-x":
            read = RescaledRead(read, RTMW_SCORE_DIVISOR)
    return RTMPoseExtractor(read=read, index=spec.index)
