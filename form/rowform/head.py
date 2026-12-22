"""The neck angle at each stroke's catch and finish, read again after the row with RTMPose whole-body.

On the side camera MediaPipe's ear point moves under a cap: with a cap painted onto side-view pictures
of a real row, its shoulder-to-ear angle moved 11° a stroke, while RTMPose whole-body (rtmlib,
Apache-2.0) moved 2.3°. RTMPose takes about a third of a second a picture on the hub's computer, far
too slow for every picture, so after the row it reads only the pictures a stroke's neck is recorded from
(rowform.posture.stroke_posture): the catch, the finish, and the picture where MediaPipe's neck reads
most forward. Its box around the body comes from MediaPipe's landmarks of the same picture, so
RTMPose's own person detector never runs.

The hinge stays MediaPipe's: a cap moves the ear, not the shoulders or the hips.
"""

from __future__ import annotations

import hashlib
import math
import os
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .posture import hinge_angle, neck_angle
from .track import PoseTrack

MODEL_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
             "rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip")
# The zip as OpenMMLab published it: another is refused before it is opened.
MODEL_SHA256 = "1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c"
MODEL_MEMBER = "end2end.onnx"
MODEL_INPUT = (192, 256)  # width, height: the model's name says 256x192, height first

# COCO-WholeBody's first 17 points are COCO's body points; these are the ones the neck needs.
POINTS = {"left_ear": 3, "right_ear": 4, "left_shoulder": 5, "right_shoulder": 6, "left_hip": 11, "right_hip": 12}
# RTMPose's own score for a point; under it the point is a guess (a hidden ear, a shoulder behind an arm).
MIN_SCORE = 0.3
# A picture of the film matches a track frame within this many seconds. The two are the same decoded
# picture, a millisecond apart at most from rounding the start time; a 30 fps frame lasts 33 ms.
MATCH_S = 0.005
NECK_FROM = "rtmpose"

# (points (K, 2) in pixels, scores (K,)) for one picture and the box around its body
Read = Callable[[np.ndarray, list], tuple[np.ndarray, np.ndarray]]


def model_file(fetch: Callable[[str, Path], None] = urllib.request.urlretrieve) -> Path:
    """The model in the model cache (ROWFORM_MODEL_DIR), downloading and checking it the first time."""
    cache = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    path = cache / (Path(MODEL_URL).stem + ".onnx")
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    download = path.with_suffix(".zip.part")
    print(f"Downloading RTMPose whole-body to {path} ...", flush=True)
    try:
        fetch(MODEL_URL, download)
        unpack(download, path)
    finally:
        download.unlink(missing_ok=True)
    return path


def unpack(zip_path: Path, path: Path) -> None:
    """Writes the model out of its published zip, whole or not at all, once the zip matches its hash."""
    digest = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError(f"{Path(MODEL_URL).name} does not match its published sha256")
    tmp = path.with_suffix(".onnx.part")
    with zipfile.ZipFile(zip_path) as z, z.open(MODEL_MEMBER) as src, open(tmp, "wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    os.replace(tmp, path)


class Reader:
    """RTMPose whole-body on the CPU, loaded on its first picture."""

    def __init__(self, model: Path | None = None):
        self._model, self._pose = model, None

    def __call__(self, image: np.ndarray, box: list) -> tuple[np.ndarray, np.ndarray]:
        if self._pose is None:
            from rtmlib import RTMPose

            self._pose = RTMPose(str(self._model or model_file()), model_input_size=MODEL_INPUT,
                                 backend="onnxruntime", device="cpu")
        points, scores = self._pose(image, bboxes=[box])
        return points[0], scores[0]


def body_box(xy: np.ndarray) -> list[float] | None:
    """The box around one frame's landmarks (J, 2), in pixels, as RTMPose takes it: x0, y0, x1, y1.
    rtmlib widens it by a quarter itself, which takes in the top of the head above the ears."""
    seen = xy[np.all(np.isfinite(xy), axis=1)]
    if len(seen) < 2:
        return None
    return [float(seen[:, 0].min()), float(seen[:, 1].min()), float(seen[:, 0].max()), float(seen[:, 1].max())]


def neck_from(points: np.ndarray, scores: np.ndarray, forward: int) -> float | None:
    """One picture's neck angle (rowform.posture) from RTMPose's points (K, 2) and scores (K,).

    The side RTMPose places best is read, which is the side facing the camera; its own hip and shoulder
    give the torso's line. None when that side's ear, shoulder or hip is a guess."""
    best = None
    for side in ("left", "right"):
        idx = [POINTS[f"{side}_{j}"] for j in ("ear", "shoulder", "hip")]
        if np.all(scores[idx] >= MIN_SCORE) and (best is None or scores[idx].sum() > scores[best].sum()):
            best = idx
    if best is None:
        return None
    ear, sh, hip = (np.asarray(points[i], dtype=float)[None, :] for i in best)
    neck = float(neck_angle(sh, ear, hinge_angle(sh, hip, forward), forward)[0])
    return round(neck, 1) if math.isfinite(neck) else None


def frames_to_read(k, strokes) -> dict[int, list[tuple[int, str]]]:
    """Per track frame, the strokes (by index) and places whose neck is read from it: "catch", "finish",
    and "most", where MediaPipe's neck reads most forward between the catch and the next catch."""
    want: dict[int, list[tuple[int, str]]] = {}
    for n, s in enumerate(strokes):
        places = [("catch", s.catch), ("finish", s.finish)]
        part = k.neck[s.catch : s.next_catch + 1]
        if np.any(np.isfinite(part)):
            places.append(("most", s.catch + int(np.nanargmax(part))))
        for place, i in places:
            want.setdefault(int(i), []).append((n, place))
    return want


def read_necks(frames: Iterable[int], track: PoseTrack, pictures: Iterable[tuple[float, np.ndarray]],
               read: Read, forward: int) -> dict[int, float | None]:
    """The neck angle at each track frame asked for that the film still has, from its pictures
    (track seconds, BGR picture) in time order. Stops reading the film after the last one."""
    wanted = sorted(i for i in set(frames) if body_box(track.xy[i]) is not None)
    out: dict[int, float | None] = {}
    j = 0
    for t, image in pictures:
        while j < len(wanted) and track.t[wanted[j]] < t - MATCH_S:
            j += 1  # the film has no picture for this frame
        if j == len(wanted):
            break
        i = wanted[j]
        if abs(track.t[i] - t) <= MATCH_S:
            points, scores = read(image, body_box(track.xy[i]))
            out[i] = neck_from(points, scores, forward)
            j += 1
    return out


def reread_necks(results, strokes, k, track: PoseTrack, pictures: Iterable[tuple[float, np.ndarray]],
                 read: Read) -> int:
    """Replaces each stroke's neck readings (StrokeResult.posture) with RTMPose's from the film, and
    marks them so. Leaves them as MediaPipe read them when the film has none of the pictures.
    Returns how many pictures RTMPose read."""
    want = frames_to_read(k, strokes)
    necks = read_necks(want, track, pictures, read, k.forward)
    if not necks:
        return 0
    got: list[dict[str, float | None]] = [{} for _ in strokes]
    for i, places in want.items():
        for n, place in places:
            got[n][place] = necks.get(i)
    for result, places in zip(results, got):
        p = result.posture
        p["catch"]["neck"], p["finish"]["neck"] = places.get("catch"), places.get("finish")
        seen = [v for v in places.values() if v is not None]
        p["neck_forward_most"] = max(seen) if seen else None
        p["neck_from"] = NECK_FROM
    return len(necks)
