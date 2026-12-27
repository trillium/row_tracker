"""The back's curve from points along the spine, read by SpinePose, from one camera or two.

The body mask's outline (rowform.posture) needs a camera square to the rower's side: from 45 degrees
the edge of the body is the side of the back, not its line. SpinePose (DFKI: Khan, Krauss and Stricker,
"Towards Unconstrained 2D Pose Estimation of the Human Spine", CVPR 2025 workshops, and SIMSPINE, CVPR
2026; https://github.com/dfki-av/spinepose) is RTMPose with nine more points, down the spine from the top
of the neck to the pelvis, which it places from any side. Its weights are CC BY-NC 4.0: free for this
personal, non-commercial use, never for a commercial one. rtmlib runs it; its first 26 points are
RTMPose's Halpe26, so rowform.rtmpose's box keeping serves it unchanged.

The bend is the angle between a straight line along the lower half of the back (pelvis to the
thoracolumbar junction) and one along the upper half (that junction to the base of the neck), as the
outline's is: 0 a straight back, positive rounded (bowed out behind), negative arched. In 3D the points
are first laid in the body's own side plane, square to the line from one hip (and shoulder) to the other,
so an angle needs no up direction, no floor and no scale: a rig with no size in metres reads it the same.

On public videos read here (fixtures/README.md): a person bending to lift reads a median -5 degrees with the
back held flat (six pictures in ten read surely, a hand lying over the back) and +17 rounded (every picture);
the Navy instructor's eleven catches read 7-16 degrees, nine of them 8-12.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rtmpose import BODY, KEEP_BOX_S, body_box, coreml_session, model_file, search_boxes

# The published file at a fixed revision of its Hugging Face repository; another is refused before it is used.
MODEL_URL = ("https://huggingface.co/dfki-av/spinepose/resolve/ab98f8b467b9b9ca6e09467525d49a1b0c8fc9fa/"
             "spinepose-m_32xb256-10e_simspine-256x192.onnx")
MODEL_SHA256 = "4474605a4336754e2ee55e4178d531ed70bb2f1661cf69e41570cb65804bf392"
MODEL_INPUT = (192, 256)  # width, height: the model's name says 256x192, height first

# The spine from the pelvis up, with SpinePose's index and the vertebra its authors place each at.
SPINE = {"hip": 19,  # the middle of the pelvis
         "spine_01": 26,  # L5
         "spine_02": 27,  # L3
         "spine_03": 28,  # T12/L1, the thoracolumbar junction
         "spine_04": 29,  # T8
         "spine_05": 30,  # T3
         "neck": 18,  # C7, the base of the neck
         "neck_02": 35,  # C3/C4
         "neck_03": 36}  # C1
SPINE_NAMES = list(SPINE)
BACK = SPINE_NAMES[:7]  # the back the bend is read along, pelvis to C7; each half takes four points
# The body points the bend's side plane, its front and the stroke's catch need (COCO's, as in Halpe26).
BODY_POINTS = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_wrist": 9, "right_wrist": 10, "left_hip": 11,
               "right_hip": 12, "left_ankle": 15, "right_ankle": 16}
POINTS = {**SPINE, **BODY_POINTS}
POINT_NAMES = list(POINTS)
MIN_PER_HALF = 2  # of each half's four points that must be read for a bend
MIN_SCORE = 0.3  # SpinePose's own score; under it the point is a guess
# How far square to the back's line a sign of the front must lie, as a share of its own length, to be read: the
# feet of a body standing upright lie straight below the back, and say nothing about which way it faces.
MIN_FRONT = 0.2


@dataclass
class Reading:
    """One picture's points in POINT_NAMES order: (P, 2) pixels and (P,) scores."""

    xy: np.ndarray
    score: np.ndarray

    def point(self, name: str) -> np.ndarray:
        return self.xy[POINT_NAMES.index(name)]


def load(threads: int = 1, gpu: bool = False, model: Path | None = None):
    """rtmlib's RTMPose holding SpinePose: on the CPU with `threads` threads, or with `gpu` on the Mac's
    GPU through Core ML as rowform.rtmpose loads RTMPose, from the compiled model the first such load kept."""
    import onnxruntime as ort
    from rtmlib import RTMPose

    path = Path(model or model_file(MODEL_URL, MODEL_SHA256))
    pose = RTMPose(str(path), model_input_size=MODEL_INPUT, backend="onnxruntime", device="cpu")
    if gpu and "CoreMLExecutionProvider" in ort.get_available_providers():
        pose.session = coreml_session(path, "CPUAndGPU", "batch", threads=threads)
        return pose
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    pose.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return pose


class SpineReader:
    """Follows one rower through one camera's pictures, each read in the box around the body in the picture
    read before (rowform.rtmpose.RTMPoseExtractor's way), so no person detector runs."""

    def __init__(self, read: Callable):
        """`read(image, bboxes)` gives points (B, 37, 2) and scores (B, 37), as rtmlib's RTMPose does."""
        self._read = read
        self._box: list[float] | None = None
        self._seen_at = -math.inf

    def process(self, t: float, image: np.ndarray) -> Reading | None:
        h, w = image.shape[:2]
        near = self._box is not None and t - self._seen_at <= KEEP_BOX_S
        points, scores = self._read(image, bboxes=[self._box] if near else search_boxes(w, h))
        best = int(np.argmax(scores[:, :BODY].mean(axis=1)))
        points, scores = points[best], scores[best]
        box = body_box(points, scores)
        if box is None:
            return None
        self._box, self._seen_at = box, t
        idx = list(POINTS.values())
        return Reading(np.asarray(points[idx], dtype=float), np.asarray(scores[idx], dtype=float))


def _direction(points: np.ndarray) -> np.ndarray:
    """The unit direction of the straight line through points (N, 2), pointing from the first to the last."""
    centred = points - points.mean(axis=0)
    d = np.linalg.svd(centred)[2][0]
    return d if d @ (points[-1] - points[0]) >= 0 else -d


def bend(back: np.ndarray, front: np.ndarray) -> float:
    """The back's bend in degrees from its seven points (7, 2) in its side plane, pelvis first (NaN where one is
    missing), and the unit direction (2,) the body's front faces: positive when the upper half's line turns toward
    the front of the lower half's, which is a back bowed out behind."""
    halves = [h[np.isfinite(h).all(axis=1)] for h in (back[:4], back[3:])]
    lower, upper = _direction(halves[0]), _direction(halves[1])
    angle = math.degrees(math.acos(float(np.clip(lower @ upper, -1.0, 1.0))))
    return angle if (upper - lower) @ front >= 0 else -angle


def mean_point(points: dict[str, np.ndarray], *names: str) -> np.ndarray | None:
    """The mean of the named points that are there and finite, or None with none."""
    seen = [points[n] for n in names if n in points and np.all(np.isfinite(points[n]))]
    return np.mean(seen, axis=0) if seen else None


def _front(chord: np.ndarray, points: dict[str, np.ndarray], across: np.ndarray | None = None) -> np.ndarray | None:
    """The unit direction square to the back's chord toward the body's front, or None where nothing tells it.

    The nose lies ahead of the top of the neck whatever the body does, seated, lying back or bent over with the
    head hanging (as rowform.posture.facing reads the nose ahead of the ears); with the head thrown back, the
    feet, which lie ahead of the back on a rowing machine. On the public videos (fixtures/README.md) the nose
    told the front in 277 of the lifting video's 284 read pictures and every Navy one, and never wrongly; the feet,
    cut off below the lifting video's picture, were guessed the wrong way in 32. `across`, in 3D, is the
    left-to-right direction the signs are laid flat along first."""
    u = chord / np.linalg.norm(chord)
    for ahead, behind in ((points.get("nose"), points.get("neck_03")),
                          (mean_point(points, "left_ankle", "right_ankle"), points.get("hip"))):
        if ahead is None or behind is None or not (np.all(np.isfinite(ahead)) and np.all(np.isfinite(behind))):
            continue
        v = ahead - behind
        if across is not None:
            v = v - (v @ across) * across
        f = v - (v @ u) * u
        size, length = float(np.linalg.norm(f)), float(np.linalg.norm(v))
        if length > 0 and size >= MIN_FRONT * length:
            return f / size
    return None


def back_bend_2d(points: dict[str, np.ndarray]) -> float | None:
    """The bend from one picture's points (name: (2,) pixels), for a camera square to the rower's side; None
    where too few points of the back are there or nothing tells the front. From any other angle the picture shortens the
    back's side plane and this is not its bend: back_bend_3d reads two such cameras."""
    back = _back(points)
    if back is None:
        return None
    seen = back[np.isfinite(back).all(axis=1)]
    front = _front(seen[-1] - seen[0], points)
    return None if front is None else bend(back, front)


def back_bend_3d(points: dict[str, np.ndarray]) -> float | None:
    """The bend from triangulated points (name: (3,), any unit, any orientation): the back's points are laid
    in the plane square to the hips' (and shoulders') left-to-right line. None where too few points of the back, both
    hip-to-hip and shoulder-to-shoulder lines, or anything telling the front is missing."""
    back = _back(points)
    across = [points[f"left_{j}"] - points[f"right_{j}"] for j in ("hip", "shoulder")
              if f"left_{j}" in points and f"right_{j}" in points]
    across = [a / np.linalg.norm(a) for a in across if np.all(np.isfinite(a)) and np.any(a)]
    if back is None or not across:
        return None
    lr = sum(across)
    lr = lr / np.linalg.norm(lr)
    flat = back - np.outer(back @ lr, lr)  # the back in its side plane, still in 3D (NaN where a point is missing)
    seen = flat[np.isfinite(flat).all(axis=1)]
    chord = seen[-1] - seen[0]
    if not np.any(chord):
        return None
    front = _front(chord, points, lr)
    if front is None:
        return None
    up = chord / np.linalg.norm(chord)
    plane = np.stack([(flat - seen[0]) @ up, (flat - seen[0]) @ front], axis=1)
    return bend(plane, np.array([0.0, 1.0]))


def _back(points: dict[str, np.ndarray]) -> np.ndarray | None:
    """The back's seven points (7, D), pelvis first, NaN beyond the lowest and highest one read; None unless at least half of each
    half's four points (the thoracolumbar junction belongs to both) are there, so one hidden point does not hide the
    back. On the captain's kept rows (two cameras, through the rig) it read the back in 32% of moments against 16%
    with all seven needed, and 980 catches against 562, though a catch's reading then changes more from one catch
    to the next (median 6.6 degrees against 4.8)."""
    dims = next((np.shape(p) for p in points.values()), None)
    if dims is None:
        return None
    back = np.array([points.get(n, np.full(dims, np.nan)) for n in BACK], dtype=float)
    there = np.isfinite(back).all(axis=1)
    back[~there] = np.nan
    if there[:4].sum() < MIN_PER_HALF or there[3:].sum() < MIN_PER_HALF:
        return None
    # A point hidden between two read ones is put on the line between them, so the halves' lines run through the
    # same stretch of back whichever points were read; leaving it out turns a bowed back's line toward its chord.
    first, last = np.flatnonzero(there)[[0, -1]]
    index = np.arange(first, last + 1)
    for d in range(back.shape[1]):
        back[first:last + 1, d] = np.interp(index, np.flatnonzero(there), back[there, d])
    return back if np.any(back[last] - back[first]) else None
