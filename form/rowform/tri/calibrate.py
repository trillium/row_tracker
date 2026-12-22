"""Calibrates the two cameras from one ChArUco board both see, and holds the result (the rig).

Each camera's own picture of the board gives that camera's intrinsics (focal length, optical
centre, lens distortion). The frames in which both cameras saw the board at the same moment give
the second camera's place relative to the first: X_front = R @ X_side + T, with T in metres
because the board's squares are a known size. The side view is the reference, as in
`rowform.join`.

A board seen by one camera only is still good for that camera's intrinsics. Pairs are only taken
while the board is nearly still in both views: the two cameras stamp the same instant a few tens of
milliseconds apart (`rowform.join.offsets` learns the exact lag only from body motion), and a moving
board would turn that gap into a wrong pose.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .board import make_board

VIEWS = ("side", "front45")
MIN_CORNERS = 6  # a pose of the board needs at least this many corners found
MIN_VIEWS = 8  # views of the board each camera needs for its own intrinsics
MIN_PAIRS = 6  # moments both cameras saw the board, held still, for the extrinsics
PAIR_MS = 150.0  # frames of the two cameras this close count as one moment: each camera also stamps a fixed delay of its own
STILL_PX = 2.5  # the board moved less than this between a view's consecutive detections
MAX_USED = 60  # more views than this add time and no accuracy
MAX_RMS_PX = 1.5  # a calibration that leaves a corner this far off is refused
RIG_FILE = "rig-calibration.json"


class CalibrationError(ValueError):
    """The board pictures cannot give a rig; the message says what to do differently."""


@dataclass
class Detection:
    ms: float  # hub time of the frame, milliseconds since the epoch
    ids: np.ndarray  # (n,) ChArUco corner ids
    xy: np.ndarray  # (n, 2) pixels
    still: bool = True  # the board barely moved since this view's previous detection


def _detector() -> "cv2.aruco.CharucoDetector":
    # Seen from a steep angle a marker is a thin sliver: the defaults reject those as too small or too skewed.
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.015
    params.polygonalApproxAccuracyRate = 0.06
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(make_board(), cv2.aruco.CharucoParameters(), params)


def detect(img: np.ndarray, ms: float) -> Detection | None:
    detector = _detector()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    return Detection(ms, ids.reshape(-1).astype(int), corners.reshape(-1, 2).astype(np.float64))


def mark_still(previous: Detection | None, current: Detection) -> None:
    if previous is None:
        current.still = False
        return
    common, a, b = np.intersect1d(previous.ids, current.ids, return_indices=True)
    current.still = len(common) >= MIN_CORNERS and \
        float(np.median(np.linalg.norm(previous.xy[a] - current.xy[b], axis=1))) < STILL_PX


@dataclass
class Rig:
    size: dict[str, tuple[int, int]]  # view -> (width, height) of the pictures it was calibrated on
    K: dict[str, np.ndarray]
    dist: dict[str, np.ndarray]
    R: np.ndarray  # side camera frame -> front45 camera frame
    T: np.ndarray  # metres
    rms_px: dict[str, float]
    stereo_rms_px: float
    pairs: int
    created: str

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T))

    def projection(self, view: str) -> np.ndarray:
        """3x4 matrix taking a point in the side camera's frame to this view's normalised image plane."""
        if view == "side":
            return np.hstack([np.eye(3), np.zeros((3, 1))])
        return np.hstack([self.R, self.T.reshape(3, 1)])

    def to_dict(self) -> dict:
        return {
            "format": "rowform-rig/1", "created": self.created,
            "views": {v: {"size": list(self.size[v]), "K": self.K[v].tolist(), "dist": self.dist[v].reshape(-1).tolist(),
                          "rms_px": round(self.rms_px[v], 3)} for v in VIEWS},
            "R": self.R.tolist(), "T": self.T.reshape(-1).tolist(),
            "stereo_rms_px": round(self.stereo_rms_px, 3), "pairs": self.pairs,
            "baseline_m": round(self.baseline_m, 3),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Rig":
        if d.get("format") != "rowform-rig/1":
            raise ValueError("not a rowform rig file")
        v = d["views"]
        return cls({n: tuple(v[n]["size"]) for n in VIEWS}, {n: np.array(v[n]["K"]) for n in VIEWS},
                   {n: np.array(v[n]["dist"]) for n in VIEWS}, np.array(d["R"]), np.array(d["T"]).reshape(3, 1),
                   {n: v[n]["rms_px"] for n in VIEWS}, d["stereo_rms_px"], d["pairs"], d["created"])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Rig | None":
        path = Path(path)
        if not path.exists():
            return None
        return cls.from_dict(json.loads(path.read_text()))


def _spread(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, n)]


def _intrinsics(view: str, dets: list[Detection], size: tuple[int, int]):
    board = make_board()
    used = _spread(dets, MAX_USED)
    if len(used) < MIN_VIEWS:
        raise CalibrationError(f"The {view} camera saw the board {len(used)} times; it needs {MIN_VIEWS}. "
                               "Hold the board closer and face it to the camera.")
    obj, img = [], []
    for d in used:
        o, i = board.matchImagePoints(d.xy.reshape(-1, 1, 2).astype(np.float32), d.ids.reshape(-1, 1))
        obj.append(o.reshape(-1, 3).astype(np.float32))
        img.append(i.reshape(-1, 2).astype(np.float32))
    w, h = size
    guess = np.array([[0.9 * w, 0, w / 2], [0, 0.9 * w, h / 2], [0, 0, 1.0]])
    # Webcam pixels are square and the optical centre sits within a few percent of the picture's, so both are
    # held: that removes the ambiguity between focal length, centre and distance that a board seen at only
    # a few tilts leaves, and it is all a board held by hand for half a minute can pin down.
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO \
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, guess, None, flags=flags)
    if rms > MAX_RMS_PX:
        raise CalibrationError(f"The {view} camera's board corners fit to only {rms:.1f} px. "
                               "Hold the board flat and still, and tilt it between pauses.")
    return K, dist, float(rms)


def pair_detections(side: list[Detection], front: list[Detection]) -> list[tuple[Detection, Detection]]:
    out = []
    for a in side:
        if not a.still:
            continue
        best = min(front, key=lambda b: abs(b.ms - a.ms), default=None)
        if best is not None and best.still and abs(best.ms - a.ms) <= PAIR_MS:
            out.append((a, best))
    return out


def calibrate(dets: dict[str, list[Detection]], size: dict[str, tuple[int, int]]) -> Rig:
    board = make_board()
    K, dist, rms = {}, {}, {}
    for v in VIEWS:
        K[v], dist[v], rms[v] = _intrinsics(v, dets[v], size[v])
    pairs = pair_detections(dets["side"], dets["front45"])
    obj, a_pts, b_pts = [], [], []
    for a, b in pairs:
        common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
        if len(common) < MIN_CORNERS:
            continue
        o, _ = board.matchImagePoints(a.xy[ia].reshape(-1, 1, 2).astype(np.float32), common.reshape(-1, 1))
        obj.append(o.reshape(-1, 3).astype(np.float32))
        a_pts.append(a.xy[ia].astype(np.float32))
        b_pts.append(b.xy[ib].astype(np.float32))
    if len(obj) < MIN_PAIRS:
        raise CalibrationError(
            f"Both cameras saw the same part of the board, held still, {len(obj)} times; it needs {MIN_PAIRS}. "
            "The cameras are far apart round the rower: turn the board toward the middle of the two and hold it "
            "close, pausing a second at each tilt.")
    keep = _spread(list(range(len(obj))), MAX_USED)
    stereo_rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        [obj[i] for i in keep], [a_pts[i] for i in keep], [b_pts[i] for i in keep],
        K["side"], dist["side"], K["front45"], dist["front45"], size["side"], flags=cv2.CALIB_FIX_INTRINSIC)
    if stereo_rms > MAX_RMS_PX:
        raise CalibrationError(f"The two cameras' views of the board disagree by {stereo_rms:.1f} px. "
                               "Hold the board still while both cameras see it.")
    return Rig(dict(size), K, dist, R, T, rms, float(stereo_rms), len(obj), datetime.now().astimezone().isoformat(timespec="seconds"))
