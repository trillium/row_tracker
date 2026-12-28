"""Two virtual laptops filming one rower, for the tests of placing the cameras and of the side view built from both.

There is no public recording of one rower from two cameras, so the pictures are made: a body with limbs of typed
length, left and right alike, rows the Navy fixture's own eight strokes (its hips, lean and hands), and two cameras
standing where a test types them film it. What a test expects (which way a camera faces, a knee's angle) is
therefore typed, or worked out from the body before any camera saw it. Metres; forward, up and right of the rail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rowfixtures import navy_row
from rowform.kinematics import compute
from rowform.track import JOINT_NAMES, PoseTrack
from rowform.tri.body import WIDTHS
from rowform.tri.calibrate import Rig

W, H = 1280, 720
UPPER_ARM, FOREARM, THIGH, SHIN, TORSO = 0.27, 0.25, 0.41, 0.40, 0.48
HALF = {j: WIDTHS[j][0] for j in ("shoulder", "wrist", "hip", "knee", "ankle")}  # this rower is of usual width


def _bend(near: np.ndarray, far: np.ndarray, upper: float, lower: float, pole: np.ndarray) -> np.ndarray:
    """Where the knee or elbow of a two-boned limb is, bent toward `pole`."""
    d = far - near
    reach = np.linalg.norm(d, axis=1, keepdims=True)
    along = d / reach
    a = (upper**2 - lower**2 + reach**2) / (2 * reach)
    out = np.sqrt(np.maximum(upper**2 - a**2, 0))
    side = pole - (along @ pole)[:, None] * along
    return near + a * along + out * side / np.linalg.norm(side, axis=1, keepdims=True)


def _within(near: np.ndarray, far: np.ndarray, reach: float) -> np.ndarray:
    d = far - near
    return near + d * np.minimum(1.0, 0.995 * reach / np.linalg.norm(d, axis=1, keepdims=True))


def rower(real: PoseTrack | None = None) -> np.ndarray:
    """(N, J, 3): the body at each of the track's pictures. Joints no rule reads are NaN."""
    real = real or navy_row()
    k = compute(real)
    metres = k.cm_per_px / 100
    n, zero = len(real), np.zeros(len(real))
    at = {j: real.joint(f"{k.side}_{j}") * metres * [k.forward, -1] for j in ("hip", "wrist", "ankle")}
    ankle = np.median(at["ankle"], axis=0)
    lean, seat = np.radians(k.lean), np.median(at["hip"][:, 1])  # the seat rolls on a level rail
    hip = np.stack([at["hip"][:, 0], np.full(n, seat), zero], 1)
    shoulder = hip + TORSO * np.stack([np.sin(lean), np.cos(lean), zero], 1) + [0, 0, HALF["shoulder"]]
    hip = hip + [0, 0, HALF["hip"]]
    foot = np.tile([ankle[0], ankle[1], HALF["ankle"]], (n, 1))
    hip = _within(foot, hip, THIGH + SHIN)
    shoulder[:, 0] += hip[:, 0] - at["hip"][:, 0]
    wrist = _within(shoulder, np.c_[at["wrist"], np.full(n, HALF["wrist"])], UPPER_ARM + FOREARM)
    joints = {"hip": hip, "shoulder": shoulder, "ankle": foot, "wrist": wrist,
              "knee": _bend(hip, foot, THIGH, SHIN, np.array([0.0, 1.0, 0.0])),
              "elbow": _bend(shoulder, wrist, UPPER_ARM, FOREARM, np.array([-0.4, -1.0, 0.5]))}
    body = np.full((n, len(JOINT_NAMES), 3), np.nan)
    for name, p in joints.items():
        body[:, JOINT_NAMES.index(f"right_{name}")] = p
        body[:, JOINT_NAMES.index(f"left_{name}")] = p * [1, 1, -1]
    return body


@dataclass
class Laptop:
    """Stands `away` metres from the rower's middle, facing them: `facing` is degrees from square to their right
    side, 0 a camera at their right, -45 one at the front right, -135 one at the front left."""

    facing: float
    away: float = 1.7
    above: float = 0.15
    focal: float = 0.70  # over the picture's width

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.focal * W, 0, W / 2], [0, self.focal * W, H / 2], [0, 0, 1.0]])

    def pose(self, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(R, C): the camera's right, down and away as rows, and where it stands."""
        a = np.radians(self.facing)
        back = np.array([np.sin(a), 0, -np.cos(a)])
        C = middle - self.away * back + [0, self.above, 0]
        z = (middle - C) / np.linalg.norm(middle - C)
        x = np.cross(z, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z]), C


SQUARE, FRONT_RIGHT, FRONT_LEFT = Laptop(0.0), Laptop(-45.0), Laptop(-135.0)


def middle_of(body: np.ndarray) -> np.ndarray:
    return np.nanmedian(body.reshape(-1, 3), axis=0) * [1, 1, 0]


def film(body: np.ndarray, laptop: Laptop, view: str, noise_px: float = 0.0, delay_s: float = 0.0,
         stamps: np.ndarray | None = None, seed: int = 1) -> PoseTrack:
    """The pose track of the body as this laptop sees it. The camera runs free of the Navy film's own instants: it
    films at `stamps` where given, else half a picture's time after each, and stamps every picture `delay_s` late."""
    real = navy_row()
    t = np.tile(real.t, -(-len(body) // len(real)))[: len(body)] \
        + np.repeat(np.arange(-(-len(body) // len(real))), len(real))[: len(body)] * (real.t[-1] + 1 / 30)
    if stamps is None:
        stamps = t[:-1] + (1 / 60 if view == "front45" else 0.0)
    moved = np.stack([np.interp(stamps, t, body[:, j, c]) for j in range(body.shape[1]) for c in range(3)], 1)
    R, C = laptop.pose(middle_of(body))
    p = (moved.reshape(len(stamps), -1, 3) - C) @ R.T
    xy = p[..., :2] / p[..., 2:] * laptop.K[0, 0] + [W / 2, H / 2]
    xy = xy + np.random.default_rng(seed).normal(0, noise_px, xy.shape)
    vis = np.where(np.isfinite(xy[..., 0]), 0.7, 0.0)
    return PoseTrack(stamps + delay_s, xy, vis, np.full(p.shape, np.nan), W, H, {**real.meta, "view": view})


def hips_of(body: np.ndarray) -> np.ndarray:
    """Where the rower's hips are on average over the row: the middle of the two, forward, up and right of the rail."""
    return np.nanmean(body[:, JOINT_NAMES.index("right_hip")], axis=0) * [1, 1, 0]


def depth_of(body: np.ndarray, laptop: Laptop) -> float:
    """How far in front of the laptop the rower's hips are, along its line of sight: its z."""
    R, C = laptop.pose(middle_of(body))
    return float((hips_of(body) - C) @ R[2])


def true_rig(body: np.ndarray, side: Laptop, front: Laptop, lag_s: float = 0.0) -> Rig:
    """Where the two laptops really stand, as `calibrate` would say it."""
    (Rs, Cs), (Rf, Cf) = side.pose(middle_of(body)), front.pose(middle_of(body))
    axes = Rs @ np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    hips = (hips_of(body) - Cs) * [1, 1, -1]  # the rig's axes run forward, up and left
    return Rig({"side": (W, H), "front45": (W, H)}, {"side": side.K, "front45": front.K}, Rf @ Rs.T,
               (Rf @ (Cs - Cf)).reshape(3, 1), axes, float(Cs[2]), {j: w for j, (w, _) in WIDTHS.items()}, lag_s,
               1.0, 250, "2026-12-21T10:00:00-08:00", tuple(float(x) for x in hips))


def angle_at(body: np.ndarray, a: str, b: str, c: str) -> np.ndarray:
    """The right side's angle at joint `b`, seen square from the side: the law of cosines on its three lengths."""
    p = [body[:, JOINT_NAMES.index(f"right_{j}"), :2] for j in (a, b, c)]
    ab, bc, ac = (np.linalg.norm(u - v, axis=1) for u, v in ((p[0], p[1]), (p[1], p[2]), (p[0], p[2])))
    return np.degrees(np.arccos(np.clip((ab**2 + bc**2 - ac**2) / (2 * ab * bc), -1, 1)))
