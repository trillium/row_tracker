"""Finds where the two cameras stand from the rower alone, and holds the result (the rig).

Nothing is held up or pressed: a minute of rowing is a few hundred moments in which both cameras saw the same
shoulders, elbows, wrists, hips and knees. The fit looks for the placing of the cameras, their lenses' focal
lengths and the leftover lag between their clocks under which all those sightings belong to one body, left and
right alike, moving along one level rail (`body`). A laptop that has been moved is found again the same way, from
the next minute of rowing.

Calibrating from the people in the pictures is known to work for walkers (Takahashi et al. 2018, "Human Pose as
Calibration Pattern"); the packages that do it (Pose2Sim, Kineo) are whole motion-capture systems. The lines of
sight alone, as they use them, placed these cameras up to 20 degrees apart from one minute to the next, because a
rower turns so little; the body's symmetry is what holds them still.

A body gives no metres, so the rower's own torso is the ruler, `kinematics.TORSO_CM`, as it is for one camera.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..join.offsets import absolute_times, learn_offset
from ..kinematics import TORSO_CM, compute
from ..strokes import segment
from ..track import JOINT_NAMES, MIN_VISIBILITY, PoseTrack
from .body import SOFT_PX, WIDTHS, Sightings, at_times, places, rays, trust

VIEWS = ("side", "front45")
RIG_FILE = "rig-calibration.json"
FORMAT = "rowform-rig/2"

# The feet are left out: they hardly move, so they say little, and a laptop's picture cuts them off most often.
FITTED = ("shoulder", "elbow", "wrist", "hip", "knee")
LIMBS = (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"))
MIN_SIGHTINGS = 5  # of the ten joints, how many each camera must have seen for a moment to be used
MAX_MOMENTS = 250  # spread over the stretch: more add time, not accuracy
MIN_MOMENTS = 100
FOCAL_GUESS = 0.70  # focal length over picture width of a laptop's camera, about 71 degrees across

# What the fit is told before it sees a picture, and how far off each may be for the price of half a pixel at
# every sighting.
FOCAL_SPREAD = 0.05  # share of the guess: laptops differ less than a body can tell
TORSO_SPREAD_M = 0.005
WIDTH_SPREAD_M = 0.03
SLOPE_SPREAD_DEG = 1.0  # the rail is level: the hips' path along it may seem to climb this much
LIMB_SPREAD_M = 0.02  # a limb keeps its length all stroke long: how much the found one may seem to change
LIMB_SURE = 0.1  # a limb seen less surely than this, on average, counts for its share of it
PRIOR_PX = 0.5

# Where the fit starts: from what each picture says of its own camera (`seen_from`), wherever the laptops stand, and
# from the places they usually have, as (facing in degrees from square to the rower's right side, metres away).
STARTS = (((0.0, 1.4), (-135.0, 1.4)), ((-45.0, 1.4), (-135.0, 1.4)))
DOWN_DEG = (0.0, 15.0)  # a laptop at the rower's height looks level, one on a table down at them
HEAD_ON_DEG = 50.0  # a picture taken from farther round than this tells poorly which way the rower goes across it
# How many rounds the tries still in the race get, and how many of them go on. Half-way from a wrong start already
# looks believable, so more than one is followed to where it settles.
RACE = ((3, 3), (6, 2), (50, 1))
MAX_MISS_PX = 15.0  # a fit whose sightings miss by more than this, at the median, is refused
MAX_WIDTH_OFF_M = 0.075  # joints this much nearer together or farther apart than an adult's: not a person
MIN_TURN_DEG = 35.0  # cameras closer in direction than this, or to facing each other, cannot tell near from far
MIN_ROWING_S = 15.0  # at 30 pictures a second: half a dozen strokes
MIN_TRAVEL_M = 0.4  # the hands' travel over the stretch: less is not rowing


class CalibrationError(ValueError):
    """The stretch cannot place the cameras; the message says why."""


class SpotsError(CalibrationError):
    """The laptops stand where no two views can be read together; `advice` tells the rower what to move."""

    def __init__(self, apart_deg: float):
        super().__init__(apart_deg)  # and no more: the hub's placing process sends the error back by its arguments
        self.apart_deg = apart_deg

    def __str__(self) -> str:
        return f"the cameras face {self.apart_deg:.0f} degrees apart, which cannot tell near from far"

    @property
    def advice(self) -> str:
        if self.apart_deg < 90:
            return "Both laptops see you from nearly the same side: move one of them farther round you."
        return "The laptops face each other across you: move one of them a foot or two to the side."


@dataclass
class Rig:
    size: dict[str, tuple[int, int]]  # view -> (width, height) of the pictures it was fitted on
    K: dict[str, np.ndarray]
    R: np.ndarray  # side camera frame -> front45 camera frame
    T: np.ndarray  # metres, by the torso's ruler
    axes: np.ndarray  # the rower's forward, up and left as columns, in the side camera's frame
    middle_m: float  # how far left of the side camera the rail runs
    half_m: dict[str, float]  # half the distance between this rower's left and right joints
    lag_s: float  # how much later the front view stamps an instant than the side view does
    miss_px: float  # the median sighting's distance from the fitted body
    moments: int
    created: str
    # Where the rower's hips are, on average over the stretch: metres forward, up and left of the side camera, in the
    # rower's axes. None in a rig saved before it was kept; such a rig places no camera's depth.
    hips_m: tuple[float, float, float] | None = None

    def projection(self, view: str) -> np.ndarray:
        """3x4 matrix taking a point in the side camera's frame to this view's normalised image plane."""
        if view == "side":
            return np.hstack([np.eye(3), np.zeros((3, 1))])
        return np.hstack([self.R, self.T.reshape(3, 1)])

    def facing_deg(self, view: str) -> float:
        """Which way the camera faces, seen from above: 0 is square to the rower's right side, and negative is
        turned back toward the rower from farther ahead, so a camera at the front right reads about -45."""
        look = np.array([0, 0, 1.0]) if view == "side" else self.R.T @ [0, 0, 1.0]
        return float(np.degrees(np.arctan2(look @ self.axes[:, 0], look @ self.axes[:, 2])))

    def depth_m(self, view: str) -> float | None:
        """How far in front of this camera the rower's hips are, along its line of sight (its z), in metres by the
        rower's torso; None where the rig does not know where the hips are."""
        if self.hips_m is None:
            return None
        hips = self.axes @ np.asarray(self.hips_m, dtype=float)  # in the side camera's frame
        return float(hips[2] if view == "side" else (self.R @ hips + self.T.reshape(3))[2])

    def swapped(self) -> "Rig":
        """The same two laptops with their views exchanged, so the front45 camera's frame is the one all is in."""
        R, T = self.R.T, -self.R.T @ self.T.reshape(3, 1)
        moved = (-self.R.T @ self.T.reshape(3)) @ self.axes  # the front45 camera, forward, up and left of the side one
        other = {"side": "front45", "front45": "side"}
        return Rig({v: self.size[other[v]] for v in VIEWS}, {v: self.K[other[v]] for v in VIEWS}, R, T,
                   self.R @ self.axes, self.middle_m - float(moved[2]), dict(self.half_m), -self.lag_s,
                   self.miss_px, self.moments, self.created,
                   None if self.hips_m is None else tuple(float(x) for x in np.subtract(self.hips_m, moved)))

    def to_dict(self) -> dict:
        return {
            "format": FORMAT, "created": self.created,
            "views": {v: {"size": list(self.size[v]), "K": self.K[v].tolist(),
                          "facing_deg": round(self.facing_deg(v), 1)} for v in VIEWS},
            "R": self.R.tolist(), "T": self.T.reshape(-1).tolist(), "axes": self.axes.tolist(),
            "middle_m": self.middle_m, "half_m": self.half_m, "lag_s": self.lag_s,
            "miss_px": round(self.miss_px, 2), "moments": self.moments,
            **({} if self.hips_m is None else {"hips_m": list(self.hips_m)}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Rig":
        if d.get("format") != FORMAT:
            raise ValueError("not a rig file of this version")
        v = d["views"]
        return cls({n: tuple(v[n]["size"]) for n in VIEWS}, {n: np.array(v[n]["K"]) for n in VIEWS},
                   np.array(d["R"]), np.array(d["T"]).reshape(3, 1), np.array(d["axes"]), d["middle_m"],
                   dict(d["half_m"]), d["lag_s"], d["miss_px"], d["moments"], d["created"],
                   tuple(d["hips_m"]) if "hips_m" in d else None)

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


class RigMismatch(ValueError):
    """The rig was fitted on pictures of another size than the tracks."""


def check_sizes(rig: Rig, side: PoseTrack, front: PoseTrack) -> None:
    for view, track in zip(VIEWS, (side, front)):
        if (track.width, track.height) != tuple(rig.size[view]):
            raise RigMismatch(f"the {view} view's pictures are {track.width}x{track.height} but the rig was "
                              f"fitted at {rig.size[view][0]}x{rig.size[view][1]}")


def _axes(R: np.ndarray, facing: float) -> np.ndarray:
    """The rower's forward, up and left in the side camera's frame, which faces `facing` radians from square. A
    laptop on a level surface has a level picture, so up is square to both pictures' left-right axes."""
    across = np.array([1.0, 0, 0])
    up = np.cross(across, R.T @ across)
    up /= np.linalg.norm(up)
    up = up if up[1] < 0 else -up  # a picture's y grows downward
    forward = np.cos(facing) * across + np.sin(facing) * np.cross(up, across)
    return np.stack([forward, up, np.cross(up, forward)], 1)


def _length_changes(at: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """How much each of LIMBS changes length over the stretch (standard deviation, metres), from `body.places`'
    (N, FITTED, 4) and how surely each was seen. A limb hardly ever seen says as little."""
    out = []
    for one, other in LIMBS:
        i, j = FITTED.index(one), FITTED.index(other)
        length = np.linalg.norm(at[:, i, :3] - at[:, j, :3], axis=1)  # one half of the body: its middle is shared
        w = np.minimum(sure[:, i], sure[:, j])
        out.append(np.sqrt(np.average((length - np.average(length, weights=w)) ** 2, weights=w)
                           * min(1.0, w.mean() / LIMB_SURE)))
    return np.array(out)


# The fit's unknowns, one flat vector: R as a rotation vector, T, the log of each focal length over its guess, the
# lag, the side camera's facing, the rail's place and the half widths of FITTED.
_ROT, _T, _FOCAL, _LAG, _FACING, _MIDDLE, _HALF = slice(0, 3), slice(3, 6), slice(6, 8), 8, 9, 10, slice(11, 16)
_NUDGE = np.array([1e-4] * 6 + [1e-3, 1e-3, 2e-3, 1e-3, 1e-3] + [1e-3] * 5)  # to see each one's effect


class _Stretch:
    """A stretch of rowing both cameras filmed, and how well a placing of the cameras explains it."""

    def __init__(self, side: PoseTrack, front: PoseTrack, lag_s: float):
        self.front, self.size = front, {"side": (side.width, side.height), "front45": (front.width, front.height)}
        self.left = [JOINT_NAMES.index(f"left_{j}") for j in FITTED]
        self.right = [JOINT_NAMES.index(f"right_{j}") for j in FITTED]
        both = self.left + self.right
        t = absolute_times(side)
        side_trust, front_trust = trust(side.xy, side.vis, self.size["side"]), self._front(t + lag_s)[1]
        used = np.flatnonzero(((side_trust[:, both] > 0).sum(1) >= MIN_SIGHTINGS)
                              & ((front_trust[:, both] > 0).sum(1) >= MIN_SIGHTINGS))
        if len(used) > MAX_MOMENTS:
            used = used[np.linspace(0, len(used) - 1, MAX_MOMENTS).astype(int)]
        self.t, self.xy, self.trust = t[used], side.xy[used], side_trust[used]
        self.spread = np.tile([WIDTHS[j][1] for j in FITTED], len(used))
        self.usual = np.array([WIDTHS[j][0] for j in FITTED])
        self.body: np.ndarray | None = None  # the pairs' places at the best placing so far: the next one starts there

    def __len__(self) -> int:
        return len(self.t)

    def _front(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy, vis = at_times(self.front, t)
        return xy, trust(xy, vis, self.size["front45"])

    def K(self, view: str, log_focal: float) -> np.ndarray:
        w, h = self.size[view]
        f = FOCAL_GUESS * w * np.exp(log_focal)
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    def misses(self, p: np.ndarray, keep: bool = False) -> np.ndarray:
        """What the fit makes small: every sighting's miss, softened, then what each prior is off by."""
        R = cv2.Rodrigues(p[_ROT].reshape(3, 1))[0]
        Ka, Kb = (self.K(v, f) for v, f in zip(VIEWS, p[_FOCAL]))
        xy, front_trust = self._front(self.t + p[_LAG])
        a, b = rays(self.xy, Ka), rays(xy, Kb, R)
        halves = (self.left, self.right)
        s = Sightings(np.stack([np.zeros(3)] * 2 + [-R.T @ p[_T]] * 2),
                      np.stack([r[:, i].reshape(-1, 3) for r in (a, b) for i in halves]),
                      np.array([Ka[0, 0]] * 2 + [Kb[0, 0]] * 2),
                      np.stack([w[:, i].ravel() for w in (self.trust, front_trust) for i in halves]))
        half = np.tile(p[_HALF], len(self))
        q, px, counted = places(s, _axes(R, p[_FACING]), p[_MIDDLE], half, self.spread, self.body,
                                8 if self.body is None else 3)
        if keep:
            self.body, self.px, self.counted = q, px[s.trust > 0], counted
        n = max(int((s.trust > 0).sum()), 1)
        seen = (np.sqrt(s.trust) * SOFT_PX * np.sqrt(np.log1p((px / SOFT_PX) ** 2))).ravel() / np.sqrt(n)
        by_joint = q.reshape(len(self), len(FITTED), 4)
        sure = counted.reshape(4, len(self), -1).sum(0) + 1e-9
        shoulder, hip = by_joint[:, FITTED.index("shoulder")], by_joint[:, FITTED.index("hip")]
        torso = np.median(np.hypot(shoulder[:, 0] - hip[:, 0], shoulder[:, 1] - hip[:, 1]))
        w = sure[:, FITTED.index("hip")]
        along, high = hip[:, 0] - np.average(hip[:, 0], weights=w), hip[:, 1]
        slope = np.degrees(np.sum(w * along * high) / (np.sum(w * along**2) + 1e-4 * np.sum(w)))
        priors = np.concatenate([_length_changes(by_joint, sure) / LIMB_SPREAD_M, p[_FOCAL] / FOCAL_SPREAD,
                                 [(torso - TORSO_CM / 100) / TORSO_SPREAD_M], [slope / SLOPE_SPREAD_DEG],
                                 (p[_HALF] - self.usual) / WIDTH_SPREAD_M])
        return np.concatenate([seen, PRIOR_PX * priors])

    def fit(self, p: np.ndarray, rounds: int) -> tuple[np.ndarray, float, bool]:
        """Levenberg-Marquardt from `p`, its slopes read off by nudging each unknown: the best placing, its cost,
        and whether it settled there rather than ran out of rounds on the way."""
        self.body = None
        r = self.misses(p, keep=True)
        cost, damp = float(r @ r), 1e-2
        for _ in range(rounds):
            here = self.misses(p)  # again from the body just kept, as every nudged one is
            J = np.stack([(self.misses(p + h) - here) / h.max() for h in np.diag(_NUDGE)], 1)
            A, g = J.T @ J, J.T @ r
            while damp < 1e6:
                step = -np.linalg.solve(A + damp * np.diag(np.diag(A) + 1e-9), g)
                tried = self.misses(p + step)
                if tried @ tried < cost:
                    break
                damp *= 5
            else:
                return p, cost, True
            gained = cost - float(tried @ tried)
            p, damp = p + step, max(damp / 5, 1e-7)
            r = self.misses(p, keep=True)
            cost = float(r @ r)
            if gained < 1e-4 * cost:
                return p, cost, True
        return p, cost, False

    def start(self, one: tuple[float, float], other: tuple[float, float], down_deg: float, lag_s: float) -> np.ndarray:
        """Two cameras facing these ways from so far off, `down_deg` below level, looking straight at the rower."""
        (facing_deg, away), (other_deg, other_away) = one, other
        level, down = np.cos(np.radians(down_deg)), np.sin(np.radians(down_deg))

        def looks(deg: float) -> np.ndarray:  # rows: the picture's right, down and away, in forward, down, left
            a = np.radians(deg)
            x, z = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a) * level, down, np.cos(a) * level])
            return np.stack([x, np.cross(z, x), z])

        R = looks(other_deg) @ looks(facing_deg).T
        T = np.array([0, 0, other_away]) - R @ np.array([0, 0, away])
        return np.concatenate([cv2.Rodrigues(R)[0].ravel(), T, [0, 0, lag_s, np.radians(facing_deg),
                                                                away * level * np.cos(np.radians(facing_deg))], self.usual])

    def start_from(self, rig: Rig) -> np.ndarray:
        focal = [np.log(rig.K[v][0, 0] / (FOCAL_GUESS * rig.size[v][0])) for v in VIEWS]
        return np.concatenate([cv2.Rodrigues(rig.R)[0].ravel(), rig.T.ravel(), focal,
                               [rig.lag_s, np.radians(rig.facing_deg("side")), rig.middle_m],
                               [rig.half_m[j] for j in FITTED]])

    def hips(self) -> tuple[float, float, float]:
        """The kept body's hips, forward, up and left of the side camera: each moment counted by how surely its
        sightings placed them, so a moment nobody saw the hips in counts for nothing."""
        hip = FITTED.index("hip")
        at = self.body.reshape(len(self), len(FITTED), 4)[:, hip]
        sure = self.counted.reshape(4, len(self), len(FITTED)).sum(0)[:, hip] + 1e-9
        return tuple(float(np.average(at[:, i], weights=sure)) for i in (0, 1, 3))

    def rig(self, p: np.ndarray, now: datetime | None) -> Rig:
        R = cv2.Rodrigues(p[_ROT].reshape(3, 1))[0]
        half = {j: w for j, (w, _) in WIDTHS.items()} | {j: float(w) for j, w in zip(FITTED, p[_HALF])}
        created = (now or datetime.now().astimezone()).isoformat(timespec="seconds")
        return Rig(self.size, {v: self.K(v, f) for v, f in zip(VIEWS, p[_FOCAL])}, R, p[_T].reshape(3, 1).copy(),
                   _axes(R, p[_FACING]), float(p[_MIDDLE]), half, float(p[_LAG]), float(np.median(self.px)),
                   len(self), created, self.hips())


def seen_from(track: PoseTrack) -> list[tuple[float, float]]:
    """Roughly which way the camera faces, in degrees from square to the rower's right side, and how many metres off it
    stands, from its picture alone: across it lie the shoulders by the sine of the angle and the reach by its cosine.
    Both ways round where the rower comes nearly straight at the camera or goes straight from it."""
    left, right, hip, wrist = (np.where(track.joint_vis(j)[:, None] >= MIN_VISIBILITY, track.joint(j), np.nan)
                               for j in ("left_shoulder", "right_shoulder", "right_hip", "right_wrist"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a joint never seen is all NaN
        # A torso leaning toward the camera looks short: the longest it gets is the ruler.
        torso = np.nanpercentile(np.linalg.norm(right - hip, axis=1), 90)
        across = np.nanmedian(right[:, 0] - left[:, 0]) / torso * (TORSO_CM / 100) / (2 * WIDTHS["shoulder"][0])
        ahead = np.nanmedian(wrist[:, 0] - hip[:, 0])
    if not np.isfinite([torso, across, ahead]).all():
        return []
    a = float(np.degrees(np.arcsin(np.clip(across, -1, 1))))
    ways = [a, np.copysign(180.0, a) - a]
    if ahead < 0:
        ways.reverse()
    return [(way, float(FOCAL_GUESS * track.width * TORSO_CM / 100 / torso))
            for way in (ways if abs(a) > HEAD_ON_DEG else ways[:1])]


def calibrate(side: PoseTrack, front: PoseTrack, lag_s: float, near: Rig | None = None,
              now: datetime | None = None) -> Rig:
    """The rig, from a stretch of rowing both cameras filmed; CalibrationError where the stretch cannot tell.
    `lag_s` is what `join.offsets.learn_offset` found, which the fit settles to the hundredth. `near` is a rig from
    earlier in the row: the search starts there too, and is much shorter where the cameras still stand so."""
    stretch = _Stretch(side, front, lag_s)
    if len(stretch) < MIN_MOMENTS:
        raise CalibrationError(f"both cameras saw the body together in only {len(stretch)} pictures")
    best: tuple[np.ndarray, float, bool] | None = None
    if near is not None and near.size == stretch.size:
        best = stretch.fit(stretch.start_from(near), 20)
    if best is None or not best[2] or np.median(stretch.px) > MAX_MISS_PX:
        seen = [(a, b) for a in seen_from(side) for b in seen_from(front)]
        tries = [stretch.start(a, b, down, lag_s) for a, b in seen for down in DOWN_DEG] \
            + [stretch.start(a, b, 0.0, lag_s) for a, b in STARTS]
        if best:
            tries.append(best[0])
        for rounds, stay in RACE:
            fits = sorted((stretch.fit(p, rounds) for p in tries), key=lambda fit: fit[1])[:stay]
            tries = [fit[0] for fit in fits]
        best = stretch.fit(tries[0], 5)  # once more, so that the body and the misses kept are the winner's
    rig = stretch.rig(best[0], now)
    hands = stretch.body.reshape(len(stretch), len(FITTED), 4)[:, FITTED.index("wrist"), 0]
    if np.subtract(*np.percentile(hands, [95, 5])) < MIN_TRAVEL_M:
        raise CalibrationError("the hands hardly moved: this is not rowing")
    if not rig.miss_px <= MAX_MISS_PX:
        raise CalibrationError(f"the two views do not fit one body (a joint misses by {rig.miss_px:.0f} px)")
    odd = [j for j in FITTED if abs(rig.half_m[j] - WIDTHS[j][0]) > MAX_WIDTH_OFF_M]
    if odd:
        raise CalibrationError(f"the body that fits both views has no person's {' and '.join(odd)}s")
    apart = float(np.degrees(np.arccos(np.clip(rig.R[2, 2], -1, 1))))
    if not MIN_TURN_DEG <= apart <= 180 - MIN_TURN_DEG / 2:
        raise SpotsError(apart)
    return rig


def _rowing(side: PoseTrack, front: PoseTrack) -> np.ndarray:
    """Which of the side view's pictures lie inside a stroke. A rower who gets off and walks about is no longer
    over the rail, and would bend the fit. A camera straight ahead of the rower sees no stroke go across its picture,
    so the one that sees more of them tells."""
    t, found = absolute_times(side), []
    for track in (side, front):
        inside = np.zeros(len(side), dtype=bool)
        if len(track) >= 2:
            its = absolute_times(track)
            for s in segment(compute(track).handle_cm):
                inside |= (t >= its[s.catch]) & (t <= its[s.next_catch])
        found.append(inside)
    return found[0] if np.count_nonzero(found[0]) >= 0.8 * np.count_nonzero(found[1]) else found[1]


def place(side: PoseTrack, front: PoseTrack, near: Rig | None = None) -> Rig:
    """The rig, from any stretch of a row: its strokes are found and the clocks' lag learned first."""
    inside = _rowing(side, front)
    if np.count_nonzero(inside) < MIN_ROWING_S * 30:
        raise CalibrationError(f"less than {MIN_ROWING_S:g} seconds of rowing to tell from")
    lag = learn_offset(side, front)
    if lag is None:
        raise CalibrationError("the two views could not be lined up in time: too little shared motion")
    rowed = replace(side, t=side.t[inside], xy=side.xy[inside], vis=side.vis[inside], world=side.world[inside],
                    back=side.back[inside])
    return calibrate(rowed, front, lag.offset_s, near)
