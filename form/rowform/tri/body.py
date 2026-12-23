"""The rower as two cameras see them: a body with a left and a right half, moving along one upright plane.

On a rowing machine both hands hold one handle, both feet stand on one footplate and the seat runs on one rail,
so a rower's left and right joints share their place along the machine and their height, and sit about as far to
either side of the rail all stroke long. That turns two cameras' four sightings of a pair of joints (left and
right, in each picture) into eight numbers about four unknowns: how far along, how high, how far apart, and where
the middle is, the last two nearly the same in every picture. One sighting that is wrong, such as an arm the body
hides or a hand past the picture's edge, is outvoted by the other three instead of bending the answer, which a
plain meeting of two lines of sight (`angles.triangulate_points`) cannot do.

`calibrate` finds where the cameras stand by asking which placing makes all the sightings of a stretch of rowing
fit such a body best, and `sideview` then reads every picture of the row with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..join.offsets import absolute_times
from ..track import JOINT_NAMES, PoseTrack

# Half the distance between the left and right joint in metres (adults: Drillis and Contini's breadths, and the
# hands on a rowing machine's handle), and how far it strays from the rower's own during a stroke: the elbows flare.
WIDTHS = {"shoulder": (0.19, 0.03), "elbow": (0.25, 0.12), "wrist": (0.21, 0.03), "hip": (0.135, 0.03),
          "knee": (0.12, 0.04), "ankle": (0.10, 0.03), "ear": (0.075, 0.02), "heel": (0.10, 0.03),
          "foot_index": (0.11, 0.03)}
MIDDLE_SPREAD_M = 0.02  # how far a pair's middle strays from over the rail
MIN_VISIBILITY = 0.3  # a pose model surer than this of a joint is listened to, by the square of how sure it is
EDGE_SHARE = 0.02  # a joint this near the picture's edge, as a share of its size, may be a guess at one past it
SOFT_PX = 8.0  # a sighting off by more than this counts ever less (Cauchy)
MAX_BRACKET_S = 0.1  # a joint is read between two of the other camera's pictures no farther apart than this
_SPAN_M = 1.5  # about how far the cameras stand off: only the first round's guess at what a pixel is worth


def at_times(track: PoseTrack, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The track's joints at the epoch seconds `t`, read between its pictures: ((N, J, 2) pixels, (N, J)
    confidence), the confidence 0 where no two pictures near enough surround the moment."""
    if len(track) < 2:
        return np.full((len(t), len(JOINT_NAMES), 2), np.nan), np.zeros((len(t), len(JOINT_NAMES)))
    own = absolute_times(track)
    right = np.searchsorted(own, t).clip(1, len(own) - 1)
    left = right - 1
    span = own[right] - own[left]
    w = (t - own[left]) / np.maximum(span, 1e-9)
    ok = (w >= 0) & (w <= 1) & (span <= MAX_BRACKET_S)
    xy = track.xy[left] * (1 - w)[:, None, None] + track.xy[right] * w[:, None, None]
    return xy, np.where(ok[:, None], np.minimum(track.vis[left], track.vis[right]), 0.0)


def trust(xy: np.ndarray, vis: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """How much each sighting counts before the fit has had its say; 0 where there is none to use."""
    w, h = size
    with np.errstate(invalid="ignore"):
        ok = (vis >= MIN_VISIBILITY) & (xy[..., 0] > EDGE_SHARE * w) & (xy[..., 0] < (1 - EDGE_SHARE) * w) \
            & (xy[..., 1] > EDGE_SHARE * h) & (xy[..., 1] < (1 - EDGE_SHARE) * h)
    return np.where(ok, vis, 0.0) ** 2


@dataclass
class Sightings:
    """Four sightings of N pairs of joints: the first camera's left and right, then the second's."""

    centre: np.ndarray  # (4, 3) where each sighting's camera stands
    ray: np.ndarray  # (4, N, 3) unit directions toward the joint
    focal: np.ndarray  # (4,) pixels
    trust: np.ndarray  # (4, N)


HALVES = (1.0, -1.0, 1.0, -1.0)  # which side of the middle each of the four sightings is of: left, right, left, right


def rays(xy: np.ndarray, K: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    """Unit directions of the pixels `xy` in the first camera's frame; `R` takes that frame to this camera's."""
    d = np.stack([(xy[..., 0] - K[0, 2]) / K[0, 0], (xy[..., 1] - K[1, 2]) / K[1, 1], np.ones(xy.shape[:-1])], -1)
    d = np.nan_to_num(d / np.linalg.norm(d, axis=-1, keepdims=True))
    return d if R is None else d @ R


def places(s: Sightings, axes: np.ndarray, middle: float, half: np.ndarray, spread: np.ndarray,
           start: np.ndarray | None = None, rounds: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each pair of joints is: ((N, 4) metres forward, up, half the pair's width and the middle's place to the
    left; (4, N) how far each sighting misses it, in pixels; (4, N) how much each sighting counted in the end).

    `axes` has the rower's forward, up and left as columns. Iterated least squares: every round solves all pairs at
    once with the sightings weighed by how well they fitted the round before."""
    n = s.trust.shape[1]
    toward = [axes @ np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, h, 1]]) for h in HALVES]

    def missed(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px, depth = np.empty((4, n)), np.empty((4, n))
        for i, M in enumerate(toward):
            v = q @ M.T - s.centre[i]
            along = np.einsum("nd,nd->n", v, s.ray[i])
            depth[i] = np.maximum(along, 0.3)
            px[i] = np.linalg.norm(v - along[:, None] * s.ray[i], axis=1) * s.focal[i] / depth[i]
        return px, depth

    q, depth, counted = start, np.full((4, n), _SPAN_M), s.trust
    if start is not None:
        px, depth = missed(start)
        counted = s.trust / (1 + (px / SOFT_PX) ** 2)
    # One spread off the usual width costs what a fully trusted sighting SOFT_PX off does.
    hold_half, hold_middle = (SOFT_PX / spread) ** 2, (SOFT_PX / MIDDLE_SPREAD_M) ** 2
    for _ in range(rounds):
        A, b = np.zeros((n, 4, 4)), np.zeros((n, 4))
        for i, M in enumerate(toward):
            k = counted[i] * (s.focal[i] / depth[i]) ** 2
            along, c = s.ray[i] @ M, s.ray[i] @ s.centre[i]
            A += k[:, None, None] * (M.T @ M - along[:, :, None] * along[:, None, :])
            b += k[:, None] * (M.T @ s.centre[i] - along * c[:, None])
        A[:, 2, 2] += hold_half
        b[:, 2] += hold_half * half
        A[:, 3, 3] += hold_middle
        b[:, 3] += hold_middle * middle
        A[:, 0, 0] += 1e-3  # a pair nobody saw still solves; its trust says to leave it out
        A[:, 1, 1] += 1e-3
        q = np.linalg.solve(A, b[..., None])[..., 0]
        px, depth = missed(q)
        counted = s.trust / (1 + (px / SOFT_PX) ** 2)
    return q, px, counted
