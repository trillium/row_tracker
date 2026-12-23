"""A known two-camera rig, and the pictures it would take, for the 3D tests.

The second camera is placed by a typed rotation and distance, so every expected number (the
baseline, the focal length, a joint's angle) is the one typed here, never read back from the code under test.
Board pictures are the real ChArUco board page warped through each camera's pinhole; body points are the
real MediaPipe world-coordinate readings of the Navy rowing fixtures, projected through the same cameras.
"""

from __future__ import annotations

import cv2
import numpy as np

from rowform.track import PoseTrack
from rowform.tri.board import COLUMNS, ROWS, SQUARE_M, make_board
from rowform.tri.calibrate import Rig

W, H, F = 1280, 720, 1000.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
CENTRE = np.array([0.0, 0.0, 3.0])  # where the rower sits, in the side camera's frame


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def second_pose(around_deg: float, centre: np.ndarray = CENTRE) -> tuple[np.ndarray, np.ndarray]:
    """R, T taking the side camera's frame to a camera that has gone `around_deg` round the rower at `centre`."""
    R = rot_y(around_deg)
    return R, centre - R @ centre


def make_rig(around_deg: float = 135.0, centre: np.ndarray = CENTRE) -> Rig:
    R, T = second_pose(around_deg, centre)
    return Rig({"side": (W, H), "front45": (W, H)}, {"side": K.copy(), "front45": K.copy()},
               {"side": np.zeros(5), "front45": np.zeros(5)}, R, T.reshape(3, 1),
               {"side": 0.3, "front45": 0.3}, 0.4, 20, "2026-12-21T10:00:00-08:00")


def project(points: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(N, 3) points in the side camera's frame to pixels of a camera at (R, T)."""
    cam = points @ R.T + T.reshape(1, 3)
    return (cam @ K.T)[:, :2] / cam[:, 2:3]


BOARD_CENTRE = np.array([0.0, 0.0, 1.4])  # held at arm's length from cameras that stand a little over a metre off


def board_views(around_deg: float, n: int = 30, seed: int = 3):
    """n moments in which a board, tilted a little differently each time, is filmed by both cameras: lists
    of (side image, front image). The board hangs where the rig's cameras converge, facing the middle of the two;
    the rig is `make_rig(around_deg, BOARD_CENTRE)`."""
    rng = np.random.default_rng(seed)
    board = make_board()
    size = (1400, 933)
    img = board.generateImage(size, marginSize=0, borderBits=1)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    R2, T2 = second_pose(around_deg, BOARD_CENTRE)
    out = []
    for _ in range(n):
        facing = -around_deg / 2 + rng.uniform(-22, 22)
        # The board's own axes (u right, v down, u x v = normal) read unmirrored when the normal points away from the
        # viewer, so it faces the cameras with its normal turned to the far side: -around/2 about the vertical.
        Rb = rot_y(facing) @ rot_x(rng.uniform(-25, 25)) @ rot_z(rng.uniform(-20, 20))
        centre = BOARD_CENTRE + rng.uniform(-0.1, 0.1, 3) * [1, 1, 0.5]
        # board plane: X = Rb @ [u, v, 0] + centre, with (u, v) metres from the board's own corner
        half = np.array([COLUMNS * SQUARE_M / 2, ROWS * SQUARE_M / 2, 0.0])
        views = []
        for R, T in ((np.eye(3), np.zeros(3)), (R2, T2)):
            corners_m = np.array([[0, 0, 0], [COLUMNS * SQUARE_M, 0, 0], [COLUMNS * SQUARE_M, ROWS * SQUARE_M, 0],
                                  [0, ROWS * SQUARE_M, 0]]) - half
            world = (Rb @ corners_m.T).T + centre
            dst = project(world, R, T).astype(np.float32)
            margin = 60
            src = np.float32([[margin, margin], [margin + size[0], margin], [margin + size[0], margin + size[1]],
                              [margin, margin + size[1]]])
            M = cv2.getPerspectiveTransform(src, dst)
            views.append(cv2.warpPerspective(img, M, (W, H), borderValue=255))
        out.append(tuple(views))
    return out


def body_tracks(real: PoseTrack, around_deg: float, noise_px: float = 0.0, seed: int = 1,
                shift_deg: float = 0.0, tilt_deg: float = 0.0, centre: np.ndarray = CENTRE,
                front_delay_s: float = 0.0, front_t: np.ndarray | None = None) -> tuple[PoseTrack, PoseTrack, np.ndarray]:
    """Side and front tracks of the real Navy body, as the rig's cameras would see it, and its 3D truth
    (N, J, 3). `shift_deg` takes the second camera round the rower and `tilt_deg` pitches it, after the rig was made,
    as a bumped laptop would. `front_delay_s` makes the second camera free-running: each of its frames is taken that
    much after the side camera's, of a body that has moved on, and stamped with its own time (the truth returned is the
    side camera's instants')."""
    rng = np.random.default_rng(seed)
    truth = real.world.copy() + centre
    n, nj = truth.shape[:2]
    R2, T2 = second_pose(around_deg, centre)
    R2s = rot_x(tilt_deg) @ rot_y(shift_deg) @ R2
    T2s = T2 if shift_deg == 0 else centre - rot_y(shift_deg) @ R2 @ centre
    T2s = rot_x(tilt_deg) @ T2s
    flat = truth.reshape(-1, 3)
    side_xy = project(flat, np.eye(3), np.zeros(3)).reshape(n, nj, 2)
    ft = real.t + front_delay_s if front_t is None else np.asarray(front_t, dtype=float)
    if front_delay_s or front_t is not None:
        later = np.stack([np.stack([np.interp(ft, real.t, truth[:, j, c]) for c in range(3)], -1)
                          for j in range(nj)], 1)
    else:
        later = truth
    nf = len(ft)
    front_xy = project(later.reshape(-1, 3), R2s, T2s).reshape(nf, nj, 2)

    def track(xy: np.ndarray, view: str) -> PoseTrack:
        t = ft if view == "front45" else real.t
        m = len(t)
        return PoseTrack(t.copy(), xy + rng.normal(0, noise_px, xy.shape) if noise_px else xy.copy(),
                         np.full((m, nj), 0.9), np.full((m, nj, 3), np.nan), W, H, {**real.meta, "view": view})

    return track(side_xy, "side"), track(front_xy, "front45"), truth
