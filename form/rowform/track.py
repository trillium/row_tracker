"""A pose track: per-frame body landmarks from one recording, and its CSV form.

The track is the hand-off between pose extraction (MediaPipe, slow, needs a
video) and scoring (pure numpy, fast). Saving it as CSV lets a session be
re-scored after a rule changes without re-running the camera model, and lets
the tests run on real pose readings without MediaPipe installed.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The MediaPipe pose landmarks the checker reads, with their MediaPipe index.
# The ears came later (for the neck angle): a track saved before them reads
# back with the ears missing.
JOINTS: dict[str, int] = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}
JOINT_NAMES = list(JOINTS)

# What makes a joint a sighting rather than the model's guess at one it cannot see (`in_sight`).
MIN_VISIBILITY = 0.3  # under this score RTMPose is guessing
EDGE_SHARE = 0.02  # a joint past the picture's edge is put just inside it: this near, as a share of the picture's size

# Per joint: image x, y in pixels (y grows downward), the model's own confidence
# 0-1 (MediaPipe's visibility), and world x, y, z in metres (MediaPipe's
# hip-centred estimate; blank where RTMPose read, rowform.rtmpose).
_FIELDS = ("x", "y", "v", "wx", "wy", "wz")

# The back's outline, read from the pose model's body mask (rowform.posture):
# at each station, a share of the way from the hips to the shoulders, how far
# behind the hip-to-shoulder line the back's edge lies, as a share of that
# line's length. NaN where the edge was not read (no mask, or an arm in the way).
BACK_STATIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BACK_COLUMNS = [f"back_{round(s * 100)}" for s in BACK_STATIONS]


def in_sight(xy: np.ndarray, vis: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Which of the (..., 2) pixels are joints the picture of this (width, height) shows."""
    w, h = size
    x, y = xy[..., 0], xy[..., 1]
    with np.errstate(invalid="ignore"):
        return (vis >= MIN_VISIBILITY) & (x > EDGE_SHARE * w) & (x < (1 - EDGE_SHARE) * w) \
            & (y > EDGE_SHARE * h) & (y < (1 - EDGE_SHARE) * h)


@dataclass
class PoseTrack:
    """Landmarks for N frames. Frames with no person detected hold NaN."""

    t: np.ndarray  # (N,) seconds from the start of the recording
    xy: np.ndarray  # (N, J, 2) image pixels
    vis: np.ndarray  # (N, J) visibility
    world: np.ndarray  # (N, J, 3) metres
    width: int
    height: int
    meta: dict[str, str] = field(default_factory=dict)
    back: np.ndarray | None = None  # (N, len(BACK_STATIONS)) outline offsets; None reads as all NaN

    def __post_init__(self) -> None:
        if self.back is None:
            self.back = np.full((len(self.t), len(BACK_STATIONS)), np.nan)

    def __len__(self) -> int:
        return len(self.t)

    def joint(self, name: str) -> np.ndarray:
        return self.xy[:, JOINT_NAMES.index(name), :]

    def joint_vis(self, name: str) -> np.ndarray:
        return self.vis[:, JOINT_NAMES.index(name)]

    def joint_world(self, name: str) -> np.ndarray:
        return self.world[:, JOINT_NAMES.index(name), :]

    def slice(self, start: int, stop: int) -> "PoseTrack":
        return PoseTrack(
            self.t[start:stop],
            self.xy[start:stop],
            self.vis[start:stop],
            self.world[start:stop],
            self.width,
            self.height,
            dict(self.meta),
            self.back[start:stop],
        )


class TrackBuilder:
    """Collects frames one at a time (a live camera has no known length)."""

    def __init__(self, width: int, height: int, meta: dict[str, str] | None = None):
        self.width = width
        self.height = height
        self.meta = dict(meta or {})
        self._t: list[float] = []
        self._rows: list[np.ndarray] = []
        self._back: list[np.ndarray] = []

    def add(self, t: float, landmarks: np.ndarray | None, back: np.ndarray | None = None) -> None:
        """landmarks: (J, 6) array of x_px, y_px, vis, wx, wy, wz, or None.
        back: the back outline's offsets at BACK_STATIONS, or None when it was not read."""
        self._t.append(t)
        if landmarks is None:
            landmarks = np.full((len(JOINT_NAMES), len(_FIELDS)), np.nan)
        self._rows.append(np.asarray(landmarks, dtype=float))
        self._back.append(np.full(len(BACK_STATIONS), np.nan) if back is None else np.asarray(back, dtype=float))

    def __len__(self) -> int:
        return len(self._t)

    def build(self) -> PoseTrack:
        return self._build(0)

    def build_tail(self, seconds: float) -> PoseTrack:
        """The last `seconds` of frames, keeping their original times."""
        if not self._t:
            return self._build(0)
        start = int(np.searchsorted(np.asarray(self._t), self._t[-1] - seconds))
        return self._build(start)

    def _build(self, start: int) -> PoseTrack:
        n, j = len(self._t) - start, len(JOINT_NAMES)
        rows = np.stack(self._rows[start:]) if n > 0 else np.empty((0, j, len(_FIELDS)))
        back = np.stack(self._back[start:]) if n > 0 else np.empty((0, len(BACK_STATIONS)))
        return PoseTrack(
            t=np.asarray(self._t[start:], dtype=float),
            xy=rows[:, :, 0:2].reshape(n, j, 2),
            vis=rows[:, :, 2].reshape(n, j),
            world=rows[:, :, 3:6].reshape(n, j, 3),
            width=self.width,
            height=self.height,
            meta=dict(self.meta),
            back=back,
        )


def _columns() -> list[str]:
    return ["t"] + [f"{name}_{fld}" for name in JOINT_NAMES for fld in _FIELDS] + BACK_COLUMNS


def write_csv(track: PoseTrack, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(f"# width={track.width} height={track.height}\n")
        for key, value in track.meta.items():
            f.write(f"# {key}={value}\n")
        w = csv.writer(f)
        w.writerow(_columns())
        for i in range(len(track)):
            row = [f"{track.t[i]:.4f}"]
            for j in range(len(JOINT_NAMES)):
                vals = (*track.xy[i, j], track.vis[i, j], *track.world[i, j])
                for k, val in enumerate(vals):
                    if math.isnan(val):
                        row.append("")
                    else:
                        row.append(f"{val:.1f}" if k < 2 else f"{val:.3f}" if k == 2 else f"{val:.4f}")
            row += ["" if math.isnan(val) else f"{val:.3f}" for val in track.back[i]]
            w.writerow(row)


def read_csv(path: str | Path) -> PoseTrack:
    path = Path(path)
    meta: dict[str, str] = {}
    width = height = 0
    with path.open(newline="") as f:
        lines = f.read().splitlines()
    body = []
    for line in lines:
        if not line.startswith("#"):
            body.append(line)
            continue
        text = line[1:].strip()
        if text.startswith("width="):
            size = dict(part.partition("=")[::2] for part in text.split())
            width, height = int(size["width"]), int(size["height"])
        else:
            # One key per line; the value runs to the end ("camera 0", "Erg row.mov").
            key, _, value = text.partition("=")
            if key:
                meta[key] = value
    reader = csv.reader(body)
    header = next(reader)
    # Columns are found by name, so a track saved before a column existed (the
    # ears, the back outline) still reads, with that column empty.
    known = {name: i for i, name in enumerate(_columns())}
    if not header or header[0] != "t" or any(name not in known for name in header):
        raise ValueError(f"{path}: not a pose track CSV (unexpected columns)")
    where = np.array([known[name] for name in header[1:]], dtype=int) - 1
    width_all = len(known) - 1
    n_joint = len(JOINT_NAMES) * len(_FIELDS)
    builder = TrackBuilder(width, height, meta)
    for row in reader:
        vals = np.full(width_all, np.nan)
        vals[where] = [float(v) if v else np.nan for v in row[1:]]
        builder.add(float(row[0]), vals[:n_joint].reshape(len(JOINT_NAMES), len(_FIELDS)), vals[n_joint:])
    return builder.build()
