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
JOINTS: dict[str, int] = {
    "nose": 0,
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

# Per joint: image x, y in pixels (y grows downward), the model's own confidence
# 0-1 (MediaPipe's visibility), and world x, y, z in metres (MediaPipe's
# hip-centred estimate; blank in most frames RTMPose read, rowform.rtmpose).
_FIELDS = ("x", "y", "v", "wx", "wy", "wz")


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
        )


class TrackBuilder:
    """Collects frames one at a time (a live camera has no known length)."""

    def __init__(self, width: int, height: int, meta: dict[str, str] | None = None):
        self.width = width
        self.height = height
        self.meta = dict(meta or {})
        self._t: list[float] = []
        self._rows: list[np.ndarray] = []

    def add(self, t: float, landmarks: np.ndarray | None) -> None:
        """landmarks: (J, 6) array of x_px, y_px, vis, wx, wy, wz, or None."""
        self._t.append(t)
        if landmarks is None:
            landmarks = np.full((len(JOINT_NAMES), len(_FIELDS)), np.nan)
        self._rows.append(np.asarray(landmarks, dtype=float))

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
        return PoseTrack(
            t=np.asarray(self._t[start:], dtype=float),
            xy=rows[:, :, 0:2].reshape(n, j, 2),
            vis=rows[:, :, 2].reshape(n, j),
            world=rows[:, :, 3:6].reshape(n, j, 3),
            width=self.width,
            height=self.height,
            meta=dict(self.meta),
        )


def write_csv(track: PoseTrack, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(f"# width={track.width} height={track.height}\n")
        for key, value in track.meta.items():
            f.write(f"# {key}={value}\n")
        w = csv.writer(f)
        w.writerow(["t"] + [f"{name}_{fld}" for name in JOINT_NAMES for fld in _FIELDS])
        for i in range(len(track)):
            row = [f"{track.t[i]:.4f}"]
            for j in range(len(JOINT_NAMES)):
                vals = (*track.xy[i, j], track.vis[i, j], *track.world[i, j])
                for k, val in enumerate(vals):
                    if math.isnan(val):
                        row.append("")
                    else:
                        row.append(f"{val:.1f}" if k < 2 else f"{val:.3f}" if k == 2 else f"{val:.4f}")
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
    want = ["t"] + [f"{name}_{fld}" for name in JOINT_NAMES for fld in _FIELDS]
    if header != want:
        raise ValueError(f"{path}: not a pose track CSV (unexpected columns)")
    builder = TrackBuilder(width, height, meta)
    for row in reader:
        vals = np.array([float(v) if v else np.nan for v in row[1:]], dtype=float)
        builder.add(float(row[0]), vals.reshape(len(JOINT_NAMES), len(_FIELDS)))
    return builder.build()
