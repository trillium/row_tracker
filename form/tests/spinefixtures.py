"""SpinePose's readings of the public videos (fixtures/*-spinepose.json, fixtures/README.md), as the tests of the
back's curve read them."""

from __future__ import annotations

import json

import numpy as np

from conftest import FIXTURES
from rowform import spine

TORSO_M = 0.5  # pelvis to the base of the neck: the ruler a rig worked out from the body has
HALF_WIDTH_M = 0.18  # the body's left and right points either side of its middle


def pictures(fixture: str, clip: str) -> tuple[np.ndarray, float, list[dict[str, np.ndarray]]]:
    """(each picture's clip seconds, the clip's start in video seconds, each picture's sure points by name)."""
    data = json.loads((FIXTURES / fixture).read_text())
    c = data["clips"][clip]
    sure = [{} if pts is None else {n: np.array(p[:2]) for n, p in zip(data["points"], pts) if p[2] >= spine.MIN_SCORE}
            for _, pts in c["frames"]]
    return np.array([t for t, _ in c["frames"]]), float(c["start"]), sure


def bends(fixture: str, clip: str) -> tuple[np.ndarray, np.ndarray]:
    """(clip seconds, the back's bend in each picture as one square side camera reads it, NaN where none)."""
    seconds, _, sure = pictures(fixture, clip)
    return seconds, np.array([np.nan if (b := spine.back_bend_2d(p)) is None else b for p in sure])


def navy_in_3d(clip: str) -> list[tuple[float, dict[str, np.ndarray]]]:
    """A Navy clip's side-camera readings as points in space, as two cameras through a rig would give them: the
    picture is the rower's side plane, the left and right points stand HALF_WIDTH_M either side of it, all in
    metres with the torso as the ruler, then turned and moved as a rig's first camera might see them."""
    seconds, _, sure = pictures("navy-spinepose.json", clip)
    first = next(p for p in sure if "hip" in p and "neck" in p)
    scale = TORSO_M / float(np.linalg.norm(first["neck"] - first["hip"]))
    turned, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(3, 3)))
    out = []
    for t, pts in zip(seconds, sure):
        space = {}
        for name, (x, y) in pts.items():
            depth = HALF_WIDTH_M if name.startswith("left_") else -HALF_WIDTH_M if name.startswith("right_") else 0.0
            space[name] = turned @ np.array([x * scale, y * scale, depth]) + [0.4, -0.2, 2.5]
        out.append((float(t), space))
    return out
