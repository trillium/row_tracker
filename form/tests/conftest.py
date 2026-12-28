"""Real pose readings for the tests: see fixtures/README.md for their source."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rowform.kinematics import compute
from rowform.rules import score
from rowform.strokes import segment
from rowform.track import read_csv

FIXTURES = Path(__file__).parent / "fixtures"

# The side camera's picture through three rows of Dec 25-27, 2026 that filmed a shut laptop lid, as measured in each
# row's kept video from 2 s to 50 minutes in: blue 0, green 7, red 0 nearly everywhere, the brightest pixels at
# (3, 9, 2). Before the camera's first picture of a row, the camera relay on that laptop sends black ones: all 0.
SHUT_LID = np.zeros((720, 1280, 3), np.uint8)
SHUT_LID[..., 1] = 7
SHUT_LID[::40, ::40] = (3, 9, 2)
RELAY_START = np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture
def scored():
    """Loads a fixture track and scores it the way `row form` does: (kinematics, strokes, results)."""

    def load(name: str):
        k = compute(read_csv(FIXTURES / f"{name}.pose.csv"))
        strokes = segment(k.handle_cm)
        return k, strokes, score(k, strokes)

    return load


def recorded_rtmpose(name: str):
    """A Navy fixture track with what RTMPose whole-body read at the pictures the hub asks it for
    (fixtures/navy-rtmpose.json): (track, pictures as the re-score gives them, a reader of those readings, the
    pictures it read). Each picture of the film is stood in for by its time, which the reader looks the
    reading up by."""
    track = read_csv(FIXTURES / f"{name}.pose.csv")
    readings = {r["t"]: r for r in json.loads((FIXTURES / "navy-rtmpose.json").read_text())[name]}
    read_at = []

    def read(picture, box):
        read_at.append(picture)
        r = readings[picture]
        return np.array(r["points"]), np.array(r["scores"])

    return track, [(float(t), round(float(t), 3)) for t in track.t], read, read_at


def check(rule, name: str):
    return next(c for c in rule.checks if c.name == name)
