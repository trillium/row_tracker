"""Real pose readings for the tests: see fixtures/README.md for their source."""

from __future__ import annotations

from pathlib import Path

import pytest

from rowform.kinematics import compute
from rowform.rules import score
from rowform.strokes import segment
from rowform.track import read_csv

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def scored():
    """Loads a fixture track and scores it the way `row form` does: (kinematics, strokes, results)."""

    def load(name: str):
        k = compute(read_csv(FIXTURES / f"{name}.pose.csv"))
        strokes = segment(k.handle_cm)
        return k, strokes, score(k, strokes)

    return load


def check(rule, name: str):
    return next(c for c in rule.checks if c.name == name)
