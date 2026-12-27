"""When the back's curve at the catch is trusted, and when a catch warns (rowform.backwatch), on SpinePose's real
readings of the public videos (fixtures/README.md). The captain: "show that a reading can be trusted before it
triggers a warning"."""

import numpy as np

from conftest import FIXTURES
from rowform.backwatch import (LEARNING, ROUND_MARGIN_DEG, STEADY, STEADY_CATCHES, STEADY_STEP_DEG, UNSTEADY,
                                BackWatch)
from rowform.hub.backlive import CATCH_WINDOW_S
from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.track import read_csv
from spinefixtures import bends, pictures

NAVY = ["navy-demo-stroke", "navy-lunge", "navy-back-early", "navy-knees-early"]


def reading_at(seconds: np.ndarray, bend: np.ndarray, t: float) -> float | None:
    """A moment's reading as the live hub takes a catch's: the median of those near it."""
    near = bend[(np.abs(seconds - t) <= CATCH_WINDOW_S) & np.isfinite(bend)]
    return float(np.median(near)) if len(near) else None


def navy_catches() -> list[float | None]:
    """The Navy instructor's catches in video order, each stroke's catch as rowform.strokes finds it."""
    out = []
    for name in NAVY:
        k = compute(read_csv(FIXTURES / f"{name}.pose.csv"))
        strokes = segment(k.handle_cm)
        seconds, bend = bends("navy-spinepose.json", name)
        for t in sorted({k.t[s.catch] for s in strokes} | {k.t[s.next_catch] for s in strokes}):
            out.append(reading_at(seconds, bend, t))
    return out


def lifting_moments(start: float, end: float) -> list[float | None]:
    """The lifting video's back every half second from `start` to `end` video seconds."""
    seconds, bend = bends("lifting-spinepose.json", "lifting-flat-then-rounded")
    clip_start = pictures("lifting-spinepose.json", "lifting-flat-then-rounded")[1]
    return [reading_at(seconds + clip_start, bend, t) for t in np.arange(start, end + 0.01, 0.5)]


def jumping() -> list[float | None]:
    """A back whose reading jumps between pictures: the lifting video's flat back and its rounded back, read
    in turn (about 35 degrees apart), as a camera that loses the back to a hand or a shadow every other picture does."""
    flat, rounded = lifting_moments(31.5, 35.5), lifting_moments(36.5, 40.5)
    return [x for pair in zip(flat, rounded) for x in pair]


def test_steady_catches_are_trusted_from_the_sixth_against_their_own_median():
    catches = navy_catches()
    assert len(catches) > STEADY_CATCHES and None not in catches
    watch = BackWatch()
    checks = [watch.add(i, deg) for i, deg in enumerate(catches)]
    assert [c.state for c in checks[:STEADY_CATCHES - 1]] == [LEARNING] * (STEADY_CATCHES - 1)
    assert checks[STEADY_CATCHES - 1].state == STEADY
    assert watch.baseline == np.median(catches[:STEADY_CATCHES])
    assert not any(c.warn for c in checks)  # the instructor never rounds at the catch


def test_a_back_whose_reading_jumps_is_never_trusted():
    watch = BackWatch()
    checks = [watch.add(i, deg) for i, deg in enumerate(jumping())]
    assert len(checks) >= STEADY_CATCHES
    assert STEADY not in {c.state for c in checks} and watch.baseline is None


def test_a_reading_that_stops_holding_steady_after_a_steady_start_is_no_longer_trusted():
    # A knocked camera or a hidden body after the row's steady start: the instructor's first six catches, then the
    # jumping reading (`jumping`).
    watch = BackWatch()
    start = [watch.add(i, deg) for i, deg in enumerate(navy_catches()[:STEADY_CATCHES])]
    assert start[-1].state == STEADY
    later = [watch.add(STEADY_CATCHES + i, deg) for i, deg in enumerate(jumping())]
    assert {c.state for c in later} == {UNSTEADY} and not any(c.warn for c in later)


def test_a_start_that_changes_level_partway_sets_no_baseline():
    # A back that rounds over the first strokes: each change between catches is small, but the start is no one
    # level to compare later catches with. The instructor's first three catches, then the lifting video's first
    # three rounded moments.
    watch = BackWatch()
    checks = [watch.add(i, deg) for i, deg in enumerate(navy_catches()[:3] + lifting_moments(36.5, 37.5))]
    assert len(checks) == STEADY_CATCHES
    assert checks[-1].step <= STEADY_STEP_DEG  # the change from catch to catch alone would trust it
    assert checks[-1].state == UNSTEADY and watch.baseline is None


def test_a_back_rounder_than_its_steady_start_warns_from_the_second_rounded_catch():
    # No public video shows a rower rounding at the catch after a steady start, so the instructor's first six
    # catches start the row and the lifting video's rounded back (36.5-40.5 s), both real readings, follows them.
    watch = BackWatch()
    start = [watch.add(i, deg) for i, deg in enumerate(navy_catches()[:STEADY_CATCHES])]
    assert start[-1].state == STEADY and not any(c.warn for c in start)
    later = [watch.add(STEADY_CATCHES + i, deg) for i, deg in enumerate(lifting_moments(36.5, 40.5))]
    warned = [i for i, c in enumerate(later) if c.warn]
    assert warned
    first = warned[0]
    assert first >= 1 and later[first - 1].rounded and later[first].rounded
    assert all(c.over >= ROUND_MARGIN_DEG and c.state == STEADY for c in later if c.warn)


def test_a_catch_that_was_not_read_starts_the_count_again():
    catches = navy_catches()
    watch = BackWatch()
    for i, deg in enumerate(catches[:STEADY_CATCHES - 1]):
        watch.add(i, deg)
    missed = watch.add(STEADY_CATCHES - 1, None)
    assert (missed.state, missed.run) == (LEARNING, 0)
    assert watch.add(STEADY_CATCHES, catches[STEADY_CATCHES - 1]).run == 1
