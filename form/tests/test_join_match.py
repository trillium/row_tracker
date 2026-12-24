"""Intent (ROT-23 plan, ROT-26): map PM5 elapsed time to the hub computer's time (smallest arrival minus
elapsed over the row), match each side-camera stroke to its PM5 stroke by time, and learn the lag as the
median over the row, never assuming where in the stroke the PM5 marks it. Intent (joined report counts only
the strokes the PM5 counted): the PM5's clock stops in a rest, so the mapping restarts after each rest, or
every stroke after the first rest finds no camera stroke to pair with. Intent (ROT-130): rhythm is judged on the
PM5's own drive and recovery times wherever a stroke has them. Intent (ROT-132): rhythm is not judged on a stroke
the rower rested after."""

import numpy as np
import pytest

from conftest import FIXTURES
from rowfixtures import navy_row, pm5_messages
from rowform.join.match import CameraStroke, match_strokes
from rowform.join.pm5 import (PM5Stroke, arrival_offsets, hub_times, own_timings, read_strokes, rests_after,
                              rhythm_readings)
from rowform.kinematics import compute
from rowform.rules import Rest, Timing
from rowform.strokes import segment


def camera_strokes():
    side = navy_row()
    k = compute(side)
    t0 = float(side.meta["t0"])
    return [CameraStroke(t0 + k.t[s.catch], t0 + k.t[s.finish], t0 + k.t[s.next_catch]) for s in segment(k.handle_cm)]


def strokes_from(messages):
    return [PM5Stroke.from_message(m) for m in messages]


def test_pm5_time_on_the_hub_clock_is_elapsed_plus_the_smallest_arrival_minus_elapsed():
    # Ten real stroke messages from one piece of a row, with no rest (tests/fixtures/pm5-strokes.jsonl): the
    # smallest arrival minus elapsed over them is 1797924065.956173, read from the file's lines.
    strokes = read_strokes(FIXTURES / "pm5-strokes.jsonl")
    assert len(strokes) == 10
    assert arrival_offsets(strokes) == pytest.approx([1797924065.956173] * 10, abs=1e-6)
    times = hub_times(strokes)
    # Stroke 231 (second line) arrived exactly at that minimum, so its mapped time is its arrival time;
    # the others arrived later than their elapsed time says, so they are mapped earlier than they arrived.
    assert times[1] == pytest.approx(1797924932.836173)
    assert all(t <= s.t + 1e-6 for t, s in zip(times, strokes))
    assert max(s.t - t for t, s in zip(times, strokes)) == pytest.approx(0.534, abs=0.001)


def test_after_a_rest_the_pm5_time_is_lined_up_again_from_the_strokes_after_it():
    # Ten real stroke messages around two rests (tests/fixtures/pm5-rest-strokes.jsonl): stroke 799 arrived
    # 16.9 s after 798 and stroke 800 18.4 s after 799, while the PM5's elapsed time ran on 8.1 and 8.2 s.
    # Each run's smallest arrival minus elapsed, read from the file's lines: 797's, 799's own, and 805's.
    strokes = read_strokes(FIXTURES / "pm5-rest-strokes.jsonl")
    assert [s.stroke for s in strokes] == list(range(796, 806))
    assert arrival_offsets(strokes) == pytest.approx(
        [1797926782.7447] * 3 + [1797926791.6968212] + [1797926801.768631] * 6, abs=1e-6)
    # So no stroke is placed later than it arrived, nor earlier than its run's most delayed one allows
    # (801: arrival minus elapsed 1797926802.0325289, 0.264 s above its run's smallest).
    times = hub_times(strokes)
    assert all(t <= s.t + 1e-6 for t, s in zip(times, strokes))
    assert max(s.t - t for t, s in zip(times, strokes)) == pytest.approx(0.264, abs=0.001)


def test_a_strokes_pm5_times_are_its_own_drive_and_the_recovery_its_next_count_brings():
    # A stroke's message carries the recovery before its drive (rowform.join.pm5.own_timings), so stroke 230 of
    # tests/fixtures/pm5-strokes.jsonl is timed by its own drive, 0.88 s, and the recovery on 231's line, 1.62 s
    # (its own line reads 1.53). The last line, 239, has no next count to bring its recovery.
    timed = own_timings(read_strokes(FIXTURES / "pm5-strokes.jsonl"))
    assert timed[(38, 230)] == Timing(0.88, 1.62, "PM5")
    assert timed[(38, 238)] == Timing(0.89, 1.41, "PM5")
    assert sorted(n for _, n in timed) == list(range(230, 239))


def test_a_stroke_the_rower_rested_after_has_no_pm5_times():
    # tests/fixtures/pm5-rest-strokes.jsonl: 799 came 16.9 s after 798 and 800 18.4 s after 799, while their lines
    # read recoveries of 1.52 and 2.31 s. The strokes away from a rest keep their times: 797's drive 1.07 s with
    # 798's recovery 1.52 s, 800's drive 2.0 s with 801's recovery 2.05 s.
    timed = own_timings(read_strokes(FIXTURES / "pm5-rest-strokes.jsonl"))
    assert sorted(n for _, n in timed) == [796, 797, 800, 801, 802, 803, 804]
    assert timed[(40, 797)] == Timing(1.07, 1.52, "PM5")
    assert timed[(40, 800)] == Timing(2.0, 2.05, "PM5")


def test_the_pm5_shows_the_strokes_the_rower_rested_after_by_how_late_it_counted_the_next():
    # tests/fixtures/pm5-rest-strokes.jsonl: 799 arrived 16.923 s after 798 and 800 18.378 s after 799. The last line,
    # 805, has no next count, so the PM5 does not say whether the rower rested after it.
    strokes = read_strokes(FIXTURES / "pm5-rest-strokes.jsonl")
    rests = rests_after(strokes)
    assert sorted(rests) == [(40, 798), (40, 799)]
    assert rests[(40, 798)].s == pytest.approx(16.923, abs=0.001) and rests[(40, 798)].by == "PM5"
    assert rests[(40, 799)].s == pytest.approx(18.378, abs=0.001)
    said = rhythm_readings(strokes)
    assert sorted(n for _, n in said) == list(range(796, 805))
    assert [n for (_, n), x in sorted(said.items()) if isinstance(x, Rest)] == [798, 799]


def test_a_stroke_sent_twice_is_kept_once_and_other_messages_are_skipped(tmp_path):
    line = (FIXTURES / "pm5-strokes.jsonl").read_text().splitlines()[0]
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join([line, '{"type": "stats", "connected": true}', "{not json", line]) + "\n")
    assert [s.stroke for s in read_strokes(path)] == [230]


@pytest.mark.parametrize("lag", [0.45, 1.0, -0.3])
def test_each_camera_stroke_pairs_to_its_pm5_stroke_and_the_median_lag_is_found(lag):
    cams = camera_strokes()
    messages = pm5_messages([c.catch for c in cams], lag)
    # The camera missed the PM5's first stroke and saw one the PM5 never counted.
    cams.insert(3, CameraStroke(cams[2].catch + 1.2, cams[2].catch + 2.0, cams[2].catch + 3.0))
    pm5 = strokes_from(messages)
    match = match_strokes(cams, hub_times(pm5))
    assert match is not None
    assert match.lag_catch_s == pytest.approx(lag, abs=0.005)
    pairs = dict(match.pairs)
    assert 3 not in pairs
    for i, j in pairs.items():
        assert pm5[j].stroke == 100 + (i if i < 3 else i - 1)
    assert len(pairs) == len(cams) - 1


def test_the_lag_is_learned_not_assumed_from_where_the_pm5_marks_the_stroke():
    cams = camera_strokes()
    # A PM5 that counts at the finish: its lag from the finish is 0.05 s and from the catch the drive longer.
    messages = pm5_messages([c.finish for c in cams], 0.05)
    match = match_strokes(cams, hub_times(strokes_from(messages)))
    assert match.anchor == "finish"
    assert match.lag_finish_s == pytest.approx(0.05, abs=0.005)
    drives = np.median([c.finish - c.catch for c in cams])
    assert match.lag_catch_s == pytest.approx(0.05 + drives, abs=0.15)
    assert [(i, j) for i, j in match.pairs] == [(i, i) for i in range(len(cams))]


def test_a_row_with_fewer_than_three_pairs_is_not_joined():
    cams = camera_strokes()
    assert match_strokes(cams[:2], hub_times(strokes_from(pm5_messages([c.catch for c in cams[:2]], 0.2)))) is None
    assert match_strokes(cams, []) is None
