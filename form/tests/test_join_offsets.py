"""Intent (ROT-23 plan, ROT-26): pair frames from both cameras within 17 ms of the hub computer's time,
after learning each view's fixed capture offset from the data (the same joint's motion in both views)."""

import numpy as np
import pytest

from rowfixtures import navy_row, second_camera
from rowform.join.offsets import PAIR_TOLERANCE_S, absolute_times, learn_offset, pair_frames
from rowform.track import PoseTrack


@pytest.mark.parametrize("offset_s", [0.0, 0.123, -0.2, 0.31])
def test_the_offset_a_camera_stamps_with_is_learned_from_the_shared_motion(offset_s):
    side = navy_row()
    other = second_camera(side, offset_s)
    learned = learn_offset(side, other)
    assert learned is not None
    assert learned.offset_s == pytest.approx(offset_s, abs=0.005)
    assert learned.votes >= 4


def test_no_offset_is_learned_where_the_other_camera_saw_nobody():
    side = navy_row()
    empty = second_camera(side, 0.1)
    empty.xy = np.full_like(empty.xy, np.nan)
    assert learn_offset(side, empty) is None


def test_corrected_frames_pair_within_17_ms_of_the_same_instant_and_uncorrected_ones_do_not():
    offset = 0.123
    side = navy_row()
    other = second_camera(side, offset, phase_s=0.011)
    learned = learn_offset(side, other)
    t_side, t_other = absolute_times(side), absolute_times(other)
    # The instant each frame of the other camera really saw is its stamp less the offset it was stamped with.
    true_other = t_other - offset

    pairs = pair_frames(t_side, t_other, learned.offset_s)
    assert len(pairs) > 0.9 * len(t_other)
    gaps = [abs(t_side[i] - true_other[j]) for i, j in pairs]
    assert max(gaps) <= PAIR_TOLERANCE_S
    assert len({j for _, j in pairs}) == len(pairs)

    # Taking nothing off pairs frames about 0.12 s apart in real time (a frame is 0.033 s).
    wrong = pair_frames(t_side, t_other, 0.0)
    assert np.median([abs(t_side[i] - true_other[j]) for i, j in wrong]) > 0.05


def test_a_stretch_one_camera_dropped_has_no_pairs():
    side = navy_row()
    other = second_camera(side, 0.0)
    keep = (other.t < 8.0) | (other.t > 11.0)
    gapped = PoseTrack(other.t[keep], other.xy[keep], other.vis[keep], other.world[keep], other.width, other.height,
                       other.meta)
    t0 = float(side.meta["t0"])
    pairs = pair_frames(absolute_times(side), absolute_times(gapped), 0.0)
    paired_times = np.array([absolute_times(side)[i] - t0 for i, _ in pairs])
    assert not np.any((paired_times > 8.05) & (paired_times < 10.95))
    assert np.any(paired_times < 8.0) and np.any(paired_times > 11.0)
