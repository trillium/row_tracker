"""The side view's centimetres. On a real row the scale doubled between stretches and drives read up to 46% short
of the rowing machine's own length; the ask is centimetres within 10% from start to end."""

import numpy as np
import pytest

from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.track import PoseTrack, read_csv

from conftest import FIXTURES


def test_a_drive_reads_the_length_the_rowing_machine_in_the_picture_gives_it(scored):
    # By eye, the machine is 1,472 pixels long from foot to foot at 101.2 s of
    # the video (a caption hides its front foot, placed from the picture at
    # 90 s), and its maker gives 244 cm; the near wrist moves 940 pixels from
    # the catch to the finish, so the drive is 156 cm.
    k, strokes, _ = scored("navy-demo-stroke")
    s = strokes[0]
    assert k.handle_cm[s.finish] - k.handle_cm[s.catch] == pytest.approx(156, rel=0.1)


def test_a_camera_moved_during_the_row_does_not_change_the_centimetres():
    # Two minutes of the knees-early strokes; half way, the camera is moved
    # back, so the same body is two thirds the size and elsewhere in the picture.
    clip = read_csv(FIXTURES / "navy-knees-early.pose.csv")
    times, half, n = 16, 8, len(clip)
    step = np.median(np.diff(clip.t))
    row = compute(PoseTrack(
        np.concatenate([clip.t + i * (clip.t[-1] + step) for i in range(times)]),
        np.concatenate([clip.xy if i < half else clip.xy * 2 / 3 + [150, 90] for i in range(times)]),
        np.tile(clip.vis, (times, 1)), np.tile(clip.world, (times, 1, 1)), clip.width, clip.height))
    strokes = segment(row.handle_cm)
    lengths = []
    for i in set(range(times)) - {half}:  # the move itself cuts a stroke of that repeat in two
        # The clip holds two strokes; the cut to the next repeat can end a third.
        lengths.append([row.handle_cm[s.finish] - row.handle_cm[s.catch] for s in strokes
                        if i * n <= s.catch and s.finish < (i + 1) * n][:2])
    lengths = np.array(lengths)
    assert lengths.shape == (times - 1, 2)
    assert (lengths.max(axis=0) <= 1.1 * lengths.min(axis=0)).all()
