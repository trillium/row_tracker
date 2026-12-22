"""The saved pose track (.pose.csv) that `row form track` re-scores."""

import numpy as np

from rowform.track import JOINT_NAMES, read_csv, write_csv

from conftest import FIXTURES


def test_a_saved_track_reads_back_whole_with_a_source_name_holding_spaces(tmp_path):
    # Recordings are named by people ("Morning row.mov") and live sessions by
    # their camera ("camera 0"); the name must survive a save and re-score.
    track = read_csv(FIXTURES / "navy-lunge.pose.csv")
    track.meta["source"] = "Morning row.mov"
    write_csv(track, tmp_path / "t.pose.csv")
    back = read_csv(tmp_path / "t.pose.csv")
    assert back.meta["source"] == "Morning row.mov"
    assert (back.width, back.height) == (1320, 728)
    np.testing.assert_array_equal(back.t, track.t)
    np.testing.assert_array_equal(back.xy, track.xy)
    np.testing.assert_array_equal(back.world, track.world)


def test_a_saved_track_keeps_the_ears_and_the_backs_outline(tmp_path):
    # The neck is read from the ears and the back's curve from its outline, both after the row from the saved track.
    track = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    assert np.isfinite(track.joint("right_ear")).all() and np.isfinite(track.back).sum() > 0.8 * track.back.size
    write_csv(track, tmp_path / "t.pose.csv")
    again = read_csv(tmp_path / "t.pose.csv")
    np.testing.assert_array_equal(again.xy, track.xy)
    np.testing.assert_array_equal(again.back, track.back)


def test_a_track_saved_before_the_ears_and_outline_reads_with_them_missing(tmp_path):
    # Tracks saved by the earlier checker name neither; they still re-score, their posture reading "-".
    lines = (FIXTURES / "navy-lunge.pose.csv").read_text().splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("t,"))
    keep = [i for i, name in enumerate(lines[head].split(",")) if not name.startswith(("left_ear", "right_ear", "back_"))]
    rows = [",".join(line.split(",")[i] for i in keep) for line in lines[head:]]
    (tmp_path / "old.pose.csv").write_text("\n".join(lines[:head] + rows) + "\n")
    old, new = read_csv(tmp_path / "old.pose.csv"), read_csv(FIXTURES / "navy-lunge.pose.csv")
    assert np.isnan(old.joint("left_ear")).all() and np.isnan(old.back).all()
    others = [j for j, name in enumerate(JOINT_NAMES) if "ear" not in name]
    np.testing.assert_array_equal(old.xy[:, others], new.xy[:, others])
