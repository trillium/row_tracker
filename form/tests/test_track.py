"""The saved pose track (.pose.csv) that `row form track` re-scores."""

import numpy as np

from rowform.track import read_csv, write_csv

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
