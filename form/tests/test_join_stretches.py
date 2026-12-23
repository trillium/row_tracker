"""Intent (ROT-83): a row that a hub restart split into two stretches per view joins as one
rowform-session/2, its tracks and stroke logs merged by hub time."""

import json

import pytest

from rowfixtures import T0, catches_of, navy_row, pm5_messages, second_camera, symmetric_front
from rowform import cli
from rowform.join.session import posture_path
from rowform.track import PoseTrack, write_csv

LAG = 0.45
SPLIT_S = 3.0  # the restart's gap: the second stretch films this much later
CUT = 1  # the second stretch starts with the second Navy clip


def stretches(track: PoseTrack, cut_t: float) -> tuple[PoseTrack, PoseTrack]:
    """The track as two recordings, the second starting its own clock SPLIT_S after the cut."""
    at = int((track.t < cut_t).sum())
    before, after = track.slice(0, at), track.slice(at, len(track))
    after.meta["t0"] = f"{float(track.meta['t0']) + after.t[0] + SPLIT_S:.3f}"
    after.t = after.t - after.t[0]
    return before, after


def split_row(tmp_path):
    """Side and front-left tracks and the PM5's strokes, each in two files as a mid-row restart left them."""
    side = navy_row()
    front = second_camera(symmetric_front(side), 0.123)
    catches = catches_of(side)
    cut_t = catches[3 * CUT] - T0 - 0.2
    files = {"side": [], "front45": []}
    for view, track, t in (("side", side, cut_t), ("front45", front, cut_t + 0.123)):
        for n, part in enumerate(stretches(track, t)):
            path = tmp_path / f"{view}-{n}.pose.csv"
            write_csv(part, path)
            files[view].append(path)
    moved = [c if c - T0 < cut_t else c + SPLIT_S for c in catches]
    messages = pm5_messages(moved, LAG)
    early = sum(1 for c in catches if c - T0 < cut_t)
    logs = [tmp_path / "a.strokes.jsonl", tmp_path / "b.strokes.jsonl"]
    logs[0].write_text("".join(json.dumps(m) + "\n" for m in messages[:early]))
    # The bridge can resend the stroke the first hub already logged.
    logs[1].write_text("".join(json.dumps(m) + "\n" for m in messages[early - 1:]))
    return files, logs, catches, early


def run(capsys, tmp_path, *argv) -> dict:
    cli.main(["--sessions-dir", str(tmp_path / "sessions"), "--rows-file", str(tmp_path / "none.txt"),
              "join", *map(str, argv), "--json", "--no-save"])
    return json.loads(capsys.readouterr().out)


def test_two_stretches_of_each_view_and_two_stroke_logs_join_as_one_row(tmp_path, capsys):
    files, logs, _, _ = split_row(tmp_path)
    # Named in the wrong order: hub time orders them, not the command line.
    data = run(capsys, tmp_path, *reversed(files["side"]), "--front", *files["front45"], "--pm5", *logs)
    assert [s["pm5"]["stroke"] for s in data["strokes"]] == [100, 101, 102, 103, 104, 105, 106, 107]
    assert data["sync"]["pm5"] == {**data["sync"]["pm5"], "strokes": 8, "matched": 8}
    assert data["sync"]["front45_offset"]["offset_s"] == pytest.approx(0.123, abs=0.005)
    assert all(s["views"]["front45"]["paired_frames"] > 20 for s in data["strokes"])
    assert data["t0"] == T0
    assert data["views"]["side"]["track"] == "side-0.pose.csv + side-1.pose.csv"
    assert data["views"]["front45"]["track"] == "front45-0.pose.csv + front45-1.pose.csv"


def test_a_later_stretchs_kept_posture_lands_on_its_own_stroke(tmp_path, capsys):
    files, logs, catches, early = split_row(tmp_path)
    second = files["side"][1]
    second_t0 = float(next(line for line in second.read_text().splitlines() if line.startswith("# t0=")).split("=")[1])
    # The fifth stroke's posture, by its catch on the second stretch's own clock, as the hub keeps it.
    on_its_clock = round(catches[4] + SPLIT_S - second_t0, 2)
    posture_path(second).write_text(json.dumps(
        {"format": "rowform-posture/1", "track": second.name,
         "strokes": [{"t_catch": on_its_clock, "posture": {"neck_from": "rtmpose"}}]}))
    assert early < 4
    data = run(capsys, tmp_path, *files["side"], "--pm5", *logs)
    kept = [(s["views"]["side"]["posture"] or {}).get("neck_from") == "rtmpose" for s in data["strokes"]]
    assert kept == [False, False, False, False, True, False, False, False]


def test_the_same_stretch_given_twice_is_refused(tmp_path, capsys):
    files, logs, _, _ = split_row(tmp_path)
    with pytest.raises(SystemExit, match="film the same time"):
        run(capsys, tmp_path, files["side"][0], files["side"][0], "--pm5", *logs)
