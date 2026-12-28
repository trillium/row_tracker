"""Intent (ROT-26): a new session format rowform-session/2 holds, per stroke, the PM5 fields and each view's
measures and verdicts, linked to the bridge session id; `row form report` and the daily row line read it.
Intent (joined report counts only the strokes the PM5 counted): on a row with PM5 strokes, the report and
the daily line count and judge only the camera strokes the PM5 also counted and show the others apart; a
row with no PM5 strokes keeps counting every camera stroke. Intent (ROT-130): rhythm gives the verdict the PM5's
own drive and recovery times give wherever a stroke has them, the camera's elsewhere, and the report says which.
Intent (ROT-132): rhythm does not judge a stroke the rower rested after, and the report says why."""

import json
import re
import subprocess
import sys
import os

import pytest

from rowfixtures import REAL_STROKES, catches_of, navy_row, pm5_messages, second_camera, symmetric_front
from rowform import daily
from rowform.join.pm5 import PM5Stroke
from rowform.join.session import FORMAT, join_row, save
from rowform.report import render
from rowform.track import write_csv

OFFSET = 0.123
LAG = 0.45
ROWS = "2026-12-13T06:40:00-08:00\n"


def joined(with_front=True, with_pm5=True, bridge_session=38):
    side = navy_row()
    front = second_camera(symmetric_front(side), OFFSET) if with_front else None
    pm5 = [PM5Stroke.from_message(m) for m in pm5_messages(catches_of(side), LAG, session=bridge_session)] \
        if with_pm5 else []
    return side, front, join_row(side, front, pm5)


def test_each_stroke_holds_its_pm5_fields_and_both_views_verdicts_linked_to_the_bridge_session():
    side, front, session = joined()
    data = session.to_dict()
    assert data["format"] == FORMAT == "rowform-session/2"
    assert data["bridge_session"] == 38
    assert data["sync"]["front45_offset"]["offset_s"] == pytest.approx(OFFSET, abs=0.005)
    assert data["sync"]["pm5"]["lag_catch_s"] == pytest.approx(LAG, abs=0.005)
    assert data["sync"]["pm5"]["matched"] == 8
    for i, stroke in enumerate(data["strokes"]):
        assert stroke["pm5"]["stroke"] == 100 + i
        assert stroke["pm5"]["session"] == 38
        assert stroke["pm5"]["drive_time_s"] == REAL_STROKES[i]["drive_time_s"]
        assert [r["key"] for r in stroke["views"]["side"]["rules"]][:2] == ["catch", "drive_order"]
        assert len(stroke["views"]["side"]["rules"]) == 7
        assert [r["key"] for r in stroke["views"]["front45"]["rules"]] == ["lr_timing", "knees_in_line", "hands_level"]
        assert stroke["views"]["front45"]["paired_frames"] > 20
    assert data["summary"]["matched_to_pm5"] == 8
    assert set(data["summary"]["rules"]) >= {"catch", "consistency", "lr_timing", "hands_level"}
    assert json.loads(json.dumps(data)) == data  # plain JSON


def test_the_side_views_seven_verdicts_are_the_same_with_or_without_the_other_view():
    _, _, both = joined()
    _, _, alone = joined(with_front=False)
    for a, b in zip(both.strokes, alone.strokes):
        assert [(r.key, r.status) for r in a.side.rules] == [(r.key, r.status) for r in b.side.rules]


def test_without_the_front_view_or_pm5_strokes_the_row_still_joins_and_says_what_is_missing():
    _, _, session = joined(with_front=False, with_pm5=False)
    data = session.to_dict()
    assert len(data["strokes"]) == data["summary"]["strokes"] == 8  # every camera stroke still counts
    assert data["summary"]["counted_by"] == "camera" and data["camera_only"] == []
    assert all(s["pm5"] is None for s in data["strokes"])
    assert data["bridge_session"] is None
    assert data["sync"]["front45_offset"] is None
    assert any("front-left" in w for w in data["warnings"])
    assert any("PM5" in w for w in data["warnings"])


def test_a_front_view_that_shows_nobody_is_not_judged_and_the_row_says_so():
    side = navy_row()
    front = second_camera(side, OFFSET)
    front.xy[:] = float("nan")
    data = join_row(side, front, []).to_dict()
    assert {r["status"] for s in data["strokes"] for r in s["views"]["front45"]["rules"]} == {"skip"}
    assert any("could not be lined up" in w for w in data["warnings"])


def test_report_and_daily_line_read_the_joined_session(tmp_path):
    side, front, session = joined()
    sessions = tmp_path / "sessions"
    path = save(session, sessions)
    data = json.loads(path.read_text())

    text = render(data, detail=True)
    assert "PM5 session: 38" in text
    assert re.search(r"Front-left camera: stamps \+12\d ms", text)
    assert "PM5 lag: +0.45 s from the catch" in text
    assert "8 complete strokes matched to a PM5 stroke" in text
    assert "PM5 stroke 100: drive 0.88 s, recovery before it 1.53 s" in text  # line 1 of pm5-strokes.jsonl
    assert "10 Level hands" in text

    day = data["recorded_at"][:10]
    line = daily.summary_line(sessions, day)
    assert line.startswith("Form: 0/8 strokes passed every rule")  # the Navy clips are mistake demonstrations
    assert "(side + front-left views; 8 matched to the PM5)" in line


def test_rhythm_is_judged_on_the_pm5s_times_wherever_a_stroke_has_them_and_the_report_says_which(tmp_path):
    # Stroke 100+i carries line i's times of pm5-strokes.jsonl (REAL_STROKES), so stroke 100 is judged on 230's
    # drive 0.88 s and the recovery 231's line brings, 1.62 s: 1.84. Stroke 105, at 31 spm, is not judged. The last,
    # 107, has no next count, so the camera times it: by eye a 1.1 s drive and a 3.2 s recovery (test_rules), a fail.
    _, _, session = joined()
    data = json.loads(save(session, tmp_path).read_text())
    rhythm = [next(r for r in s["views"]["side"]["rules"] if r["key"] == "rhythm") for s in data["strokes"]]
    assert rhythm[0]["checks"] == [{"name": "PM5 recovery / drive", "value": 1.84, "target": "1.5-2.5", "ok": True}]
    assert rhythm[5]["status"] == "skip"
    assert rhythm[7]["status"] == "fail" and rhythm[7]["checks"][0]["name"] == "camera recovery / drive"
    assert data["summary"]["rules"]["rhythm"]["timed_by"] == {"PM5": 6, "camera": 1}
    assert re.search(r"\n  5  Rhythm +6/7 +timed by the PM5 on 6 and the camera on 1\n", render(data))

    _, _, no_pm5 = joined(with_pm5=False)
    assert no_pm5.summary()["rules"]["rhythm"]["timed_by"] == {"PM5": 0, "camera": 7}


def test_a_stroke_the_rower_rested_after_is_not_judged_on_rhythm_and_the_report_says_why(tmp_path):
    # The rower rests 15 s in the third stroke's recovery (navy_row's rest_s), so the PM5 counts 103 more than 5 s
    # after 102, and 102's camera recovery runs across the rest.
    side = navy_row(rest_s=15.0)
    messages = pm5_messages(catches_of(side), LAG)
    note = f"rested after it: the PM5 counted the next stroke {messages[3]['t'] - messages[2]['t']:.1f} s later"
    data = json.loads(save(join_row(side, None, [PM5Stroke.from_message(m) for m in messages]), tmp_path).read_text())
    rhythm = next(r for r in data["strokes"][2]["views"]["side"]["rules"] if r["key"] == "rhythm")
    assert data["strokes"][2]["pm5"]["stroke"] == 102
    assert (rhythm["status"], rhythm["note"]) == ("skip", note)
    assert data["summary"]["rules"]["rhythm"]["rested"] == 1
    text = render(data, detail=True)
    assert re.search(r"\n  5  Rhythm +\d+/\d+ +timed by .*; not judged on 1 the rower rested after\n", text)
    assert f"5 Rhythm: not judged ({note})" in text


def test_camera_strokes_the_pm5_never_counted_are_left_out_of_the_count_and_the_verdicts_and_shown_apart(tmp_path):
    side = navy_row()
    catches = catches_of(side)
    # The PM5 counts six of the camera's eight strokes: never the third or the sixth.
    counted = [c for i, c in enumerate(catches) if i not in (2, 5)]
    pm5 = [PM5Stroke.from_message(m) for m in pm5_messages(counted, LAG)]
    session = join_row(side, second_camera(symmetric_front(side), OFFSET), pm5)
    data = json.loads(save(session, tmp_path / "sessions").read_text())

    assert [s["number"] for s in data["strokes"]] == [1, 2, 3, 4, 5, 6]
    assert [s["pm5"]["stroke"] for s in data["strokes"]] == [100, 101, 102, 103, 104, 105]
    assert data["summary"]["strokes"] == 6 and data["summary"]["counted_by"] == "pm5"
    for rule in data["summary"]["rules"].values():
        assert rule["pass"] + rule["fail"] + rule["skip"] == 6
    t0 = float(side.meta["t0"])
    assert [x["t_catch"] for x in data["camera_only"]] == pytest.approx([catches[2] - t0, catches[5] - t0], abs=0.01)
    assert data["summary"]["camera_only"] == 2
    assert all("rules" not in x for x in data["camera_only"])

    text = render(data)
    assert "6 complete strokes matched to a PM5 stroke; 2 camera strokes the PM5 did not count listed apart" in text
    assert "Left out and not judged, 2 camera strokes the PM5 did not count:" in text
    assert "0 of 6 strokes passed" in text
    line = daily.summary_line(tmp_path / "sessions", data["recorded_at"][:10])
    assert line.startswith("Form: 0/6 strokes passed every rule")
    assert line.endswith("(side + front-left views; 6 matched to the PM5, "
                         "2 camera strokes the PM5 did not count left out)")


def test_a_session_of_the_first_format_still_reads(tmp_path):
    from conftest import FIXTURES
    out = subprocess.run([sys.executable, "-m", "rowform", "--sessions-dir", str(tmp_path), "track",
                          str(FIXTURES / "navy-lunge.pose.csv")], capture_output=True, text=True, check=True,
                         env={**os.environ, "NO_COLOR": "1"}).stdout
    assert "Rowing form - " in out and "joined row" not in out
    assert "rowform-session/1" in next(tmp_path.glob("*.json")).read_text()


def test_row_form_join_writes_the_session_and_report_prints_it(tmp_path):
    side, front, _ = joined()
    sessions = tmp_path / "sessions"
    write_csv(side, tmp_path / "side.pose.csv")
    write_csv(front, tmp_path / "front.pose.csv")
    strokes = tmp_path / "row.strokes.jsonl"
    strokes.write_text("\n".join(json.dumps(m) for m in pm5_messages(catches_of(side), LAG)) + "\n")
    (tmp_path / "rows.txt").write_text(ROWS)
    env = {**os.environ, "NO_COLOR": "1"}

    def run(*args):
        return subprocess.run([sys.executable, "-m", "rowform", "--sessions-dir", str(sessions), "--rows-file",
                               str(tmp_path / "rows.txt"), *map(str, args)],
                              capture_output=True, text=True, check=True, env=env).stdout

    out = run("join", tmp_path / "side.pose.csv", "--front", tmp_path / "front.pose.csv", "--pm5", strokes)
    assert "8 complete strokes matched to a PM5 stroke" in out and "Saved" in out
    saved = list(sessions.glob("*-hub-joined.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["bridge_session"] == 38
    assert "PM5 session: 38" in run("report")
    assert run("today", "--day", json.loads(saved[0].read_text())["recorded_at"][:10]).startswith("Form: 0/8")


def test_each_stroke_keeps_the_posture_the_hub_read_after_the_row(tmp_path, scored):
    """The captain: "This thing could potentially actually track my posture pretty well", recorded per stroke.
    After the row the hub keeps each side stroke's posture beside the track, its neck read again by RTMPose
    whole-body (rowform.head); the joined session it then writes carries that posture, and the report prints it."""
    from conftest import recorded_rtmpose
    from rowform import head
    from rowform.hub.rowjoin import JoinJob, run_join
    from rowform.hub.spool import Paths
    from rowform.join.session import save_posture

    k, strokes, results = scored("navy-lunge")
    track, pictures, read, _ = recorded_rtmpose("navy-lunge")
    head.reread_necks(results, strokes, k, track, pictures, read)
    meta = tmp_path / ".spool" / "20261222T010000-hub-side.json"
    meta.parent.mkdir()
    side = Paths.from_meta(tmp_path, meta).track
    write_csv(track, side)
    save_posture(results, side)

    data = json.loads(run_join(JoinJob(tmp_path, {"side": meta}), rows_file=None).read_text())
    # Head tilt is a later measure on the same posture (rowform.headtilt); this test owns the kept neck.
    kept = [{k: v for k, v in s["views"]["side"]["posture"].items() if k != "head"} for s in data["strokes"]]
    assert kept == [r.posture for r in results]
    assert {s["views"]["side"]["posture"]["neck_from"] for s in data["strokes"]} == {"rtmpose"}
    text = render(data, detail=True)
    assert "Posture, median of 2 strokes (measured, not judged):" in text
    assert "neck read again by RTMPose whole-body" in text
    assert text.count("    Posture: hinge catch ") == 2
