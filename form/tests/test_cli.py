"""`row form` from the command line: score a recording, save the session, link
it to the logged row, print the report, and add the day's line to the `row`
report (the ask: "a way to run it on a recorded or live video, and a simple
report", built into the existing row_tracker)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from rowform import daily
from rowform.pose import camera_source

from conftest import FIXTURES

REPO = Path(__file__).resolve().parents[2]
TRACK = FIXTURES / "navy-knees-early.pose.csv"
ROWS = "2026-12-12T07:58:10-08:00\n2026-12-13T06:40:00-08:00\n2026-12-13T08:21:30-08:00\n"
AT = "2026-12-13T08:10:00-08:00"


def rowform(*args) -> str:
    env = {**os.environ, "NO_COLOR": "1"}
    done = subprocess.run([sys.executable, "-m", "rowform", *map(str, args)],
                          capture_output=True, text=True, env=env, check=True)
    return done.stdout


def test_scoring_a_recording_prints_the_report_and_saves_it_linked_to_the_logged_row(tmp_path):
    rows = tmp_path / "rows.txt"
    rows.write_text(ROWS)
    sessions = tmp_path / "sessions"

    out = rowform("--sessions-dir", sessions, "--rows-file", rows, "track", TRACK, "--at", AT)

    # Linked to the same day's row nearest in time (08:21:30, not 06:40:00).
    assert "Logged row: 2026-12-13T08:21:30-08:00" in out
    grid = [line for line in out.splitlines() if re.match(r"^[12] +0:0", line)]
    assert len(grid) == 2
    assert all(line.rstrip().endswith("FAIL") for line in grid)
    assert "0 of 2 strokes passed every judged rule." in out

    saved = list(sessions.glob("*.json"))
    assert len(saved) == 1
    data = json.loads(saved[0].read_text())
    assert data["row"] == "2026-12-13T08:21:30-08:00"
    assert data["recorded_at"] == AT
    assert len(data["strokes"]) == 2

    # `row form report` prints the saved session's report again.
    again = rowform("--sessions-dir", sessions, "report")
    assert again.strip() in out


def test_the_days_form_line_names_the_weakest_rule(tmp_path):
    sessions = tmp_path / "sessions"
    rowform("--sessions-dir", sessions, "track", TRACK, "--at", AT)
    # Both strokes fail rules 1-4 and 6; ties go to the earliest rule.
    line = "Form: 0/2 strokes passed every rule · weakest: catch position 0/2"
    assert daily.summary_line(sessions, "2026-12-13") == line
    assert rowform("--sessions-dir", sessions, "today", "--day", "2026-12-13").strip() == line
    assert daily.summary_line(sessions, "2026-12-12") == ""


def test_the_weakest_rule_is_one_most_strokes_were_judged_on(tmp_path):
    # The first two-camera row (2026-12-22), its feet out of the picture: one stray stroke of 440 was judged on the
    # catch, and the line named the catch over the handle path, which 439 strokes had failed.
    sessions = tmp_path / "sessions"
    rowform("--sessions-dir", sessions, "track", TRACK, "--at", AT)
    saved, = sessions.glob("*.json")
    data = json.loads(saved.read_text())
    counts = {"catch": (0, 1), "drive_order": (1, 0), "finish": (1, 4), "recovery_order": (0, 3), "rhythm": (59, 317),
              "handle_path": (1, 439), "consistency": (0, 0)}
    data["summary"]["strokes"] = 440
    for key, (passed, failed) in counts.items():
        data["summary"]["rules"][key].update({"pass": passed, "fail": failed, "skip": 440 - passed - failed})
    saved.write_text(json.dumps(data))
    line = "Form: 0/440 strokes passed every rule · weakest: handle path 1/440"
    assert daily.summary_line(sessions, "2026-12-13") == line


def test_the_row_report_shows_the_days_form_line(tmp_path):
    # A copy of the parts of the repository the report reads: row.sh, the log,
    # and form/ with the day's saved session.
    shutil.copy(REPO / "row.sh", tmp_path / "row.sh")
    (tmp_path / "rows.txt").write_text(ROWS)
    (tmp_path / "form" / "rowform").mkdir(parents=True)
    shutil.copy(REPO / "form" / "rowform" / "daily.py", tmp_path / "form" / "rowform" / "daily.py")
    sessions = tmp_path / "form" / "sessions"
    rowform("--sessions-dir", sessions, "track", TRACK, "--at", AT)

    # row.sh calls the macOS date (date -j); a GNU date earlier on PATH breaks it.
    env = {**os.environ, "PATH": "/usr/bin:/bin:" + os.environ.get("PATH", "")}

    def report(as_of: str) -> list[str]:
        done = subprocess.run(["bash", "row.sh", "--dry", as_of], cwd=tmp_path, env=env,
                              capture_output=True, text=True, check=True)
        return done.stdout.splitlines()

    assert daily.summary_line(sessions, "2026-12-13") in report("2026-12-13T09:00:00-08:00")
    assert not [line for line in report("2026-12-12T09:00:00-08:00") if line.startswith("Form:")]


def test_live_takes_a_camera_number_or_a_stream_address():
    assert camera_source("0") == 0
    assert camera_source("1") == 1
    assert camera_source("rtsp://192.168.1.20:8554/live") == "rtsp://192.168.1.20:8554/live"
