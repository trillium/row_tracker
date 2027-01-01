"""One line on the day's form sessions, for the `row` report.

Standard library only: row.sh runs this with the system python3, so the daily
report never waits on MediaPipe or a virtual environment.

    python3 form/rowform/daily.py SESSIONS_DIR YYYY-MM-DD
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def sessions_on(sessions_dir: str | Path, day: str) -> list[dict]:
    """Saved sessions recorded on day (YYYY-MM-DD, the recording's local date), oldest first."""
    out = []
    for path in sorted(Path(sessions_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("format", "").startswith("rowform-session/") and str(data.get("recorded_at", ""))[:10] == day:
            out.append(data)
    return sorted(out, key=lambda d: d["recorded_at"])


def summary_line(sessions_dir: str | Path, day: str) -> str:
    """'' when no session was recorded that day."""
    sessions = sessions_on(sessions_dir, day)
    if not sessions:
        return ""
    latest = sessions[-1]
    s = latest["summary"]
    if s["strokes"] == 0:
        line = "Form: no complete strokes found"
    else:
        line = f"Form: {s['passed']}/{s['strokes']} strokes passed every rule"
        # A rule whose body part the camera hardly showed is judged on a stray stroke or two: no word on the row.
        judged = [r for r in s["rules"].values() if 2 * (r["pass"] + r["fail"]) >= s["strokes"]]
        if judged:
            worst = min(judged, key=lambda r: (r["pass"] / (r["pass"] + r["fail"]), r["number"]))
            if worst["fail"]:
                line += f" · weakest: {worst['title'].lower()} {worst['pass']}/{worst['pass'] + worst['fail']}"
    if latest["format"].startswith("rowform-session/2") and s["strokes"]:
        views = ["side"] + (["front-left"] if (latest["sync"] or {}).get("front45_offset") else [])
        line += f" ({' + '.join(views)} view{'s' if len(views) > 1 else ''}; {s['matched_to_pm5']} matched to the PM5"
        if s.get("camera_only"):
            n = s["camera_only"]
            line += f", {n} camera stroke{'' if n == 1 else 's'} the PM5 did not count left out"
        line += ")"
    if len(sessions) > 1:
        line += f" (latest of {len(sessions)} sessions)"
    return line


def coach_line(sessions_dir: str | Path) -> str:
    """'Coach: N new notes' for notes the rower has not opened yet, else ''. The store is loaded by path: this file
    runs as a script with the system python3, where the package is not importable."""
    import importlib.util

    path = Path(__file__).with_name("coach") / "store.py"
    try:
        spec = importlib.util.spec_from_file_location("rowform_coach_store", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        n = module.new_note_count(sessions_dir)
    except (OSError, ValueError, KeyError, AttributeError):
        return ""
    return f"Coach: {n} new note{'' if n == 1 else 's'}" if n else ""


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: daily.py SESSIONS_DIR YYYY-MM-DD", file=sys.stderr)
        return 2
    for line in (summary_line(argv[0], argv[1]), coach_line(argv[0])):
        if line:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
