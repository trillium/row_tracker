"""A scored session: what the report prints and the `row` report summarises.

Saved as one JSON file per session in form/sessions/ (ignored by git: the
repository is public, and these are measurements of a person's body). The
format is read back by `row form report` and by rowform.daily (the `row`
report line), so its keys are a contract; bump FORMAT when they change.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .kinematics import Kinematics
from .rules import RULES, StrokeResult, Thresholds

FORMAT = "rowform-session/1"
DEFAULT_SESSIONS_DIR = Path(__file__).resolve().parent.parent / "sessions"

# Shoulders looking this far apart, over the torso's length: from a camera square to the side they read up to 0.35
# on real rows, from 45 degrees round to the front 0.5 and more.
SIDE_ON_WARN = 0.35
TURNED = 0.45  # past this the camera is not a side camera at all
VISIBILITY_WARN = 0.6


@dataclass
class Session:
    recorded_at: str  # ISO 8601 with offset, local time
    source: str
    model: str
    camera: dict
    strokes: list[StrokeResult]
    thresholds: dict = field(default_factory=lambda: asdict(Thresholds()))
    warnings: list[str] = field(default_factory=list)
    row: str | None = None  # the rows.txt entry this session belongs to

    def summary(self) -> dict:
        rules = {}
        for number, key, title in RULES:
            counts = {"pass": 0, "fail": 0, "skip": 0}
            for s in self.strokes:
                counts[s.rule(key).status] += 1
            rules[key] = {"number": number, "title": title, **counts}
        return {
            "strokes": len(self.strokes),
            "passed": sum(1 for s in self.strokes if s.passed),
            "rules": rules,
        }

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "recorded_at": self.recorded_at,
            "source": self.source,
            "row": self.row,
            "model": self.model,
            "camera": self.camera,
            "warnings": self.warnings,
            "thresholds": self.thresholds,
            "summary": self.summary(),
            "strokes": [s.to_dict() for s in self.strokes],
        }


def camera_info(k: Kinematics) -> dict:
    return {
        "side": k.side,
        "side_on_ratio": round(k.side_on_ratio, 2),
        "cm_per_px": round(k.cm_per_px, 4),
        "fps": round(k.fps, 1),
        "seconds": round(float(k.t[-1] - k.t[0]), 1) if len(k) else 0.0,
    }


def view_warnings(k: Kinematics, strokes: int, one_camera: bool = True) -> list[str]:
    out = []
    if one_camera and k.side_on_ratio > SIDE_ON_WARN:
        out.append("The camera looks angled to the rower; angles are most accurate with it "
                   "level with the seat and square to the rower's side.")
    if float(k.visibility.mean()) < VISIBILITY_WARN:
        out.append("Joints were often hard to see; check the lighting and that the whole body is in frame.")
    torso = np.isfinite(k.lean) & np.isfinite(k.handle_cm)
    if torso.any() and np.isfinite(k.knee[torso]).mean() < 0.5:
        out.append("The rower's legs were out of the picture for most of the row, so the checks that read the knees "
                   "and shins are not judged: show the feet by tilting the camera down or moving it back.")
    if strokes == 0:
        out.append("No complete strokes found: a stroke counts once the handle has gone "
                   "catch, finish and back to the next catch.")
    return out


def local_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_time(path: str | Path) -> str:
    """When a recording was made: its file's birth time where the OS keeps one."""
    st = Path(path).stat()
    ts = getattr(st, "st_birthtime", None) or st.st_mtime
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


_ROW_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")


def link_row(recorded_at: str, rows_file: str | Path | None) -> str | None:
    """The rows.txt entry on the same day nearest in time to the recording."""
    if not rows_file or not Path(rows_file).exists():
        return None
    when = datetime.fromisoformat(recorded_at)
    day = recorded_at[:10]
    best = None
    for line in Path(rows_file).read_text().splitlines():
        line = line.strip()
        if _ROW_RE.match(line) and line[:10] == day:
            gap = abs((datetime.fromisoformat(line) - when).total_seconds())
            if best is None or gap < best[0]:
                best = (gap, line)
    return best[1] if best else None


def save(session: Session, sessions_dir: str | Path) -> Path:
    sessions_dir = Path(sessions_dir)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    stamp = session.recorded_at[:19].replace(":", "").replace("-", "")
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(session.source).stem)[:40] or "session"
    path = sessions_dir / f"{stamp}-{stem}.json"
    path.write_text(json.dumps(session.to_dict(), indent=1) + "\n")
    return path
