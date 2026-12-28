"""Joins a row's two pose tracks with the PM5's strokes into one `rowform-session/2`.

Where `rowform-session/1` is one camera's strokes, this holds per stroke the
PM5's record and each view's measures and verdicts, linked to the bridge's
session id. A view that was not filmed, or could not be lined up, is `null`
in the stroke and shows `-` in the report. Times are seconds after `t0`, the
epoch second of the side track's first frame, on the hub computer's clock.

The side view finds the strokes (its catch and finish are the reference
moments); the other view is corrected by its learned offset and read inside
each drive. Where the side view's strokes pair with the PM5's, only the paired
ones are strokes: one the PM5 never counted was a seat rolled without a pull,
a pause or the camera being set up, so it is kept apart in `camera_only`,
unjudged, and the rules (rule 7's medians too) see the PM5's strokes alone.
A row with no PM5 strokes, or none that pair, counts every camera stroke.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..headtilt import attach_head
from ..rules import RULES, TIMERS, StrokeResult, Thresholds, rested, score, timed_by
from ..session import camera_info, link_row, view_warnings
from ..strokes import segment
from ..track import PoseTrack
from .front import FRONT_RULES, FrontStroke, score_stroke, signals, skipped
from .match import CameraStroke, match_strokes
from .offsets import PAIR_TOLERANCE_S, absolute_times, learn_offset, pair_frames
from .pm5 import PM5Stroke, hub_times, rhythm_readings
from ..tri.angles import THREE_D_RULES, rule_hip
from ..tri.calibrate import Rig
from ..tri.judge import SIDE_CAMERA, compare, read_row

FORMAT = "rowform-session/2"
ALL_RULES = RULES + FRONT_RULES + THREE_D_RULES
POSTURE_FORMAT = "rowform-posture/1"


def _rule_dict(rule) -> dict:
    return asdict(rule)


def _timing_dict(result: StrokeResult) -> dict:
    return {"t_catch": result.t_catch, "t_finish": result.t_finish, "t_next_catch": result.t_next_catch,
            "rate_spm": result.rate_spm, "drive_s": result.drive_s, "recovery_s": result.recovery_s,
            "length_cm": result.length_cm}


def _view_dict(result: StrokeResult | FrontStroke) -> dict:
    if isinstance(result, FrontStroke):
        return {"paired_frames": result.paired_frames, "passed": result.passed,
                "rules": [_rule_dict(r) for r in result.rules]}
    return {**_timing_dict(result), "passed": result.passed, "rules": [_rule_dict(r) for r in result.rules],
            "posture": result.posture}


@dataclass
class JoinedStroke:
    number: int
    side: StrokeResult
    front45: FrontStroke  # every check skipped where the view is missing
    pm5: PM5Stroke | None

    @property
    def passed(self) -> bool:
        return self.side.passed and self.front45.passed

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "pm5": None if self.pm5 is None else self.pm5.to_dict(),
            "views": {"side": _view_dict(self.side), "front45": _view_dict(self.front45)},
            "passed": self.passed,
        }


@dataclass
class JoinedSession:
    recorded_at: str
    t0: float
    clock: str
    bridge_session: int | None
    strokes: list[JoinedStroke]
    views: dict
    sync: dict
    thresholds: dict = field(default_factory=lambda: asdict(Thresholds()))
    warnings: list[str] = field(default_factory=list)
    row: str | None = None
    counted_by: str = "camera"  # "pm5" where only the camera strokes paired with a PM5 stroke count
    camera_only: list[StrokeResult] = field(default_factory=list)  # their timing only: they are not judged

    def summary(self) -> dict:
        rules = {}
        for number, key, title in ALL_RULES:
            counts = {"pass": 0, "fail": 0, "skip": 0}
            for s in self.strokes:
                view = s.front45 if (number, key, title) in FRONT_RULES else s.side
                counts[next((r.status for r in view.rules if r.key == key), "skip")] += 1
            rules[key] = {"number": number, "title": title, **counts}
        timers = Counter(timed_by(s.side.rule("rhythm")) for s in self.strokes)
        rules["rhythm"]["timed_by"] = {by: timers[by] for by in TIMERS}
        rules["rhythm"]["rested"] = sum(rested(s.side.rule("rhythm")) for s in self.strokes)
        return {
            "strokes": len(self.strokes),
            "passed": sum(1 for s in self.strokes if s.passed),
            "matched_to_pm5": sum(1 for s in self.strokes if s.pm5 is not None),
            "counted_by": self.counted_by,
            "camera_only": len(self.camera_only),
            "rules": rules,
        }

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "recorded_at": self.recorded_at,
            "source": "hub",
            "row": self.row,
            "bridge_session": self.bridge_session,
            "t0": self.t0,
            "clock": self.clock,
            "views": self.views,
            "sync": self.sync,
            "warnings": self.warnings,
            "thresholds": self.thresholds,
            "summary": self.summary(),
            "strokes": [s.to_dict() for s in self.strokes],
            "camera_only": [_timing_dict(r) for r in self.camera_only],
        }


def camera_strokes(k, strokes, t0: float) -> list[CameraStroke]:
    return [CameraStroke(t0 + float(k.t[s.catch]), t0 + float(k.t[s.finish]), t0 + float(k.t[s.next_catch]))
            for s in strokes]


def _local(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone().isoformat(timespec="seconds")


def posture_path(track_path: str | Path) -> Path:
    """Where the hub keeps a side track's per-stroke posture, beside the track."""
    track_path = Path(track_path)
    return track_path.with_name(track_path.name.removesuffix(".pose.csv") + ".posture.json")


def save_posture(results: list[StrokeResult], track_path: str | Path) -> Path:
    """Each stroke's posture by its catch time, beside the side track it was scored from."""
    path = posture_path(track_path)
    path.write_text(json.dumps({"format": POSTURE_FORMAT, "track": Path(track_path).name,
                                "strokes": [{"t_catch": r.t_catch, "posture": r.posture} for r in results]},
                               indent=1) + "\n")
    return path


def read_posture(track_path: str | Path) -> dict[float, dict]:
    """The per-stroke posture kept beside a side track, by catch time; empty where none was kept."""
    path = posture_path(track_path)
    if not path.exists():
        return {}
    return {s["t_catch"]: s["posture"] for s in json.loads(path.read_text())["strokes"]}


def join_row(side: PoseTrack, front: PoseTrack | None, pm5: list[PM5Stroke], rows_file: str | Path | None = None,
             th: Thresholds | None = None, side_name: str = "", front_name: str = "",
             posture: dict[float, dict] | None = None, rig: Rig | None = None) -> JoinedSession:
    """Pairs every side stroke with its PM5 stroke, then scores both views of the strokes that count.
    The side view is the side camera's own where that camera stands square, else the one built out of both cameras
    (rowform.tri.judge); where the cameras stand is learned from the row itself, starting from `rig` if given.
    `posture` (read_posture) replaces the posture of each of the side camera's strokes with that catch time: the
    hub's holds necks read again from the film (rowform.head), which the track alone cannot give."""
    th = th or Thresholds()
    t0 = float(side.meta.get("t0", 0.0))
    reading = read_row(side, front, rig)
    k = reading.kinematics
    if not np.isfinite(k.cm_per_px):
        raise ValueError("No body found in the side view: is the rower in frame?")
    segments = segment(k.handle_cm)
    found = camera_strokes(k, segments, t0)
    match = match_strokes(found, hub_times(pm5)) if pm5 else None
    paired_pm5: dict[int, PM5Stroke] = {i: pm5[j] for i, j in match.pairs} if match is not None else {}
    counted = sorted(paired_pm5) if match is not None else list(range(len(segments)))
    cam = [found[i] for i in counted]
    warnings = view_warnings(k, len(counted), one_camera=reading.source == SIDE_CAMERA) + reading.notes

    views = {"side": {"track": side_name, "model": side.meta.get("model"), "camera": camera_info(k),
                      "angles": reading.info}, "front45": None}
    sync: dict = {"pair_tolerance_s": PAIR_TOLERANCE_S, "front45_offset": None, "paired_frames": 0}

    fronts: list[FrontStroke]
    offset = None
    if front is not None:
        views["front45"] = {"track": front_name, "model": front.meta.get("model"),
                            "frames": len(front), "t0": float(front.meta.get("t0", 0.0))}
        offset = learn_offset(side, front)
        if offset is None:
            warnings.append("The front-left view could not be lined up with the side view (too little shared "
                            "motion), so its checks are not judged.")
            fronts = [skipped("front view: could not be lined up with the side view") for _ in segments]
        else:
            sync["front45_offset"] = offset.to_dict()
            pairs = pair_frames(absolute_times(front) - offset.offset_s, absolute_times(side))
            paired = np.zeros(len(front), dtype=bool)
            for i, _ in pairs:
                paired[i] = True
            sync["paired_frames"] = len(pairs)
            sig = signals(front, offset.offset_s, paired, reading.rigs)
            fronts = [score_stroke(sig, c.catch, c.finish, th) for c in cam]
    else:
        warnings.append("No front-left view was filmed: its checks are not judged.")
        fronts = [skipped("front view: not filmed") for _ in segments]

    judged = [segments[i] for i in counted]
    said = rhythm_readings(pm5)
    rhythm = [said.get((paired_pm5[i].session, paired_pm5[i].stroke)) if i in paired_pm5 else None for i in counted]
    results = score(k, judged, th, rhythm)
    if reading.built is not None:
        views["side"]["angles"] = {**reading.info,
                                   "built_view": compare(results, score(reading.built, judged, th, rhythm))}
    if k.hip is not None:
        for stroke, res in zip(judged, results):
            res.rules.append(rule_hip(k, stroke, th))
    for r in results if reading.source == SIDE_CAMERA else []:
        # Catch times are kept to the hundredth of a second (rowform.rules.score).
        r.posture = next((p for t, p in (posture or {}).items() if abs(t - r.t_catch) < 0.005), r.posture)
    # After the kept posture replaces the track's, so the tilt stays with that stroke either way.
    attach_head(results, side, front, offset)
    camera_only = [] if match is None else score(k, [s for i, s in enumerate(segments) if i not in paired_pm5], th)
    sync["pm5"] = {"strokes": len(pm5), "matched": 0 if match is None else len(match.pairs)}
    if match is not None:
        sync["pm5"].update(match.to_dict())
    elif pm5:
        warnings.append("The PM5's strokes could not be matched to the camera's by time.")
    elif cam:
        warnings.append("No PM5 stroke messages were recorded for this row.")

    sessions = {p.session for p in paired_pm5.values() if p.session is not None}
    bridge_session = sessions.pop() if len(sessions) == 1 else None
    if len(sessions) > 1:
        warnings.append("The strokes belong to more than one PM5 piece.")
    joined = [JoinedStroke(n + 1, r, fronts[n], paired_pm5.get(i))
              for n, (i, r) in enumerate(zip(counted, results))]
    recorded = _local(t0)
    return JoinedSession(recorded, t0, str(side.meta.get("clock", "")), bridge_session, joined, views, sync,
                         asdict(th), warnings, link_row(recorded, rows_file),
                         counted_by="pm5" if match is not None else "camera", camera_only=camera_only)


def save(session: JoinedSession, sessions_dir: str | Path) -> Path:
    sessions_dir = Path(sessions_dir)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    stamp = session.recorded_at[:19].replace(":", "").replace("-", "")
    path = sessions_dir / f"{stamp}-hub-joined.json"
    path.write_text(json.dumps(session.to_dict(), indent=1) + "\n")
    return path
