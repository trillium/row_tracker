"""What the hub adds to a row beyond filming it: the PM5's stroke messages on disk, the live verdicts
sent to the bridge, and the joined session written once the re-score is done."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..join.offsets import absolute_times
from ..join.pm5 import PM5Stroke, read_strokes
from ..join.session import JoinedSession, join_row, read_posture, save
from ..track import PoseTrack, read_csv
from ..tri.calibrate import Rig
from .gaps import FeedWatch, StrokeGaps, named
from .spool import Paths, stamp

log = logging.getLogger("rowform.hub.rowjoin")

ROWS_FILE = Path(__file__).resolve().parents[3] / "rows.txt"


class StrokeLog:
    """The bridge's stroke messages of one row, one JSON line each, beside the row's pose tracks. A restarted
    hub opens the same file again, and each stroke stays in it once. A stroke the bridge sends again after the
    feed skipped it is added when it comes, so the lines are in the order they came, not by stroke."""

    def __init__(self, sessions_dir: Path, started_ms: float, after: tuple[int, int] | None = None,
                 feed: FeedWatch | None = None):
        """`after` is the piece and newest stroke the stroke log before this one ended on (`earlier_piece`), and
        `feed` what the hub's bridge feed has shown."""
        self.path = sessions_dir / f"{stamp(started_ms)}-hub-pm5.strokes.jsonl"
        logged = read_strokes(self.path) if self.path.exists() else []
        self._seen = {(s.session, s.stroke) for s in logged}
        self._count = len(logged)
        self.gaps = StrokeGaps(self.path.name, after, feed)
        for stroke in logged:
            self.gaps.took(stroke, quiet=True)
        if self.gaps.missing:
            log.info("%s: the reopened log misses %s; asking the bridge for them", self.path.name,
                     named(self.gaps.missing))

    @property
    def last_stroke(self) -> int | None:
        return self.gaps.newest

    def add(self, msg: dict) -> None:
        stroke = PM5Stroke.from_message(msg)
        if stroke is not None and (stroke.session, stroke.stroke) in self._seen:
            self.gaps.heard(stroke)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as f:
            # A stop can leave half a line; the next message starts on a line of its own.
            if f.tell() and (f.seek(-1, 2), f.read(1))[1] != b"\n":
                f.write(b"\n")
            f.write((json.dumps(msg) + "\n").encode())
        self._count += 1
        if stroke is not None:
            self._seen.add((stroke.session, stroke.stroke))
            self.gaps.took(stroke)
            self.gaps.heard(stroke)

    def close(self) -> None:
        """The row is over: its log names in the hub's log every stroke it misses, and why."""
        self.gaps.close()

    def messages(self) -> list[dict]:
        out = []
        for line in self.path.read_text().splitlines() if self.path.exists() else []:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def __len__(self) -> int:
        return self._count


def earlier_piece(sessions_dir: Path, started_ms: float) -> tuple[int, int] | None:
    """The bridge piece the stroke log before the row started at `started_ms` ended on, and the newest stroke of
    that piece it logged; None when there is no such log or its strokes carry no piece."""
    name = f"{stamp(started_ms)}-hub-pm5.strokes.jsonl"
    earlier = sorted(p for p in sessions_dir.glob("*-hub-pm5.strokes.jsonl") if p.name < name)
    strokes = [s for s in read_strokes(earlier[-1]) if s.session is not None] if earlier else []
    if not strokes:
        return None
    session = strokes[-1].session
    return session, max(s.stroke for s in strokes if s.session == session)


@dataclass
class JoinJob:
    """Queued behind a row's re-scores, so it reads the re-scored tracks."""

    sessions_dir: Path
    metas: dict[str, Path] = field(default_factory=dict)  # view -> the stream's meta file
    strokes: Path | None = None
    rig: Rig | None = None  # where the row's live verdicts had the cameras: the join's search starts there


def merge_stretches(paths: list[Path]) -> tuple[PoseTrack, str, dict[float, dict]]:
    """One view of a row filmed in several stretches, as one split by a hub restart was, as one
    track on the first stretch's clock, with the name the session gives it and the kept postures by catch time."""
    stretches = sorted(((read_csv(p), Path(p)) for p in paths), key=lambda s: float(s[0].meta.get("t0", 0.0)))
    first = stretches[0][0]
    for (before, a), (after, b) in zip(stretches, stretches[1:]):
        if (after.width, after.height) != (first.width, first.height):
            raise ValueError(f"{b.name} was filmed at another picture size than {stretches[0][1].name}")
        if absolute_times(after)[0] <= absolute_times(before)[-1]:
            raise ValueError(f"{a.name} and {b.name} film the same time: give each stretch of a view once")
    posture: dict[float, dict] = {}
    times = []
    for track, path in stretches:
        shift = float(track.meta.get("t0", 0.0)) - float(first.meta.get("t0", 0.0))
        times.append(track.t + shift)
        for t_catch, kept in read_posture(path).items():
            # Both catch times are rounded to the hundredth, before the shift and after it, so the merged
            # track's catch can land a hundredth to either side.
            for slip in (-0.01, 0.0, 0.01) if shift else (0.0,):
                posture[round(t_catch + shift + slip, 2)] = kept
    tracks = [track for track, _ in stretches]
    merged = PoseTrack(np.concatenate(times), np.concatenate([t.xy for t in tracks]),
                       np.concatenate([t.vis for t in tracks]), np.concatenate([t.world for t in tracks]),
                       first.width, first.height, dict(first.meta), np.concatenate([t.back for t in tracks]))
    return merged, " + ".join(path.name for _, path in stretches), posture


def join_stretches(sides: list[Path], fronts: list[Path], pm5_logs: list[Path], rows_file: str | Path | None,
                   rig: Rig | None = None) -> JoinedSession:
    """One row's session from every stretch of each view's track and every stroke log, matched by hub time."""
    side, side_name, posture = merge_stretches(sides)
    front, front_name = merge_stretches(fronts)[:2] if fronts else (None, "")
    strokes: dict[tuple, PM5Stroke] = {}
    for stroke in sorted((s for log_path in pm5_logs for s in read_strokes(log_path)), key=lambda s: s.t):
        strokes.setdefault((stroke.session, stroke.stroke), stroke)
    return join_row(side, front, list(strokes.values()), rows_file, side_name=side_name, front_name=front_name,
                    posture=posture, rig=rig)


def run_join(job: JoinJob, rows_file: Path | None = ROWS_FILE) -> Path | None:
    """Writes the row's `rowform-session/2`; None where there was nothing to join."""
    tracks = {}
    for view, meta in job.metas.items():
        track = Paths.from_meta(job.sessions_dir, meta).track
        if track.exists():
            tracks[view] = [track]
    if "side" not in tracks:
        log.warning("no side-view track for this row: nothing to join")
        return None
    logs = [job.strokes] if job.strokes is not None and job.strokes.exists() else []
    session = join_stretches(tracks["side"], tracks.get("front45", []), logs, rows_file, rig=job.rig)
    path = save(session, job.sessions_dir)
    summary = session.summary()
    log.info("joined row saved: %s (%d strokes, %d matched to the PM5, %d camera strokes the PM5 did not count "
             "left out)", path.name, len(session.strokes), summary["matched_to_pm5"], summary["camera_only"])
    return path


async def put_camera(http, url: str, body: dict) -> bool:
    """One verdict to the bridge. A refusal or an unreachable bridge is logged, never raised: a verdict
    that does not arrive must not stop the cameras."""
    import aiohttp

    try:
        async with http.put(url, json=body, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status >= 300:
                log.warning("bridge refused the %s verdict for stroke %s: %s %s", body["view"], body["stroke"],
                            resp.status, (await resp.text())[:200])
                return False
            return True
    except (aiohttp.ClientError, TimeoutError) as exc:
        log.warning("could not send the %s verdict for stroke %s: %s", body["view"], body["stroke"], exc)
        return False
