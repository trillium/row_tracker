"""What the hub adds to a row beyond filming it: the PM5's stroke messages on disk, the live verdicts
sent to the bridge, and the joined session written once the re-score is done."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..join.pm5 import PM5Stroke, read_strokes
from ..join.session import join_row, read_posture, save
from ..track import read_csv
from ..tri.calibrate import Rig
from .spool import Paths, stamp

log = logging.getLogger("rowform.hub.rowjoin")

ROWS_FILE = Path(__file__).resolve().parents[3] / "rows.txt"


class StrokeLog:
    """The bridge's stroke messages of one row, one JSON line each, beside the row's pose tracks. A restarted
    hub opens the same file again, and each stroke stays in it once."""

    def __init__(self, sessions_dir: Path, started_ms: float):
        self.path = sessions_dir / f"{stamp(started_ms)}-hub-pm5.strokes.jsonl"
        logged = read_strokes(self.path) if self.path.exists() else []
        self._seen = {(s.session, s.stroke) for s in logged}
        self._count = len(logged)
        self.last_stroke = logged[-1].stroke if logged else None

    def add(self, msg: dict) -> None:
        stroke = PM5Stroke.from_message(msg)
        if stroke is not None:
            if (stroke.session, stroke.stroke) in self._seen:
                return
            self._seen.add((stroke.session, stroke.stroke))
            self.last_stroke = stroke.stroke
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as f:
            # A stop can leave half a line; the next message starts on a line of its own.
            if f.tell() and (f.seek(-1, 2), f.read(1))[1] != b"\n":
                f.write(b"\n")
            f.write((json.dumps(msg) + "\n").encode())
        self._count += 1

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


@dataclass
class JoinJob:
    """Queued behind a row's re-scores, so it reads the re-scored tracks."""

    sessions_dir: Path
    metas: dict[str, Path] = field(default_factory=dict)  # view -> the stream's meta file
    strokes: Path | None = None
    rig: Rig | None = None  # where the row's live verdicts had the cameras: the join's search starts there


def run_join(job: JoinJob, rows_file: Path | None = ROWS_FILE) -> Path | None:
    """Writes the row's `rowform-session/2`; None where there was nothing to join."""
    tracks = {}
    for view, meta in job.metas.items():
        track = Paths.from_meta(job.sessions_dir, meta).track
        if track.exists():
            tracks[view] = (track, read_csv(track))
    if "side" not in tracks:
        log.warning("no side-view track for this row: nothing to join")
        return None
    pm5 = read_strokes(job.strokes) if job.strokes is not None and job.strokes.exists() else []
    front = tracks.get("front45")
    session = join_row(tracks["side"][1], front[1] if front else None, pm5, rows_file,
                       side_name=tracks["side"][0].name, front_name=front[0].name if front else "",
                       posture=read_posture(tracks["side"][0]), rig=job.rig)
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
