"""The overnight re-read: each kept row's two videos read again by the slow models, and what that gives.

For each row the hub kept (`sessions/video/<name>.json` in state `kept`) and each of its cameras, every model of
`MODELS` reads every STRIDE-th picture and writes its own track, `sessions/teacher/<name>.<model>.pose.csv`. Their
per-joint median is `sessions/<name>.teacher.pose.csv`, a normal pose track that stands in for the camera's live one,
and `sessions/<row>-hub-teacher.json` holds the numbers the live track and every model are held to (rowform.reread.checks).
The row's training labels are then made from the medians (rowform.labels).

One job at a time (a lock in sessions/teacher), at the lowest normal priority, and never while the hub films: the
job looks at the cameras' state about once a second and sits still while any stream reads `recording`. A pass
that a restart or a row cut short resumes where its checkpoint ends. The footage is only read, in place; what
leaves a pass is joint tracks.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..hub.export import video_dir
from ..hub.keep import recording
from ..hub.pipeline import TrackSink
from ..hub.spool import read_meta, stamp
from ..hub.video import pictures
from ..join.pm5 import PM5Stroke, read_strokes
from ..kinematics import choose_side
from ..labels.job import label_row
from ..track import JOINT_NAMES, read_csv, write_csv
from .checks import check_row
from .median import median_track

log = logging.getLogger("rowform.reread")

FORMAT = "rowform-teacher/1"
MODELS = ("rtmpose-x", "rtmw-x", "vitpose-l")  # fastest first: a row stopped part-way keeps what it has
STRIDE = 2  # every second picture, as the models were compared on
TEACHER_DIR = "teacher"
CHECKPOINT_EVERY = 200  # pictures between the checkpoint's flushes
LOOK_EVERY_S = 1.0  # how often the cameras' state is read
ROW_GAP_S = 30.0  # a side and a front-left stream that started this close are one row
PM5_GAP_S = 120.0  # without row_ms: the PM5 file, named for the row's start, is this close before its streams


class Busy(RuntimeError):
    """Another re-read holds the lock."""


@contextmanager
def one_job(sessions_dir: Path) -> Iterator[None]:
    """The lock that makes this the only re-read running; raises Busy when another holds it."""
    folder = Path(sessions_dir) / TEACHER_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("another re-read is running") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Quiet:
    """Waits while the hub films. Each call is cheap; it looks at the cameras once in LOOK_EVERY_S."""

    def __init__(self, sessions_dir: Path, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self._dir, self._sleep, self._clock = Path(sessions_dir), sleep, clock
        self._looked = -math.inf
        self.waited_s = 0.0

    def __call__(self) -> None:
        if self._clock() - self._looked < LOOK_EVERY_S:
            return
        told = False
        while recording(self._dir):
            if not told:
                log.info("a row is being filmed: the re-read waits for it to end")
                told = True
            self._sleep(LOOK_EVERY_S)
            self.waited_s += LOOK_EVERY_S
        self._looked = self._clock()


@dataclass
class View:
    name: str  # <time>-hub-<view>
    view: str
    meta_path: Path
    started_ms: float
    row_ms: float | None = None  # when the hub's row began, which its PM5 log is named for

    @property
    def film(self) -> Path:
        return self.meta_path.with_suffix(".mp4")


@dataclass
class Row:
    stamp: str  # the side camera's, as the joined session is named
    side: View
    front: View | None
    pm5: Path | None


def _views(sessions_dir: Path) -> list[View]:
    out = []
    for meta_path in sorted(video_dir(sessions_dir).glob("*.json")):
        try:
            meta = read_meta(meta_path)
        except (OSError, ValueError):
            continue
        film = meta_path.with_suffix(".mp4")
        if meta.get("state") == "kept" and meta.get("view") in ("side", "front45") and film.exists() \
                and film.with_suffix(".timestamps.txt").exists():
            row_ms = float(meta["row_ms"]) if "row_ms" in meta else None
            out.append(View(meta_path.stem, meta["view"], meta_path, float(meta["started_ms"]), row_ms))
    return out


def _stamped(name: str) -> float | None:
    """The epoch second of a file's own `YYYYMMDDTHHMMSS` prefix, which the hub wrote in local time."""
    try:
        return datetime.strptime(name[:15], "%Y%m%dT%H%M%S").timestamp()
    except ValueError:
        return None


def _pm5_log(sessions_dir: Path, side: View, strokes: list[tuple[float, Path]]) -> Path | None:
    """The row's PM5 stroke log. The hub names it for the row's own start, row_ms, which can be minutes before the
    cameras' (4 min 18 s on the row of Dec 23, 2026). A video kept before the hub noted row_ms is matched by time."""
    if side.row_ms is not None:
        named = sessions_dir / f"{stamp(side.row_ms)}-hub-pm5.strokes.jsonl"
        return named if named.exists() else None
    at = side.started_ms / 1000.0
    nearest = min(strokes, key=lambda s: abs(s[0] - at), default=None)
    return nearest[1] if nearest is not None and abs(nearest[0] - at) <= PM5_GAP_S else None


def find_rows(sessions_dir: Path) -> list[Row]:
    """The kept rows that have a side camera, oldest first, each with its front-left stream and PM5 strokes."""
    sessions_dir = Path(sessions_dir)
    views = _views(sessions_dir)
    fronts = [v for v in views if v.view == "front45"]
    strokes = [(t, p) for p in sessions_dir.glob("*-hub-pm5.strokes.jsonl") if (t := _stamped(p.name)) is not None]
    rows = []
    for side in sorted((v for v in views if v.view == "side"), key=lambda v: v.started_ms):
        front = min(fronts, key=lambda f: abs(f.started_ms - side.started_ms), default=None)
        if front is not None and abs(front.started_ms - side.started_ms) > ROW_GAP_S * 1000:
            front = None
        rows.append(Row(stamp(side.started_ms), side, front, _pm5_log(sessions_dir, side, strokes)))
    return rows


def model_track_path(sessions_dir: Path, view: View, model: str) -> Path:
    return Path(sessions_dir) / TEACHER_DIR / f"{view.name}.{model}.pose.csv"


def teacher_track_path(sessions_dir: Path, view: View) -> Path:
    return Path(sessions_dir) / f"{view.name}.teacher.pose.csv"


def record_path(sessions_dir: Path, row: Row) -> Path:
    return Path(sessions_dir) / f"{row.stamp}-hub-teacher.json"


def _flat(landmarks: np.ndarray | None) -> list | None:
    """A reading's x, y and score per joint, for the checkpoint: JSON has no NaN."""
    if landmarks is None:
        return None
    return [None if not math.isfinite(v) else round(float(v), 3) for v in landmarks[:, :3].reshape(-1)]


def _unflat(row: list | None) -> np.ndarray | None:
    if row is None:
        return None
    out = np.full((len(JOINT_NAMES), 6), np.nan)
    out[:, :3] = np.array([np.nan if v is None else v for v in row]).reshape(len(JOINT_NAMES), 3)
    return out


def read_pass(sessions_dir: Path, view: View, model: str, open_reader: Callable, quiet: Callable[[], None],
              stride: int = STRIDE) -> Path:
    """One model over one camera's kept video; the track's path. A finished track is not read again, and a
    checkpoint from a pass that stopped is continued from its last picture."""
    out = model_track_path(sessions_dir, view, model)
    if out.exists():
        return out
    part = out.with_name(out.name + ".part.jsonl")
    part.parent.mkdir(parents=True, exist_ok=True)
    sink = TrackSink(view.view, view.started_ms, model, {"teacher": "1", "stride": str(stride)})
    shape: tuple | None = None
    last = -math.inf
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                saved = json.loads(line)
            except ValueError:  # a line a crash cut short is the last one
                break
            if "shape" in saved:
                shape = tuple(saved["shape"])
            else:
                sink.add(saved["ms"], shape, _unflat(saved["row"]))
                last = saved["ms"]
    log.info("%s %s: reading every picture at a multiple of %d%s", view.name, model, stride,
             f", continuing after stamp {last:.0f}" if last > -math.inf else "")
    had, began = len(sink), time.monotonic()
    with open_reader(model) as reader, part.open("a") as f:
        for n, (when, image) in enumerate(pictures(view.film)):
            if n % stride or when <= last:
                continue
            quiet()
            if shape is None:
                shape = image.shape[:2]
                f.write(json.dumps({"shape": list(shape)}) + "\n")
            landmarks = reader.process((when - view.started_ms) / 1000.0, image)
            sink.add(when, shape, landmarks)
            f.write(json.dumps({"ms": when, "row": _flat(landmarks)}) + "\n")
            if len(sink) % CHECKPOINT_EVERY == 0:
                f.flush()
    if not sink.write(out):
        raise RuntimeError(f"nothing could be read from {view.film.name}")
    part.unlink(missing_ok=True)
    log.info("%s %s: read %d pictures in %.0f s", view.name, model, len(sink) - had, time.monotonic() - began)
    return out


def _numbers(side_path: Path | None, front_path: Path | None, pm5: list[PM5Stroke], arms: dict[str, str]) -> dict:
    return check_row(read_csv(side_path), read_csv(front_path) if front_path is not None else None, pm5, arms)


def reread_row(sessions_dir: Path, row: Row, open_reader: Callable, quiet: Callable[[], None],
               models: tuple[str, ...] = MODELS, stride: int = STRIDE) -> Path:
    """Every model over both of a row's cameras, then the median track of each camera and the record of the
    checks. A row already recorded for these models, stride, cameras and PM5 log is left alone."""
    sessions_dir = Path(sessions_dir)
    record = record_path(sessions_dir, row)
    views = [row.side] + ([row.front] if row.front is not None else [])
    if record.exists():
        done = json.loads(record.read_text())
        # The hub keeps a row's videos one after the other, 16 minutes apart for a 35-minute row, so a row can have
        # been recorded from its side video alone. A camera missing now went to the free-space floor. A record that
        # names another PM5 log than the row's, or none, is made again from the finished tracks, reading no picture.
        if done.get("models") == list(models) and done.get("stride") == stride \
                and {v.view for v in views} <= set(done.get("tracks", {})) \
                and done.get("pm5") == (row.pm5.name if row.pm5 is not None else None):
            return record
    tracks = {v.view: {m: read_pass(sessions_dir, v, m, open_reader, quiet, stride) for m in models} for v in views}
    teacher = {}
    for v in views:
        median = median_track([read_csv(p) for p in tracks[v.view].values()], model="median(" + ",".join(models) + ")",
                               teacher="median")
        path = teacher_track_path(sessions_dir, v)
        median_path = path.with_name(path.name + ".part")
        write_csv(median, median_path)
        os.replace(median_path, path)
        teacher[v.view] = path
    pm5 = read_strokes(row.pm5) if row.pm5 is not None else []
    live = {v.view: sessions_dir / f"{v.name}.pose.csv" for v in views}
    live_front = live.get("front45")
    arms = {v: choose_side(read_csv(p)) for v, p in teacher.items()}
    readings = {"median": _numbers(teacher["side"], teacher.get("front45"), pm5, arms)}
    for m in models:
        readings[m] = _numbers(tracks["side"][m], tracks.get("front45", {}).get(m), pm5, arms)
    if live["side"].exists():
        readings["live"] = _numbers(live["side"], live_front if live_front and live_front.exists() else None, pm5,
                                    arms)
    body = {"format": FORMAT, "row": row.stamp, "models": list(models), "stride": stride,
            "tracks": {v: p.name for v, p in teacher.items()},
            "pm5": row.pm5.name if row.pm5 is not None else None, "pm5_strokes": len(pm5),
            "checks": readings, "made_at": time.time()}
    part = record.with_name(record.name + ".part")
    part.write_text(json.dumps(body, indent=1) + "\n")
    os.replace(part, record)
    return record


def run(sessions_dir: Path, open_reader: Callable, models: tuple[str, ...] = MODELS, stride: int = STRIDE,
        only: str | None = None, quiet: Callable[[], None] | None = None) -> list[Path]:
    """Every kept row not yet re-read, oldest first; the records written. `only` names one row by its stamp."""
    sessions_dir = Path(sessions_dir)
    quiet = quiet or Quiet(sessions_dir)
    done = []
    with one_job(sessions_dir):
        for row in find_rows(sessions_dir):
            if only is not None and row.stamp != only:
                continue
            try:
                record = reread_row(sessions_dir, row, open_reader, quiet, models, stride)
                done.append(record)
                quiet()
                label_row(sessions_dir, record)
            except Exception:  # one row that cannot be read must not stop the rows after it
                log.exception("the re-read or labelling of row %s failed; it is tried again next time", row.stamp)
    return done
