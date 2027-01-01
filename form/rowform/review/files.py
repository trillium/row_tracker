"""Where a row's review inputs are on the hub's computer, and reading them."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from ..hub.export import video_dir
from ..hub.spool import read_meta

SAME_ROW_S = 60.0  # a row's files are stamped by their own first picture, a few seconds apart
JOINED, REVIEW = "-hub-joined.json", "-hub-review.json"
BRIDGE_DB = Path.home() / ".pm5-bridge" / "rowing.db"


class ReviewError(RuntimeError):
    """Why no review can be made, in words for the person who asked."""


def _stamped(name: str) -> datetime | None:
    try:
        return datetime.strptime(name[:15], "%Y%m%dT%H%M%S")
    except ValueError:
        return None


def nearest(paths: list[Path], stamp: str) -> Path | None:
    """The path whose name's stamp is the closest to `stamp`, if within SAME_ROW_S."""
    want = _stamped(stamp)
    if want is None:
        return None
    near = [(abs((_stamped(p.name) - want).total_seconds()), p.name, p) for p in paths if _stamped(p.name)]
    return min(near)[2] if near and min(near)[0] <= SAME_ROW_S else None


def find_joined(sessions_dir: Path, row: str) -> Path:
    """The row's joined session: its file, its name or its `YYYYMMDDTHHMMSS` stamp."""
    joined = sorted(Path(sessions_dir).glob(f"*{JOINED}"))
    name = Path(row).name
    for p in joined:
        if p.name == name or (_stamped(name) is not None and p.name[:15] == name[:15]):
            return p
    found = nearest(joined, name)
    if found is None:
        have = ", ".join(p.name[:15] for p in joined[-8:]) or "none"
        raise ReviewError(f"no joined row for {row!r} in {sessions_dir}; latest rows: {have}")
    return found


def review_path(joined: Path) -> Path:
    return joined.with_name(joined.name.removesuffix(JOINED) + REVIEW)


def back_catches(sessions_dir: Path, stamp: str) -> tuple[list[dict], str | None]:
    """The row's hub-back catch records and the file's name; none where the row had no live back reading."""
    path = nearest(sorted(Path(sessions_dir).glob("*-hub-back.jsonl")), stamp)
    if path is None:
        return [], None
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if '"type":"catch"' not in line:  # the file is 20 MB of readings
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out, path.name


def back_reads(sessions_dir: Path, stamp: str, windows: list[tuple[float, float]]) -> list[dict]:
    """The row's hub-back readings (`t`, `pts`) inside any of the (start, end) windows, in epoch seconds."""
    path = nearest(sorted(Path(sessions_dir).glob("*-hub-back.jsonl")), stamp)
    out = []
    if path is None:
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if '"type":"read"' not in line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if any(a <= rec["t"] <= b for a, b in windows):
                out.append(rec)
    return out


def kept_video(sessions_dir: Path, view: str, stamp: str) -> Path | None:
    """The row's kept video of a view (`side`, `front45`), or None when it was not kept."""
    folder = video_dir(sessions_dir)
    kept = []
    for meta in sorted(folder.glob(f"*-hub-{view}.json")):
        film = meta.with_suffix(".mp4")
        try:
            ok = read_meta(meta).get("state") == "kept"
        except (OSError, ValueError):
            continue
        if ok and film.exists() and film.with_suffix(".timestamps.txt").exists():
            kept.append(film)
    return nearest(kept, stamp)


def stamps_of(video: Path) -> np.ndarray:
    return np.array([float(x) for x in video.with_suffix(".timestamps.txt").read_text().split()])


def pm5_extra(db: Path, joined: dict) -> dict:
    """The bridge database's split (s per 500 m) and stroke rate for each stroke the row's PM5 counted, by
    (piece, stroke count). Read-only; empty where the database is not there."""
    wanted = {(s["pm5"]["session"], s["pm5"]["stroke"]) for s in joined["strokes"]
              if s.get("pm5") and s["pm5"].get("session") is not None}
    if not wanted or not Path(db).exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    try:
        out = {}
        for session in {p for p, _ in wanted}:
            rows = con.execute("SELECT stroke_count, split_s, stroke_rate FROM strokes WHERE session_id = ?",
                               (session,)).fetchall()
            for count, split, rate in rows:
                if (session, count) in wanted:
                    out[(session, count)] = {"split_s": split, "rate_spm": rate}
        return out
    finally:
        con.close()
