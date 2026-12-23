"""What a stopped hub left unfinished: the row still being rowed, which it films on in the same files, and the
rows that ended without their join."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .spool import read_meta, whole_frames

# A stream in one of these states was still being filmed when its hub stopped.
FILMING = ("recording", "interrupted")


@dataclass
class Stream:
    meta: Path
    view: str
    started_ms: float


@dataclass
class Unfinished:
    row_ms: float | None = None  # the row still being rowed: when its cameras came on
    live: list[Stream] = field(default_factory=list)
    age_s: float = 0.0  # since that row's last filmed frame
    ended: dict[float, dict[str, Path]] = field(default_factory=dict)  # row_ms -> view -> meta, still to be joined


def unfinished(sessions_dir: Path, now_ms: float, grace_s: float) -> Unfinished:
    """A row is still being rowed while any of its streams holds a frame younger than the gate's grace."""
    rows: dict[float, list[tuple[Path, dict]]] = {}
    for path in sorted((Path(sessions_dir) / ".spool").glob("*.json")):
        meta = read_meta(path)
        if "row_ms" in meta:
            rows.setdefault(meta["row_ms"], []).append((path, meta))
    out = Unfinished()
    for row_ms, streams in sorted(rows.items(), reverse=True):
        filming = [(path, meta) for path, meta in streams if meta.get("state") in FILMING]
        if filming and out.row_ms is None:
            last_ms = max(whole_frames(path.with_suffix(".spool"))[1] or meta["started_ms"] for path, meta in filming)
            if now_ms - last_ms < grace_s * 1000.0:
                out.row_ms, out.age_s = row_ms, max(0.0, (now_ms - last_ms) / 1000.0)
                out.live = [Stream(path, meta["view"], meta["started_ms"]) for path, meta in filming]
                continue
        if filming or any(meta.get("join") == "waiting" for _, meta in streams):
            out.ended[row_ms] = {meta["view"]: path for path, meta in streams}
    return out
