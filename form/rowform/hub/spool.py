"""The recording of a row on disk: the encoded stream, and the pose track made from it.

All of it lives under form/sessions/, which git ignores: it measures a person's
body. `keep` is the video retention setting: none deletes the stream once the
heavy re-score has replaced the live track and the stream has been copied into its
MP4 (rowform.hub.export), week keeps it seven days, all keeps it, and compressed keeps it
until rowform.hub.keep has made and checked a small copy, then deletes it.
"""

from __future__ import annotations

import json
import os
import struct
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .protocol import HEADER_BYTES, Frame, frame_ms, pack, unpack

KEEP_CHOICES = ("none", "week", "all", "compressed")
WEEK_S = 7 * 24 * 3600
_LEN = struct.Struct("<I")


def stamp(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000.0).astimezone().strftime("%Y%m%dT%H%M%S")


@dataclass
class Paths:
    spool: Path
    meta: Path
    track: Path

    @classmethod
    def for_recording(cls, sessions_dir: Path, view: str, started_ms: float) -> "Paths":
        name = f"{stamp(started_ms)}-hub-{view}"
        return cls(sessions_dir / ".spool" / f"{name}.spool", sessions_dir / ".spool" / f"{name}.json",
                   sessions_dir / f"{name}.pose.csv")

    def film(self) -> Path:
        """What holds the stream's pictures now: its spool, or once the keep job has replaced it, the kept video
        beside the meta that moved with it."""
        if not self.spool.exists() and self.meta.with_suffix(".mp4").exists():
            return self.meta.with_suffix(".mp4")
        return self.spool

    @classmethod
    def from_meta(cls, sessions_dir: Path, meta_path: Path) -> "Paths":
        name = meta_path.stem
        return cls(meta_path.with_suffix(".spool"), meta_path, sessions_dir / f"{name}.pose.csv")


def write_meta(paths: Paths, **fields: object) -> None:
    current = json.loads(paths.meta.read_text()) if paths.meta.exists() else {}
    current.update(fields)
    tmp = paths.meta.with_suffix(".json.part")
    tmp.write_text(json.dumps(current, indent=1) + "\n")
    os.replace(tmp, paths.meta)


def read_meta(path: Path) -> dict:
    return json.loads(path.read_text())


class SpoolWriter:
    def __init__(self, paths: Paths):
        paths.spool.parent.mkdir(parents=True, exist_ok=True)
        self._f = paths.spool.open("ab")

    def write(self, frame: Frame) -> None:
        blob = pack(frame.kind, frame.capture_ms, frame.payload)
        self._f.write(_LEN.pack(len(blob)) + blob)

    def close(self) -> None:
        self._f.close()


def read_spool(path: Path) -> Iterator[Frame]:
    """The frames of a spool; a last frame cut short by a crash ends the read."""
    with path.open("rb") as f:
        while True:
            head = f.read(_LEN.size)
            if len(head) < _LEN.size:
                return
            (n,) = _LEN.unpack(head)
            blob = f.read(n)
            if len(blob) < n:
                return
            yield unpack(blob)


def whole_frames(path: Path) -> tuple[int, float | None, int]:
    """(whole frames, the last one's capture time, the bytes they fill) of a spool a stop may have cut short."""
    frames, last_ms, end = 0, None, 0
    if not path.exists():
        return frames, last_ms, end
    size = path.stat().st_size
    with path.open("rb") as f:
        while end + _LEN.size <= size:
            f.seek(end)
            (n,) = _LEN.unpack(f.read(_LEN.size))
            if end + _LEN.size + n > size:
                break
            last_ms = frame_ms(f.read(HEADER_BYTES))
            frames, end = frames + 1, end + _LEN.size + n
    return frames, last_ms, end


def apply_retention(sessions_dir: Path, keep: str, now: float | None = None) -> list[Path]:
    """Deletes finished streams the `keep` answer no longer wants; returns what it removed. A stream is
    finished once it is re-scored and exported, so none is deleted before its MP4 exists."""
    if keep not in KEEP_CHOICES:
        raise ValueError(f"keep must be one of {KEEP_CHOICES}")
    now = time.time() if now is None else now
    removed = []
    for meta_path in sorted((sessions_dir / ".spool").glob("*.json")):
        meta = read_meta(meta_path)
        if meta.get("state") != "rescored" or "exported_at" not in meta:
            continue
        if keep == "compressed":  # only rowform.hub.keep deletes a spool, after it has checked its copy
            continue
        age = now - meta.get("rescored_at", now)
        if keep == "all" or (keep == "week" and age < WEEK_S):
            continue
        paths = Paths.from_meta(sessions_dir, meta_path)
        for p in (paths.spool, paths.meta):
            p.unlink(missing_ok=True)
            removed.append(p)
    return removed
