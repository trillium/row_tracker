"""Makes a row's review: the ranking file first (so it exists within seconds of the row's kept videos), then the
worst strokes' clips or skeleton files. Runs in its own process at the lowest priority, started by the hub after
a row's join and keep, or by `row form review ROW`."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ..hub.export import video_dir
from ..hub.keep import Quiet
from ..hub.spool import read_meta
from . import clips, files
from .build import build

log = logging.getLogger("rowform.review")

FOOTAGE = ("video", "skeleton", "none")
SINCE_FILE = ".review-since"


@dataclass
class Made:
    path: Path
    strokes: int
    worst: list[int]
    clips: int
    skeletons: int

    def lines(self) -> list[str]:
        return [f"{self.path.name}: {self.strokes} strokes, worst {self.worst}",
                f"{self.clips} clips, {self.skeletons} skeleton files in {clips.REVIEW_DIR}"]


def _write(path: Path, data: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(part, path)


def make(sessions_dir: Path, row: str, footage: str = "video", db: Path | None = None,
         quiet=None) -> Made:
    if footage not in FOOTAGE:
        raise files.ReviewError(f"footage must be one of {', '.join(FOOTAGE)}")
    sessions_dir = Path(sessions_dir)
    joined_path = files.find_joined(sessions_dir, row)
    joined = json.loads(joined_path.read_text())
    stamp = joined_path.name[:15]
    live, back_name = files.back_catches(sessions_dir, stamp)
    videos = {view: v for view in ("side", "front45") if (v := files.kept_video(sessions_dir, view, stamp))}
    review = build(joined, joined_path.name, live, files.pm5_extra(db or files.BRIDGE_DB, joined),
                   {view: files.stamps_of(v) for view, v in videos.items()}, back_name)
    out = files.review_path(joined_path)
    review["footage"] = footage
    _write(out, review)
    quiet = quiet or Quiet(sessions_dir, "the review's clips")
    made_clips, made_skeletons = {}, {}
    if footage == "video" and videos:
        made_clips = clips.cut_all(sessions_dir, review, videos, stamp, quiet)
    elif footage == "skeleton":
        quiet()
        reads = files.back_reads(sessions_dir, stamp, [(s["hub_t"] - clips.LEAD_S, s["hub_t"] - clips.LEAD_S + clips.CLIP_S)
                                                       for s in review["strokes"] if s["number"] in review["worst"]])
        made_skeletons = clips.skeleton(sessions_dir, review, joined, reads)
    review["clips"] = made_clips or made_skeletons
    _write(out, review)
    return Made(out, len(review["strokes"]), review["worst"], sum(len(v) for v in made_clips.values()),
                len(made_skeletons))


def start_review(sessions_dir: Path, row: str, footage: str) -> subprocess.Popen:
    """The review in its own process in macOS's background band and at nice 20, as the keep job runs."""
    background = ["taskpolicy", "-b"] if shutil.which("taskpolicy") else []
    cmd = [*background, "nice", "-n", "20", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir),
           "review", row, "--footage", footage]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def review_since(sessions_dir: Path) -> float:
    """When the hub first ran with reviews: rows joined before it are reviewed by hand only. Written once."""
    path = Path(sessions_dir) / SINCE_FILE
    if not path.exists():
        path.write_text(f"{time.time():.0f}\n")
    return float(path.read_text())


def due(sessions_dir: Path, since: float, keeping: bool) -> list[str]:
    """The joined rows, oldest first, that have no review yet, were joined after `since` and whose streams are
    all kept (where the hub keeps video). Returns their stamps."""
    sessions_dir = Path(sessions_dir)
    spooled = [p for p in (sessions_dir / ".spool").glob("*.json")]
    out = []
    for joined in sorted(sessions_dir.glob(f"*{files.JOINED}")):
        if files.review_path(joined).exists() or joined.stat().st_mtime < since:
            continue
        if keeping and any(files.nearest([p], joined.name[:15]) is not None for p in spooled):
            continue
        out.append(joined.name[:15])
    return out
