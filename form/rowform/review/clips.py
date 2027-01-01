"""The 3-second clips of a review's worst strokes, cut from the kept videos, and the skeleton files that stand in
for them. Both run at the lowest priority and stop for a row being filmed (rowform.hub.keep.Quiet)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import av
import cv2
import numpy as np

from ..clip.footage import ClipError, Footage
from ..hub.body3d import paired_joints, rower_axes
from ..hub.export import TIME_BASE
from ..hub.keep import Quiet
from ..spine import SPINE_NAMES
from ..track import JOINT_NAMES, read_csv
from ..tri.calibrate import RIG_FILE, Rig
from ..tri.sideview import fit_pairs

CLIP_S = 3.0
LEAD_S = 0.25  # before the catch, so the clip shows the recovery's end
HEIGHT = 720
CRF = "23"
FPS = 30
SKELETON_FORMAT = "rowform-skeleton/1"
REVIEW_DIR = Path("clips") / "review"


def review_dir(sessions_dir: Path) -> Path:
    return Path(sessions_dir) / REVIEW_DIR


def _size(width: int, height: int) -> tuple[int, int]:
    return (round(width * HEIGHT / height / 2) * 2, HEIGHT)


def cut(film: Footage, start_s: float, out: Path, quiet) -> int:
    """A H.264 720p clip of CLIP_S seconds from `start_s` (seconds after the video's first picture), each picture
    shown when its stamp says. Whole or not at all; gives the pictures written."""
    numbers = film.between(max(0.0, start_s), max(0.0, start_s) + CLIP_S)
    if not len(numbers):
        raise ClipError(f"{film.path.name} has no pictures from {start_s:.1f} s")
    width, height = _size(film.width, film.height)
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(part), "w", format="mp4", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=FPS, options={"crf": CRF, "preset": "medium"})
    ctx = stream.codec_context
    ctx.width, ctx.height, ctx.pix_fmt, ctx.thread_count, ctx.time_base = width, height, "yuv420p", 2, TIME_BASE
    last, written = -1, 0
    try:
        for n, image in film.pictures(numbers):
            if written % 15 == 0:
                quiet()
            frame = av.VideoFrame.from_ndarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA),
                                               format="bgr24")
            # An MP4's times only go forward, and a stamp can step back (rowform.hub.export).
            last = max(round((film.seconds[n] - film.seconds[numbers[0]]) * 1000 * 90), last + 1)
            frame.pts, frame.time_base = last, TIME_BASE
            container.mux(stream.encode(frame))
            written += 1
        container.mux(stream.encode())
        container.close()
        os.replace(part, out)
    except BaseException:
        try:
            container.close()
        finally:
            part.unlink(missing_ok=True)
        raise
    return written


def cut_all(sessions_dir: Path, review: dict, videos: dict[str, Path], stamp: str,
            quiet: Quiet) -> dict[str, dict[str, str]]:
    """Each worst stroke's clip from each view's kept video; a clip already there is kept. Gives
    {stroke number: {view: path under the sessions folder}}."""
    made: dict[str, dict[str, str]] = {}
    films = {view: Footage(path) for view, path in videos.items()}
    by_number = {s["number"]: s for s in review["strokes"]}
    for number in review["worst"]:
        for view, film in films.items():
            where = by_number[number]["video"].get(view)
            if where is None:
                continue
            out = review_dir(sessions_dir) / f"{stamp}-s{number:03d}-{view}.mp4"
            if not out.exists():
                cut(film, where["start_s"] - LEAD_S, out, quiet)
            made.setdefault(str(number), {})[view] = str(out.relative_to(sessions_dir))
    return made


def _grid(start_epoch: float) -> np.ndarray:
    return start_epoch + np.arange(round(CLIP_S * FPS)) / FPS


def _frames_at(track, t0: float, grid: np.ndarray) -> list:
    """The track's joints (x, y) at the grid's times, the nearest picture's, null where it lies over half a
    picture away or the joint was not seen."""
    times = t0 + track.t
    idx = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
    idx = np.where(np.abs(times[idx - 1] - grid) <= np.abs(times[idx] - grid), idx - 1, idx)
    gap = np.median(np.diff(times)) if len(times) > 1 else 1.0
    out = []
    for g, i in zip(grid, idx):
        if abs(times[i] - g) > gap:
            out.append(None)
            continue
        out.append([[round(float(x), 1), round(float(y), 1)] if np.isfinite(x) and np.isfinite(y) else None
                    for x, y in track.xy[i]])
    return out


def _track(sessions_dir: Path, names: str):
    """A view's track (the joined session names it, one per stretch, ' + ' between) as one, with its t0."""
    paths = [Path(sessions_dir) / n.strip() for n in names.split("+")]
    tracks = [read_csv(p) for p in paths if p.exists()]
    if not tracks:
        return None
    t0 = float(tracks[0].meta["t0"])
    if len(tracks) > 1:
        raise ClipError("a row filmed in several stretches has no skeleton file: its tracks have separate clocks")
    return tracks[0], t0


def skeleton(sessions_dir: Path, review: dict, joined: dict, reads: list[dict]) -> dict[str, str]:
    """Each worst stroke's body at 30 a second over the clip's 3 seconds, as `<stamp>-sNNN-skeleton.json`:
    both views' 2D points, the live spine's points and, where the row's rig is saved, the 3D body (metres in
    the rower's axes f, l, u). Gives {stroke number: path under the sessions folder}."""
    views = joined["views"]
    side = _track(sessions_dir, views["side"]["track"])
    front = _track(sessions_dir, views["front45"]["track"]) if views.get("front45") else None
    rig = Rig.load(Path(sessions_dir) / RIG_FILE)
    lag = (joined["sync"].get("front45_offset") or {}).get("offset_s")
    stamp = Path(review["joined"]).name[:15]
    made = {}
    by_number = {s["number"]: s for s in review["strokes"]}
    for number in review["worst"]:
        start = by_number[number]["hub_t"] - LEAD_S
        grid = _grid(start)
        body = {"format": SKELETON_FORMAT, "row": review["row"], "stroke": number, "fps": FPS,
                "start_hub_t": round(start, 3), "joints": JOINT_NAMES, "spine_points": SPINE_NAMES,
                "side_2d": None if side is None else _frames_at(side[0], side[1], grid),
                "front45_2d": None if front is None or lag is None else _frames_at(front[0], front[1], grid + lag),
                "spine": _spine(reads, grid), "body3d": None}
        if side is not None and front is not None and rig is not None and lag is not None:
            body["body3d"] = _body3d(rig, side, front, lag, grid)
        out = review_dir(sessions_dir) / f"{stamp}-s{number:03d}-skeleton.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        part.write_text(json.dumps(body, separators=(",", ":")) + "\n")
        os.replace(part, out)
        made[str(number)] = str(out.relative_to(sessions_dir))
    return made


def _spine(reads: list[dict], grid: np.ndarray) -> list:
    """The live back reading nearest each grid time (within its 10 a second pace), its nine spine points in the
    side camera's frame, null where there is none."""
    have = [r for r in reads if all(n in r["pts"] for n in SPINE_NAMES)]
    times = np.array([r["t"] for r in have])
    out = []
    for g in grid:
        k = int(np.argmin(np.abs(times - g))) if len(times) else None
        out.append(None if k is None or abs(times[k] - g) > 0.1 else [have[k]["pts"][n] for n in SPINE_NAMES])
    return out


def _body3d(rig: Rig, side, front, lag: float, grid: np.ndarray) -> dict:
    track, t0 = side
    times = t0 + track.t
    a, b = int(np.searchsorted(times, grid[0])), int(np.searchsorted(times, grid[-1]))
    part = track.slice(max(0, a - 1), b + 1)
    placed = paired_joints(fit_pairs(rig, part, front[0], lag))
    ptimes = t0 + part.t
    axes = rower_axes(rig)
    frames = []
    for g in grid:
        i = int(np.argmin(np.abs(ptimes - g)))
        frames.append(None if abs(ptimes[i] - g) > 0.05 else
                      {n: [round(float(v), 3) for v in p[i]] for n, p in placed.items() if np.isfinite(p[i]).all()})
    return {"axes": "f along the rail toward the feet, l to the rower's left, u up, metres",
            "side_camera_to_rower": [[round(float(v), 5) for v in r] for r in axes], "frames": frames}
