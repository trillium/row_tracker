"""A re-read row's training labels: per camera a COCO keypoint file in Halpe26 order, and the row's summary.

Everything written is under `sessions/`, which is git-ignored and stays on the computer: the labels are
`sessions/labels/<row>-hub-labels-<view>.json`, the summary `sessions/<row>-hub-labels.json`. No picture is
written: each image entry names its kept video, the picture's number in it and its time on the hub's clock, and
`file_name` is where a trainer that extracts the picture should put it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..rtmpose import HALPE26
from ..track import JOINT_NAMES, PoseTrack, read_csv
from ..tri.calibrate import VIEWS, CalibrationError, Rig, place
from ..tri.judge import BLOCK_S
from .checked import Checked, check_view

FORMAT = "rowform-labels/1"
LABELS_DIR = "labels"
KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "head", "neck", "hip", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel")

# Rows whose pictures cut off the rower's feet: a model's knees and ankles there are guesses that both cameras can
# agree on well enough to pass, so none of them, nor anything below, is counted as checked.
FEET_CUT_OFF_ROWS = ("20261222T201936", "20261222T203505")
BELOW_THE_CUT = tuple(f"{side}_{joint}" for side in ("left", "right")
                      for joint in ("knee", "ankle", "heel", "foot_index"))


def summary_path(sessions_dir: Path, row: str) -> Path:
    return Path(sessions_dir) / f"{row}-hub-labels.json"


def labels_path(sessions_dir: Path, row: str, view: str) -> Path:
    return Path(sessions_dir) / LABELS_DIR / f"{row}-hub-labels-{view}.json"


def place_stretches(side: PoseTrack, front: PoseTrack) -> tuple[list[tuple[float, Rig | None]], str]:
    """The cameras placed afresh from every BLOCK_S of the row, as the joined session places them: (the side
    track's time each stretch starts at, its rig or None) in order, and why the last failure failed."""
    starts = np.arange(side.t[0], side.t[-1], BLOCK_S)
    if len(starts) > 1 and side.t[-1] - starts[-1] < BLOCK_S / 2:
        starts = starts[:-1]  # a short last stretch joins the one before
    at = [*np.searchsorted(side.t, starts), len(side)]
    out: list[tuple[float, Rig | None]] = []
    near, why = None, ""
    for start, a, b in zip(starts, at, at[1:]):
        try:
            near = place(side.slice(int(a), int(b)), front, near)
            out.append((float(start), near))
        except CalibrationError as exc:
            why = str(exc)
            out.append((float(start), None))
    return out, why


def _stretches(track: PoseTrack, t0: float, placed: list[tuple[float, Rig | None]]) -> list[tuple[slice, Rig | None]]:
    """`placed`'s stretches, whose starts are on the side track's clock (from `t0`), as runs of `track`'s pictures."""
    own = float(track.meta.get("t0", 0.0)) + track.t
    cuts = [0, *(int(np.searchsorted(own, t0 + start)) for start, _ in placed[1:]), len(track)]
    return [(slice(a, b), rig) for (_, rig), a, b in zip(placed, cuts, cuts[1:])]


def _pictures(track: PoseTrack, stamps_file: Path) -> list[tuple[int, float]]:
    """(number in the kept video, hub ms) of each picture the track read."""
    stamps = np.array([float(x) for x in stamps_file.read_text().split()])
    order = np.argsort(stamps, kind="stable")
    ordered = stamps[order]
    when = (float(track.meta["t0"]) + track.t) * 1000.0
    right = np.searchsorted(ordered, when).clip(1, len(ordered) - 1)
    nearest = np.where(when - ordered[right - 1] <= ordered[right] - when, right - 1, right)
    if np.any(np.abs(ordered[nearest] - when) > 1.0):
        raise ValueError(f"the track holds pictures {stamps_file.name} has no stamp for")
    return [(int(order[i]), float(ordered[i])) for i in nearest]


def coco(video: str, track: PoseTrack, pictures: list[tuple[int, float]], checked: Checked) -> dict:
    """COCO keypoints for the pictures with at least one kept joint. v is 2 for a kept joint and 0, not labelled,
    for every other. The box is the whole body as the teacher track saw it, so a crop from it is not cut down to
    the joints that passed."""
    name = video.removesuffix(".mp4")
    where = [HALPE26[j] for j in JOINT_NAMES]
    size = np.array([track.width, track.height])
    images, annotations = [], []
    for i in np.flatnonzero(checked.kept.any(1)):
        number, ms = pictures[i]
        points = np.zeros((len(KEYPOINTS), 3))
        kept = checked.kept[i]
        points[np.array(where)[kept]] = np.c_[checked.xy[i, kept].round(2), np.full(kept.sum(), 2)]
        body = np.vstack([track.xy[i, checked.seen[i]], checked.xy[i, kept]])
        low, high = np.clip(body.min(0), 0, size), np.clip(body.max(0), 0, size)
        ident = len(images) + 1
        images.append({"id": ident, "file_name": f"{name}/{number:06d}.jpg", "width": track.width,
                       "height": track.height, "video": video, "picture": number, "hub_ms": ms})
        annotations.append({"id": ident, "image_id": ident, "category_id": 1, "iscrowd": 0,
                            "keypoints": points.reshape(-1).tolist(), "num_keypoints": int(kept.sum()),
                            "bbox": [round(float(v), 2) for v in (*low, *(high - low))],
                            "area": round(float(np.prod(high - low)), 2)})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person", "keypoints": list(KEYPOINTS), "skeleton": []}]}


def _count(checked: Checked) -> dict:
    return {"pictures": len(checked.seen), "pictures_labelled": int(checked.kept.any(1).sum()),
            "joints": int(checked.seen.sum()), "joints_passed": int(checked.kept.sum()),
            "left_out": checked.why,
            "passed_by_joint": {name: int(n) for name, n in zip(JOINT_NAMES, checked.kept.sum(0))}}


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(body, indent=1) + "\n")
    os.replace(part, path)


def label_row(sessions_dir: Path, teacher_record: Path) -> Path:
    """Labels and summary for the row whose re-read record this is. A summary made from this record is left
    alone; a row with no front-left camera, or whose cameras could never be placed, is recorded with no labels."""
    sessions_dir = Path(sessions_dir)
    teacher = json.loads(Path(teacher_record).read_text())
    row = teacher["row"]
    out = summary_path(sessions_dir, row)
    if out.exists() and json.loads(out.read_text()).get("teacher_made_at") == teacher["made_at"]:
        return out
    body = {"format": FORMAT, "row": row, "teacher_made_at": teacher["made_at"],
            "feet_cut_off": row in FEET_CUT_OFF_ROWS, "cameras": {}, "why_not": None}
    for view in VIEWS:
        labels_path(sessions_dir, row, view).unlink(missing_ok=True)
    if set(teacher["tracks"]) != set(VIEWS):
        body["why_not"] = "only one camera filmed this row"
        _write(out, body)
        return out
    tracks = {v: read_csv(sessions_dir / teacher["tracks"][v]) for v in VIEWS}
    placed, why = place_stretches(tracks["side"], tracks["front45"])
    if not any(rig for _, rig in placed):
        body["why_not"] = f"the cameras could not be placed: {why}"
    t0 = float(tracks["side"].meta["t0"])
    for view, other in (VIEWS, VIEWS[::-1]):
        track = tracks[view]
        checked = check_view(view, track, tracks[other], _stretches(track, t0, placed),
                             BELOW_THE_CUT if body["feet_cut_off"] else ())
        body["cameras"][view] = _count(checked)
        if checked.kept.any():
            name = teacher["tracks"][view].removesuffix(".teacher.pose.csv")
            stamps = sessions_dir / "video" / f"{name}.timestamps.txt"
            _write(labels_path(sessions_dir, row, view),
                   coco(f"{name}.mp4", track, _pictures(track, stamps), checked))
    _write(out, body)
    return out
