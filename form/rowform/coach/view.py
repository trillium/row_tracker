"""What the coach page shows of a reviewed row, from a `rowform-review/1` file: pure, it reads no disk."""

from __future__ import annotations

import statistics
from pathlib import Path

from ..join.front import FRONT_RULES
from ..rules import RULES

TITLES = {key: title for _, key, title in RULES + FRONT_RULES}
ROUNDED = "Rounded back at the catch"
VIEWS = ("side", "front45")
PM5_FIELDS = ("split_s", "rate_spm", "drive_s", "recovery_s", "drive_length_m", "peak_force_lbf", "avg_force_lbf")
STAMP = "20261228T101500"  # the shape of a row's stamp, for the route's pattern


def median_pm5(strokes: list[dict]) -> dict:
    """The row's median of each PM5 number over the strokes that have it; None where none does."""
    out = {}
    for field in PM5_FIELDS:
        values = [s["pm5"][field] for s in strokes if s.get("pm5") and s["pm5"].get(field) is not None]
        out[field] = round(statistics.median(values), 2) if values else None
    return out


def failed_names(stroke: dict) -> list[str]:
    names = [TITLES.get(key, key) for key in stroke["failed"]]
    if stroke["back_at_catch"]["rounded"]:
        names.append(ROUNDED)
    return names


def footage_of(review: dict, number: int) -> dict:
    """How the page shows stroke `number`: `video` (each view's clip) or `skeleton` (its points file) or `none`."""
    made = review.get("clips", {}).get(str(number))
    if not made:
        return {"kind": "none"}
    if isinstance(made, str):
        return {"kind": "skeleton"}
    return {"kind": "video", "views": [v for v in VIEWS if v in made]}


def row_list_item(review: dict, stamp: str) -> dict:
    return {"row": stamp, "t0": review["t0"], "recorded_at": review["recorded_at"], "strokes": len(review["strokes"]),
            "faulty": sum(1 for s in review["strokes"] if s["fault"]), "worst": len(review["worst"])}


def row_detail(review: dict, stamp: str, notes: list[dict]) -> dict:
    by_number = {s["number"]: s for s in review["strokes"]}
    median = median_pm5(review["strokes"])
    worst = []
    for rank, number in enumerate(review["worst"], 1):
        s = by_number[number]
        worst.append({
            "rank": rank, "number": number, "fault": s["fault"], "failed": failed_names(s),
            "checks": [{"title": TITLES.get(k, k), "status": v} for k, v in s["checks"].items() if k in TITLES],
            "back_at_catch": s["back_at_catch"], "catch": s["catch"], "finish": s["finish"],
            "pm5": s["pm5"], "footage": footage_of(review, number),
            "notes": [{"at": n["at"], "text": n["text"]} for n in notes if n["row"] == stamp and n["stroke"] == number],
        })
    return {**row_list_item(review, stamp), "median": median, "footage": review.get("footage"), "worst_strokes": worst}


def clip_path(sessions_dir: Path, review: dict, number: int, view: str) -> Path | None:
    """The clip file of a worst stroke's view, only if the review names it and it lies in the review folder."""
    made = review.get("clips", {}).get(str(number))
    if not isinstance(made, dict) or view not in made or number not in review["worst"]:
        return None
    return _inside(sessions_dir, made[view])


def skeleton_path(sessions_dir: Path, review: dict, number: int) -> Path | None:
    made = review.get("clips", {}).get(str(number))
    if not isinstance(made, str) or number not in review["worst"]:
        return None
    return _inside(sessions_dir, made)


def _inside(sessions_dir: Path, relative: str) -> Path | None:
    from ..review.clips import review_dir

    base = review_dir(sessions_dir).resolve()
    path = (Path(sessions_dir) / relative).resolve()
    return path if path.is_file() and base in path.parents else None
