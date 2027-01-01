"""One row's `rowform-review/1`: every counted stroke with its verdicts, back curve, posture, PM5 numbers and
place in both kept videos, a fault score for each, and the row's 12 worst strokes.

Pure: it reads what `rowform.review.files` found and touches no disk. The fault score is the failed checks of
the ten (rules 1-10; the 3D hip hinge is shown, not counted, as it exists only where both cameras placed) plus
one for a rounded catch.
"""

from __future__ import annotations

import statistics

import numpy as np

from ..backwatch import ROUND_MARGIN_DEG, STEADY
from ..join.front import FRONT_RULES
from ..rules import RULES

FORMAT = "rowform-review/1"
WORST = 12
TEN = [key for _, key, _ in RULES + FRONT_RULES]
CATCH_MATCH_S = 0.35  # a live catch reading this near a stroke's catch is that stroke's

LIVE, MASK = "live3d", "mask"


def _at(d: dict | None, *path):
    for key in path:
        d = None if not isinstance(d, dict) else d.get(key)
    return d


def _mask_level(strokes: list[dict]) -> float | None:
    readings = [_at(s, "views", "side", "posture", "catch", "back") for s in strokes]
    readings = [r for r in readings if r is not None]
    return statistics.median(readings) if readings else None


def back_at_catch(stroke: dict, hub_t: float, live: list[dict], mask_level: float | None) -> dict:
    """The catch's back curve in degrees (positive rounded): the live 3D bend where the back watch trusted it,
    else the side re-score's mask curve. The mask has no trust rule of its own, so it is rounded when it reads
    ROUND_MARGIN_DEG rounder than the row's median catch."""
    near = min(live, key=lambda c: abs(c["t"] - hub_t), default=None)
    if near is not None and abs(near["t"] - hub_t) <= CATCH_MATCH_S and near.get("state") == STEADY \
            and near.get("deg") is not None:
        return {"source": LIVE, "deg": near["deg"], "rounded": bool(near.get("rounded")),
                "baseline": near.get("baseline"), "over": near.get("over")}
    deg = _at(stroke, "views", "side", "posture", "catch", "back")
    if deg is None:
        return {"source": None, "deg": None, "rounded": False, "baseline": None, "over": None}
    over = None if mask_level is None else round(deg - mask_level, 1)
    return {"source": MASK, "deg": deg, "rounded": over is not None and over >= ROUND_MARGIN_DEG,
            "baseline": mask_level, "over": over}


def span(ms: np.ndarray, start_epoch: float, end_epoch: float, shift_s: float = 0.0) -> dict | None:
    """Where a stroke lies in a video whose pictures are stamped `ms` (hub clock): seconds after its first
    picture and picture numbers. `shift_s` is how much later this camera stamps an instant. None where the
    video does not cover the stroke."""
    if not len(ms):
        return None
    a, b = (start_epoch + shift_s) * 1000.0, (end_epoch + shift_s) * 1000.0
    if a < ms[0] or b > ms[-1]:
        return None
    first, last = int(np.searchsorted(ms, a)), int(np.searchsorted(ms, b))
    return {"start_s": round((a - ms[0]) / 1000.0, 3), "end_s": round((b - ms[0]) / 1000.0, 3),
            "start_frame": first, "end_frame": last}


def _pm5(stroke: dict, extra: dict) -> dict | None:
    p = stroke.get("pm5")
    if p is None:
        return None
    more = extra.get((p.get("session"), p.get("stroke")), {})
    return {"session": p.get("session"), "stroke": p.get("stroke"), "split_s": more.get("split_s"),
            "rate_spm": more.get("rate_spm"), "drive_s": p.get("drive_time_s"),
            "recovery_s": p.get("recovery_time_s"), "drive_length_m": p.get("drive_length_m"),
            "peak_force_lbf": p.get("peak_force_lbf"), "avg_force_lbf": p.get("avg_force_lbf"),
            "force_flags": p.get("flags")}


def build(joined: dict, joined_name: str, live_catches: list[dict], pm5_extra: dict,
          stamps: dict[str, np.ndarray], back_file: str | None) -> dict:
    """`joined` is a saved `rowform-session/2`; `live_catches` the row's hub-back catch records; `pm5_extra`
    the bridge database's split and rate by (piece, stroke count); `stamps` each kept video's picture stamps
    in ms by view."""
    t0 = float(joined["t0"])
    offset = (_at(joined, "sync", "front45_offset") or {}).get("offset_s")
    mask_level = _mask_level(joined["strokes"])
    strokes = []
    for s in joined["strokes"]:
        side, front = s["views"]["side"], s["views"]["front45"]
        verdicts = {r["key"]: r["status"] for r in side["rules"] + front["rules"]}
        failed = [key for key in TEN if verdicts.get(key) == "fail"]
        hub_t = t0 + side["t_catch"]
        back = back_at_catch(s, hub_t, live_catches, mask_level)
        end = t0 + (side.get("t_next_catch") or side["t_finish"])
        posture = side.get("posture") or {}
        strokes.append({
            "number": s["number"], "hub_t": round(hub_t, 3),
            "checks": verdicts, "failed": failed,
            "back_at_catch": back,
            "catch": {k: _at(posture, "catch", k) for k in ("hinge", "neck")},
            "finish": {k: _at(posture, "finish", k) for k in ("hinge", "neck")},
            "pm5": _pm5(s, pm5_extra),
            "fault": len(failed) + (1 if back["rounded"] else 0),
            "video": {"side": span(stamps.get("side", np.empty(0)), hub_t, end),
                      "front45": None if offset is None else span(stamps.get("front45", np.empty(0)), hub_t, end, offset)},
        })
    ranked = sorted((s for s in strokes if s["fault"] > 0), key=lambda s: (-s["fault"], s["number"]))[:WORST]
    return {"format": FORMAT, "row": joined.get("row"), "recorded_at": joined["recorded_at"], "t0": t0,
            "joined": joined_name, "back_record": back_file, "counted_by": joined.get("counted_by"),
            "bridge_session": joined.get("bridge_session"), "fault_score": "failed checks of the ten + 1 for a rounded catch",
            "strokes": strokes, "worst": [s["number"] for s in ranked], "footage": None, "clips": {}}
