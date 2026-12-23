"""What a pose track is held against: the PM5's own measure of each stroke, and the other camera.

Both are the checks ROT-74 used to rank the models, so a teacher track and the live track are judged by the same
numbers: how far the track's stroke length is from the PM5's (a median, cm), how much its drive time wanders from the
PM5's (the standard deviation of the difference, s), and how well the two cameras' pictures of the rower fit one body
under the body self-calibration (the median sighting's miss, px).
"""

from __future__ import annotations

import numpy as np

from ..join.match import match_strokes
from ..join.pm5 import PM5Stroke, hub_times
from ..join.session import camera_strokes
from ..kinematics import compute
from ..rules import score
from ..strokes import segment
from ..track import PoseTrack
from ..tri.calibrate import CalibrationError, place


def stroke_check(track: PoseTrack, pm5: list[PM5Stroke]) -> dict:
    """One camera's strokes against the PM5's. The gaps are None where fewer strokes pair than the match needs."""
    out: dict = {"pm5_strokes": len(pm5), "camera_strokes": 0, "matched": 0, "length_gap_cm": None,
                 "drive_spread_s": None}
    try:
        k = compute(track)
    except ValueError:
        return out
    if not np.isfinite(k.cm_per_px):
        return out
    strokes = segment(k.handle_cm)
    out["camera_strokes"] = len(strokes)
    match = match_strokes(camera_strokes(k, strokes, float(track.meta.get("t0", 0.0))), hub_times(pm5))
    if match is None:
        return out
    results = score(k, [strokes[i] for i, _ in match.pairs])
    length, drive = [], []
    for res, (_, j) in zip(results, match.pairs):
        detail = dict(pm5[j].detail)
        if detail.get("drive_length_m") is not None:
            length.append(abs(res.length_cm - detail["drive_length_m"] * 100.0))
        if detail.get("drive_time_s") is not None:
            drive.append(res.drive_s - detail["drive_time_s"])
    out["matched"] = len(match.pairs)
    if length:
        out["length_gap_cm"] = round(float(np.median(length)), 2)
    if len(drive) > 1:
        out["drive_spread_s"] = round(float(np.std(drive)), 3)
    return out


def fit_check(side: PoseTrack, front: PoseTrack) -> dict:
    """How well the two cameras' pictures of the body fit one body: `place`'s median miss in px, or why not."""
    try:
        rig = place(side, front)
    except CalibrationError as exc:
        return {"miss_px": None, "moments": 0, "why_not": str(exc)}
    return {"miss_px": round(rig.miss_px, 1), "moments": rig.moments,
            "side_deg": round(rig.facing_deg("side"), 1), "front45_deg": round(rig.facing_deg("front45"), 1)}


def check_row(side: PoseTrack, front: PoseTrack | None, pm5: list[PM5Stroke]) -> dict:
    """The row's numbers for one reading of it: each camera against the PM5, and the two against each other."""
    out = {"side": stroke_check(side, pm5), "front45": None, "fit": None}
    if front is not None:
        out["front45"] = stroke_check(front, pm5)
        out["fit"] = fit_check(side, front)
    return out
