"""What a pose track is held against: the PM5's own measure of each stroke, and the other camera.

A camera's stroke length is off from the PM5's by about the same share all row long (its ruler is the rower's torso),
and its drive time by about the same time, whichever model reads the pictures. Neither says how good the joints are,
so both are taken out first and what is left is how closely the track follows the PM5 from stroke to stroke: the
median gap in length after the row's own median ratio is divided out (cm; the ratio is kept beside it), and the median
distance of the drive time's difference from its own median (s). The third number is how well the two cameras'
pictures of the rower fit one body under the body self-calibration (the median sighting's miss, px).
"""

from __future__ import annotations

import numpy as np

from ..join.match import match_strokes
from ..join.pm5 import PM5Stroke, hub_times
from ..join.session import camera_strokes
from ..kinematics import compute
from ..strokes import segment
from ..track import PoseTrack
from ..tri.calibrate import CalibrationError, place


def stroke_check(track: PoseTrack, pm5: list[PM5Stroke], arm: str | None = None) -> dict:
    """One camera's strokes against the PM5's, read off the hand of `arm`, or of the side the track is surest of. The
    gaps are None where fewer strokes pair than the match needs."""
    out: dict = {"arm": arm, "pm5_strokes": len(pm5), "camera_strokes": 0, "matched": 0, "length_ratio": None,
                 "length_gap_cm": None, "drive_spread_s": None}
    try:
        k = compute(track, arm)
    except ValueError:
        return out
    out["arm"] = k.side
    if not np.isfinite(k.cm_per_px):
        return out
    strokes = segment(k.handle_cm)
    out["camera_strokes"] = len(strokes)
    match = match_strokes(camera_strokes(k, strokes, float(track.meta.get("t0", 0.0))), hub_times(pm5))
    if match is None:
        return out
    length, drive = [], []
    for i, j in match.pairs:
        stroke, detail = strokes[i], dict(pm5[j].detail)
        if detail.get("drive_length_m"):
            length.append((k.handle_cm[stroke.finish] - k.handle_cm[stroke.catch], detail["drive_length_m"] * 100.0))
        if detail.get("drive_time_s"):
            drive.append(k.t[stroke.finish] - k.t[stroke.catch] - detail["drive_time_s"])
    out["matched"] = len(match.pairs)
    if length:
        camera, machine = np.array(length).T
        ratio = np.median(camera / machine)
        out["length_ratio"] = round(float(ratio), 3)
        out["length_gap_cm"] = round(float(np.median(np.abs(camera / ratio - machine))), 2)
    if len(drive) > 1:
        out["drive_spread_s"] = round(float(np.median(np.abs(drive - np.median(drive)))), 3)
    return out


def fit_check(side: PoseTrack, front: PoseTrack) -> dict:
    """How well the two cameras' pictures of the body fit one body: `place`'s median miss in px, or why not."""
    try:
        rig = place(side, front)
    except CalibrationError as exc:
        return {"miss_px": None, "moments": 0, "why_not": str(exc)}
    return {"miss_px": round(rig.miss_px, 1), "moments": rig.moments,
            "side_deg": round(rig.facing_deg("side"), 1), "front45_deg": round(rig.facing_deg("front45"), 1)}


def check_row(side: PoseTrack, front: PoseTrack | None, pm5: list[PM5Stroke],
              arms: dict[str, str] | None = None) -> dict:
    """The row's numbers for one reading of it: each camera against the PM5, and the two against each other. `arms`
    names each camera's arm, so that several readings of one row can be compared: from the front left two models can
    each be surer of another arm, and the two arms do not read the same length."""
    arms = arms or {}
    out = {"side": stroke_check(side, pm5, arms.get("side")), "front45": None, "fit": None}
    if front is not None:
        out["front45"] = stroke_check(front, pm5, arms.get("front45"))
        out["fit"] = fit_check(side, front)
    return out
