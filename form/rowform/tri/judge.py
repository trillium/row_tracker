"""Decides, for one stretch of a row, whether the side view's angles can be the 3D ones."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..kinematics import Kinematics
from ..rules import Thresholds
from ..track import PoseTrack
from .angles import RigMismatch, body_angles, drift_px, drift_warning, triangulate, with_3d
from .calibrate import Rig

MIN_COVERAGE = 0.5  # share of side frames an angle needs in 3D, each of knee, hip and elbow on its own, or its flat angle stays


@dataclass
class ThreeD:
    """`kinematics` is None where the stretch is judged flat; `notes` says why, and goes to the row's warnings."""

    kinematics: Kinematics | None
    info: dict
    notes: list[str] = field(default_factory=list)


CAMERA_NAMES = {"side": "side (right)", "front45": "front-left"}


def moved_warning(shifts: dict[str, dict] | None) -> str | None:
    moved = [v for v, s in (shifts or {}).items() if s.get("moved")]
    if not moved:
        return None
    names = " and ".join(CAMERA_NAMES.get(v, v) for v in moved)
    px = max(shifts[v]["shift_px"] for v in moved)
    return (f"The {names} camera's view has shifted by {px:g} px since the last calibration, so its 3D angles "
            "would be wrong. Hold the calibration board up again and press Calibrate on a camera page.")


def judge_3d(rig: Rig | None, k: Kinematics, side: PoseTrack, front: PoseTrack | None,
             offset_s: float | None, th: Thresholds, shifts: dict[str, dict] | None = None) -> ThreeD:
    """`shifts` is each view's `ViewShift.to_dict()` from the row's first picture against the calibration's."""
    if rig is None:
        return ThreeD(None, {"angles": "flat", "reason": "no calibration"})
    if front is None or offset_s is None:
        return ThreeD(None, {"angles": "flat", "reason": "front-left view not lined up"},
                      ["3D angles need the front-left view lined up with the side view: judged flat."])
    moved = moved_warning(shifts)
    if moved:
        return ThreeD(None, {"angles": "flat", "reason": "camera shifted", "recalibrate": True, "view_shift": shifts},
                      [moved + " Judged flat until then."])
    try:
        joints = triangulate(rig, side, front, offset_s)
    except cv2.error as exc:
        return ThreeD(None, {"angles": "flat", "reason": "triangulation failed"},
                      [f"The 3D angles could not be worked out ({exc.__class__.__name__}): judged flat."])
    except RigMismatch as exc:
        return ThreeD(None, {"angles": "flat", "reason": "rig does not fit the pictures"},
                      [f"The 3D rig does not fit this row ({exc}): judged flat. Calibrate again."])
    drift = drift_px(joints)
    info = {"angles": "flat", "rig_created": rig.created, "drift_px": None if not np.isfinite(drift) else round(drift, 2),
            "paired_frames": joints.paired_frames}
    if shifts:
        info["view_shift"] = shifts
    warning = drift_warning(drift, th)
    if warning:
        info["reason"] = "camera shifted"
        info["recalibrate"] = True
        return ThreeD(None, info, [warning + " Judged flat until then."])
    angles = body_angles(joints, k.side)
    coverage = {name: float(np.mean(np.isfinite(x))) for name, x in angles.items()}
    info["coverage"] = round(coverage["knee"], 2)
    info["coverage_by_angle"] = {name: round(c, 2) for name, c in coverage.items()}
    # Each angle stands on its own frames: an arm the front camera cannot see keeps its flat verdicts.
    seen = {name: x for name, x in angles.items() if coverage[name] >= MIN_COVERAGE}
    if not seen:
        info["reason"] = "too few frames seen by both views"
        return ThreeD(None, info, [f"Only {coverage['knee']:.0%} of frames had the {k.side} leg in both views: judged flat."])
    info["angles"] = "3d"
    notes = []
    if len(seen) < len(angles):
        flat = [n for n in angles if n not in seen]
        info["flat_angles"] = flat
        notes.append(f"Only the {', '.join(seen)} could be read in 3D; the {', '.join(flat)} stayed flat.")
    return ThreeD(with_3d(k, seen), info, notes)
