"""Starter checks for the second camera, usually about 45 degrees front-left of the rower.

Three checks, numbered 8-10 after the side view's seven. Each stroke's drive
(catch to finish) comes from the side view, whose catch and finish are the
reference moments; this view is read on its own frames, with its capture offset
taken off and only those with a side frame within the pairing tolerance, so both
views describe the same instants.

  8  Left-right timing  the left and right knees reach half their drive range
                        together, and the left and right hands half their travel.
  9  Knees in line      the knees stay as far apart as the feet.
  10 Level hands        the two wrists stay at one height difference.

A 45 degree view foreshortens everything, and the near half of the body unlike the
far one. A knee's timing holds all the same, and the knees' spread over the feet's from
anywhere but nearly square to the rower, where it is not judged. The
hands do not compare in the picture, so they are read as places along the machine
and above it (rowform.tri.oneview), which takes knowing where the cameras stand:
without that, 8 and 10 are not judged. The arms are timed by the hands, not the
elbows: from here a flaring elbow cannot be told from one that bends sooner, and a
rower whose arms move as one read 0.03-0.07 s apart by them.

The numbers are starting points, like the side rules'.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..kinematics import SMOOTH_SECONDS, TORSO_CM, _angle, _fill_gaps, smooth
from ..rules import Check, RuleResult, Thresholds
from ..track import PoseTrack
from ..tri.calibrate import Rig
from ..tri.oneview import VIEW, on_its_plane
from .offsets import absolute_times

FRONT_RULES = [
    (8, "lr_timing", "Left-right timing"),
    (9, "knees_in_line", "Knees in line"),
    (10, "hands_level", "Level hands"),
]
FRONT_KEYS = [key for _, key, _ in FRONT_RULES]
# From nearer to square than this the knees and the feet hardly look apart, and much of the gap comes of one leg being
# nearer the camera: a rower whose knees stand 1.2 times as far apart as the feet reads up to 1.6 at 30 degrees.
KNEES_FROM_DEG = 40.0


@dataclass
class FrontStroke:
    paired_frames: int  # frames of this view used in the drive
    rules: list[RuleResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.status != "fail" for r in self.rules)

    def rule(self, key: str) -> RuleResult:
        return next(r for r in self.rules if r.key == key)


def _result(number: int, checks: list[Check], note: str = "") -> RuleResult:
    _, key, title = FRONT_RULES[number - 8]
    unseen = [c.name for c in checks if c.unseen]
    if unseen:
        for c in checks:
            if c.unseen:
                c.value = None
        return RuleResult(number, key, title, "skip", checks, "not visible: " + ", ".join(unseen))
    return RuleResult(number, key, title, "pass" if all(c.ok for c in checks) else "fail", checks, note)


def skipped(note: str) -> FrontStroke:
    """What a stroke gets when this view is missing or could not be lined up: three `-`."""
    return FrontStroke(0, [RuleResult(n, key, title, "skip", [], note) for n, key, title in FRONT_RULES])


@dataclass
class FrontSignals:
    t: np.ndarray  # frame times on the hub's clock, with the capture offset taken off
    knee: dict[str, np.ndarray]
    hand_back: dict[str, np.ndarray]  # metres toward the finish; NaN where the cameras are not placed
    knee_spread: np.ndarray  # |left knee - right knee| across the image, over the foot spread
    foot_spread: np.ndarray  # in torso lengths
    hand_gap: np.ndarray  # left wrist height minus right, in torso lengths; NaN where the cameras are not placed
    paired: np.ndarray  # True where a side frame is within the pairing tolerance
    placed: bool  # whether it is known where the cameras stood


def _in_force(t: np.ndarray, rigs: Sequence[tuple[float, Rig]]) -> np.ndarray:
    """Per frame, which rig it is read with: the last one to begin by then."""
    return np.maximum(np.searchsorted([since for since, _ in rigs], t, side="right") - 1, 0)


def _hands(track: PoseTrack, t: np.ndarray, rigs: Sequence[tuple[float, Rig]]) -> dict[str, np.ndarray]:
    """Each hand's (N, 2) metres forward and up."""
    which = _in_force(t, rigs)
    out = {}
    for half in ("left", "right"):
        at = np.full((len(t), 2), np.nan)
        for i, (_, rig) in enumerate(rigs):
            at[which == i] = on_its_plane(rig, track, f"{half}_wrist")[which == i]
        out[half] = np.stack([_fill_gaps(at[:, 0], t), _fill_gaps(at[:, 1], t)], axis=1)
    return out


def signals(track: PoseTrack, offset_s: float, paired: np.ndarray,
            rigs: Sequence[tuple[float, Rig]] = ()) -> FrontSignals:
    """`rigs` says where the cameras stood: each from its time on the hub's clock until the next one's."""
    t = absolute_times(track) - offset_s
    rigs = [(since, rig) for since, rig in rigs if tuple(rig.size[VIEW]) == (track.width, track.height)]
    dt = np.diff(t)
    fps = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else 30.0
    window = max(1, int(round(SMOOTH_SECONDS * fps)) | 1)

    def pt(name: str) -> np.ndarray:
        p = track.joint(name)
        return np.stack([_fill_gaps(p[:, 0], t), _fill_gaps(p[:, 1], t)], axis=1)

    j = {n: pt(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
                            "left_ankle", "right_ankle")}
    hands = _hands(track, t, rigs)
    with np.errstate(invalid="ignore"):
        torso = np.linalg.norm((j["left_shoulder"] + j["right_shoulder"]) / 2 - (j["left_hip"] + j["right_hip"]) / 2,
                               axis=1)
        torso = np.nanmedian(torso) if np.any(np.isfinite(torso)) else float("nan")
        knee_sep = np.abs(j["left_knee"][:, 0] - j["right_knee"][:, 0])
        foot_sep = np.abs(j["left_ankle"][:, 0] - j["right_ankle"][:, 0])
        ratio = np.where(foot_sep > 0, knee_sep / foot_sep, np.nan)
    if rigs:
        across = np.abs([np.sin(np.radians(rig.facing_deg(VIEW))) for _, rig in rigs]) >= np.sin(np.radians(KNEES_FROM_DEG))
        ratio = np.where(across[_in_force(t, rigs)], ratio, np.nan)
    return FrontSignals(
        t=t,
        knee={s: smooth(_angle(j[f"{s}_hip"], j[f"{s}_knee"], j[f"{s}_ankle"]), window) for s in ("left", "right")},
        hand_back={s: smooth(-hands[s][:, 0], window) for s in ("left", "right")},
        knee_spread=smooth(ratio, window),
        foot_spread=smooth(foot_sep / torso, window),
        hand_gap=smooth((hands["left"][:, 1] - hands["right"][:, 1]) / (TORSO_CM / 100), window),
        paired=np.asarray(paired, dtype=bool),
        placed=bool(rigs),
    )


def _half_time(t: np.ndarray, x: np.ndarray, min_range: float) -> float:
    """When x first crosses half way between its start and its highest, or NaN if it rises less than min_range."""
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return float("nan")
    t, x = t[ok], x[ok]
    end = int(np.argmax(x))
    if x[end] - x[0] < min_range:
        return float("nan")
    mid = (x[0] + x[end]) / 2.0
    seg_t, seg_x = t[: end + 1], x[: end + 1]
    crossed = np.flatnonzero(seg_x >= mid)
    if len(crossed) == 0:
        return float("nan")
    i = int(crossed[0])
    if i == 0:
        return float(seg_t[0])
    frac = (mid - seg_x[i - 1]) / (seg_x[i] - seg_x[i - 1])
    return float(seg_t[i - 1] + frac * (seg_t[i] - seg_t[i - 1]))


def score_stroke(sig: FrontSignals, catch: float, finish: float, th: Thresholds) -> FrontStroke:
    """The three checks for one drive, catch and finish being times on the hub's clock."""
    inside = (sig.t >= catch) & (sig.t <= finish) & sig.paired
    n = int(inside.sum())
    if n < th.front_min_drive_frames:
        return skipped(f"front view: only {n} paired frames in the drive")
    t = sig.t[inside]

    def span(x: np.ndarray) -> np.ndarray:
        """The middle 80% of the drive: the catch and finish transitions belong to the side rules."""
        keep = (t >= catch + 0.1 * (finish - catch)) & (t <= finish - 0.1 * (finish - catch))
        return x[inside][keep]

    def check(name: str, value: float, target: str, ok: bool) -> Check:
        # A NaN value is a measurement that could not be made: `_result` turns that into "not judged".
        return Check(name, value if math.isfinite(value) else float("nan"), target, ok if math.isfinite(value) else True)

    def lead(x: dict[str, np.ndarray], min_range: float) -> float:
        """How much later the left one is half way than the right one, in percent of the drive."""
        late = _half_time(t, x["left"][inside], min_range) - _half_time(t, x["right"][inside], min_range)
        return round(100.0 * late / (finish - catch), 1)

    def unplaced(number: int) -> RuleResult:
        _, key, title = FRONT_RULES[number - 8]
        return RuleResult(number, key, title, "skip", [], "front view: not known yet where the cameras stand")

    knee_gap, hand_gap = lead(sig.knee, th.lr_min_range_deg), lead(sig.hand_back, th.lr_min_travel_m)
    target = f"within +-{th.lr_timing_pct:g}%"
    timing = _result(8, [
        check("left knee late (% of drive)", knee_gap, target, abs(knee_gap) <= th.lr_timing_pct),
        check("left hand late (% of drive)", hand_gap, target, abs(hand_gap) <= th.lr_timing_pct),
    ]) if sig.placed else unplaced(8)

    feet, ratio = span(sig.foot_spread), span(sig.knee_spread)
    usable = np.isfinite(ratio) & np.isfinite(feet) & (feet >= th.knee_line_min_foot_spread)
    median = float(np.median(ratio[usable])) if usable.sum() >= 3 else float("nan")
    knees = _result(9, [check("knee spread / foot spread", median, f"{th.knee_line_ratio_min:g}-{th.knee_line_ratio_max:g}",
                              th.knee_line_ratio_min <= median <= th.knee_line_ratio_max)])

    gap = span(sig.hand_gap)
    gap = gap[np.isfinite(gap)]
    rng = float(np.subtract(*np.percentile(gap, [90.0, 10.0]))) if len(gap) >= 3 else float("nan")
    hands = _result(10, [check("hand height difference range (torso lengths)", rng, f"<= {th.hands_level_range:g}",
                               rng <= th.hands_level_range)]) if sig.placed else unplaced(10)
    for rule in (timing, knees, hands):
        for c in rule.checks:
            if c.value is not None:
                c.value = round(c.value, 3)
    return FrontStroke(n, [timing, knees, hands])
