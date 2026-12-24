"""The seven starter rules, scored pass/fail for each stroke.

The rules are common coaching targets for a side-view camera, not lab
standards; every number lives in Thresholds so it can be tuned to one body.

  1 Catch           shins within 10 deg of vertical, torso 20-30 deg forward,
                    elbows straight (>160 deg).
  2 Drive order     knees reach about 150 deg before the torso starts swinging
                    back; elbows stay straight until the knees pass about 160 deg.
  3 Finish          knees >170 deg, torso 20-30 deg behind vertical, wrists
                    between the belly button and the lower ribs.
  4 Recovery order  arms straighten, then the torso tips forward, before the
                    knees bend more than about 20 deg.
  5 Rhythm          recovery 1.5-2.5x as long as the drive, at easy rates; timed by
                    the PM5 wherever it timed the stroke, else by the camera. Not
                    judged on a stroke the rower rested after.
  6 Handle path     wrist height stays within a few cm during the drive.
  7 Consistency     stroke length and catch/finish angles barely vary from
                    stroke to stroke (what set elite rowers apart in Cerne et
                    al. 2013).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np

from .kinematics import Kinematics
from .posture import stroke_posture
from .strokes import Stroke


@dataclass(frozen=True)
class Thresholds:
    # Rule 1
    catch_shin_max: float = 10.0
    catch_lean_min: float = 20.0
    catch_lean_max: float = 30.0
    straight_elbow: float = 160.0  # also "elbows straight" in rules 2 and 4
    # Rule 2
    drive_knee_at_torso_open: float = 150.0
    drive_knee_at_arm_bend: float = 160.0
    # The torso counts as swinging back once it is this many degrees behind
    # its most forward angle of the drive; MediaPipe torso jitter is ~1-2 deg.
    torso_open_deg: float = 3.0
    # Rule 3
    finish_knee_min: float = 170.0
    finish_lean_min: float = 20.0  # degrees behind vertical
    finish_lean_max: float = 30.0
    # Wrist height along the torso, as a fraction of hip-to-shoulder. NASA
    # anthropometry puts the navel ~0.28 and the bottom of the sternum, where
    # the lower ribs meet at the front, ~0.63 of the way up; the wrist sits a
    # few cm below the fist on the handle, hence the top of 0.70.
    finish_wrist_frac_min: float = 0.25
    finish_wrist_frac_max: float = 0.70
    # Rule 4
    recovery_knee_bend: float = 20.0
    # "Torso tips forward": past vertical by half the catch lean minimum.
    recovery_torso_forward: float = 10.0
    # Rule 5. Centred on the coaches' 2:1 recovery to drive, which names no start or end of the drive. Concept2's
    # ErgData shows that ratio from the PM5's own times, which the rule reads wherever it has them; their drive, the
    # flywheel speeding up, is about 0.3 s shorter than the camera's catch to finish on the rows filmed so far.
    rhythm_ratio_min: float = 1.5
    rhythm_ratio_max: float = 2.5
    easy_rate_max_spm: float = 24.0
    # A camera recovery longer than this ran across a rest. Used only where the PM5 does not say (Rest): on four
    # rows of Dec 22 and 23, no stroke the PM5 timed had a camera recovery over 3.3 s, and the slowest recovery in
    # the test clips, 3.2 s, is one rule 5 must still fail.
    rest_recovery_s: float = 4.0
    # Rule 6. The first and last 10% of the drive are the catch and finish
    # transitions that rules 1 and 3 already judge. The height range is taken
    # between the 10th and 90th percentiles, so a wrist landmark that jumps for
    # a frame or two (MediaPipe loses the far-side hand behind the knees) does
    # not count as the handle moving.
    handle_path_cm: float = 5.0
    handle_path_trim: float = 0.10
    handle_path_percentile: float = 10.0
    # Rule 7
    consistency_length_pct: float = 5.0
    consistency_angle_deg: float = 5.0
    consistency_min_strokes: int = 4
    # The rules say "about" for the drive and recovery knee angles; pose
    # estimates of a knee are good to roughly +-5 deg, so "about" allows that.
    about_tolerance: float = 5.0
    # Front-left 45 degree view, starter checks 8-10 (rowform.join.front).
    # Left and right move together: the moments each knee reaches half its drive
    # range, and each hand half its travel, may lie this far apart. A share of
    # the drive, since one lead of a hand takes longer to make up at a slower
    # pull. Tuned on a 440-stroke row whose video shows the handle square: the
    # model's points alone put knees and hands up to 6% apart in 19 of 20.
    lr_timing_pct: float = 8.0
    lr_min_range_deg: float = 40.0  # a knee that moves less than this has no half-way point to time
    lr_min_travel_m: float = 0.4  # nor has a hand that travels less than this
    # The knees stay over the feet: knee spread over foot spread in the image
    # (both shrink together as the camera foreshortens, so the ratio stays near 1).
    knee_line_ratio_min: float = 0.8
    knee_line_ratio_max: float = 1.25
    knee_line_min_foot_spread: float = 0.05  # of torso length; closer feet make the ratio meaningless
    # Level hands: the left-right height difference of the wrists may wander this
    # much (between its 10th and 90th percentiles, in torso lengths) in the drive.
    hands_level_range: float = 0.12
    front_min_drive_frames: int = 6  # paired front frames needed in a drive to judge anything
    # Rule 11, from the side view built out of both cameras (rowform.tri). The hip angle is shoulder-hip-knee, so a
    # torso 25 degrees behind vertical over flat legs reads 115. Starting points, not yet tuned on real rowing.
    catch_hip_max: float = 70.0
    finish_hip_min: float = 100.0


RULES = [
    (1, "catch", "Catch position"),
    (2, "drive_order", "Drive order"),
    (3, "finish", "Finish position"),
    (4, "recovery_order", "Recovery order"),
    (5, "rhythm", "Rhythm"),
    (6, "handle_path", "Handle path"),
    (7, "consistency", "Consistency"),
]
RULE_KEYS = [key for _, key, _ in RULES]


@dataclass(frozen=True)
class Timing:
    """One stroke's drive and the recovery after it, in seconds, and who timed them."""
    drive_s: float
    recovery_s: float
    by: str  # one of TIMERS


TIMERS = ("PM5", "camera")


@dataclass(frozen=True)
class Rest:
    """The rower rested after a stroke, so its recovery runs across the rest. `s` is what `by` (one of TIMERS) saw:
    for the PM5 the time from this count to the next, for the camera the recovery itself."""
    s: float
    by: str


REST_NOTE = "rested after it"


def rest_note(rest: Rest) -> str:
    seen = (f"the PM5 counted the next stroke {rest.s:.1f} s later" if rest.by == "PM5"
            else f"the camera's recovery ran {rest.s:.1f} s")
    return f"{REST_NOTE}: {seen}"


def rested(rhythm: RuleResult) -> bool:
    """Whether a rhythm verdict was left unjudged for a rest after the stroke (rest_note)."""
    return rhythm.status == "skip" and rhythm.note.startswith(REST_NOTE + ":")


def camera_timing(k: Kinematics, s: Stroke) -> Timing:
    return Timing(float(k.t[s.finish] - k.t[s.catch]), float(k.t[s.next_catch] - k.t[s.finish]), "camera")


def rhythm_check(by: str) -> str:
    return f"{by} recovery / drive"


def timed_by(rhythm: RuleResult) -> str | None:
    """Which of TIMERS timed a rhythm verdict; None for one not judged."""
    return next((by for by in TIMERS for c in rhythm.checks if c.name == rhythm_check(by)), None)


@dataclass
class Check:
    name: str
    value: float | None
    target: str
    ok: bool

    def __post_init__(self) -> None:
        # Rules compare numpy values; the session JSON needs plain Python types.
        self.ok = bool(self.ok)
        self.value = None if self.value is None else float(self.value)

    @property
    def unseen(self) -> bool:
        """The measurement was NaN: a joint it needs was not tracked."""
        return self.value is not None and not math.isfinite(self.value)


@dataclass
class RuleResult:
    number: int
    key: str
    title: str
    status: str  # "pass", "fail" or "skip"
    checks: list[Check] = field(default_factory=list)
    note: str = ""


@dataclass
class StrokeResult:
    number: int
    t_catch: float
    t_finish: float
    t_next_catch: float
    rate_spm: float
    drive_s: float
    recovery_s: float
    length_cm: float
    rules: list[RuleResult]
    posture: dict = field(default_factory=dict)  # rowform.posture.stroke_posture: measures, not judged

    @property
    def passed(self) -> bool:
        return all(r.status != "fail" for r in self.rules)

    def rule(self, key: str) -> RuleResult:
        return next(r for r in self.rules if r.key == key)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


def _result(number: int, checks: list[Check], note: str = "") -> RuleResult:
    _, key, title = RULES[number - 1]
    unseen = [c.name for c in checks if c.unseen]
    if unseen:
        # A body part out of sight is not a fault: the rule is not judged.
        for c in checks:
            if c.unseen:
                c.value = None
        return RuleResult(number, key, title, "skip", checks, "not visible: " + ", ".join(unseen))
    status = "pass" if all(c.ok for c in checks) else "fail"
    return RuleResult(number, key, title, status, checks, note)


def _skip(number: int, note: str) -> RuleResult:
    _, key, title = RULES[number - 1]
    return RuleResult(number, key, title, "skip", [], note)


def _first(mask: np.ndarray, start: int) -> int | None:
    hits = np.flatnonzero(mask)
    return int(start + hits[0]) if len(hits) else None


def _r(x: float) -> float:
    return round(float(x), 1)


def _hidden(k: Kinematics, start: int, stop: int, *signals: str) -> list[str]:
    """Signals tracked in under half the frames of [start, stop]: too little to order events."""
    out = []
    for name in signals:
        x = getattr(k, name)[start : stop + 1]
        if np.count_nonzero(np.isfinite(x)) < 0.5 * len(x):
            out.append(name)
    return out


def rule_catch(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    c = s.catch
    return _result(1, [
        Check("shin from vertical", _r(k.shin[c]), f"<= {th.catch_shin_max:g} deg", k.shin[c] <= th.catch_shin_max),
        Check("torso forward", _r(k.lean[c]), f"{th.catch_lean_min:g}-{th.catch_lean_max:g} deg",
              th.catch_lean_min <= k.lean[c] <= th.catch_lean_max),
        Check("elbow", _r(k.elbow[c]), f"> {th.straight_elbow:g} deg", k.elbow[c] > th.straight_elbow),
    ])


def rule_drive_order(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    c, f = s.catch, s.finish
    hidden = _hidden(k, c, f, "knee", "elbow", "lean")
    if hidden:
        return _skip(2, "not visible: " + ", ".join(hidden) + " during the drive")
    # Each event is the moment after which the body never returns: the torso
    # swings back once it leaves its forward-most angle for good, and the arms
    # bend once they are straight for the last time. A one-frame landmark wobble
    # early in the drive is not the event.
    lean = k.lean[c : f + 1]
    still_forward = np.flatnonzero(lean >= np.nanmax(lean) - th.torso_open_deg)
    i_open = c + int(still_forward[-1]) + 1 if len(still_forward) else c
    if i_open > f:
        i_open = None
    still_straight = np.flatnonzero(k.elbow[c : f + 1] >= th.straight_elbow)
    i_bend = c + int(still_straight[-1]) + 1 if len(still_straight) else c
    if i_bend > f:
        i_bend = None
    knee_open_min = th.drive_knee_at_torso_open - th.about_tolerance
    knee_bend_min = th.drive_knee_at_arm_bend - th.about_tolerance
    checks = []
    notes = []
    if i_open is None:
        notes.append("torso did not swing back during the drive")
        checks.append(Check("knee when torso swings back", None, f">= about {th.drive_knee_at_torso_open:g} deg", True))
    else:
        checks.append(Check("knee when torso swings back", _r(k.knee[i_open]),
                            f">= about {th.drive_knee_at_torso_open:g} deg", k.knee[i_open] >= knee_open_min))
    if i_bend is None:
        notes.append("elbows stayed straight through the drive")
        checks.append(Check("knee when elbows bend", None, f">= about {th.drive_knee_at_arm_bend:g} deg", True))
    else:
        checks.append(Check("knee when elbows bend", _r(k.knee[i_bend]),
                            f">= about {th.drive_knee_at_arm_bend:g} deg", k.knee[i_bend] >= knee_bend_min))
    return _result(2, checks, "; ".join(notes))


def rule_finish(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    f = s.finish
    back = -k.lean[f]
    return _result(3, [
        Check("knee", _r(k.knee[f]), f"> {th.finish_knee_min:g} deg", k.knee[f] > th.finish_knee_min),
        Check("torso back", _r(back), f"{th.finish_lean_min:g}-{th.finish_lean_max:g} deg",
              th.finish_lean_min <= back <= th.finish_lean_max),
        Check("wrist height on torso", round(float(k.wrist_frac[f]), 2),
              f"{th.finish_wrist_frac_min:g}-{th.finish_wrist_frac_max:g} (navel to lower ribs)",
              th.finish_wrist_frac_min <= k.wrist_frac[f] <= th.finish_wrist_frac_max),
    ])


def rule_recovery_order(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    f, n = s.finish, s.next_catch
    hidden = _hidden(k, f, n, "knee", "elbow", "lean")
    if hidden:
        return _skip(4, "not visible: " + ", ".join(hidden) + " during the recovery")
    bend_limit = th.recovery_knee_bend + th.about_tolerance
    i_knee = _first(k.knee[f : n + 1] < k.knee[f] - bend_limit, f)
    i_arms = _first(k.elbow[f : n + 1] >= th.straight_elbow, f)
    i_body = _first(k.lean[f : n + 1] >= th.recovery_torso_forward, f)
    knee_end = n if i_knee is None else i_knee

    def at(i: int | None) -> float | None:
        return None if i is None else _r(k.t[i] - k.t[f])

    knee_target = f"knees bend about {th.recovery_knee_bend:g} deg"
    checks = [
        Check("arms straight (s after finish)", at(i_arms), f"first, before torso and {knee_target}",
              i_arms is not None and i_arms <= knee_end and (i_body is None or i_arms <= i_body)),
        Check("torso tipped forward (s after finish)", at(i_body), f"before {knee_target}",
              i_body is not None and i_body <= knee_end),
    ]
    note = (f"{knee_target} at {at(i_knee)} s after finish" if i_knee is not None
            else "knees stayed within about 20 deg of straight until the catch")
    return _result(4, checks, note)


def rule_rhythm(camera: Timing, th: Thresholds, pm5: Timing | Rest | None = None) -> RuleResult:
    """`pm5` is what the PM5 says of the stroke (rowform.join.pm5.rhythm_readings): its own times, a rest after it,
    or nothing. A stroke the rower rested after is not judged: its recovery runs across the rest, and the PM5's next
    message holds no recovery for it either. Where the PM5 says nothing, a camera recovery over
    `rest_recovery_s` is the rest.

    Whether the rate is easy is the camera's catch-to-catch rate also where the PM5 timed the stroke: it is the
    rate the report shows, and the PM5's drive and recovery leave out a moment between them."""
    if pm5 is None and camera.recovery_s > th.rest_recovery_s:
        pm5 = Rest(camera.recovery_s, "camera")
    if isinstance(pm5, Rest):
        return _skip(5, rest_note(pm5))
    rate = 60.0 / (camera.drive_s + camera.recovery_s)
    if rate > th.easy_rate_max_spm:
        return _skip(5, f"rate {rate:.0f} spm is above an easy rate ({th.easy_rate_max_spm:g} spm)")
    timed = pm5 or camera
    ratio = timed.recovery_s / timed.drive_s if timed.drive_s > 0 else float("inf")
    return _result(5, [
        Check(rhythm_check(timed.by), round(float(ratio), 2), f"{th.rhythm_ratio_min:g}-{th.rhythm_ratio_max:g}",
              th.rhythm_ratio_min <= ratio <= th.rhythm_ratio_max),
    ])


def rule_handle_path(k: Kinematics, s: Stroke, th: Thresholds) -> RuleResult:
    c, f = s.catch, s.finish
    trim = int(round((f - c) * th.handle_path_trim))
    h = k.wrist_cm[c + trim : f - trim + 1]
    seen = np.isfinite(h)
    if np.count_nonzero(seen) < max(2, 0.5 * len(h)):
        return _skip(6, "not visible: wrist during the drive")
    h = h[seen]
    lo, hi = np.percentile(h, [th.handle_path_percentile, 100.0 - th.handle_path_percentile])
    spread = float(hi - lo)
    return _result(6, [
        Check("wrist height range in drive (cm)", _r(spread), f"<= {th.handle_path_cm:g} cm",
              spread <= th.handle_path_cm),
    ])


def _consistency_metrics(k: Kinematics, s: Stroke) -> dict[str, float]:
    return {
        "length": float(k.handle_cm[s.finish] - k.handle_cm[s.catch]),
        "catch knee": float(k.knee[s.catch]),
        "catch torso": float(k.lean[s.catch]),
        "finish knee": float(k.knee[s.finish]),
        "finish torso": float(k.lean[s.finish]),
    }


def rule_consistency(metrics: list[dict[str, float]], i: int, th: Thresholds) -> RuleResult:
    if len(metrics) < th.consistency_min_strokes:
        return _skip(7, f"needs {th.consistency_min_strokes} strokes to compare, have {len(metrics)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a side view nobody could judge has no angle in any stroke
        med = {key: float(np.nanmedian([m[key] for m in metrics])) for key in metrics[0]}
    m = metrics[i]
    checks = []
    for key, value in m.items():
        if key == "length":
            pct = 100.0 * (value - med[key]) / med[key] if med[key] else float("inf")
            checks.append(Check("stroke length vs session median (%)", _r(pct),
                                f"within +-{th.consistency_length_pct:g}%", abs(pct) <= th.consistency_length_pct))
        else:
            diff = value - med[key]
            checks.append(Check(f"{key} vs session median (deg)", _r(diff),
                                f"within +-{th.consistency_angle_deg:g} deg", abs(diff) <= th.consistency_angle_deg))
    return _result(7, checks)


def score(k: Kinematics, strokes: list[Stroke], th: Thresholds | None = None,
          pm5: list[Timing | Rest | None] | None = None) -> list[StrokeResult]:
    """`pm5`, beside `strokes`, holds what the PM5 says of each stroke's rhythm (rowform.join.pm5.rhythm_readings)."""
    th = th or Thresholds()
    metrics = [_consistency_metrics(k, s) for s in strokes]
    pm5 = pm5 or [None] * len(strokes)
    results = []
    for i, s in enumerate(strokes):
        rules = [
            rule_catch(k, s, th),
            rule_drive_order(k, s, th),
            rule_finish(k, s, th),
            rule_recovery_order(k, s, th),
            rule_rhythm(camera_timing(k, s), th, pm5[i]),
            rule_handle_path(k, s, th),
            rule_consistency(metrics, i, th),
        ]
        drive = float(k.t[s.finish] - k.t[s.catch])
        recovery = float(k.t[s.next_catch] - k.t[s.finish])
        results.append(StrokeResult(
            number=i + 1,
            t_catch=round(float(k.t[s.catch]), 2),
            t_finish=round(float(k.t[s.finish]), 2),
            t_next_catch=round(float(k.t[s.next_catch]), 2),
            rate_spm=round(60.0 / (drive + recovery), 1),
            drive_s=round(drive, 2),
            recovery_s=round(recovery, 2),
            length_cm=round(metrics[i]["length"], 1),
            rules=rules,
            posture=stroke_posture(k, s.catch, s.finish, s.next_catch),
        ))
    return results
