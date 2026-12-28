"""Live verdicts: scores each stroke as it finishes and builds the bridge's camera PUT for it.

The hub calls `poll` about once a second with the last seconds of each view's
track and `add_stroke` with each stroke message the bridge sends. A camera
stroke's side body is sent once, when it can be paired with a PM5 stroke by the
lag learned so far (not before MIN_PAIRS strokes have paired, since the lag is
the median of them) and the PM5 has counted the next stroke, whose message
brings this one's recovery (rowform.join.pm5.own_timings), or shows that the
rower rested after this one, which leaves rhythm unjudged (rests_after); where
no next count comes within REST_GAP_S, rhythm is the camera's, unjudged too
where the camera's recovery ran across a rest. Its front-left body is sent
once, when that view's frames have reached the stroke's finish.
The body of each PUT is what the bridge's `pm5_camera.parse` accepts:
one per view, so a view that is missing sends nothing and the bridge's page
shows no flag for it. The side body is held back too while the side camera stands
at an angle and nobody has worked out yet where the two cameras stand.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ..rules import RuleResult, StrokeResult, Thresholds, Timing, rule_rhythm, score
from ..strokes import segment
from ..track import PoseTrack
from .front import FrontStroke, score_stroke, signals, skipped
from .match import CameraStroke, match_strokes
from .offsets import absolute_times, learn_offset, pair_frames
from .pm5 import REST_GAP_S, PM5Stroke, hub_times, rhythm_readings
from ..tri.angles import rule_hip
from ..tri.calibrate import Rig
from ..tri.judge import UNREAD, read

# The bridge's field limits (pm5_camera.MAX_FLAGS, MAX_TITLE, MAX_NOTE): a longer value is refused, not cut.
MAX_FLAGS, MAX_TITLE, MAX_NOTE = 6, 24, 50
OFFSET_REFIT_S = 30.0  # how often the front view's offset is learned again from the latest seconds
OFFSET_KEPT = 5  # the offset used is the median of this many fits


def flags_for(rules: list[RuleResult]) -> list[dict]:
    """The failed rules as the bridge's flags: id, a short title, and the first miss in words."""
    out = []
    for rule in rules:
        if rule.status != "fail":
            continue
        miss = next((c for c in rule.checks if not c.ok), None)
        note = rule.note
        if miss is not None:
            value = "-" if miss.value is None else f"{miss.value:g}"
            note = f"{miss.name} {value}, want {miss.target}"
        if len(note) > MAX_NOTE:
            note = note[: MAX_NOTE - 1].rstrip() + "…"
        out.append({"id": rule.key.replace("_", "-"), "title": rule.title[:MAX_TITLE],
                    "note": note or rule.title})
    return out[:MAX_FLAGS]


@dataclass
class _Camera:
    stroke: CameraStroke
    side: StrokeResult | None  # None while the side view cannot be read: no verdict, which is not a clean one
    front: FrontStroke
    side_sent: bool = False
    front_sent: bool = False


class LiveJoin:
    def __init__(self, th: Thresholds | None = None):
        self.th = th or Thresholds()
        self.rig: Rig | None = None  # where the two cameras stand; None until this row's rowing, or `use`, has told
        self.source: str | None = None  # which side view the newest strokes were read from (rowform.tri.judge)
        self._lock = threading.Lock()
        self._pm5: list[PM5Stroke] = []
        self._cams: list[_Camera] = []
        self._offsets: list[float] = []
        self._offset_at: float | None = None  # side-track time of the last fit
        self._placed = False  # the rig came from this row, so its lag is this row's too
        self._front_until: float | None = None  # hub time the front track reaches, offset taken off

    def use(self, rig: Rig, placed: bool) -> None:
        """Reads the strokes from here on with this rig. `placed`: from this very row, not an earlier one."""
        self.rig, self._placed = rig, placed

    def swap_views(self) -> None:
        """The two laptops traded places mid-row (rowform.tri.roles): the rig is turned round to match, and the lag
        learned between them is the other way round. Strokes already sent keep their verdicts."""
        with self._lock:
            if self.rig is not None:
                self.rig = self.rig.swapped()
            self._offsets = [-o for o in self._offsets]
            self._front_until = None

    def add_stroke(self, msg: dict) -> None:
        stroke = PM5Stroke.from_message(msg)
        if stroke is None:
            return
        with self._lock:
            if all((p.session, p.stroke) != (stroke.session, stroke.stroke) for p in self._pm5):
                self._pm5.append(stroke)

    @property
    def offset_s(self) -> float | None:
        """How much later the front view stamps an instant than the side view does. An earlier row's rig knows
        where the cameras stand but not this: the lag is the open pages' own, new with each of them."""
        if self._placed:
            return self.rig.lag_s
        return float(np.median(self._offsets)) if self._offsets else None

    def _fit_offset(self, side: PoseTrack, front: PoseTrack) -> None:
        if self._placed:
            return
        now = float(side.t[-1])
        if self._offsets and self._offset_at is not None and now - self._offset_at < OFFSET_REFIT_S:
            return
        found = learn_offset(side, front)
        if found is not None:
            self._offsets = (self._offsets + [found.offset_s])[-OFFSET_KEPT:]
            self._offset_at = now

    def _remember(self, side: PoseTrack, front: PoseTrack | None) -> None:
        offset = self.offset_s
        reading = read(side, front, self.rig, offset)
        k = reading.kinematics
        self.source = reading.source
        if not np.isfinite(k.cm_per_px):
            return
        t0 = float(side.meta.get("t0", 0.0))
        segments = segment(k.handle_cm)
        results: list[StrokeResult | None] = [None] * len(segments)
        if reading.source != UNREAD:
            results = score(k, segments, self.th)
            if k.hip is not None:
                for seg, res in zip(segments, results):
                    res.rules.append(rule_hip(k, seg, self.th))
        sig = None
        if front is not None and offset is not None:
            pairs = pair_frames(absolute_times(front) - offset, absolute_times(side))
            paired = np.zeros(len(front), dtype=bool)
            paired[[i for i, _ in pairs]] = True
            sig = signals(front, offset, paired, [(-np.inf, self.rig)] if self.rig is not None else [])
            self._front_until = float(sig.t[-1])
        for seg, res in zip(segments, results):
            stroke = CameraStroke(t0 + float(k.t[seg.catch]), t0 + float(k.t[seg.finish]),
                                  t0 + float(k.t[seg.next_catch]))
            front_res = score_stroke(sig, stroke.catch, stroke.finish, self.th) if sig is not None \
                else skipped("front view: not lined up yet")
            known = next((c for c in self._cams if abs(c.stroke.catch - stroke.catch) < 0.4), None)
            if known is None:
                self._cams.append(_Camera(stroke, res, front_res))
            else:  # a later window knows more of the stroke's surroundings
                known.stroke = stroke
                if not known.side_sent:
                    known.side = res
                if not known.front_sent:
                    known.front = front_res
        self._cams.sort(key=lambda c: c.stroke.catch)

    def poll(self, side: PoseTrack | None, front: PoseTrack | None) -> list[dict]:
        """The PUT bodies for strokes that have just become pairable (the side body) or whose front-left frames have just reached the finish (the front body); each view's body is returned once per stroke."""
        if side is None or len(side) < 30:
            return []
        with self._lock:
            pm5 = list(self._pm5)
        try:
            if front is not None and len(front) >= 30:
                self._fit_offset(side, front)
            else:
                front = None
            self._remember(side, front)
            match = match_strokes([c.stroke for c in self._cams], hub_times(pm5)) if pm5 else None
        except ValueError:  # a window with too few usable frames to measure
            return []
        if match is None:
            return []
        said = rhythm_readings(pm5)
        now = float(side.meta.get("t0", 0.0)) + float(side.t[-1])  # the hub's clock, which the bridge's `t` is on
        out = []
        for i, j in match.pairs:
            cam = self._cams[i]
            base = {"stroke": pm5[j].stroke, "session": pm5[j].session}
            pm5_says = said.get((pm5[j].session, pm5[j].stroke))
            if not cam.side_sent and cam.side is not None and (pm5_says is not None or now - pm5[j].t > REST_GAP_S):
                cam.side_sent = True
                if pm5_says is not None:
                    c = cam.stroke
                    camera = Timing(c.finish - c.catch, c.next_catch - c.finish, "camera")
                    rhythm = rule_rhythm(camera, self.th, pm5_says)
                    cam.side.rules = [rhythm if r.key == "rhythm" else r for r in cam.side.rules]
                out.append({"view": "side", **base, "flags": flags_for(cam.side.rules)})
            # The front view's pose can run behind (the hub's own model queues): judge a drive only once
            # its frames have all arrived, or its verdict is made on part of them and never revised.
            if not cam.front_sent and self._front_until is not None and self._front_until >= cam.stroke.finish:
                cam.front_sent = True
                if any(r.status != "skip" for r in cam.front.rules):
                    out.append({"view": "front45", **base, "flags": flags_for(cam.front.rules)})
        return out
