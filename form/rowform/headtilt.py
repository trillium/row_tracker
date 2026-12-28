"""Head tilt from the near ear to the nose, against this row's own level.

The line from the nearer ear to the nose, as an angle below the horizontal.
Image y grows downward, so a positive angle is the nose below the ear. A cap,
the chin or where the laptop stands moved that angle 10 to 14 degrees between
rows, so a stroke is shown as how far it sits from this row's own running
median, never from a fixed angle. The level is that median once about 20
strokes have one; before that there is nothing to show. It is a measure, not
a verdict: no warning, and it does not read a turn to the left or the right.

The near ear is the one the model scores higher. Both the nose and that ear
must score at least 0.3, the same floor the live pose uses for a joint it
will draw. A stroke is the median of its pictures, and a picture the model
did not score does not count.
"""

from __future__ import annotations

import math

import numpy as np

from .join.offsets import absolute_times
from .track import JOINT_NAMES, PoseTrack

MIN_SCORE = 0.3
# Nothing is shown until about this many strokes have set the row's own level.
LEVEL_STROKES = 20
# Fewer scored pictures than this is not a stroke's tilt: one guess must not move the level.
MIN_FRAMES = 4
# A pause is not a stroke. The reading that sat 20 degrees lower used windows of 1 to 6 seconds
# between the PM5's stroke times, and left the rests out.
MIN_STROKE_S = 1.0
MAX_STROKE_S = 6.0

_NOSE, _LEFT, _RIGHT = (JOINT_NAMES.index(name) for name in ("nose", "left_ear", "right_ear"))


def frame_tilts(xy: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """The angle below level of each picture, or nan where the nose or the near ear scores under 0.3.

    `xy` is (N, J, 2) pixels and `vis` is (N, J). The near ear is the higher-scored one; a missing
    score loses to a scored ear, and loses outright when neither ear scores."""
    nose = xy[:, _NOSE]
    left, right = xy[:, _LEFT], xy[:, _RIGHT]
    left_s = np.where(np.isfinite(vis[:, _LEFT]), vis[:, _LEFT], -1.0)
    right_s = np.where(np.isfinite(vis[:, _RIGHT]), vis[:, _RIGHT], -1.0)
    nose_s = np.where(np.isfinite(vis[:, _NOSE]), vis[:, _NOSE], -1.0)
    use_left = left_s >= right_s
    ear = np.where(use_left[:, None], left, right)
    ear_s = np.where(use_left, left_s, right_s)
    angle = np.degrees(np.arctan2(nose[:, 1] - ear[:, 1], np.abs(nose[:, 0] - ear[:, 0])))
    angle = angle.astype(float)
    angle[(nose_s < MIN_SCORE) | (ear_s < MIN_SCORE) | ~np.isfinite(angle)] = np.nan
    return angle


def frame_tilt(landmarks: np.ndarray | None) -> float:
    """One picture's angle below level, from the (J, 6) landmarks the live pose keeps. nan when it cannot."""
    if landmarks is None or getattr(landmarks, "ndim", 0) != 2 or landmarks.shape[0] <= _RIGHT:
        return math.nan
    return float(frame_tilts(landmarks[None, :, :2], landmarks[None, :, 2])[0])


def _median(values: np.ndarray) -> float:
    scored = values[np.isfinite(values)]
    if len(scored) < MIN_FRAMES:
        return math.nan
    return float(np.median(scored))


def readings_for_windows(times: np.ndarray, tilts: np.ndarray,
                         windows: list[tuple[float, float]]) -> list[dict | None]:
    """Each window's tilt and its difference from the running median of the windows before it.

    A window with fewer than MIN_FRAMES scored pictures has no tilt and does not move the level.
    `diff` stays None until LEVEL_STROKES earlier windows have a tilt: the level is their median,
    and the window being read is not part of its own level. Positive is lower than this row
    (the nose further below the ear than usual)."""
    out: list[dict | None] = []
    done: list[float] = []
    for start, end in windows:
        tilt = _median(tilts[(times >= start) & (times < end)])
        diff = None
        if len(done) >= LEVEL_STROKES and math.isfinite(tilt):
            diff = round(tilt - float(np.median(done)), 1)
        if math.isfinite(tilt):
            done.append(tilt)
            out.append({"tilt": round(tilt, 1), "diff": diff})
        else:
            out.append(None)
    return out


def pm5_windows(stroke_times: list[float]) -> list[tuple[float, float]]:
    """From each PM5 stroke time to the next, where that gap is a stroke and not a pause."""
    return [(a, b) for a, b in zip(stroke_times, stroke_times[1:])
            if MIN_STROKE_S < b - a < MAX_STROKE_S]


def row_differences(track: PoseTrack, stroke_times: list[float]) -> list[dict | None]:
    """Each PM5 stroke's tilt and difference, on the track's clock (epoch seconds).

    Pauses are left out. This is the check a saved 45-degree track is read with."""
    return readings_for_windows(absolute_times(track), frame_tilts(track.xy, track.vis), pm5_windows(stroke_times))


def _window_median(frames: list[tuple[float, float]], start: float, end: float) -> float:
    scored = [tilt for t, tilt in frames if start <= t < end and math.isfinite(tilt)]
    if len(scored) < MIN_FRAMES:
        return math.nan
    return float(np.median(scored))


class RowHead:
    """One row's live tilt. The 45-degree camera when it is filming, otherwise the side camera.

    A different camera's angle is not this level, so changing source starts again. A hub restarted
    mid-row starts again too: the pictures from before the restart are not in this process."""

    def __init__(self) -> None:
        self.source: str | None = None
        self._done: list[float] = []
        self._open: float | None = None
        self._frames: list[tuple[float, float]] = []

    def use(self, view: str | None) -> None:
        if view != self.source:
            self._done.clear()
            self._frames.clear()
            self._open = None
            self.source = view

    def note(self, epoch_s: float, tilt: float) -> None:
        if math.isfinite(tilt):
            self._frames.append((epoch_s, float(tilt)))

    def stroke(self, epoch_s: float) -> None:
        """The PM5 counted a stroke at this epoch second. The window since the previous one closes."""
        if self._open is not None and MIN_STROKE_S < epoch_s - self._open < MAX_STROKE_S:
            tilt = _window_median(self._frames, self._open, epoch_s)
            if math.isfinite(tilt):
                self._done.append(tilt)
        self._open = epoch_s
        self._frames = [(t, tilt) for t, tilt in self._frames if t >= epoch_s]

    def reading(self, now: float | None = None) -> dict | None:
        """The stroke in progress, as tilt and its difference from the level, or None before the level is set.

        A pause (no scored pictures yet, or the gap already longer than a stroke) keeps showing the
        last stroke, so the line does not vanish between strokes or during a rest."""
        if len(self._done) < LEVEL_STROKES:
            return None
        level = float(np.median(self._done))
        tilt = self._done[-1]
        if self._open is not None and self._frames:
            # `now` is exclusive. With no clock, include the newest picture: adding a tiny epsilon to an
            # epoch second does not move it, so the newest picture would otherwise never count.
            latest = self._frames[-1][0]
            end = now if now is not None else latest + 1.0
            if (now if now is not None else latest) - self._open < MAX_STROKE_S:
                current = _window_median(self._frames, self._open, end)
                if math.isfinite(current):
                    tilt = current
        return {"tilt": round(float(tilt), 1), "diff": round(float(tilt) - level, 1)}


def attach_head(results, side: PoseTrack, front: PoseTrack | None, offset) -> None:
    """Writes each stroke's tilt and difference into its posture. The 45-degree track when it can be
    lined up with the side track, otherwise the side track. A stroke the picture did not score keeps
    no head key, so an old session and an unseen head look the same."""
    if not results:
        return
    if front is not None and offset is not None:
        frame_t = absolute_times(front) - offset.offset_s - float(side.meta.get("t0", 0.0))
        tilts = frame_tilts(front.xy, front.vis)
    else:
        frame_t = side.t
        tilts = frame_tilts(side.xy, side.vis)
    windows = [(r.t_catch, r.t_next_catch) for r in results]
    for result, head in zip(results, readings_for_windows(frame_t, tilts, windows)):
        if head is not None:
            result.posture = {**result.posture, "head": head}


def with_head(message: dict, view: str, source: str | None, reading: dict | None) -> None:
    """Puts the row's head reading on the pose the source view sends, beside hinge and back.

    The other view carries none, so the page has one line. A front-45 pose has no hinge; the key is
    still present and null, which is the shape the bridge already passes on."""
    if reading is None or view != source:
        return
    posture = message.get("posture")
    if posture is None:
        message["posture"] = {"hinge": None, "head": reading}
    else:
        posture["head"] = reading
