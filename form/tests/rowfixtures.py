"""Two-view and PM5 inputs built from the repository's real readings (fixtures/README.md).

There is no public two-camera rowing recording, so the second camera is made from
the Navy side-view track: its landmarks sampled at other instants, stamped with
a chosen offset. What a test then expects (the offset, the lag, a verdict) is the
number typed into its inputs, never something the code under test computed.
"""

from __future__ import annotations

import json

import numpy as np

from conftest import FIXTURES
from rowform.kinematics import compute
from rowform.strokes import segment
from rowform.track import JOINT_NAMES, PoseTrack, read_csv

T0 = 1797931548.0  # the epoch second of the hub-style track's first frame


def navy_row(t0: float = T0, rest_s: float = 0.0) -> PoseTrack:
    """The three Navy mistake clips end to end: eight strokes, as a hub's side track would hold them. The first clip
    ends in the recovery of its third stroke; `rest_s` more seconds pass before the second clip goes on with it, a
    rest the camera did not film."""
    clips = [read_csv(FIXTURES / f"{n}.pose.csv") for n in ("navy-lunge", "navy-back-early", "navy-knees-early")]
    t, shift = [], 0.0
    for i, c in enumerate(clips):
        t.append(c.t - c.t[0] + shift)
        shift = t[-1][-1] + 0.5 + (rest_s if i == 0 else 0.0)
    return PoseTrack(np.concatenate(t), np.concatenate([c.xy for c in clips]), np.concatenate([c.vis for c in clips]),
                     np.concatenate([c.world for c in clips]), clips[0].width, clips[0].height,
                     {"source": "hub", "view": "side", "clock": "m1studio1", "t0": f"{t0:.3f}", "model": "heavy"})


def resample(track: PoseTrack, times: np.ndarray, **meta: str) -> PoseTrack:
    """The track's landmarks at other instants (linear between its frames), stamped with `times`."""
    def at(arr: np.ndarray, src: np.ndarray) -> np.ndarray:
        flat = arr.reshape(len(track.t), -1)
        out = np.stack([np.interp(src, track.t, flat[:, i]) for i in range(flat.shape[1])], axis=1)
        return out.reshape((len(src),) + arr.shape[1:])

    return PoseTrack(times, at(track.xy, times), at(track.vis, times), at(track.world, times), track.width,
                     track.height, {**track.meta, **meta})


def second_camera(side: PoseTrack, offset_s: float, phase_s: float = 0.011, x_scale: float = 0.7) -> PoseTrack:
    """A camera filming the same rowing from another angle: it samples `phase_s` after the side camera
    and stamps each frame `offset_s` late. `x_scale` squeezes the picture's width, as a 45 degree view
    foreshortens the fore-aft swing."""
    inside = (side.t + phase_s > side.t[0]) & (side.t + phase_s < side.t[-1])
    sampled = side.t[inside] + phase_s
    other = resample(side, sampled, view="front45", t0=side.meta["t0"])
    other.xy = other.xy.copy()
    other.xy[:, :, 0] *= x_scale
    other.t = sampled + offset_s
    return other


def symmetric_front(side: PoseTrack, foot_gap_px: float = 40.0) -> PoseTrack:
    """A body whose right half is its left half moved `foot_gap_px` across: the front checks must all pass it.
    The left landmarks are the side track's visible side, so the movement is real rowing."""
    k = compute(side)
    out = resample(side, side.t.copy())
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        src = side.joint(f"{k.side}_{part}")
        for which, dx in (("left", 0.0), ("right", foot_gap_px)):
            j = JOINT_NAMES.index(f"{which}_{part}")
            out.xy[:, j, :] = src + [dx, 0.0]
            out.vis[:, j] = side.joint_vis(f"{k.side}_{part}")
    return out


REAL_STROKES = [json.loads(line) for line in (FIXTURES / "pm5-strokes.jsonl").read_text().splitlines()]


def pm5_messages(catches: list[float], lag_s: float, session: int = 38, first: int = 100) -> list[dict]:
    """Stroke messages for a PM5 that counts each stroke `lag_s` after the given hub times. Message i holds
    what line i of tests/fixtures/pm5-strokes.jsonl (REAL_STROKES, repeated) says about its stroke, and the
    delay on its arrival is that line's too (arrival minus elapsed, less its smallest); elapsed_s is the PM5's
    own steady clock."""
    delay = [m["t"] - m["elapsed_s"] for m in REAL_STROKES]
    delay = [d - min(delay) for d in delay]
    base = 1000.0  # where the PM5's piece clock starts: only differences matter
    out = []
    for i, c in enumerate(catches):
        true = c + lag_s
        real = REAL_STROKES[i % len(REAL_STROKES)]
        out.append({**real, "session": session, "stroke": first + i, "t": true + delay[i % len(delay)],
                    "elapsed_s": true - (T0 - base)})
    return out


def catches_of(track: PoseTrack) -> list[float]:
    k = compute(track)
    return [float(track.meta["t0"]) + float(k.t[s.catch]) for s in segment(k.handle_cm)]


def counted_catches(track: PoseTrack) -> list[float]:
    """The catches a PM5 counts a stroke from on this track: every complete stroke's, and the one that ends the
    last of them, whose drive the camera saw begin and the PM5 counts once it ends."""
    k = compute(track)
    strokes = segment(k.handle_cm)
    return catches_of(track) + [float(track.meta["t0"]) + float(k.t[strokes[-1].next_catch])]
