"""A check of the clocks against the rowing itself: the microphone hears the flywheel faintly under the speech.

The flywheel is loudest as a drive ends, about when the PM5 counts the stroke, and fades through the recovery.
Each sound band of every clip is compared with that shape, laid at the PM5's stroke times and moved by one
offset for the whole row. The match is weak under speech, so it answers only when most bands name the same
offset, each half of the sound names it too, and it beats every match found where the strokes cannot line up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..join.pm5 import PM5Stroke, hub_times

HOP_S = 0.05
BANDS_HZ = np.geomspace(80, 7500, 7)
MAX_LAG_S = 6.0
AGREE_S = 0.25
AGREE_BANDS = 4  # of 6
MIN_SOUND_S = 60.0
# A stretch shorter than two strokes cannot show their shape; on a real row the many short commands drowned
# the match that the dictations found.
MIN_STRETCH_S = 5.0
# The halves are alternate blocks of this length (about ten strokes), so one long dictation is split too. On a
# real row, chance alone beat every other test and would have moved the clips 0.6 s; its halves disagreed.
BLOCK_S = 30.0
DECAY_S = 2.0  # how fast a flywheel's sound fades with no pull
NULL_SHIFTS_S = np.arange(40.0, 640.0, 2 * MAX_LAG_S + 3)  # each side: offsets no clock is wrong by
GRID_S = 0.02


@dataclass
class StrokeFit:
    offset_s: float  # add to a clip's time on the hub's clock to lay it on the strokes
    r: float
    chance_r: float  # the best match found at offsets no clock is wrong by
    bands: int  # how many of the sound bands name this offset


def envelopes(audio: np.ndarray, rate: int) -> np.ndarray:
    """(frames, bands) log energy of the sound, one frame each HOP_S."""
    n = int(rate * HOP_S)
    if len(audio) < n:
        return np.zeros((0, len(BANDS_HZ) - 1))
    frames = audio[:len(audio) // n * n].reshape(-1, n) * np.hanning(n)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    hz = np.fft.rfftfreq(n, 1 / rate)
    return np.stack([np.log(power[:, (hz >= a) & (hz < b)].sum(axis=1) + 1e-9)
                     for a, b in zip(BANDS_HZ, BANDS_HZ[1:])], axis=1)


def flywheel(strokes: list[PM5Stroke]) -> tuple[float, np.ndarray]:
    """(its first moment on the hub's clock, how loud the flywheel should be every GRID_S from then)."""
    times = np.array(hub_times(strokes))
    order = np.argsort(times)
    drives = np.array([dict(s.detail).get("drive_time_s") or 0.8 for s in strokes], float)[order]
    times = times[order]
    start = times[0] - MAX_LAG_S
    grid = start + np.arange(int((times[-1] + MAX_LAG_S - start) / GRID_S) + 1) * GRID_S
    out = np.zeros(len(grid))
    for t, drive in zip(times, np.clip(drives, 0.3, 2.0)):
        rise = (grid > t - drive) & (grid <= t)
        out[rise] = np.maximum(out[rise], (grid[rise] - t + drive) / drive)
        fade = (grid > t) & (grid <= t + 5 * DECAY_S)
        out[fade] = np.maximum(out[fade], np.exp(-(grid[fade] - t) / DECAY_S))
    return float(start), out


def fit(sounds: list[tuple[float, np.ndarray]], rate: int, strokes: list[PM5Stroke]) -> StrokeFit | None:
    """`sounds` are unbroken stretches as (hub seconds of the first sample, samples). None where the sound
    does not line up with the strokes better than chance."""
    if len(strokes) < 10:
        return None
    start, shape = flywheel(strokes)
    heard, when, group = [], [], []
    for i, (at, audio) in enumerate(sounds):
        if len(audio) < rate * MIN_STRETCH_S:
            continue
        env = envelopes(audio, rate)
        heard.append(env - env.mean(axis=0))
        when.append(at + (np.arange(len(env)) + 0.5) * HOP_S)
        group.append(np.full(len(env), len(group)))
    if not heard or sum(map(len, when)) * HOP_S < MIN_SOUND_S:
        return None
    heard, when, group = np.concatenate(heard), np.concatenate(when), np.concatenate(group)
    counts = np.bincount(group)
    lags = np.arange(-MAX_LAG_S, MAX_LAG_S + HOP_S / 2, HOP_S)

    def match(shift: float, part: np.ndarray | slice = slice(None)) -> np.ndarray:
        """(lags, bands) correlation with every stretch's own level taken off both, over the frames in `part`."""
        sound = heard[part]
        norms = np.sqrt((sound ** 2).sum(axis=0)) + 1e-12
        out = np.zeros((len(lags), heard.shape[1]))
        for j, lag in enumerate(lags):
            at = ((when + shift + lag - start) / GRID_S).round().astype(int)
            wanted = np.where((at >= 0) & (at < len(shape)), shape[at.clip(0, len(shape) - 1)], 0.0)
            wanted = (wanted - (np.bincount(group, wanted) / counts)[group])[part]
            out[j] = wanted @ sound / (norms * (np.sqrt(wanted @ wanted) + 1e-12))
        return out

    found = match(0.0)
    mean = found.mean(axis=1)
    best = int(mean.argmax())
    bands = int((np.abs(lags[found.argmax(axis=0)] - lags[best]) <= AGREE_S).sum())
    if bands < AGREE_BANDS:
        return None
    even = (when // BLOCK_S) % 2 == 0
    for half in (even, ~even):
        if not half.any() or abs(lags[match(0.0, half).mean(axis=1).argmax()] - lags[best]) > AGREE_S:
            return None
    chance = max(float(match(s).mean(axis=1).max()) for side in (-1, 1) for s in side * NULL_SHIFTS_S)
    if mean[best] <= chance:
        return None
    return StrokeFit(round(float(lags[best]), 2), float(mean[best]), chance, bands)
