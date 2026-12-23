"""The room average built from the row itself, how a picture differs from it, and the room check on the alpha."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from . import body

# A pixel's difference from the room, past its own flicker, below which it is room and above which it is not.
MATCH_LOW, MATCH_HIGH = 6.0, 16.0
BRIGHT = 235  # clipped highlights say nothing about how the exposure changed


def smoothstep(x, low: float, high: float):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Room:
    picture: np.ndarray  # BGR uint8; where the room was never seen, filled in from around it
    seen: np.ndarray  # bool: enough pictures showed the room here
    slack: np.ndarray  # float: each pixel's own flicker allowance

    def __post_init__(self) -> None:
        self._blurred = cv2.GaussianBlur(self.picture, (3, 3), 0).astype(np.float32)
        self.gray = cv2.cvtColor(self.picture, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def differences(self, image: np.ndarray, rower: np.ndarray) -> np.ndarray:
        """|picture - room| per pixel (the largest of the colours) less the flicker allowance, the room's
        brightness first matched to this picture's exposure away from the rower."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        usable = self.seen & (self.gray < BRIGHT) & (gray < BRIGHT) & ~rower
        ys, xs = np.nonzero(usable[::4, ::4])
        gain, offset = 1.0, 0.0
        if len(ys) > 500:
            x, y = self.gray[::4, ::4][ys, xs], gray[::4, ::4][ys, xs]
            for _ in range(2):
                gain, offset = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[0]
                residual = np.abs(y - (gain * x + offset))
                keep = residual < 3 * np.median(residual) + 1
                x, y = x[keep], y[keep]
        room = np.clip(gain * self._blurred + offset, 0, 255)
        diff = np.abs(cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32) - room).max(axis=2)
        return np.maximum(diff - self.slack, 0)


def average(pictures: Sequence[np.ndarray], rower: Sequence[np.ndarray]) -> Room:
    """The per-pixel median of `pictures`, each with the rower (a bool mask) left out."""
    pics, masks = np.stack(pictures), np.stack(rower)
    h, w = pics.shape[1:3]
    picture = np.zeros((h, w, 3), np.uint8)
    spread = np.zeros((h, w), np.float32)
    for y in range(0, h, 40):  # in strips: the whole stack as floats is several gigabytes
        block = pics[:, y:y + 40].astype(np.float32)
        block[masks[:, y:y + 40]] = np.nan
        with np.errstate(all="ignore"):
            median = _nanmedian(block)
            deviation = _nanmedian(np.abs(block - median[None])).max(axis=2)
        picture[y:y + 40] = np.clip(np.nan_to_num(median), 0, 255).astype(np.uint8)
        spread[y:y + 40] = np.nan_to_num(deviation)
    seen = (~masks).sum(axis=0) >= max(6, len(pics) // 30)
    picture = cv2.inpaint(picture, (~seen).astype(np.uint8), 9, cv2.INPAINT_TELEA)
    slack = cv2.dilate(2.5 * spread, np.ones((5, 5), np.uint8))
    return Room(picture, seen, slack)


def _nanmedian(block: np.ndarray) -> np.ndarray:
    """np.nanmedian over the first axis, without its per-pixel Python loop. All-NaN pixels stay NaN."""
    ordered = np.sort(block, axis=0)  # NaN sorts last
    count = (~np.isnan(block)).sum(axis=0)
    low = np.take_along_axis(ordered, np.maximum(count - 1, 0)[None] // 2, axis=0)[0]
    high = np.take_along_axis(ordered, (count // 2)[None], axis=0)[0]
    return (low + high) / 2


def check(alpha: np.ndarray, differences: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The matting model's alpha with what matches the room dropped. Kept whatever it matches: the body's
    solid core, and the thighs and shins at nine tenths of their width, or black clothes over a dark floor
    would go with the room."""
    shape = alpha.shape
    match = 1 - smoothstep(differences, MATCH_LOW, MATCH_HIGH)
    solid = cv2.erode((alpha > 0.9).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    near = cv2.dilate(body.drawn(points, shape), np.ones((15, 15), np.uint8)) > 0
    core = cv2.GaussianBlur((solid.astype(bool) & near).astype(np.float32), (0, 0), 2)
    legs = body.limbs(points, shape, body.THIGHS_AND_SHINS, scale=0.9).astype(np.float32)
    spared = np.maximum(core, cv2.GaussianBlur(legs, (0, 0), 2))
    return alpha * (1 - match * (1 - spared))
