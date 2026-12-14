"""Draws the tracked side of the body and a status panel onto video frames."""

from __future__ import annotations

import numpy as np

_BONES = [
    ("shoulder", "elbow"),
    ("elbow", "wrist"),
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
]

GREEN = (80, 200, 80)
RED = (60, 60, 230)
GREY = (200, 200, 200)
YELLOW = (40, 210, 240)


def draw_pose(frame: np.ndarray, points: dict[str, np.ndarray], color=YELLOW) -> None:
    """points maps joint name (without side) to an (x, y) pixel array."""
    import cv2

    for a, b in _BONES:
        pa, pb = points.get(a), points.get(b)
        if pa is None or pb is None or not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue
        cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb), color, 3, cv2.LINE_AA)
    for p in points.values():
        if p is not None and np.all(np.isfinite(p)):
            cv2.circle(frame, tuple(int(v) for v in p), 5, (255, 255, 255), -1, cv2.LINE_AA)


def draw_panel(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    """Text lines on a dark box in the top-left corner, sized to the frame."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    # About 30 lines of text fit the frame height, readable from a rower's seat.
    scale = max(0.5, frame.shape[0] / 1100.0)
    thick = max(1, int(round(2 * scale)))
    sizes = [cv2.getTextSize(text, font, scale, thick)[0] for text, _ in lines]
    line_h = int(max((h for _, h in sizes), default=10) * 1.8)
    pad = int(10 * scale)
    width = max((w for w, _ in sizes), default=0) + 2 * pad
    height = line_h * len(lines) + pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (min(width, frame.shape[1]), height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, dst=frame)
    for i, (text, color) in enumerate(lines):
        y = line_h * (i + 1) - int(line_h * 0.25)
        cv2.putText(frame, text, (pad, y), font, scale, color, thick, cv2.LINE_AA)


def side_points(xy_frame: np.ndarray, joint_names: list[str], side: str) -> dict[str, np.ndarray]:
    out = {}
    for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"):
        out[j] = xy_frame[joint_names.index(f"{side}_{j}")]
    return out
