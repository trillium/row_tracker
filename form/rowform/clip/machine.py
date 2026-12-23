"""The rowing machine's outline, traced by hand once per camera placement, and where it sits in a picture.

Outlines live in `sessions/machine/`, git-ignored with the rest of the sessions: `<name>.json` holds the
polygons in the pixels of the picture they were traced on, `<name>.still.png` the piece of that picture the rower
never enters, and `<name>.anchor.png` the piece around one fixed part of the machine. Finding the still piece says
whether a row was filmed from the same placement. It does not say where the machine is: a camera set down again
turns a little, and the machine shifts on the floor, so the far corner of the room and the machine move by
different amounts (13 px apart after one real move). The outline therefore follows the anchor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FOLDER = "machine"
STILL = (1040, 90, 1240, 260)  # x0, y0, x1, y1: the ceiling beams and door at the top right
SEARCH_PX = 120  # how far a nudged laptop is followed
ANCHOR_SEARCH_PX = 40  # how far the machine may sit from where the room's shift puts it
ANCHOR_PAD = 6
MATCH = 0.6  # normalised correlation below which a piece is not found


@dataclass
class Outline:
    name: str
    parts: list[dict]  # {"name", "kind": "fixed" | "seat", "poly": [[x, y], ...]}
    still: tuple[int, int, int, int]
    piece: np.ndarray  # gray
    anchor: tuple[int, int, int, int]
    anchor_piece: np.ndarray  # gray

    def room_shift(self, image: np.ndarray, around: tuple[int, int] = (0, 0),
                   reach: int = SEARCH_PX) -> tuple[int, int, float]:
        """(dx, dy, score): where the still corner is in `image`, against where it was traced."""
        return _find(image, self.piece, self.still, around, reach)

    def machine_shift(self, image: np.ndarray, around: tuple[int, int],
                      reach: int = ANCHOR_SEARCH_PX) -> tuple[int, int]:
        """(dx, dy) of the machine; `around` itself where the anchor is covered or out of the picture."""
        dx, dy, score = _find(image, self.anchor_piece, self.anchor, around, reach)
        return (dx, dy) if score >= MATCH else around

    def masks(self, shape, dx: int = 0, dy: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(fixed parts, seat path) as soft masks, moved by (dx, dy). The fixed parts show whatever the camera
        sees there; the seat path only where it differs from the room."""
        out = []
        for kind in ("fixed", "seat"):
            mask = np.zeros(shape, np.uint8)
            for part in self.parts:
                if part["kind"] == kind:
                    cv2.fillPoly(mask, [np.array(part["poly"], np.int32) + (dx, dy)], 1)
            out.append(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5))
        return out[0], out[1]


def _find(image: np.ndarray, piece: np.ndarray, box, around, reach: int) -> tuple[int, int, float]:
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    left, top = max(x0 + around[0] - reach, 0), max(y0 + around[1] - reach, 0)
    right, bottom = min(x1 + around[0] + reach, w), min(y1 + around[1] + reach, h)
    if bottom - top < piece.shape[0] or right - left < piece.shape[1]:
        return 0, 0, 0.0
    area = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, piece, cv2.TM_CCOEFF_NORMED))
    return left + x - x0, top + y - y0, float(score)


def load(sessions_dir: Path) -> list[Outline]:
    out = []
    for path in sorted((Path(sessions_dir) / FOLDER).glob("*.json")):
        spec = json.loads(path.read_text())
        pieces = [cv2.imread(str(path.with_suffix(f".{kind}.png")), cv2.IMREAD_GRAYSCALE) for kind in ("still", "anchor")]
        if any(p is None for p in pieces):
            continue
        out.append(Outline(path.stem, spec["parts"], tuple(spec["still"]), pieces[0],
                           tuple(spec["anchor_box"]), pieces[1]))
    return out


def best(outlines: list[Outline], image: np.ndarray) -> tuple[Outline, int, int] | None:
    """The outline traced from this picture's placement, with the room's shift since; None when none matches."""
    found = [(o, *o.room_shift(image)) for o in outlines]
    found = [f for f in found if f[3] >= MATCH]
    if not found:
        return None
    outline, dx, dy, _ = max(found, key=lambda f: f[3])
    return outline, dx, dy


def save(sessions_dir: Path, name: str, spec: dict, image: np.ndarray) -> Path:
    """Keeps a traced outline with the pieces of the picture it was traced on. The anchor is the fixed part
    named by "anchor", else the last fixed part listed."""
    parts = spec.get("parts") or []
    if not parts or any(p.get("kind") not in ("fixed", "seat") or len(p.get("poly", [])) < 3 for p in parts):
        raise ValueError('an outline needs "parts", each with "kind" fixed or seat and a "poly" of 3 or more points')
    fixed = [p for p in parts if p["kind"] == "fixed" and p.get("name") == spec.get("anchor", p.get("name"))]
    if not fixed:
        raise ValueError('an outline needs a "fixed" part to follow the machine by (the one "anchor" names)')
    h, w = image.shape[:2]
    points = np.array(fixed[-1]["poly"])
    low = np.maximum(points.min(axis=0) - ANCHOR_PAD, 0)
    high = np.minimum(points.max(axis=0) + ANCHOR_PAD, (w, h))
    boxes = {"still": tuple(spec.get("still", STILL)), "anchor": (int(low[0]), int(low[1]), int(high[0]), int(high[1]))}
    folder = Path(sessions_dir) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    for kind, (x0, y0, x1, y1) in boxes.items():
        cv2.imwrite(str(path.with_suffix(f".{kind}.png")), cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    path.write_text(json.dumps({**spec, "still": list(boxes["still"]), "anchor_box": list(boxes["anchor"])}, indent=1))
    return path
