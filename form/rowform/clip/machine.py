"""The rowing machine's outline, traced by hand once per camera placement, and where it sits in a picture.

Outlines live in `sessions/machine/`, git-ignored with the rest of the sessions: `<name>.json` holds the
polygons in the pixels of the picture they were traced on, and `<name>.still.png` the piece of that picture the
rower never enters. Finding that piece again says whether a row was filmed from the same placement, and by how
much the camera has moved since.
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
MATCH = 0.6  # normalised correlation below which the picture is from another placement


@dataclass
class Outline:
    name: str
    parts: list[dict]  # {"name", "kind": "fixed" | "seat", "poly": [[x, y], ...]}
    still: tuple[int, int, int, int]
    piece: np.ndarray  # gray

    def shift(self, image: np.ndarray, around: tuple[int, int] = (0, 0),
              reach: int = SEARCH_PX) -> tuple[int, int, float]:
        """(dx, dy, score): where the still piece is in `image`, against where it was traced."""
        x0, y0, x1, y1 = self.still
        h, w = image.shape[:2]
        left, top = max(x0 + around[0] - reach, 0), max(y0 + around[1] - reach, 0)
        right, bottom = min(x1 + around[0] + reach, w), min(y1 + around[1] + reach, h)
        area = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        if area.shape[0] < self.piece.shape[0] or area.shape[1] < self.piece.shape[1]:
            return 0, 0, 0.0
        scores = cv2.matchTemplate(area, self.piece, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        return left + x - x0, top + y - y0, float(score)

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


def load(sessions_dir: Path) -> list[Outline]:
    out = []
    for path in sorted((Path(sessions_dir) / FOLDER).glob("*.json")):
        spec = json.loads(path.read_text())
        piece = cv2.imread(str(path.with_suffix(".still.png")), cv2.IMREAD_GRAYSCALE)
        if piece is None:
            continue
        out.append(Outline(path.stem, spec["parts"], tuple(spec["still"]), piece))
    return out


def best(outlines: list[Outline], image: np.ndarray) -> tuple[Outline, int, int] | None:
    """The outline traced from this picture's placement, with the camera's shift since; None when none matches."""
    found = [(o, *o.shift(image)) for o in outlines]
    found = [f for f in found if f[3] >= MATCH]
    if not found:
        return None
    outline, dx, dy, _ = max(found, key=lambda f: f[3])
    return outline, dx, dy


def save(sessions_dir: Path, name: str, spec: dict, image: np.ndarray) -> Path:
    """Keeps a traced outline with the still piece of the picture it was traced on."""
    parts = spec.get("parts") or []
    if not parts or any(p.get("kind") not in ("fixed", "seat") or len(p.get("poly", [])) < 3 for p in parts):
        raise ValueError('an outline needs "parts", each with "kind" fixed or seat and a "poly" of 3 or more points')
    x0, y0, x1, y1 = still = tuple(spec.get("still", STILL))
    folder = Path(sessions_dir) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    cv2.imwrite(str(path.with_suffix(".still.png")), cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    path.write_text(json.dumps({**spec, "still": list(still)}, indent=1))
    return path
