"""The ChArUco board the captain holds, and the picture to print.

The board is 6 x 4 squares of 40 mm on a Letter page (216 x 279 mm), landscape. The
two cameras sit about 135 degrees apart around the rower, so one board must be seen
from both at a steep angle: big squares and 4x4-bit markers keep the corners
readable there. The scale bar lets a person check the printout was not shrunk to fit:
the rig's distances are in metres only if the squares really are 40 mm.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

COLUMNS, ROWS = 6, 4
SQUARE_M, MARKER_M = 0.040, 0.030
DPI = 300
PAGE_MM = (279.4, 215.9)  # Letter, landscape
DICTIONARY = cv2.aruco.DICT_4X4_50
SCALE_BAR_MM = 100.0


def make_board() -> "cv2.aruco.CharucoBoard":
    return cv2.aruco.CharucoBoard((COLUMNS, ROWS), SQUARE_M, MARKER_M, cv2.aruco.getPredefinedDictionary(DICTIONARY))


def _px(mm: float) -> int:
    return int(round(mm / 25.4 * DPI))


def render_page() -> np.ndarray:
    """The whole printable page, 300 dpi: the board centred, a 100 mm scale bar and print instructions."""
    board = make_board()
    side = (COLUMNS * SQUARE_M * 1000, ROWS * SQUARE_M * 1000)
    page = np.full((_px(PAGE_MM[1]), _px(PAGE_MM[0])), 255, np.uint8)
    img = board.generateImage((_px(side[0]), _px(side[1])), marginSize=0, borderBits=1)
    x0 = (page.shape[1] - img.shape[1]) // 2
    y0 = _px(14)
    page[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    bar_y = y0 + img.shape[0] + _px(10)
    bar_x = x0
    page[bar_y:bar_y + _px(1.5), bar_x:bar_x + _px(SCALE_BAR_MM)] = 0
    for mm in (0, SCALE_BAR_MM):
        page[bar_y - _px(3):bar_y + _px(4.5), bar_x + _px(mm) - 2:bar_x + _px(mm) + 2] = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        f"Rowing camera calibration board: {COLUMNS} x {ROWS} squares of {SQUARE_M * 1000:.0f} mm.",
        f"Print at 100% (Actual size), not Fit to page. The bar above must measure {SCALE_BAR_MM:.0f} mm.",
        "Glue it flat on stiff card or a clipboard. Hold it flat, not curled.",
    ]
    for i, text in enumerate(lines):
        cv2.putText(page, text, (x0, bar_y + _px(12 + 7 * i)), font, 0.9, 0, 2, cv2.LINE_AA)
    cv2.putText(page, f"{SCALE_BAR_MM:.0f} mm", (bar_x + _px(SCALE_BAR_MM) + _px(4), bar_y + _px(2)), font, 0.9, 0, 2,
                cv2.LINE_AA)
    return page


def write_page(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", render_page(), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("could not encode the board page")
    # pHYs makes a PNG print at its real size: OpenCV writes none, so the dpi is added to the file.
    path.write_bytes(_with_dpi(buf.tobytes(), DPI))
    return path


def _with_dpi(png: bytes, dpi: int) -> bytes:
    import struct
    import zlib

    per_m = int(round(dpi / 0.0254))
    data = struct.pack(">IIB", per_m, per_m, 1)
    chunk = struct.pack(">I", len(data)) + b"pHYs" + data + struct.pack(">I", zlib.crc32(b"pHYs" + data))
    ihdr_end = 8 + 8 + 13 + 4
    return png[:ihdr_end] + chunk + png[ihdr_end:]
