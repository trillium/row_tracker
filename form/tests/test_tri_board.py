"""Intent (ROT-27, captain's 3D answer): prepare the printed ChArUco board for the captain to hold."""

import struct

import cv2
import numpy as np

from rowform.tri.board import COLUMNS, DPI, ROWS, render_page, write_page
from rowform.tri.calibrate import detect


def test_the_page_prints_at_letter_size_with_40_mm_squares():
    page = render_page()
    assert page.shape == (round(215.9 / 25.4 * 300), round(279.4 / 25.4 * 300))  # typed: Letter at 300 dpi
    rows, _ = np.nonzero(page < 128)
    row = page[rows.min() + 10]  # just under the board's top edge: the top-left square is its first black run
    run = row[int(np.argmax(row < 128)):]
    first_square_px = int(np.argmax(run >= 128))
    assert abs(first_square_px / DPI * 25.4 - 40.0) < 0.2


def test_the_png_declares_300_dpi_so_a_print_dialog_keeps_its_size(tmp_path):
    data = write_page(tmp_path / "b.png").read_bytes()
    at = data.index(b"pHYs")
    per_m_x, per_m_y, unit = struct.unpack(">IIB", data[at + 4:at + 13])
    assert unit == 1 and round(per_m_x * 0.0254) == 300 == round(per_m_y * 0.0254)


def test_opencv_finds_the_board_on_the_printed_page_and_when_it_is_tilted_60_degrees():
    page = cv2.cvtColor(render_page(), cv2.COLOR_GRAY2BGR)
    flat = detect(page, 0.0)
    assert flat is not None and len(flat.ids) >= 0.8 * (COLUMNS - 1) * (ROWS - 1)
    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    squeeze = w * (1 - np.cos(np.radians(60))) / 2  # a page turned 60 degrees about its vertical axis, roughly
    dst = np.float32([[squeeze, h * 0.15], [w - squeeze, 0], [w - squeeze, h], [squeeze, h * 0.85]])
    tilted = cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255))
    found = detect(cv2.resize(tilted, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA), 0.0)
    assert found is not None and len(found.ids) >= 0.8 * (COLUMNS - 1) * (ROWS - 1)
