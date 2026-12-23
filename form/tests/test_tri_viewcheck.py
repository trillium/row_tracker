"""Intent: a laptop that was moved since the last row is not read as if it still stood there. Each camera's room is
matched against its picture from when it was last placed. The picture is a real frame of the Navy rowing video."""

import cv2
import numpy as np
import pytest

from conftest import FIXTURES
from rowform.tri import viewcheck as vc


@pytest.fixture(scope="module")
def room():
    return cv2.imread(str(FIXTURES / "navy-finish.jpg"))


def shifted(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REFLECT)


def test_a_room_moved_10_px_reads_10_px_and_an_unmoved_one_reads_nothing(room):
    ref = vc.reference_from(room)
    assert vc.measure(ref, room).shift_px == pytest.approx(0.0, abs=0.5)
    got = vc.measure(ref, shifted(room, 8, 6))  # typed: the hypotenuse of 8 and 6
    assert got.shift_px == pytest.approx(10.0, abs=1.0) and got.moved


def test_a_rower_sitting_where_the_room_was_empty_does_not_count_as_a_move(room):
    ref = vc.reference_from(room)
    sitting = room.copy()
    h, w = room.shape[:2]
    sitting[h // 5:4 * h // 5, w // 3:2 * w // 3] = np.random.default_rng(0).integers(0, 255, (3 * h // 5 + 0, w // 3, 3))
    got = vc.measure(ref, sitting)
    assert not got.moved and got.shift_px is not None and got.shift_px < vc.SHIFT_PX


def test_a_dark_or_blank_picture_says_it_cannot_tell_rather_than_moved(room):
    ref = vc.reference_from(room)
    got = vc.measure(ref, np.zeros_like(room))
    assert got.shift_px is None and not got.moved


def test_references_survive_the_file(room, tmp_path):
    ref = vc.reference_from(room)
    vc.save_references(tmp_path / "r.npz", {"side": ref})
    back = vc.load_references(tmp_path / "r.npz")["side"]
    assert back.size == ref.size and np.array_equal(back.desc, ref.desc)
    assert vc.load_references(tmp_path / "none.npz") == {}
