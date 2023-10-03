"""Tests for dense codes with dead print-head lines and a torn edge."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import dead_lines, steps
from quro import receipt_qr as q

DOTS = 3  # print-head dots per module
PIXELS = 2  # photo pixels per dot


def printed(version=15, dead_modules=(), dead_dots=(), torn_rows=0, seed=4):
    """A receipt code printed by a head with dead dots, photographed flat.

    dead_modules lose all dots of those module columns; dead_dots are single
    dot columns. torn_rows of the bottom are replaced by a dark table.
    """
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, 30 * version, dtype=np.uint8))
    code = segno.make_qr(payload, version=version, error="L", mask=5, boost_error=False)
    matrix = np.array(code.matrix, bool)
    n = len(matrix)
    dots = np.kron(np.pad(matrix, 4), np.ones((DOTS, DOTS), bool))
    for column in dead_modules:
        dots[:, (4 + column) * DOTS:(5 + column) * DOTS] = False
    for dot in dead_dots:
        dots[:, 4 * DOTS + dot] = False
    image = np.where(dots, 70.0, 225.0)
    image = cv2.resize(image, None, fx=PIXELS, fy=PIXELS, interpolation=cv2.INTER_NEAREST)
    scale = DOTS * PIXELS
    if torn_rows:
        y, x = np.indices(image.shape)
        edge = scale * (4 + n - torn_rows + 0.4 * np.sin(x / 23))
        image = np.where(y > edge, 50 + 8 * np.sin(x / 31), image)
    image = cv2.GaussianBlur(image, (0, 0), 0.7) + rng.normal(0, 3, image.shape)
    photo = np.clip(image, 0, 255).astype(np.uint8)
    corners = np.float32([[4, 4], [4 + n, 4], [4 + n, 4 + n], [4, 4 + n]]) * scale - 0.5
    return photo, payload, matrix, corners


class DeadLineTests(unittest.TestCase):
    def test_dead_lines_partial_dots_and_a_torn_edge(self):
        photo, expected, matrix, corners = printed(
            dead_modules=(9, 23, 40, 58), dead_dots=(31, 100, 101, 160, 215), torn_rows=3)
        n = len(matrix)
        record = steps.Steps()
        with steps.recording(record):
            read = dead_lines.scan_dead_lines(photo, [(corners, n)])
        self.assertIsNotNone(read)
        self.assertEqual(read.value, expected)
        np.testing.assert_array_equal(read.repaired, matrix)
        self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_rotated_photo_with_streaks_along_rows(self):
        photo, expected, matrix, corners = printed(dead_modules=(12, 33), dead_dots=(70, 71, 140))
        n = len(matrix)
        turned = np.rot90(photo).copy()
        # The same outer corners, as they land in the turned photo.
        width = photo.shape[1]
        turned_corners = np.float32([[y, width - 1 - x] for x, y in corners])
        turned_corners = np.roll(turned_corners, -1, axis=0)
        read = dead_lines.scan_dead_lines(turned, [(turned_corners, n)])
        self.assertIsNotNone(read)
        self.assertEqual(read.value, expected)

    def test_too_many_dead_lines_are_refused(self):
        photo, _, matrix, corners = printed(dead_modules=tuple(range(9, 80, 4)))
        self.assertIsNone(dead_lines.scan_dead_lines(photo, [(corners, len(matrix))]))

    def test_layouts_must_agree_on_every_module(self):
        photo, expected, matrix, corners = printed(dead_modules=(12,))
        first = q.MatrixRead(expected, matrix, matrix)
        other = q.MatrixRead(expected, matrix, ~matrix)
        zero = np.zeros((len(matrix), len(matrix)), np.float32)
        reads = iter([(first, zero, zero, 0, 1), (other, zero, zero, 0, 1)])
        with patch.object(dead_lines, "_reads", return_value=reads):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                dead_lines.scan_dead_lines(photo, [(corners, len(matrix))])

    def test_block_solver_finds_two_wrong_visible_bits(self):
        code = segno.make_qr(b"block solver", version=5, error="L", mask=1, boost_error=False)
        matrix = np.array(code.matrix, bool)
        n = len(matrix)
        rows, cols = dead_lines._module_order(5)
        blocks, parity = dead_lines._blocks(5, 1)
        flips = dead_lines.MASKS[1](rows, cols)
        index = (8 * np.asarray(blocks[0])[:, None] + np.arange(8)).ravel()
        truth = (matrix[rows[index], cols[index]] ^ flips[index]).astype(np.uint8)
        damaged = truth.copy()
        erased = np.zeros(len(truth), bool)
        erased[10:60] = True
        damaged[erased] = 0
        damaged[[100, 300]] ^= 1  # two wrong bits outside the erasures
        solved = dead_lines.solve_block(damaged, erased, parity)
        np.testing.assert_array_equal(solved, truth)
        self.assertEqual(n, 37)


if __name__ == "__main__":
    unittest.main()
