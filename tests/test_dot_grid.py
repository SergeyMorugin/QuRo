"""Printed codes with sparse surviving dots and no readable finder squares."""
import unittest

import cv2
import numpy as np
import segno
import zxingcpp as zx

from quro import dot_grid, steps
from quro import receipt_qr as q


def striped_photo(version, dots, mask, loss, *, corrupt=False):
    rng = np.random.default_rng(238)
    value = rng.bytes(8 * version)
    code = segno.make_qr(value, version=version, error="L", mask=mask, mode="byte", boost_error=False)
    matrix = np.asarray(code.matrix, bool)
    n = len(matrix)
    printed = matrix.copy()
    if corrupt:
        data = ~q.fixed_modules(n)
        printed[data] = rng.integers(0, 2, data.sum())

    # Each column has at least one live dot, except for the fully lost
    # columns. A dead dot stays blank over the whole length of the paper.
    columns = np.arange(1, n - 1)
    rng.shuffle(columns)
    live = rng.random((n, dots)) < 0.24
    live[np.arange(n), rng.integers(dots, size=n)] = True
    live[columns[:int(n * loss)]] = False
    marks = np.repeat(printed, dots, axis=1) & live.ravel()
    pitch = dots * 3
    marks = np.repeat(np.repeat(marks, pitch, axis=0), 3, axis=1)
    paper = np.where(np.pad(marks, 4 * pitch), 54., 210.)
    gray = cv2.GaussianBlur(paper, (5, 5), 0.85) + rng.normal(0, 2, paper.shape)
    corners = np.float32([[4, 4], [n + 4, 4], [n + 4, n + 4], [4, n + 4]]) * pitch - 0.5
    return gray.clip(0, 255).astype(np.uint8), value, matrix, corners


class DotGridTests(unittest.TestCase):
    def test_recovers_binary_payload_and_exact_printed_matrix(self):
        gray, expected, matrix, _ = striped_photo(8, 3, 4, 0.19)
        record = steps.Steps()
        value, png = q.recover(gray, record)
        self.assertEqual(value, expected)
        copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(copy).bytes, expected)
        np.testing.assert_array_equal(copy, q.render(matrix))
        self.assertIn("repair", [step["key"] for step in record.frames])

    def test_rotated_outline_split_by_blank_stripes(self):
        for version, dots, mask in [(15, 4, 0), (17, 6, 7)]:
            with self.subTest(version=version, dots=dots):
                gray, expected, matrix, corners = striped_photo(version, dots, mask, 0.1)
                # A contour search missed the first six columns of print.
                corners[[0, 3], 0] += 6 * dots * 3
                rotated = np.float32([[y, len(gray) - 1 - x] for x, y in corners])
                grid = (18, np.roll(rotated, -1, axis=0), len(matrix), True)
                result = dot_grid.scan_dots(np.rot90(gray).copy(), [grid])
                self.assertIsNotNone(result)
                self.assertEqual(result.value, expected)
                np.testing.assert_array_equal(result.repaired, matrix)

    def test_too_much_loss_and_inconsistent_data_leave_no_repair(self):
        for loss, corrupt in [(0.32, False), (0.1, True)]:
            with self.subTest(loss=loss, corrupt=corrupt):
                gray, _, matrix, corners = striped_photo(12, 5, 1, loss, corrupt=corrupt)
                record = steps.Steps()
                with steps.recording(record):
                    self.assertIsNone(dot_grid.scan_dots(gray, [(18, corners, len(matrix), False)]))
                self.assertEqual(record.frames, [])
