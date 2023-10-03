"""Tests for dense codes smeared by motion blur on bent paper."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import smeared_grid, steps
from quro import receipt_qr as q


def smeared(version=24, length=15, bend=0.01, seed=7):
    """A code on paper that sags in the middle, smeared diagonally.

    Returns the photo, the payload, the matrix and the outer corners of a plain
    perspective through the corners, which the bend makes inaccurate inside.
    """
    rng = np.random.default_rng(seed)
    # About 70 % of the H capacity of a large code; small ones hold only a few dozen bytes.
    payload = bytes(rng.integers(0, 256, 18 * version if version >= 10 else 40, dtype=np.uint8))
    code = segno.make_qr(payload, version=version, error="H", mask=2, boost_error=False)
    matrix = np.array(code.matrix, bool)
    n = len(matrix)
    cell, quiet = 10, 4
    flat = q.render(matrix, cell).astype(np.float32)
    side = flat.shape[0]
    # Bent paper: cells move sideways by up to `bend` of the width mid-height.
    y, x = np.mgrid[:side, :side].astype(np.float32)
    u = (y / side - 0.5)
    v = (x / side - 0.5)
    warped = cv2.remap(flat, x + bend * side * (1 - 4 * u * u) * (1 - 4 * v * v), y, cv2.INTER_LINEAR,
                       borderValue=255)
    kernel = np.zeros((length, length), np.float32)
    np.fill_diagonal(kernel[::-1], 1)
    smear = cv2.filter2D(warped, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    small = cv2.resize(smear, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    photo = np.clip(40 + small * 0.72 + rng.normal(0, 3, small.shape), 0, 255).astype(np.uint8)
    start, end = quiet * cell / 2 - 0.5, (quiet + n) * cell / 2 - 0.5
    corners = np.float32([[start, start], [end, start], [end, end], [start, end]])
    return photo, payload, matrix, corners


class SmearedGridTests(unittest.TestCase):
    def test_bent_and_smeared_dense_code(self):
        photo, expected, matrix, corners = smeared()
        n = len(matrix)
        record = steps.Steps()
        with steps.recording(record):
            read = smeared_grid.scan_smeared(photo, [(corners, n)])
        self.assertIsNotNone(read)
        self.assertEqual(read.value, expected)
        np.testing.assert_array_equal(read.repaired, matrix)
        self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_the_bent_grid_beats_one_perspective(self):
        photo, _, matrix, corners = smeared()
        n = len(matrix)
        pattern = q.known_patterns(n)
        known = pattern != 2
        bent = smeared_grid.bent_centres(photo, corners, n, 2)
        y, x = np.mgrid[:n, :n].astype(np.float32)
        to_photo = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5],
                                                           [-0.5, n - 0.5]]), corners)
        flat = cv2.perspectiveTransform(np.stack([x, y], -1).reshape(-1, 1, 2), to_photo).reshape(n, n, 2)
        errors = []
        for centres in (flat, bent):
            scores = smeared_grid.equalised(smeared_grid.neighbourhood(photo, centres, 2), pattern)
            errors.append(np.mean((scores > 0)[known] != (pattern[known] == 1)))
        self.assertLess(errors[1], errors[0] / 2)

    def test_heavy_blur_needs_the_equaliser(self):
        # Half a cell of Gaussian blur on a version 13 code: the other passes give up.
        code = segno.make_qr(b"x" * 40, version=13, error="L", boost_error=False)
        cell = 8
        image = q.render(code.matrix, cell).astype(np.float32) / 255
        ink = 1 - cv2.GaussianBlur(image, (0, 0), 0.5 * cell)
        noise = np.random.default_rng(3).normal(0, 5, image.shape)
        photo = np.clip(190 - 120 * ink + noise, 0, 255).astype(np.uint8)
        with patch.object(smeared_grid, "scan_smeared", return_value=None):
            with self.assertRaises(ValueError):
                q.recover(photo)
        data, _ = q.recover(photo)
        self.assertEqual(data, b"x" * 40)

    def test_small_codes_are_left_to_other_passes(self):
        photo, _, matrix, corners = smeared(version=5, length=3, bend=0)
        self.assertIsNone(smeared_grid.scan_smeared(photo, [(corners, len(matrix))]))

    def test_fits_must_agree_on_every_module(self):
        photo, expected, matrix, corners = smeared()
        first = q.MatrixRead(expected, matrix, matrix)
        other = q.MatrixRead(expected, matrix, ~matrix)
        reads = iter([(first, None), (other, None)])
        with patch.object(smeared_grid, "_reads", return_value=reads):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                smeared_grid.scan_smeared(photo, [(corners, len(matrix))])


if __name__ == "__main__":
    unittest.main()
