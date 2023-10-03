"""Generated print defects with a known QR and no saved receipt data."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import print_profile, steps
from quro import receipt_qr as q


def streaks():
    payload = b"thermal head alignment check " + bytes(range(110))
    code = segno.make_qr(payload, version=12, error="M", mask=3, boost_error=False)
    n = len(code.matrix)
    photo = q.render(code.matrix, 12)
    # Four printer elements per cell, each worn element leaves a white streak.
    missing = np.repeat(np.random.default_rng(7).random(n * 4) < 0.45, 3)
    inner = photo[48:-48, 48:-48]
    inner[:, missing] = 255
    corners = np.float32([[0, 0], [n, 0], [n, n], [0, n]]) * 12 + 48
    return cv2.GaussianBlur(photo, (5, 5), 0.85), (corners, n), payload, np.array(code.matrix)


class PrintProfileTests(unittest.TestCase):
    def test_flat_print_needs_no_second_marker_search(self):
        photo, grid, expected, matrix = streaks()
        with patch.object(print_profile, "_refit") as retry:
            result = print_profile.scan_profile(photo, [grid], [grid])
        retry.assert_not_called()
        self.assertEqual(result.value, expected)
        np.testing.assert_array_equal(result.repaired, matrix)

    def test_detect_markers_again_on_straightened_outline(self):
        photo, grid, expected, matrix = streaks()
        record = steps.Steps()
        with steps.recording(record):
            result = print_profile.scan_profile(photo, [], [grid])
        self.assertEqual(result.value, expected)
        np.testing.assert_array_equal(result.repaired, matrix)
        self.assertIsNotNone(record.flat)
        self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_uniform_columns_carry_no_information(self):
        samples = np.full((65, 65, 8), 27, np.float32)
        self.assertFalse(print_profile._scores(samples).any())
