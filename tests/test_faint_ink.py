"""Synthetic glare over a patch of thermal print."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import faint_ink, steps
from quro import receipt_qr as q


class FaintInkTests(unittest.TestCase):
    def test_patchy_highlights_restore_original_matrix(self):
        expected = b"faint regression print"
        code = segno.make_qr(expected, version=4, error="M", mask=0, boost_error=False)
        n = len(code.matrix)
        ink = q.render(code.matrix, 20) < 128
        # Near the fold some black cells are nearly white. Others vanish.
        patchy = np.random.default_rng(2).random((11, n)) < 0.55
        darkness = np.full(ink.shape, 175, np.uint8)
        darkness[80:300, 80:-80] = np.repeat(np.repeat(np.where(patchy, 0, 36), 20, 0), 20, 1)
        gray = cv2.GaussianBlur(255 - ink * darkness, (9, 9), 1.5)
        edge = 80 + n * 20
        corners = np.float32([[80, 80], [edge, 80], [edge, edge], [80, edge]])
        for turn in (0, 1):
            record = steps.Steps()
            with self.subTest(turn=turn), steps.recording(record):
                alignment = q.align_faded(np.rot90(q.normalize_faded(gray), turn))
                read = faint_ink.scan_faint(gray, [(corners, n, turn, alignment)])
                self.assertEqual(read.value, expected)
                np.testing.assert_array_equal(read.repaired, code.matrix)
                self.assertGreater(np.count_nonzero(read.matrix != read.repaired), 30)
                self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_uniform_paper_skips_full_size_filter(self):
        gray = np.full((400, 400), 215, np.uint8)
        corners = np.float32([[20, 20], [380, 20], [380, 380], [20, 380]])
        with patch.object(q, "residual_ink") as expensive:
            self.assertIsNone(faint_ink.scan_faint(gray, [(corners, 33, 0, None)]))
            expensive.assert_not_called()

    def test_conflicting_windows_rejected(self):
        def density(payload):
            code = segno.make_qr(payload, version=4, error="M", mask=3, boost_error=False)
            return np.asarray(code.matrix, np.float32) * 160

        a, b = density(b"one receipt"), density(b"another receipt")
        with patch.object(q, "sample_at_offsets", side_effect=[a, a, b]):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                faint_ink._repair(None, (0, None, None))
