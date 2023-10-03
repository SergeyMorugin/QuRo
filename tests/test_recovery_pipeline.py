"""Regression checks for the costlier retries and their acceptance rules."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno
import zxingcpp as zx

from quro import blur_grid, marker_grid
from quro import receipt_qr as q


class RecoveryPipelineTests(unittest.TestCase):
    def test_dense_closeup_with_changing_pitch_on_both_axes(self):
        expected = b"independent test payload-" + bytes(range(128))
        code = segno.make_qr(expected, version=18, error="L", mask=5, boost_error=False)
        n = len(code.matrix)
        side = n * 10
        y, x = np.mgrid[:side, :side].astype(np.float32) / side - 0.5
        u = 0.5 + x * (1.12 - 0.12 * y - 0.55 * y**2) + 0.08 * y
        v = 0.5 + y * 1.10 - 0.1 * x + 0.05 * y**2
        photo = cv2.remap(q.render(code.matrix, 10), (u * n + 4) * 10 - 0.5, (v * n + 4) * 10 - 0.5,
                          cv2.INTER_LINEAR, borderValue=255)
        photo = cv2.GaussianBlur(photo, (0, 0), 3)
        with patch.object(q, "scan_blurred_tiles", wraps=q.scan_blurred_tiles) as retry:
            data, png = q.recover(photo)
        self.assertIn(n, retry.call_args.args[1])
        self.assertEqual(data, expected)
        copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(copy).bytes, expected)

    def test_two_tile_alignments_cannot_repeat_a_single_vote(self):
        photo = np.full((210, 210), 127, np.uint8)
        first = q.MatrixRead(b"first", np.zeros((21, 21), np.uint8))
        other = q.MatrixRead(b"other", first.matrix)
        candidate = ([None] * 4, None, None)
        with (
            patch.object(blur_grid, "measure", return_value=[candidate, candidate]),
            patch.object(q, "read_marker_window") as read,
        ):
            read.side_effect = [first, None, None, None] * 2
            self.assertIsNone(q.scan_blurred_tiles(photo, [21]))
            read.side_effect = [first, None, None, None, other, other, None, None]
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                q.scan_blurred_tiles(photo, [21])

    def test_singletons_from_two_turns_need_a_new_window(self):
        first = q.MatrixRead(b"first", np.zeros((21, 21), np.uint8))
        other = q.MatrixRead(b"other", first.matrix)
        photo = q.render(first.matrix)
        grid = [(marker_grid._bounds(len(photo)), 21)]
        with (
            patch.object(q, "align_faded", return_value=(0, 0, 0)),
            patch.object(q, "faded_reads", return_value=[]),
            patch.object(q, "streaked_reads") as streaks,
        ):
            streaks.side_effect = [[first], [first], []]
            self.assertIsNone(q.read_faded_grids(photo, grid))
            self.assertEqual(streaks.call_args.kwargs["windows"], ((19, 11),))
            streaks.side_effect = [[first], [first], [first]]
            self.assertIs(q.read_faded_grids(photo, grid), first)
            for attempts in ([[first], [first], [other]], [[other], [first, first]]):
                streaks.side_effect = attempts
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    q.read_faded_grids(photo, grid)

    def test_failed_grid_is_retained_for_the_faded_retry(self):
        photo = np.full((210, 210), 128, np.uint8)
        corners = marker_grid._bounds(210)
        history = q.ScanHistory()
        samples = [np.float32(q.known_patterns(21) == 0) * 200] * 3
        with (
            patch.object(marker_grid, "measure", return_value=[(samples, 0, 0)]) as measure,
            patch.object(q, "read_marker_window", return_value=None),
            patch.object(marker_grid, "grids", return_value=[(corners + 0.01, 21)]),
            patch.object(q, "read_faded_grids", return_value=None) as retry,
        ):
            self.assertIsNone(q._sample_markers(photo, [(corners, 21)], history))
            self.assertIsNone(q.scan_markers(photo, history=history))
            measure.assert_called_once()
            self.assertIs(retry.call_args.args[1][0][0], corners)
            self.assertTrue(history.add_grid(corners, 25))
            self.assertTrue(history.add_grid(np.roll(corners, 1, axis=0), 21))
