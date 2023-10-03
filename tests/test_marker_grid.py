"""End-to-end checks for locating a QR without a separate outer contour."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno
import zxingcpp as zx

from quro import marker_grid, steps
from quro import receipt_qr as q


def dark_edges(version=6):
    expected = b"test receipt on dark table"
    code = segno.make_qr(expected, version=version, error="L", mask=3, boost_error=False)
    # The paper ends at the print on two sides. All three outer finder
    # rings touch the dark table, but their centres are still visible.
    photo = np.pad(q.render(code.matrix, 10), 80, constant_values=235)
    photo[:120, :] = photo[:, :120] = 35
    s = len(photo)
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [s, 0], [s, s], [0, s]]),
        np.float32([[124, 23], [s, 60], [s - 60, s - 5], [50, s - 104]]),
    )
    view = cv2.warpPerspective(photo, transform, photo.shape, borderValue=35)
    return cv2.GaussianBlur(view, (7, 7), 1), expected


class MarkerGridTests(unittest.TestCase):
    def test_outer_rings_merge_into_table(self):
        for version, turns in ((6, 0), (9, 1)):
            photo, expected = dark_edges(version)
            with self.subTest(version=version), patch.object(q, "scan_markers", wraps=q.scan_markers) as last:
                record = steps.Steps()
                data, png = q.recover(np.rot90(photo, turns).copy(), record)
                last.assert_called_once()
                self.assertEqual(data, expected)
                copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                self.assertEqual(zx.read_barcode(copy).bytes, expected)
                self.assertIn("grid", [frame["key"] for frame in record.frames])
                self.assertIn("photo", record.frames[-1])

    def test_two_finders_and_internal_alignment_patterns(self):
        expected = b"one corner has been rubbed off"
        code = segno.make_qr(expected, version=12, error="M", mask=1, boost_error=False)
        photo = q.render(code.matrix, 8)
        photo[4 * 8:12 * 8, -12 * 8:-4 * 8] = 255
        # Isolate the two-finder path.
        with patch.object(marker_grid, "_triples", return_value=[]):
            result = q.scan_markers(photo)
        self.assertIsNotNone(result)
        self.assertEqual(result.value, expected)

    def test_internal_targets_can_override_a_weak_timing_line(self):
        expected = b"sample with an interrupted timing stripe"
        for version, turns in ((12, 0), (19, 1)):
            with self.subTest(version=version, turns=turns):
                code = segno.make_qr(expected, version=version, error="M", boost_error=False)
                matrix = np.asarray(code.matrix).copy()
                matrix[:8, -8:] = 0
                # Remove the timing stripe between the two remaining finders.
                matrix[8:-8, 6] = 0
                photo = np.rot90(q.render(matrix, 8), turns).copy()
                finders = marker_grid._finders(photo)
                # Emulate a finder-pitch estimate one QR version too small.
                n = len(matrix)
                pitch = 8 * (n - 7) / (n - 11)
                finders = [(score, centre, pitch) for score, centre, _ in finders[:2]]
                with patch.object(marker_grid, "_timing", return_value=(0, 0)):
                    candidates = list(marker_grid.alternative_grids(photo, finders))
                self.assertTrue(candidates)
                self.assertEqual(candidates[0][1], n)
                self.assertLessEqual(len(candidates), 4)
                result = q.scan_markers(photo, candidates=candidates)
                self.assertIsNotNone(result)
                self.assertEqual(result.value, expected)

    def test_alternative_grids_require_internal_evidence(self):
        gray = np.full((480, 480), 200, np.uint8)
        finders = [(0.8, np.float32([60, 60]), 6), (0.8, np.float32([420, 60]), 6)]
        self.assertEqual(list(marker_grid.alternative_grids(gray, finders)), [])
        self.assertEqual(list(marker_grid.alternative_grids(gray, finders[:1])), [])

    def test_sampling_windows_must_agree(self):
        gray = np.full((200, 200), 128, np.uint8)
        first = q.MatrixRead(b"first", np.zeros((21, 21), np.uint8))
        other = q.MatrixRead(b"other", first.matrix)
        samples = [np.ones((21, 21))] * 3
        with (
            patch.object(marker_grid, "grids", return_value=[(None, 21)]),
            patch.object(marker_grid, "measure", return_value=[(samples, 0, 0)]) as measure,
            patch.object(q, "read_marker_window") as read,
        ):
            read.side_effect = [first, None, None]
            self.assertIsNone(q.scan_markers(gray))
            read.side_effect = [first, first, other]
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                q.scan_markers(gray)
            measure.return_value = [(samples, 0, 0), (samples, 1, 0)]
            read.side_effect = [first, None, None, first, None, None]
            self.assertIsNone(q.scan_markers(gray))
            read.side_effect = [first, None, None, other, other, None]
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                q.scan_markers(gray)

    def test_earlier_success_skips_marker_search(self):
        expected = b"pair of intact finder patterns"
        code = segno.make_qr(expected, version=4, error="M", mask=6, boost_error=False)
        photo = q.render(code.matrix, 12)
        with patch.object(q, "scan_markers") as last:
            for view in (photo, photo[:-120]):
                self.assertEqual(q.scan(view), expected)
            last.assert_not_called()

    def test_markers_with_random_data_are_rejected(self):
        bits = q.function_patterns(41)
        data = bits == 2
        bits[data] = np.random.default_rng(17).integers(0, 2, data.sum())
        self.assertIsNone(q.scan_markers(q.render(bits)))
