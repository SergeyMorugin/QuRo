"""Generated folds with no private receipt data."""
import unittest

import cv2
import numpy as np
import segno

from quro import local_grid, marker_grid
from quro import receipt_qr as q


def folded_receipt(bend=0.2):
    expected = b"folded receipt on uneven paper " + bytes(range(170))
    code = segno.make_qr(expected, version=20, error="L", boost_error=False)
    n, scale = len(code.matrix), 9
    # Two creases change the visible pitch near the right and bottom edges.
    y, x = np.mgrid[-4 * scale:(n + 14) * scale, -4 * scale:(n + 14) * scale].astype(np.float32)
    x, y = (x + 0.5) / scale, (y + 0.5) / scale
    right = bend * np.maximum(x - 0.1 * y - 0.56 * n, 0)
    bottom = bend * np.maximum(y - 0.61 * n, 0)
    u, v = x - right - 0.44 * bottom, y + 0.48 * right + 0.32 * bottom
    photo = cv2.remap(q.render(code.matrix, scale), (u + 4) * scale - 0.5, (v + 4) * scale - 0.5,
                      cv2.INTER_LINEAR, borderValue=255)
    return cv2.GaussianBlur(photo, (7, 7), 0.9), expected


class LocalGridTests(unittest.TestCase):
    def test_streaks_after_warping_to_eight_pixels_per_cell(self):
        expected = b"folds and stripes in a dense receipt"
        code = segno.make_qr(expected, version=12, error="L", mask=5, boost_error=False)
        n = len(code.matrix)
        view = q.render(code.matrix, 8)[32:-32, 32:-32].copy()
        missing = np.repeat(np.random.default_rng(1234).random(n * 4) < 0.4, 2)
        view[:, missing] = 255
        view = cv2.GaussianBlur(view, (5, 5), 0.8)
        reads = list(local_grid._stripe_reads(view, n))
        self.assertGreaterEqual(len(reads), 2)
        self.assertTrue(all(read.value == expected for read in reads))

    def test_folded_print(self):
        photo, expected = folded_receipt()
        data, png = q.recover(photo)
        self.assertEqual(data, expected)
        self.assertEqual(q.scan(cv2.imdecode(np.frombuffer(png, np.uint8), 0)), expected)

    def test_curled_edge_extrapolates_to_last_column(self):
        n = 97
        x, y = np.meshgrid([6, 34, 62, 90], [6, 34, 62, 90])
        points = np.column_stack([x.ravel(), y.ravel()])
        # Horizontal displacement grows along a rolled edge. Its last
        # internal target is six cells in from the outside of the QR.
        u, v = points.T / n
        shifts = np.column_stack([6 * u * v**3, v**2])
        field = local_grid._offsets(points, shifts, n)
        self.assertAlmostEqual(float(field[-1, -1, 0]), 6 * ((n - 1) / n)**4, places=5)

    def test_insufficient_support(self):
        gray = np.full((400, 400), 125, np.uint8)
        corners = np.float32([[0, 0], [400, 0], [400, 400], [0, 400]])
        self.assertIsNone(local_grid.scan_local(gray, [(corners, 97)]))
        # Three markers alone do not constrain a local warp.
        small = segno.make_qr(b"small", version=4)
        photo = q.render(small.matrix)
        self.assertIsNone(local_grid.scan_local(photo, marker_grid.grids(photo)))

    def test_collinear_targets_cannot_determine_a_surface(self):
        points = np.column_stack([np.arange(6, 126, 20), np.full(6, 6)])
        self.assertIsNone(local_grid._offsets(points, np.zeros_like(points), 125))
