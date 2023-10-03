"""Receipts with print gaps, a crease and ink flecks inside a faded corner."""
import unittest

import cv2
import numpy as np
import segno
import zxingcpp as zx

from quro import marker_grid, mixed_recovery, steps
from quro import receipt_qr as q


def mixed_photo(seed=17, glare=0.28):
    rng = np.random.default_rng(seed)
    payload = rng.bytes(180)
    code = segno.make_qr(payload, version=15, mask=2, error="L", mode="byte", boost_error=False)
    matrix = np.array(code.matrix)
    n, pitch = len(matrix), 10
    ink = (q.render(matrix, pitch) == 0).astype(np.float32) * 142
    # Each dead print-head dot leaves a two-pixel gap down the whole receipt.
    ink[:, np.repeat(rng.random(ink.shape[1] // 2) < 0.32, 2)] = 0
    y, x = np.indices(ink.shape, dtype=np.float32)
    u = ((x + 0.5) / pitch - 4) / n
    v = ((y + 0.5) / pitch - 4) / n
    corner = np.hypot(1 - u, v) < glare
    ink[corner] = 0
    flecks = np.zeros_like(ink)
    flecks[corner] = (rng.random(corner.sum()) < 0.007) * 135
    ink += cv2.dilate(flecks, np.ones((2, 2), np.uint8))
    # Curvature along the feed and a second bend past a slanting crease.
    fold = np.maximum(0.6 * v - u + 0.1, 0)
    px = x + pitch * (0.4 * np.sin(np.pi * v) + 0.6 * fold)
    py = y + pitch * (0.24 * np.sin(2 * np.pi * v) + 0.8 * fold)
    bent = cv2.remap(ink, px, py, cv2.INTER_LINEAR)
    gray = 255 - cv2.GaussianBlur(bent, (5, 5), 0.78) + rng.normal(0, 1.5, ink.shape)
    return gray.clip(0, 255).astype(np.uint8), payload, matrix


def tear(photo, n, side):
    y, x = np.indices(photo.shape)
    across, along = (x, y) if side == "right" else (y, x)
    torn = photo.copy()
    missing = across > (n + 4 - 4.5) * 10 + 5 * np.sin(along / 54)
    torn[missing] = 159 + 9 * np.cos(along[missing] / 66)
    return torn


class MixedRecoveryTests(unittest.TestCase):
    def test_recovers_binary_payload_and_original_matrix(self):
        photo, payload, matrix = mixed_photo()
        record = steps.Steps()
        value, png = q.recover(photo, record)
        self.assertEqual(value, payload)
        copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(copy, q.render(matrix))
        self.assertEqual(zx.read_barcode(copy).bytes, payload)
        self.assertIn("repair", [frame["key"] for frame in record.frames])
        self.assertEqual(record.frames[-1]["key"], "clean")

    def test_sideways_photo_at_seven_pixels_per_cell(self):
        photo, payload, matrix = mixed_photo(seed=4)
        small = cv2.resize(photo, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        turned = np.rot90(small).copy()
        read = mixed_recovery.scan_mixed(turned, marker_grid.grids(turned))
        self.assertIsNotNone(read)
        self.assertEqual(read.value, payload)
        np.testing.assert_array_equal(read.repaired, matrix)

    def test_faded_corner_and_a_ragged_tear(self):
        photo, payload, matrix = mixed_photo(glare=0.2)
        n = len(matrix)
        corners = (marker_grid._bounds(n) + 4.5) * 10 - 0.5
        for side in ("right", "bottom"):
            with self.subTest(side=side):
                torn = tear(photo, n, side)
                read = mixed_recovery.scan_mixed(torn, [(corners, n)])
                self.assertIsNotNone(read)
                self.assertEqual(read.value, payload)
                np.testing.assert_array_equal(read.repaired, matrix)

    def test_closeup_with_only_one_intact_finder(self):
        photo, payload, matrix = mixed_photo(seed=1209, glare=0.26)
        torn = tear(photo, len(matrix), "bottom")
        value, png = q.recover(torn)
        self.assertEqual(value, payload)
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), 0), q.render(matrix))

    def test_too_much_missing_ink_leaves_no_repair(self):
        photo, _, matrix = mixed_photo(glare=0.6)
        n = len(matrix)
        corners = (marker_grid._bounds(n) + 4.5) * 10 - 0.5
        record = steps.Steps()
        with steps.recording(record):
            self.assertIsNone(mixed_recovery.scan_mixed(photo, [(corners, n)]))
        self.assertEqual(record.frames, [])

    def test_different_recoverable_codes_are_rejected(self):
        left, _, matrix = mixed_photo()
        right, _, _ = mixed_photo(seed=4)
        n = len(matrix)
        corners = (marker_grid._bounds(n) + 4.5) * 10 - 0.5
        grids = [(corners, n), (corners + np.float32([left.shape[1], 0]), n)]
        record = steps.Steps()
        with steps.recording(record), self.assertRaisesRegex(ValueError, "Conflicting"):
            mixed_recovery.scan_mixed(np.hstack((left, right)), grids)
        self.assertEqual(record.frames, [])
