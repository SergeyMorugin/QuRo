"""Tests for a ragged tear with a dark surface visible behind the missing print."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import steps, torn_edge
from quro import receipt_qr as q


def torn_photo(version, right=False):
    payload = b"sample receipt with a ragged tear"
    code = segno.make_qr(payload, version=version, error="L", mask=2, boost_error=False)
    n, scale = len(code.matrix), 12
    image = q.render(code.matrix, scale)
    y, x = np.indices(image.shape)
    along, across = (y, x) if right else (x, y)
    edge = scale * (4 + n - 3.2 + 0.9 * np.sin(along / 57) + 0.2 * np.cos(along / 8))
    table = 47 + 12 * np.sin(along / 29 + across / 65)
    photo = np.where(across > edge, table, 35 + image * 0.75).astype(np.uint8)
    return cv2.GaussianBlur(photo, (5, 5), 1.0), payload, np.array(code.matrix)


class TornEdgeTests(unittest.TestCase):
    def test_small_code_needs_only_two_markers(self):
        photo, expected, matrix = torn_photo(6, right=True)
        record = steps.Steps()
        with steps.recording(record):
            read = torn_edge.scan_torn(np.rot90(photo).copy(), candidates=[])
        self.assertIsNotNone(read)
        self.assertEqual(read.value, expected)
        np.testing.assert_array_equal(read.repaired, matrix)
        self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_dense_grid_and_uneven_bottom_edge(self):
        photo, expected, matrix = torn_photo(13)
        read = torn_edge.scan_torn(photo)
        self.assertIsNotNone(read)
        self.assertEqual(read.value, expected)
        np.testing.assert_array_equal(read.repaired, matrix)

    def test_excessive_loss_is_rejected(self):
        photo, _, _ = torn_photo(6)
        photo[-18 * 12:] = 70
        self.assertIsNone(torn_edge.scan_torn(photo))

    def test_two_windows_must_agree_on_every_module(self):
        photo, expected, matrix = torn_photo(6, right=True)
        first = q.MatrixRead(expected, matrix, matrix)
        other = q.MatrixRead(expected, matrix, 1 - matrix)
        with patch.object(torn_edge, "_vote", side_effect=[first, other, None]):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                torn_edge.scan_torn(photo, candidates=[])
