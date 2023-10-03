"""Check the flattened preview of a rotated code read by the tile sampler."""
import unittest

import cv2
import numpy as np
import segno

from quro import steps
from quro import receipt_qr as q


class BlurStepsTests(unittest.TestCase):
    def test_rotated_photo_preserves_the_quiet_zone(self):
        expected = b"sample receipt"
        code = segno.make_qr(expected, version=6, error="M", boost_error=False)
        photo = q.render(code.matrix, 12)
        reference = np.pad(np.asarray(code.matrix, bool), steps.QUIET)
        for turns in range(4):
            with self.subTest(turns=turns):
                record = steps.Steps()
                with steps.recording(record):
                    read = q.scan_blurred_tiles(np.rot90(photo, turns).copy(), [len(code.matrix)])
                self.assertIsNotNone(read)
                self.assertEqual(read.value, expected)
                self.assertIsNotNone(record.flat)
                # The interior can decode even if extending the rotated offsets
                # repeats the edge modules across all four margins.
                gray = cv2.cvtColor(record.flat, cv2.COLOR_BGR2GRAY)
                cells = cv2.resize(gray, reference.shape, interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(cells < 128, reference)
