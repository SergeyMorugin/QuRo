"""Generated receipt URLs with washed-out and completely missing ink."""
import base64
import unittest

import cv2
import numpy as np
import segno
import zxingcpp as zx

from quro import faded_url, steps
from quro import receipt_qr as q


def faded_photo(version, pitch, length, missing, prefix=b"https://example.org/r?data="):
    rng = np.random.default_rng(13)
    value = prefix + base64.urlsafe_b64encode(rng.bytes(length))
    code = segno.make_qr(value, version=version, mask=6, error="L", boost_error=False, mode="byte")
    matrix = np.array(code.matrix)
    n = len(matrix)
    # The right third has barely visible ink, with some cells rubbed off.
    darkness = np.full((n, n), 140.)
    patch = darkness[:, int(n * 0.67):]
    patch[:] = rng.uniform(5, 24, patch.shape)
    patch[rng.random(patch.shape) < missing] = 0
    photo = np.pad(255 - matrix * darkness, 4, constant_values=255)
    photo = np.repeat(np.repeat(photo, pitch, 0), pitch, 1)
    photo += rng.normal(0, 1.3, photo.shape)
    gray = cv2.GaussianBlur(photo.clip(0, 255).astype(np.uint8), (5, 5), 1)
    corners = np.float32([[4, 4], [n + 4, 4], [n + 4, n + 4], [4, n + 4]]) * pitch - 0.5
    return gray, value, matrix, [(corners, n)]


class FadedUrlTests(unittest.TestCase):
    def test_recovers_the_original_matrix_after_downsampling_a_closeup(self):
        gray, value, matrix, grids = faded_photo(8, 18, 112, 0)
        result = faded_url.scan_faded_url(gray, None, grids)
        self.assertIsNotNone(result)
        self.assertEqual(result.value, value)
        np.testing.assert_array_equal(result.repaired, matrix)

    def test_full_scan_of_grayscale_photo_with_erased_and_faint_cells(self):
        gray, value, matrix, _ = faded_photo(17, 9, 428, 0.2)
        record = steps.Steps()
        data, png = q.recover(gray, record)
        self.assertEqual(data, value)
        clean = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(clean).bytes, value)
        np.testing.assert_array_equal(clean, q.render(matrix))
        self.assertIn("repair", [frame["key"] for frame in record.frames])

    def test_two_different_recoverable_urls_are_rejected(self):
        left, _, _, grids = faded_photo(8, 18, 112, 0)
        right, _, matrix, other = faded_photo(8, 18, 112, 0, prefix=b"https://example.net/r?data=")
        gray = np.hstack((left, right))
        corners = other[0][0] + np.float32([left.shape[1], 0])
        record = steps.Steps()
        with steps.recording(record), self.assertRaisesRegex(ValueError, "Conflicting"):
            faded_url.scan_faded_url(gray, None, grids + [(corners, len(matrix))])
        self.assertEqual(record.frames, [])

    def test_erased_region_cannot_be_filled_by_url_format_alone(self):
        gray, _, _, grids = faded_photo(8, 18, 112, 1)
        self.assertIsNone(faded_url.scan_faded_url(gray, None, grids))

    def test_other_ascii_data_is_left_to_the_regular_decoders(self):
        gray, _, _, grids = faded_photo(8, 18, 112, 0, prefix=b"receipt-number-")
        self.assertIsNone(faded_url.scan_faded_url(gray, None, grids))
