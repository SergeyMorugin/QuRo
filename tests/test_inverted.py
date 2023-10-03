"""Light print on a dark label, with no dependency on customer photos."""
import unittest

import cv2
import numpy as np
import segno
import zxingcpp as zx

import quro
from quro import steps
from quro import receipt_qr as q


def woven_label(version=9, error="M", bow=0.65):
    expected = b"printed label test payload with different characters 002"
    code = segno.make_qr(expected, version=version, mask=5, error=error, boost_error=False)
    n, pitch = len(code.matrix), 14
    image = 255 - q.render(code.matrix, pitch)
    # A printed emblem obscures part of the data, and the light ink spreads.
    centre = ((n // 2 + 4) * pitch, int((4 + 0.60 * n) * pitch))
    cv2.circle(image, centre, int(0.105 * n * pitch), 255, -1)
    image = cv2.dilate(image, np.ones((5, 5), np.uint8))
    # Bow the label sideways and compress the last rows near the seam.
    h = len(image)
    y, x = np.mgrid[:h, :h].astype(np.float32)
    u = x + pitch * bow * (4 * (y / h - 0.5)**2 - 1)
    v = y + 0.9 * np.maximum(y - (n + 1) * pitch, 0)
    image = cv2.remap(image, u, v, cv2.INTER_LINEAR)
    image = cv2.GaussianBlur(image, (0, 0), pitch * 0.115)
    image = 5 + 4.2 * y / h + 105 * (1 - 0.15 * x / h) * image / 255
    perspective = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [h, 0], [h, h], [0, h]]),
        np.float32([[10, 28], [h, 8], [h - 24, h - 82], [58, h - 40]]),
    )
    image = cv2.warpPerspective(image, perspective, (h, h), borderValue=5)
    noise = np.random.default_rng(72).normal(0, 2, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), expected


class InvertedTests(unittest.TestCase):
    def test_dark_label_upload_recovers_payload_and_readable_copy(self):
        photo, expected = woven_label()
        record = steps.Steps()
        result = quro.read(cv2.imencode(".png", photo)[1].tobytes(), record=record)
        self.assertEqual(result.data, expected)
        clean = cv2.imdecode(np.frombuffer(result.png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(clean).bytes, expected)
        self.assertIn("invert", [step["key"] for step in record.frames])
        self.assertEqual(record.frames[-1]["key"], "clean")
        self.assertIn("photo", record.frames[-1])

    def test_sideways_labels_bowed_by_more_than_a_cell(self):
        for version, turns in ((7, 1), (10, 3)):
            with self.subTest(version=version, turns=turns):
                photo, expected = woven_label(version=version, error="Q", bow=1.45)
                self.assertEqual(q.scan(np.rot90(photo, turns).copy()), expected)

    def test_small_dark_label_on_light_surface(self):
        photo, expected = woven_label(version=7, error="Q", bow=1.45)
        wide = np.pad(photo, len(photo) // 4, constant_values=255)
        self.assertEqual(q.scan(wide), expected)

    def test_light_markers_cannot_validate_corrupt_data(self):
        code = segno.make_qr(b"unrecoverable", version=7, mask=1, error="L", boost_error=False)
        bits = np.array(code.matrix)
        data = ~q.fixed_modules(len(bits))
        bits[data] = np.random.default_rng(401).integers(0, 2, data.sum())
        with self.assertRaises(ValueError):
            q.scan(255 - q.render(bits, 8))
