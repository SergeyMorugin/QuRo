"""End-to-end checks using generated data. No private receipt is required."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno
import zxingcpp as zx

import quro
from quro.receipt_qr import MatrixRead, layout, recover, render, scan, scan_faded

from .synthetic import sample


class ReceiptTests(unittest.TestCase):
    def test_blurred_closeup_with_compressed_rows(self):
        for version, sigma in ((5, 7), (6, 5), (8, 5), (8, 7)):
            with self.subTest(version=version, sigma=sigma):
                self.check_blurred_closeup(version, sigma)

    def check_blurred_closeup(self, version, sigma):
        expected = b"blur regression " + bytes(range(48))
        code = segno.make_qr(expected, version=version, error="L", mask=2, boost_error=False)
        n = len(code.matrix)
        # Simulate a receipt curling away from the lens. Rows near the
        # bottom are half as high as at the top, with a slight taper.
        w, h = n * 22, n * 16
        y, x = np.mgrid[-20:h + 20, -26:w + 26].astype(np.float32)
        v = (1.35 - np.sqrt(1.35**2 - 1.4 * y / h)) / 0.7
        u = (x / w - 0.5) / (1 - 0.06 * v) + 0.5
        photo = cv2.remap(render(code.matrix, 20), (u * n + 4) * 20 - 0.5, (v * n + 4) * 20 - 0.5,
                          cv2.INTER_LINEAR, borderValue=255)
        ink = 1 - cv2.GaussianBlur(photo.astype(np.float32) / 255, (0, 0), sigma)
        noise = np.random.default_rng(3).normal(0, 5, photo.shape)
        blurred = np.clip(185 - 110 * ink + noise, 0, 255).astype(np.uint8)
        data, png = recover(blurred)
        self.assertEqual(data, expected)
        copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(copy, render(code.matrix))

    def test_cropped_edge_with_two_visible_finders(self):
        expected = b"pair of intact finder patterns"
        code = segno.make_qr(expected, version=4, error="M", mask=6, boost_error=False)
        photo = render(code.matrix, 12)
        # Six rows covered by paper, with a small blemish at the cut.
        covered = photo.copy()
        covered[-10 * 12:] = 230
        covered[-16 * 12:-11 * 12, 4 * 12:6 * 12] = 10
        # In this view the right edge lies outside the photo altogether.
        clipped = np.rot90(photo[:, :-10 * 12], 1).copy()
        for image in (covered, clipped):
            with self.subTest(shape=image.shape):
                data, png = recover(image)
                self.assertEqual(data, expected)
                copy = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                self.assertEqual(zx.read_barcode(copy).bytes, expected)
                np.testing.assert_array_equal(copy, render(code.matrix))

    def test_too_many_missing_rows(self):
        code = segno.make_qr(b"lost data", version=4, error="M", boost_error=False)
        with self.assertRaises(ValueError):
            scan(render(code.matrix, 10)[:-180])

    def test_print_defects(self):
        for version, index, profile in (
            (5, 6, "dense"),
            (10, 3, "vertical"),
            (16, 7, "pale"),
            (20, 2, "horizontal"),
        ):
            with self.subTest(profile=profile):
                photo, expected = sample(version, index, profile)
                self.assertEqual(scan(photo), expected)

    def test_rotation_with_shadow(self):
        photo, expected = sample(10, 3, "vertical")
        gradient = np.linspace(0.58, 1, photo.shape[1])
        shaded = (photo * gradient).astype(np.uint8)
        for turns in range(4):
            with self.subTest(turns=turns):
                self.assertEqual(scan(np.rot90(shaded, turns).copy()), expected)

    def test_dense_streaks_hide_outer_columns(self):
        for version, index, seed in ((10, 6, 0), (16, 2, 0), (20, 10, 0), (16, 11, 10000)):
            photo, expected = sample(version, index, "dense", seed)
            with self.subTest(version=version, index=index):
                self.assertEqual(scan(photo), expected)

    def test_uneven_fading(self):
        expected = b"https://example.org/receipt/12345"
        code = segno.make_qr(expected, version=12, error="L", boost_error=False)
        printed = render(code.matrix, 12) == 0
        y, x = np.indices(printed.shape)
        # Several unrelated patches of extremely low ink-to-paper contrast.
        contrast = np.where(np.cos(x / 92) + np.cos(y / 61) > 0, 22, 172)
        paper = (235 - contrast * printed).astype(np.float32)
        noise = np.random.default_rng(1).normal(0, 6, printed.shape)
        photo = np.clip(cv2.GaussianBlur(paper, (5, 5), 1) + noise, 0, 255).astype(np.uint8)
        with patch("quro.receipt_qr.scan_faded", wraps=scan_faded) as fallback:
            self.assertEqual(scan(photo), expected)
            fallback.assert_called_once()

    def test_clean_qr_skips_faded_recovery(self):
        expected = b"ordinary receipt"
        photo = render(segno.make_qr(expected).matrix)
        with patch("quro.receipt_qr.scan_faded") as fallback:
            self.assertEqual(scan(photo), expected)
            fallback.assert_not_called()

    def test_faded_and_streaked_reads_must_agree_on_the_same_grid(self):
        code = segno.make_qr(b"test", version=5)
        photo = render(code.matrix, 20)
        n = len(code.matrix)
        corners = np.float32([[0, 0], [n, 0], [n, n], [0, n]]) * 20 + 80
        first = MatrixRead(b"test", np.array(code.matrix))
        other = MatrixRead(b"other", np.array(code.matrix))
        with (
            patch("quro.receipt_qr.faded_grids", return_value=[(corners, n)]),
            patch("quro.receipt_qr.faded_reads", return_value=[first]),
            patch("quro.receipt_qr.streaked_reads") as extra,
        ):
            extra.return_value = []
            self.assertIsNone(scan_faded(photo, []))
            extra.return_value = [first]
            self.assertEqual(scan_faded(photo, []).value, b"test")
            extra.return_value = [first, other]
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                scan_faded(photo, [])

    def test_no_qr(self):
        blank = np.full((480, 480), 240, np.uint8)
        text = blank.copy()
        for y in range(25, 470, 35):
            cv2.putText(text, "TEST RECEIPT 12.50", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2)
        noise = np.random.default_rng(7).integers(0, 256, blank.shape, dtype=np.uint8)
        for image in (blank, text, noise):
            with self.assertRaises(ValueError):
                scan(image)

    def test_clean_copy_keeps_the_original_layout(self):
        photo, expected = sample(10, 3, "vertical")
        _, png = recover(photo)
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        copy = zx.read_barcode(image)
        self.assertEqual(copy.bytes, expected)
        # benchmark.sample prints version 10 at level L with mask index % 8.
        self.assertEqual(layout(image, copy), (10, "L", 3))

    def test_clean_copy_moves_on_when_the_original_layout_is_too_small(self):
        # Digits fit version 1 in numeric mode, but the copy is written in byte mode.
        expected = b"12345678901234567890123456789012345678"
        photo = render(segno.make_qr(expected, version=1, error="L", boost_error=False).matrix)
        data, png = recover(photo)
        self.assertEqual(data, expected)
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        copy = zx.read_barcode(image)
        self.assertEqual(copy.bytes, expected)
        self.assertEqual(layout(image, copy)[1], "M")

    def test_read_from_file_bytes_and_regenerated_png(self):
        photo, expected = sample(10, 3, "dense")
        result = quro.read(cv2.imencode(".png", photo)[1].tobytes())
        self.assertEqual(result.data, expected)
        self.assertEqual(result.text, expected.decode())
        image = cv2.imdecode(np.frombuffer(result.png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(image).bytes, expected)


if __name__ == "__main__":
    unittest.main()
