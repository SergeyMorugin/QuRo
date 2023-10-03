"""Opening photos: hostile files are refused before a decoder or the scanner sees them."""
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import segno
from PIL import Image, ImageOps

import quro
from quro import receipt_qr

EPS = b"""%!PS-Adobe-3.0 EPSF-3.0
%%BoundingBox: 0 0 100 100
newpath 10 10 moveto 90 10 lineto 90 90 lineto closepath fill
showpage
"""


def png(width, height):
    buffer = io.BytesIO()
    Image.new("L", (width, height), 255).save(buffer, "PNG")
    return buffer.getvalue()


class SourceTests(unittest.TestCase):
    expected = b"https://example.org/receipt?id=42"

    def setUp(self):
        photo = np.pad(quro.render(segno.make_qr(self.expected).matrix), 40, constant_values=255)
        self.body = cv2.imencode(".png", photo)[1].tobytes()

    def test_bytes_path_and_file_object(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.png"
            path.write_bytes(self.body)
            sources = (self.body, bytearray(self.body), path, str(path), io.BytesIO(self.body))
            for source in sources:
                with self.subTest(source=type(source).__name__):
                    self.assertEqual(quro.read(source).data, self.expected)

    def test_text_replaces_invalid_utf8(self):
        result = quro.Result(b"caf\xe9", b"")
        self.assertEqual(result.text, "caf�")

    def test_missing_file_is_not_an_image_error(self):
        with self.assertRaises(FileNotFoundError):
            quro.read(Path("no-such-receipt.png"))

    def test_blank_page_is_a_read_error(self):
        with self.assertRaises(quro.ReadError):
            quro.read(png(240, 240))


class HostileFileTests(unittest.TestCase):
    def test_postscript_never_reaches_ghostscript(self):
        with patch.object(subprocess, "check_call") as run, patch.object(subprocess, "Popen") as spawn:
            with self.assertRaises(quro.ImageError):
                quro.read(EPS)
        run.assert_not_called()
        spawn.assert_not_called()

    def test_formats_outside_the_allowlist(self):
        for fmt in ("GIF", "BMP", "TIFF", "PPM"):
            buffer = io.BytesIO()
            Image.new("L", (64, 64), 255).save(buffer, fmt)
            with self.subTest(format=fmt), self.assertRaises(quro.ImageError):
                quro.read(buffer.getvalue())

    def test_resolution_is_checked_before_decoding(self):
        # About 100 KB as a file, 64 MP once decoded.
        bomb = png(8000, 8000)
        with patch.object(Image.Image, "load") as decode:
            with self.assertRaises(quro.ImageTooLarge):
                quro.read(bomb)
        decode.assert_not_called()

    def test_garbage_is_rejected(self):
        for body in (b"\x89PNG\r\n\x1a\n" + b"\0" * 64, b"\xff\xd8\xff" + b"A" * 64, b"<svg/>"):
            with self.subTest(body=body[:8]), self.assertRaises(quro.ImageError):
                quro.read(body)


class LoadingTests(unittest.TestCase):
    def test_large_photos_are_scanned_at_the_scan_size(self):
        # A 24 MP photo taken sideways: EXIF says turn it upright.
        photo = Image.new("RGB", (6000, 4000), (230, 230, 230))
        exif = Image.Exif()
        exif[0x0112] = 6
        buffer = io.BytesIO()
        photo.save(buffer, "JPEG", quality=80, exif=exif)
        body = buffer.getvalue()
        gray = receipt_qr.load_gray(io.BytesIO(body), quro.MAX_PIXELS, quro.SCAN_PIXELS)
        colour = receipt_qr.load_rgb(io.BytesIO(body), quro.MAX_PIXELS, quro.SCAN_PIXELS)
        self.assertLessEqual(gray.size, quro.SCAN_PIXELS)
        self.assertGreater(gray.size, 0.99 * quro.SCAN_PIXELS)
        self.assertGreater(gray.shape[0], gray.shape[1])  # upright
        # The colour pass reuses grids found on the grayscale image.
        self.assertEqual(colour.shape, (*gray.shape, 3))

    def test_usual_phone_photos_keep_their_size(self):
        buffer = io.BytesIO()
        Image.new("RGB", (4032, 3024), 255).save(buffer, "JPEG")
        gray = receipt_qr.load_gray(io.BytesIO(buffer.getvalue()), quro.MAX_PIXELS, quro.SCAN_PIXELS)
        self.assertEqual(gray.shape, (3024, 4032))

    def test_jpeg_grayscale_matches_a_colour_decode(self):
        # Borderline photos can flip on a level or two, so keep the exact pixels.
        rng = np.random.default_rng(1)
        photo = Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        photo.save(buffer, "JPEG", quality=85)
        with Image.open(io.BytesIO(buffer.getvalue())) as image:
            expected = np.asarray(image.convert("RGB").convert("L"))
        np.testing.assert_array_equal(receipt_qr.load_gray(io.BytesIO(buffer.getvalue())), expected)

    def test_orientation_matches_exif_transpose(self):
        source = np.arange(30 * 20, dtype=np.uint8).reshape(20, 30)
        for tag in range(1, 9):
            with self.subTest(orientation=tag):
                exif = Image.Exif()
                exif[0x0112] = tag
                buffer = io.BytesIO()
                Image.fromarray(source).save(buffer, "PNG", exif=exif)
                with Image.open(io.BytesIO(buffer.getvalue())) as image:
                    expected = np.asarray(ImageOps.exif_transpose(image).convert("L"))
                np.testing.assert_array_equal(receipt_qr.load_gray(io.BytesIO(buffer.getvalue())), expected)


if __name__ == "__main__":
    unittest.main()
