"""Checks for coloured pen strokes and mixed glare over a receipt QR."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno
import zxingcpp as zx

import quro
from quro import color_recovery, marker_grid, reader, steps
from quro import receipt_qr as q
from quro.color_recovery import scan_color


def marked_receipt(colour):
    expected = b"receipt marked in pen"
    code = segno.make_qr(expected, version=6, error="L", mask=3, boost_error=False)
    gray = q.render(code.matrix, 12)
    ink = np.zeros(gray.shape, np.uint8)
    strokes = (
        ((42, 65), (478, 460)), ((76, 129), (458, 86)), ((196, 514), (330, 52)),
        ((520, 420), (108, 432)), ((94, 302), (443, 315)), ((300, 522), (265, 137)),
    )
    for start, end in strokes:
        cv2.line(ink, start, end, 255, 20, cv2.LINE_AA)
    # Translucent ink also darkens the underlying black print.
    paper = gray.astype(np.float32) * (175 / 255) + 50
    marked = paper[..., None] * (1 - (ink[..., None] / 255) * (1 - np.float32(colour) / 225))
    return cv2.GaussianBlur(marked.astype(np.uint8), (5, 5), 0.85), expected


class ColorRecoveryTests(unittest.TestCase):
    def test_local_channel_selection_in_mixed_glare(self):
        expected = b"receipt under mixed illumination"
        code = segno.make_qr(expected, version=8, error="L", mask=3, boost_error=False)
        printed = q.render(code.matrix, 12) == 0
        # Across three regions, glare washes out two different channels.
        # The faded print remains visible in the third, with slight sensor noise.
        y, x = np.indices(printed.shape)
        paper = 245 + 3 * np.sin(x / 75) + 2 * np.cos(y / 100)
        region = 3 * x // printed.shape[1]
        active = region[..., None] == np.arange(3)
        exposed = np.where(printed, 225, paper)
        image = np.where(active, exposed[..., None], 255)
        image += np.random.default_rng(5).normal(0, 1, image.shape)
        rgb = cv2.GaussianBlur(np.clip(image, 0, 255).astype(np.uint8), (5, 5), 1)
        self.assertIsNone(color_recovery._suppress_ink(rgb))
        self.assertIsNone(zx.read_barcode(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
        n = len(code.matrix)
        corners = np.float32([[4, 4], [n + 4, 4], [n + 4, n + 4], [4, n + 4]]) * 12 - 0.5
        for channel in cv2.split(rgb):
            self.assertIsNone(q.scan_markers(channel, candidates=[(corners, n)]))
        record = steps.Steps()
        with steps.recording(record), patch.object(marker_grid, "grids") as search:
            recovered = scan_color(rgb, candidates=[(corners, n)])
        search.assert_not_called()
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered.result().bytes, expected)
        self.assertIn("color", [frame["key"] for frame in record.frames])
        self.assertEqual(scan_color(rgb).value, expected)

    def test_glare_requires_two_consistent_windows_on_one_grid(self):
        matrix = segno.make_qr(b"window agreement").matrix
        n = len(matrix)
        source = cv2.cvtColor(q.render(matrix, 8), cv2.COLOR_GRAY2RGB)
        corners = (marker_grid._bounds(n) + 4.5) * 8 - 0.5
        grids = [(corners, n), (corners + 1, n)]
        first = q.MatrixRead(b"first", np.asarray(matrix))
        other = q.MatrixRead(b"other", np.asarray(matrix))
        with patch.object(color_recovery, "_read_color_window") as read:
            read.side_effect = [first, None, None] * 2
            self.assertIsNone(color_recovery._scan_glare(source, grids))
            read.side_effect = [first, first, other]
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                color_recovery._scan_glare(source, grids)

    def test_upload_recovers_pen_marked_rgb_image(self):
        photo, expected = marked_receipt((48, 60, 145))
        body = cv2.imencode(".png", cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))[1].tobytes()
        record = steps.Steps()
        with patch.object(reader, "load_rgb", wraps=reader.load_rgb) as load:
            result = quro.read(body, record=record)
        load.assert_called_once()
        self.assertEqual(result.data, expected)
        self.assertIn("color", [frame["key"] for frame in record.frames])
        self.assertEqual(record.frames[-1]["key"], "clean")
        copy = cv2.imdecode(np.frombuffer(result.png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(zx.read_barcode(copy).bytes, expected)

    def test_successful_grayscale_read_skips_rgb_decode(self):
        expected = b"ordinary thermal receipt"
        gray = q.render(segno.make_qr(expected).matrix)
        photo = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        photo[:, :6] = (180, 80, 45)
        body = cv2.imencode(".png", photo)[1].tobytes()
        with patch.object(reader, "load_rgb") as load:
            result = quro.read(body)
        load.assert_not_called()
        self.assertEqual(result.data, expected)

    def test_finds_markers_under_different_ink_colours(self):
        for colour in ((48, 60, 145), (158, 53, 80), (44, 151, 60)):
            with self.subTest(colour=colour):
                photo, expected = marked_receipt(colour)
                self.assertIsNone(q.scan_markers(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)))
                record = steps.Steps()
                with steps.recording(record):
                    read = scan_color(photo, candidates=[])
                self.assertIsNotNone(read)
                self.assertEqual(read.result().bytes, expected)
                self.assertEqual(record.frames[0]["key"], "color")
                self.assertIn("grid", [frame["key"] for frame in record.frames])

    def test_reuses_full_resolution_corners(self):
        photo, expected = marked_receipt((48, 60, 145))
        enlarged = cv2.resize(photo, None, fx=3, fy=3)
        corners = np.float32([[48, 48], [540, 48], [540, 540], [48, 540]]) * 3
        with patch.object(marker_grid, "grids") as locate:
            read = scan_color(enlarged, candidates=[(corners, 41)])
        locate.assert_not_called()
        self.assertEqual(read.value, expected)

    def test_skips_neutral_photos_and_uniform_colour_cast(self):
        with patch.object(q, "scan_markers") as scan:
            for colour in ((140, 140, 140), (170, 140, 95)):
                self.assertIsNone(scan_color(np.full((180, 240, 3), colour, np.uint8)))
            scan.assert_not_called()

    def test_unrelated_colours_leave_no_steps(self):
        record = steps.Steps()
        photo = np.full((180, 240, 3), 180, np.uint8)
        photo[60:68] = (10, 150, 210)
        with steps.recording(record):
            self.assertIsNone(scan_color(photo))
        self.assertEqual(record.frames, [])
