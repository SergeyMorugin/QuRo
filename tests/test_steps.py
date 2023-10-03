"""The scanner's intermediate images, recorded only when asked for."""
import base64
import unittest

import cv2
import numpy as np
import segno

import quro
from quro import steps
from quro.receipt_qr import recover, render

from .synthetic import sample


def decode(frame):
    header, data = frame["image"].split(",", 1)
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    return header, image


def keys(record):
    return [frame["key"] for frame in record.frames]


class StepsTests(unittest.TestCase):
    def test_clear_photo_shows_the_found_code_and_the_copy(self):
        record = steps.Steps()
        recover(render(segno.make_qr(b"ordinary receipt").matrix), record)
        self.assertEqual(keys(record), ["found", "clean"])

    def test_recovery_shows_each_stage_of_the_successful_attempt(self):
        photo, expected = sample(10, 3, "vertical")
        record = steps.Steps()
        data, _ = recover(photo, record)
        self.assertEqual(data, expected)
        self.assertEqual(
            keys(record),
            ["level", "ink", "outline", "straighten", "grid", "density", "markers", "clean"],
        )
        for frame in record.frames:
            header, image = decode(frame)
            self.assertIsNotNone(image, frame["key"])
            self.assertLessEqual(max(image.shape[:2]), 700, frame["key"])
            self.assertTrue(frame["title"] and frame["caption"], frame["key"])

    def test_clean_copy_lines_up_with_the_flattened_photo(self):
        bent, _ = sample(10, 3, "vertical")
        sideways, _ = sample(20, 2, "horizontal")
        clear = np.rot90(render(segno.make_qr(b"ordinary receipt", version=4, error="L").matrix), 1).copy()
        for name, photo, version in (("bent", bent, 10), ("sideways", sideways, 20), ("clear", clear, 4)):
            with self.subTest(photo=name):
                record = steps.Steps()
                recover(photo, record)
                frame = record.frames[-1]
                self.assertIn("photo", frame)
                header, copy = decode(frame)
                self.assertTrue(header.startswith("data:image/png"))
                flat = decode({"image": frame["photo"]})[1]
                self.assertEqual(flat.shape, copy.shape)
                # Dark modules of the photo fall on the copy's dark modules, and not one module off.
                n = 17 + 4 * version + 2 * steps.QUIET
                ink = lambda image: cv2.resize(
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (n, n), interpolation=cv2.INTER_AREA,
                ) < 128
                printed, seen = ink(copy), ink(flat)
                self.assertGreater((printed == seen).mean(), 0.9)
                self.assertLess((printed == np.roll(seen, 1, axis=1)).mean(), 0.7)

    def test_horizontal_streaks_are_shown_upright(self):
        photo, _ = sample(20, 2, "horizontal")
        record = steps.Steps()
        recover(photo, record)
        frames = {frame["key"]: decode(frame)[1] for frame in record.frames}
        straight = cv2.cvtColor(frames["straighten"], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # The streaks run along rows in the photo, so rows vary less than columns.
        self.assertLess(straight.std(axis=1).mean(), straight.std(axis=0).mean())

    def test_nothing_is_recorded_without_a_record(self):
        photo, expected = sample(10, 3, "vertical")
        self.assertIsNone(steps.active())
        self.assertEqual(recover(photo)[0], expected)
        self.assertIsNone(steps.active())

    def test_recording_does_not_change_the_read(self):
        photo, _ = sample(10, 3, "dense")
        body = cv2.imencode(".png", photo)[1].tobytes()
        plain = quro.read(body)
        record = steps.Steps()
        traced = quro.read(body, record=record)
        self.assertEqual(record.frames[-1]["key"], "clean")
        self.assertEqual(plain.data, traced.data)

    def test_failed_read_still_shows_how_far_it_got(self):
        text = np.full((480, 480), 240, np.uint8)
        for y in range(25, 470, 35):
            cv2.putText(text, "TEST RECEIPT 12.50", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2)
        record = steps.Steps()
        with self.assertRaises(quro.ReadError):
            quro.read(cv2.imencode(".png", text)[1].tobytes(), record=record)
        self.assertEqual([frame["key"] for frame in record.frames][:2], ["level", "ink"])


if __name__ == "__main__":
    unittest.main()
