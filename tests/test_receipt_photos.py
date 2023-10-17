"""Regression checks on damaged receipt photos."""
import hashlib
import unittest
from pathlib import Path

import cv2
import numpy as np

import quro
from quro import steps

IMAGES = Path(__file__).parent / "images"

# Compare exact reads without including receipt contents in test output.
DIGESTS = {
    "014-streaks_faded-IMG_3847.jpg": "286db1bad8a68eba00842bb2c334b5de6bd849455f81321b7ea35be10991ca17",
    "018-folded-photo.heic": "bf0aa185a1dc99f9e29cf7f19b306c6955b3d04225cb03b9a96882a059b79f5b",
    "032-blurred_closeup-IMG_3847.jpg": "286db1bad8a68eba00842bb2c334b5de6bd849455f81321b7ea35be10991ca17",
    "033-streaks-IMG_3851.jpg": "7cd86a8f84e9b47b32f1f090f8d328810bc0c2cad83413e9e5c0e5f4ecdf053e",
    "052-blurred.jpg": "bf0aa185a1dc99f9e29cf7f19b306c6955b3d04225cb03b9a96882a059b79f5b",
    "066-streaks-IMG_3841.jpg": "dcb55df53f0cd2e77927e5aa5c1ac2e283f16fb7facd54326c678a0697ffe21d",
    "069-mixed-IMG_3851.jpg": "7cd86a8f84e9b47b32f1f090f8d328810bc0c2cad83413e9e5c0e5f4ecdf053e",
    "072-blurred.jpg": "bf0aa185a1dc99f9e29cf7f19b306c6955b3d04225cb03b9a96882a059b79f5b",
    "075-mixed-IMG_3841.jpg": "dcb55df53f0cd2e77927e5aa5c1ac2e283f16fb7facd54326c678a0697ffe21d",
    "076-dirty-IMG_3844.heic": "f7707c8fa5366615aa4b7b843a22dcdc582c508685af6cfab491db3a5bf5e225",
    "083-streaks-IMG_3840.jpg": "03f740ded8f4f363cfc932d0bfb60f5d319a75bdf601e4ee8cd7ff0508320311",
    "093-mixed-IMG_3841.jpg": "dcb55df53f0cd2e77927e5aa5c1ac2e283f16fb7facd54326c678a0697ffe21d",
    "097-mixed-IMG_3858.jpg": "1e6a8215d13a5756df7e09497526f25d88bd6f1dea2be1391079f0dc0ff3a2c2",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


class PhotoTests(unittest.TestCase):
    def read(self, name):
        path = IMAGES / name
        if not path.exists():
            self.skipTest("Receipt photo not available")
        record = steps.Steps()
        result = quro.read(path, record=record)
        self.assertEqual(digest(result.data), DIGESTS[name])
        self.assertEqual(record.frames[-1]["key"], "clean")
        return record

    def test_damaged_photos(self):
        for name in DIGESTS:
            with self.subTest(photo=name):
                self.read(name)

    def test_mixed_damage_after_resizing_or_cropping_and_turning(self):
        # Version 20-L under glare: dead print lines, a fold and a corner with
        # almost no ink.
        path = IMAGES / "093-mixed-IMG_3841.jpg"
        if not path.exists():
            self.skipTest("Receipt photo not available")
        image = quro.load_gray(path)
        smaller = cv2.resize(image, None, fx=0.92, fy=0.92, interpolation=cv2.INTER_AREA)
        cropped = np.rot90(image[1290:2330, 1590:2730], 2).copy()
        for gray in (smaller, cropped):
            with self.subTest(shape=gray.shape):
                self.assertEqual(digest(quro.scan(gray)), DIGESTS["093-mixed-IMG_3841.jpg"])


if __name__ == "__main__":
    unittest.main()
