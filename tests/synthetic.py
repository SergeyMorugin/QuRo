"""Synthetic receipt photos with printer streaks, for tests that need a damaged code."""
from base64 import urlsafe_b64encode

import cv2
import numpy as np
import segno

PAYLOAD_LENGTHS = {5: 45, 10: 155, 16: 360, 20: 570}


def sample(version, index, profile, seed_offset=0):
    # Reuse payloads, masks and camera noise across profiles.
    rng = np.random.default_rng(seed_offset + 100 * version + index)
    payload = b"https://example.org/?id=" + urlsafe_b64encode(rng.bytes(PAYLOAD_LENGTHS[version]))
    code = segno.make_qr(payload, version=version, error="L", mask=index % 8, boost_error=False)
    bits = np.array(code.matrix, dtype=np.uint8)
    side = len(bits) * 12
    ink = cv2.resize(bits, (side, side), interpolation=cv2.INTER_NEAREST)
    # Simulate four printer dots per module, each three image pixels wide.
    probability = 0.45 if profile == "dense" else 0.25
    missing = np.repeat(rng.random(len(bits) * 4) < probability, 3)
    if profile == "horizontal":
        ink[missing, :] = 0
    else:
        ink[:, missing] = 0

    dark = 173 if profile == "pale" else 42
    image = np.full((int(side * 1.8), int(side * 1.5)), 235, np.uint8)
    x, y = int(side * 0.25), int(side * 0.6)
    image[y:y + side, x:x + side] = 235 - (235 - dark) * ink
    for offset in (-0.45, -0.30, -0.15, 1.15):
        origin = (x, y + int(side * offset))
        cv2.putText(image, "Test receipt 123456", origin, cv2.FONT_HERSHEY_SIMPLEX, side / 500, dark, 2)

    h, w = image.shape
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-9, 9), 1.0)
    image = cv2.warpAffine(image, rotation, (w, h), borderValue=235)
    image = cv2.GaussianBlur(image, (5, 5), 0.8)
    image = np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    return cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE), payload
