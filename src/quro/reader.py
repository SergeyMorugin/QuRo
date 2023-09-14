"""Reads the QR of a receipt photo given as bytes, a path or a binary file."""
import io
import os
from dataclasses import dataclass

from PIL import Image

from .receipt_qr import load_gray, load_rgb, recover

# Phones save 12 or 24 MP by default. A 48 MP photo is refused before decoding.
MAX_PIXELS = 25_000_000
# Larger photos are scanned at this size; 4032 x 3024, the usual 12 MP photo,
# stays untouched. This bounds the memory one scan needs.
SCAN_PIXELS = 12_500_000


class ImageError(ValueError):
    """The file is not a JPEG, PNG or HEIF image, or it cannot be decoded."""


class ImageTooLarge(ImageError):
    """The image has more pixels than allowed. Checked in the header, before decoding."""


class ReadError(ValueError):
    """The image opened, but no QR code could be read from it."""


@dataclass(frozen=True)
class Result:
    data: bytes
    """The bytes the QR code holds."""
    png: bytes
    """A clean copy of the code as PNG, already read back and compared with data."""

    @property
    def text(self):
        """The bytes as UTF-8 text, with U+FFFD in place of invalid sequences."""
        return self.data.decode("utf-8", errors="replace")


def read(source, *, record=None, max_pixels=MAX_PIXELS, scan_pixels=SCAN_PIXELS):
    """Reads the QR code from a HEIC, JPEG or PNG photo.

    source is the file as bytes, a path, or a binary file object. Pass a
    steps.Steps as record to collect the intermediate images, on a failed read
    too. max_pixels=None turns off the size limit, scan_pixels=None scans the
    photo at full size.
    """
    opener = _opener(source)
    try:
        gray = load_gray(opener(), max_pixels, scan_pixels)
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge(f"The image has more than {max_pixels} pixels.") from exc
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise
    except Exception as exc:  # Malformed files raise a variety of decoder errors.
        raise ImageError("Could not open the image. Use HEIC, JPEG or PNG.") from exc
    try:
        data, png = recover(gray, record, load_color=lambda: load_rgb(opener(), max_pixels, scan_pixels))
    except ValueError as exc:
        raise ReadError(str(exc)) from exc
    return Result(data, png)


def _opener(source):
    """A function that gives a fresh readable source each time: colour is decoded on a second pass."""
    if isinstance(source, (str, os.PathLike)):
        return lambda: source
    if isinstance(source, (bytes, bytearray, memoryview)):
        body = bytes(source)
    else:
        body = source.read()
    return lambda: io.BytesIO(body)
