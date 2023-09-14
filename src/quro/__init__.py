"""Reads a single QR code on a receipt photo, even with fading, streaks, tears or blur.

    import quro

    result = quro.read("receipt.heic")
    print(result.text)

read() takes a HEIC, JPEG or PNG file. scan() and recover() work on a
grayscale image already in memory, such as a numpy array from OpenCV.
"""
from .reader import MAX_PIXELS, SCAN_PIXELS, ImageError, ImageTooLarge, ReadError, Result, read
from .receipt_qr import load_gray, load_rgb, read_code, recover, render, reprint, scan
from .steps import Steps

__version__ = "0.1.0"

__all__ = [
    "MAX_PIXELS",
    "SCAN_PIXELS",
    "ImageError",
    "ImageTooLarge",
    "ReadError",
    "Result",
    "Steps",
    "load_gray",
    "load_rgb",
    "read",
    "read_code",
    "recover",
    "render",
    "reprint",
    "scan",
]
