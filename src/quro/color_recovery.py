"""Recover monochrome receipt QRs obscured by coloured ink or local glare."""
from itertools import islice

import cv2
import numpy as np

from . import marker_grid
from . import steps
from .erasures import remainder_modules, repair, uncertain_modules


def _suppress_ink(rgb):
    """Lift strongly coloured strokes while preserving neutral black print."""
    red, green, blue = cv2.split(rgb)
    high = cv2.max(red, cv2.max(green, blue))
    low = cv2.min(red, cv2.min(green, blue))
    chroma = high - low
    # A colour cast or tinted paper alone is no reason to retry. Look for
    # narrow strokes whose channel spread stands out from the local background.
    excess = cv2.subtract(chroma, cv2.blur(chroma, (25, 25)))
    if np.count_nonzero(excess > 35) < max(16, high.size // 6000):
        return None
    # The brightest channel is the least attenuated by translucent ink.
    # Compensate for residual darkening above the ordinary colour noise floor.
    return cv2.add(high, cv2.subtract(chroma, 20))


def _local_scores(values):
    """Compare each cell with nearby ink and paper in the clearest channel."""
    # A 5×5 patch generally contains both colours. Use the 6th and 21st
    # values to avoid letting a single fleck or reflection set the contrast.
    padded = cv2.copyMakeBorder(values, 2, 2, 2, 2, cv2.BORDER_REFLECT_101)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5), axis=(0, 1))
    samples = windows.reshape(*values.shape, 25)
    samples.partition((5, 20), axis=-1)
    white = samples[..., 20].astype(np.float32)
    spread = white - samples[..., 5]
    # At the edge of a faded patch the neighbours may still be much
    # darker than the remaining print. Bound the departure from paper.
    margin = white - np.clip(spread / 2, 2, 15) - values
    # At a boundary between two lighting conditions, prefer the channel
    # with both good local contrast and evidence in the current cell.
    channel = (spread + margin).argmax(axis=-1, keepdims=True)
    return np.take_along_axis(margin, channel, axis=-1)[..., 0]


def _read_color_window(values):
    from . import receipt_qr as q

    scores = _local_scores(values)
    layout = q.restore_structure(scores > 0, np.zeros_like(scores, bool), upright=True)
    if layout is None:
        return None
    matrix, _, error, mask = layout
    value = q.read_matrix(matrix)
    if value is not None:
        return q.MatrixRead(value, matrix)
    missing = uncertain_modules(abs(scores), error)
    missing[remainder_modules(len(scores))] = True
    restored = repair(matrix, missing, error, mask)
    if restored is not None and (value := q.read_matrix(restored)) is not None:
        return q.MatrixRead(value, matrix, restored)
    return None


def _scan_glare(rgb, candidates):
    """Rank existing grids using the fixed patterns before sampling full RGB."""
    from . import receipt_qr as q

    ranked = []
    for corners, n in islice(candidates, 10):
        pattern = q.known_patterns(n)
        y, x = np.where(pattern != 2)
        matrix = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
        centres = cv2.perspectiveTransform(np.float32([np.column_stack((x, y))]), matrix)
        colours = cv2.remap(rgb, centres, None, cv2.INTER_LINEAR, borderValue=(255, 255, 255))[0]
        darkest = colours.min(axis=1)
        black = pattern[y, x] == 1
        contrast = darkest[~black].mean() - darkest[black].mean()
        if contrast > 10:
            ranked.append((contrast, corners, n))

    scale = marker_grid.SCALE
    seen = set()
    for _, corners, n in sorted(ranked, key=lambda item: -item[0])[:2]:
        side = n * scale
        transform = cv2.getPerspectiveTransform(corners, marker_grid._bounds(side))
        square = cv2.warpPerspective(rgb, transform, (side, side), borderMode=cv2.BORDER_REPLICATE)
        # Preserve the marker fit across areas with no visible edges.
        # A local phase estimate can drift by whole cells under glare.
        y, x = (np.mgrid[:n, :n].astype(np.float32) + 0.5) * scale - 0.5
        reads = []
        for width in (3, 5, 7):
            values = cv2.remap(cv2.blur(square, (width, width)), x, y, cv2.INTER_LINEAR)
            read = _read_color_window(values)
            if read is not None:
                reads.append(read)
        read = q.confirmed_read(reads, seen)
        if read is not None:
            if steps.active():
                guide = cv2.cvtColor(square, cv2.COLOR_RGB2GRAY)
                steps.photo("color", "Find detail under glare",
                            "Choose the colour channel with the clearest contrast in each small patch.", guide)
                view = cv2.resize(guide, (n * q.STEP, n * q.STEP))
                offsets = np.zeros_like(x)
                steps.grid(view, offsets, offsets, "Two sampling windows agree on the data.")
                read.record()
                q.record_flattened(guide, marker_grid._bounds(side), n, matrix=read.matrix)
            return read
    return None


def scan_color(rgb, candidates=None):
    """Retry marker sampling on a colour-corrected view of an RGB photo.

    Optional candidates give corners in the original photo and a grid size.
    Marker sampling still requires matching decodes from separate windows.
    """
    from .receipt_qr import scan_markers

    original = rgb
    height, width = rgb.shape[:2]
    scale = min(1.0, 1200 / max(width, height))
    if min(height, width) * scale < 21:
        return None
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    adjusted = _suppress_ink(rgb)
    cached = list(candidates) if candidates is not None else []

    # Reuse the grayscale geometry first. A stroke can obscure a finder,
    # so allow one new search if those candidates fail.
    def grids():
        for corners, n in cached:
            yield corners * scale, n
        for corners, n in marker_grid.grids(adjusted):
            cached.append((corners / scale, n))
            yield corners, n

    if adjusted is not None:
        with steps.attempt() as attempt:
            steps.photo(
                "color", "Reduce coloured ink",
                "The brightest colour channel helps separate pen strokes from the dark printed code.",
                adjusted,
            )
            read = scan_markers(adjusted, candidates=grids())
            if read is not None:
                attempt.commit()
                return read

    # Retry only if some bright areas retain meaningful colour differences.
    # A sparse preview avoids splitting the full-resolution phone photo.
    red, green, blue = cv2.split(rgb[::4, ::4])
    high, low = cv2.max(red, cv2.max(green, blue)), cv2.min(red, cv2.min(green, blue))
    bright = (high >= 240) & (high - low >= 8)
    if np.count_nonzero(bright) < max(16, high.size // 500):
        return None
    if not cached and adjusted is None:
        red, green, blue = cv2.split(rgb)
        guide = cv2.min(red, cv2.min(green, blue))
        cached = [(corners / scale, n) for corners, n in marker_grid.grids(guide)]
    # OpenCV's remap uses signed 16-bit image coordinates.
    if max(width, height) >= 32767:
        return _scan_glare(rgb, ((corners * scale, n) for corners, n in cached))
    return _scan_glare(original, cached)
