"""Recover washed-out patches using alignments retained from the faded-print pass."""
from itertools import groupby, islice

import cv2
import numpy as np

from . import steps
from .erasures import BlockRecovery, uncertain_modules


def _patchy(gray, corners, n):
    """Look for regions with much less ink than the rest at three pixels per cell."""
    from . import receipt_qr as q

    small = q.rectify(gray, corners, n * 3)
    paper = cv2.dilate(small, np.ones((9, 9), np.uint8))
    local = cv2.blur(cv2.subtract(paper, small), (21, 21))[1::3, 1::3]
    faint, strong = np.percentile(local, (10, 80))
    return strong >= 20 and faint < 0.3 * strong


def _repair(ink, alignment):
    """A pale cell is less trustworthy when little ink survives in its neighbours."""
    from . import receipt_qr as q

    rotation, dx, dy = alignment
    blocks = BlockRecovery()
    result = None
    for width in (7, 9, 11):
        density = np.rot90(q.sample_at_offsets(ink, dx, dy, (width, width)), rotation)
        local = cv2.blur(density, (3, 3))
        bits = density > 10 + 0.2 * local
        layout = q.restore_structure(bits, np.zeros_like(bits), upright=True)
        if layout is None:
            continue
        matrix, _, error, mask = layout
        # A washed-out black cell can be far below the threshold. Rank
        # erasures by surviving ink, even for an apparently clear white.
        missing = uncertain_modules(density + 0.5 * local, error)
        restored = blocks.observe(matrix, missing, error, mask, width)
        if restored is None:
            continue
        if result is not None and not np.array_equal(result.repaired, restored):
            raise ValueError("Conflicting repairs of the faint QR. Try a clearer photo.")
        value = q.read_matrix(restored)
        if value is not None:
            result = q.MatrixRead(value, matrix, restored)
    return result


def scan_faint(gray, grids):
    """Retry at most two patchy outlines with their original grid alignments."""
    from . import receipt_qr as q

    # The two turns of an outline share the image and ink filter. Each turn
    # has its own alignment and must independently verify every parity block.
    def key(grid):
        corners, n, _, _ = grid
        return corners.tobytes(), n

    attempts = 0
    for _, group in groupby(islice(grids, 16), key):
        variants = list(group)
        corners, n, _, _ = variants[0]
        if not _patchy(gray, corners, n):
            continue
        square = q.rectify(gray, corners, n * q.STEP, padding=q.MARGIN * q.STEP)
        ink = q.residual_ink(square, 41, 1)
        for _, _, turn, alignment in variants[:2]:
            read = _repair(np.rot90(ink, turn), alignment)
            if read is None:
                continue
            if steps.active():
                steps.photo("outline", "Locate faded print",
                            "Parts of this QR have much less visible ink than the surrounding paper.",
                            gray, highlight=corners)
                _, dx, dy = alignment
                view = np.rot90(square, turn)
                with steps.attempt(turns=-turn) as attempt:
                    steps.grid(view, dx, dy, "Pale areas are checked against neighbouring cells and QR parity.")
                    attempt.commit()
                read.record()
                steps.flattened(view, dx, dy, read.repaired)
            return read
        del ink, square
        attempts += 1
        if attempts == 2:
            break
    return None
