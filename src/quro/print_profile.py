"""Recover streaked print using the ink pattern repeated down each column."""
import cv2
import numpy as np

from .erasures import BlockRecovery, uncertain_modules
from . import local_grid
from . import marker_grid
from . import steps


def _scores(samples):
    """Estimate each print-head element's contrast from dark and light cells."""
    low, high = np.percentile(samples, [20, 80], axis=0)
    for _ in range(3):
        dark = samples > (low + high) / 2
        low = (samples * ~dark).sum(0) / np.maximum(1, (~dark).sum(0))
        high = (samples * dark).sum(0) / np.maximum(1, dark.sum(0))
        high = np.minimum(high, low + 155)
    # A dead element shows almost no contrast. Give it little influence on
    # the decision, and give a whole weak column low confidence for parity.
    contrast = np.where(dark.any(0) & ~dark.all(0), high - low, 0)
    weight = 25 + np.linalg.norm(contrast, axis=1)
    return ((samples - (high + low) / 2) * contrast).sum(-1) / weight


def _read(ink, centres):
    """Keep separate votes for window heights, never for trims of one window."""
    from . import receipt_qr as q

    n = len(centres)
    across = np.gradient(centres, axis=1)
    offsets = np.linspace(-0.45, 0.45, 10, dtype=np.float32)
    points = centres[:, :, None] + across[:, :, None] * offsets[None, None, :, None]
    blocks = BlockRecovery()
    result = None
    for height in (9, 11, 13, 15):
        averaged = cv2.blur(ink, (3, height))
        samples = cv2.remap(averaged, points.reshape(n, -1, 2), None, cv2.INTER_LINEAR).reshape(n, n, -1)
        for margin in (1, 2):
            scores = _scores(samples[:, :, margin:-margin])
            layout = q.restore_structure(scores > 0, np.zeros((n, n), bool), upright=True)
            if layout is None:
                continue
            matrix, _, error, mask = layout
            missing = uncertain_modules(abs(scores), error)
            repaired = blocks.observe(matrix, missing, error, mask, height)
            if repaired is None:
                continue
            if result is not None:
                if not np.array_equal(result.repaired, repaired):
                    raise ValueError("Conflicting repairs of the streaked QR. Try a clearer photo.")
                continue
            value = q.read_matrix(repaired)
            if value is not None:
                result = q.MatrixRead(value, matrix, repaired)
    return result


def _refit(gray, faded):
    """Locate the markers again after removing perspective from a strong outline."""
    from . import receipt_qr as q

    if not faded:
        return None
    corners, n = faded[0]
    if not 45 <= n <= 129:
        return None
    scale, pad = 12, 36
    patch = q.rectify(gray, corners, n * scale, padding=pad)
    fitted = local_grid._controls(patch, marker_grid.grids(patch))
    if fitted is None:
        return None
    square = np.float32([[0, 0], [n, 0], [n, n], [0, n]]) * scale + pad
    back = cv2.getPerspectiveTransform(square, corners)
    original = cv2.perspectiveTransform(fitted[0][None], back)[0]
    if not cv2.isContourConvex(original) or cv2.contourArea(original, oriented=True) <= 0:
        return None
    return local_grid._controls(gray, [(original, fitted[1])])


def _plane(controls):
    """Fit a single perspective when most targets agree, ignoring outliers."""
    corners, n, points, shifts = controls
    correction, inliers = cv2.findHomography(points, points + shifts, cv2.RANSAC, 0.35)
    if correction is None or inliers.sum() < max(6, 0.7 * len(points)):
        return None
    bounds = marker_grid._bounds(n)
    to_photo = cv2.getPerspectiveTransform(bounds, corners)
    projected = cv2.perspectiveTransform(bounds[None], to_photo @ correction)[0]
    if not cv2.isContourConvex(projected) or cv2.contourArea(projected, oriented=True) <= 0:
        return None
    return projected


def _fits(gray, grids, faded):
    # At most three warps. The direct projection can be more accurate than
    # a flexible surface if streaks obscure a few of the control points.
    first = local_grid._controls(gray, grids[:1])
    if first is not None:
        plane = _plane(first)
        if plane is not None:
            yield plane, first[1], np.zeros((first[1], first[1], 2), np.float32)
    # Defer the second marker search until the original geometry has failed.
    for locate, candidates in ((local_grid._controls, grids), (_refit, faded)):
        controls = locate(gray, candidates)
        if controls is not None:
            corners, n, points, shifts = controls
            field = local_grid._offsets(points, shifts, n)
            if field is not None and np.max(np.abs(field)) <= 3:
                yield corners, n, field


def scan_profile(gray, grids, faded):
    """Use the fitted print direction and sample only the original photo."""
    from . import receipt_qr as q

    for corners, n, field in _fits(gray, grids, faded):
        square = q.rectify(gray, corners, n * q.STEP, padding=3 * q.STEP)
        y, x = q.cell_centres(n)
        centres = np.stack((x, y), axis=-1) + q.STEP * (field + 3)
        result = _read(q.residual_ink(square, 41, 1), centres)
        if result is None:
            continue
        if steps.active():
            steps.photo("outline", "Follow the printer streaks",
                        "The alignment marks show which cells share a printer column.", gray, highlight=corners)
            dx, dy = centres[..., 0] - x, centres[..., 1] - y
            steps.grid(square, dx, dy, "Stronger parts of each column carry more weight in the reading.")
            result.record()
            steps.flattened(square, dx, dy, result.repaired)
        return result
    return None
