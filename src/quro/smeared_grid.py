"""Read a dense, smeared QR on bent paper with a learned per-photo equaliser.

Motion blur or a soft lens spreads each cell's ink over its neighbours, so a
plain threshold fails even on a well-placed grid. Two steps fix that:

1. The grid follows the paper. The finders and every alignment pattern are
   located, and a smooth quadratic or cubic map from cell to photo is fitted
   to them, instead of one perspective through three corners.
2. Each cell is read from the 5 × 5 cells around it. A ridge regression on the
   photo's own fixed patterns learns how the blur mixes neighbouring cells,
   and undoes it for the data cells.

Two different fits must reconstruct the same parity-checked matrix.
"""
import cv2
import numpy as np

from . import marker_grid
from . import steps
from .erasures import remainder_modules, repair, uncertain_modules

# Alignment patterns exist from version 2, but a curved fit needs several:
# version 7 (45 × 45) is the first with six of them.
MIN_SIZE = 45


def _terms(x, y, degree):
    terms = [np.ones_like(x), x, y, x * x, x * y, y * y]
    if degree == 3:
        terms += [x ** 3, x * x * y, x * y * y, y ** 3]
    return np.stack(terms, -1)


def bent_centres(gray, corners, n, degree, rounds=2):
    """Cell centres from a polynomial fitted to the finder and alignment patterns."""
    unit = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
    initial = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners).astype(np.float64)
    y, x = np.mgrid[:n, :n].astype(np.float64)
    grid = (np.stack([x, y], -1) - n / 2) / n
    centres = None
    for _ in range(rounds):
        cells, points, weights = [], [], []
        for cx, cy, u, v, score in marker_grid.target_matches(gray, initial, n, 2):
            if score < 0.3:
                continue
            cells.append((cx, cy))
            points.append(cv2.perspectiveTransform(np.float64([[[cx + u, cy + v]]]), initial)[0, 0])
            weights.append(score)
        # Leave a few more targets than coefficients, so one bad match cannot steer the fit.
        if len(cells) < _terms(np.zeros(1), np.zeros(1), degree).shape[1] + 3:
            return None
        cells = (np.float64(cells) - n / 2) / n
        weights = np.float64(weights)[:, None]
        design = _terms(cells[:, 0], cells[:, 1], degree) * weights
        coef = np.linalg.lstsq(design, np.float64(points) * weights, rcond=None)[0]
        centres = _terms(grid[..., 0], grid[..., 1], degree) @ coef
        quad = np.float32([centres[0, 0], centres[0, -1], centres[-1, -1], centres[-1, 0]])
        initial = cv2.getPerspectiveTransform(unit, quad).astype(np.float64)
    return centres.astype(np.float32)


def neighbourhood(gray, centres, radius):
    """Brightness at each cell and at whole-cell steps around it, plus a constant."""
    across = np.gradient(centres, axis=1)
    down = np.gradient(centres, axis=0)
    image = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.6) / 255
    features = [np.ones(centres.shape[:2], np.float32)]
    for a in range(-radius, radius + 1):
        for b in range(-radius, radius + 1):
            p = centres + a * across + b * down
            features.append(cv2.remap(image, np.ascontiguousarray(p[..., 0]), np.ascontiguousarray(p[..., 1]),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(features, -1)


def equalised(features, pattern):
    """Ink scores from a ridge fit on the fixed patterns: positive means dark."""
    known = pattern != 2
    train = features[known].astype(np.float64)
    target = pattern[known] * 2.0 - 1
    weights = np.linalg.solve(train.T @ train + np.eye(train.shape[1]), train.T @ target)
    return features @ weights


def _reads(gray, corners, n):
    from . import receipt_qr as qr

    pattern = qr.known_patterns(n)
    frame = qr.function_patterns(n)
    finders = np.zeros((n, n), bool)
    finders[:8, :8] = finders[:8, -8:] = finders[-8:, :8] = True
    for degree in (2, 3):
        centres = bent_centres(gray, corners, n, degree)
        if centres is None:
            continue
        for radius in (2, 3):
            scores = equalised(neighbourhood(gray, centres, radius), pattern)
            if np.count_nonzero(finders & ((scores > 0) != frame)) > 0.15 * finders.sum():
                continue
            layout = qr.restore_structure(scores > 0, np.zeros((n, n), bool), upright=True)
            if layout is None:
                continue
            matrix, _, error, mask = layout
            missing = uncertain_modules(np.abs(scores), error)
            missing[remainder_modules(n)] = True
            repaired = repair(matrix, missing, error, mask)
            if repaired is None:
                continue
            value = qr.read_matrix(repaired)
            if value is not None:
                yield qr.MatrixRead(value, matrix, repaired), centres


def scan_smeared(gray, candidates):
    """Return a read that two fits reconstruct identically, or None."""
    from . import receipt_qr as qr

    for corners, n in list(candidates)[:4]:
        if n < MIN_SIZE or n % 4 != 1:
            continue
        first = None
        for read, centres in _reads(gray, corners, n):
            if first is None:
                first = read
                continue
            if not np.array_equal(first.repaired, read.repaired):
                raise ValueError("Conflicting repairs of the smeared QR. Try a sharper photo.")
            if steps.active():
                steps.photo("outline", "Follow the alignment marks",
                            "Every small square inside the code pins the grid, so it can follow bent paper.",
                            gray, highlight=corners)
                side = n * qr.STEP
                square = qr.rectify(gray, corners, side)
                # Where the fitted centres land on the straightened square.
                to_square = cv2.getPerspectiveTransform(
                    corners, np.float32([[0, 0], [side, 0], [side, side], [0, side]]))
                placed = cv2.perspectiveTransform(centres.reshape(-1, 1, 2), to_square).reshape(n, n, 2)
                regular = np.arange(n, dtype=np.float32) * qr.STEP + (qr.STEP - 1) / 2
                dx, dy = placed[..., 0] - regular, placed[..., 1] - regular[:, None]
                steps.grid(square, dx, dy, "Each cell is read from the cells around it, undoing the smear "
                           "that the fixed patterns reveal.")
                read.record()
                qr.record_flattened(gray, corners, n, dx, dy, matrix=read.repaired)
            return read
    return None
