"""Recover a missing bottom or right QR edge over a textured background."""
from itertools import chain, islice

import cv2
import numpy as np

from . import marker_grid
from . import steps
from .erasures import remainder_modules, repair, uncertain_modules


def _small_pairs(gray, markers):
    """Project short codes with two finders and too few internal targets for a homography."""
    if len(markers) < 2 or markers[1][0] < 0.45:
        return
    (_, a, p), (_, b, q) = markers[:2]
    estimate = 7 + 2 * np.linalg.norm(b - a) / (p + q)
    if not 17 <= estimate <= 51 or max(p, q) > 1.5 * min(p, q):
        return
    ranked = []
    for start, end in ((a, b), (b, a)):
        u, v = end - start
        down = np.float32([-v, u])
        quad = np.float32([start, end, start + down, end + down])
        sizes = marker_grid.SIZES
        for size in sizes[np.argsort(abs(sizes - estimate))[:5]]:
            n = int(size)
            if n >= 45:  # marker_grid already fits the larger versions
                continue
            score, _ = marker_grid._timing(gray, quad[:3], n)
            if score > 25:
                ranked.append((score, quad, n))
    for _, quad, n in sorted(ranked, key=lambda item: -item[0])[:2]:
        for oriented in (quad, quad[[1, 3, 0, 2]]):
            transform = marker_grid._project(oriented, n)
            yield cv2.perspectiveTransform(marker_grid._bounds(n)[None], transform)[0], n


def _edges(values):
    """Distance to the last visible cell along a locally varying tear."""
    for right, view in enumerate((values, values.T)):
        # The desk may be as dark as the ink. Look for the disappearance of
        # cell-to-cell transitions along the edge, regardless of brightness.
        changes = np.minimum(np.abs(np.diff(view, axis=1)), 80)
        strength = changes.mean(axis=1)
        reference = np.median(strength)
        if reference < 8 or strength[-1] >= 0.5 * reference:
            continue
        depth = np.argmin(strength[::-1] < 0.5 * reference)
        if not 1 <= depth <= len(view) / 4:
            continue
        # Count only quiet rows contiguous with the outside. Bound local
        # deviations so an interior run of identical bits stays on the paper.
        local = cv2.blur(changes, (7, 1))
        runs = (local[::-1] < 0.5 * reference).cumprod(axis=0).sum(axis=0)
        lost = np.clip(np.pad(runs, (0, 1), mode="edge"), depth - 1, depth + 2)
        distance = np.arange(len(view), 0, -1)[:, None] - lost
        yield distance.T if right else distance


def _vote(values, distance):
    from .receipt_qr import MatrixRead, read_matrix, restore_structure

    threshold = cv2.blur(values, (7, 7))
    lost = distance <= 0
    lost[remainder_modules(len(lost))] = True
    layout = restore_structure(values < threshold, lost, upright=True)
    if layout is None:
        return None
    matrix, _, error, mask = layout
    # A few fibres or a shadow can obscure the cells just inside the tear.
    confidence = np.abs(values - threshold)
    confidence[distance == 1] *= 0.2
    confidence[distance == 2] *= 0.45
    confidence[lost] = -1
    missing = lost | uncertain_modules(confidence, error)
    repaired = repair(matrix, missing, error, mask)
    if repaired is not None:
        data = read_matrix(repaired)
        if data is not None:
            return MatrixRead(data, matrix, repaired, lost | (matrix != repaired))
    return None


def _measure(gray, corners, pattern):
    """Keep a margin for cells whose centres move beyond a skewed projection."""
    n, scale, pad = len(pattern), marker_grid.SCALE, 5
    dest = (marker_grid._bounds(n) + pad + 0.5) * scale - 0.5
    side = (n + 2 * pad) * scale
    square = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(corners, dest),
                                 (side, side), borderMode=cv2.BORDER_REPLICATE)
    y, x = (np.mgrid[:n, :n].astype(np.float32) + pad + 0.5) * scale - 0.5
    for _, dx, dy in marker_grid.measure(gray, corners, pattern):
        u, v = x + dx * scale, y + dy * scale
        samples = [cv2.remap(cv2.blur(square, window), u, v, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                   for window in ((7, 7), (5, 7), (7, 5))]
        contrast = samples[0][pattern == 0].mean() - samples[0][pattern == 1].mean()
        if contrast >= 30:
            yield samples, dx, dy


def scan_torn(gray, candidates=None, markers=None):
    """Require two sampling windows to reconstruct an identical, verified matrix."""
    from . import receipt_qr as qr

    if min(gray.shape) < 21:
        return None
    if candidates is None:
        candidates = marker_grid.grids(gray)
    if markers is None:
        markers = marker_grid._finders(gray)
    for corners, n in chain(islice(candidates, 6), _small_pairs(gray, markers)):
        # Check one sample per cell before allocating the larger warped image.
        transform = cv2.getPerspectiveTransform(corners, marker_grid._bounds(n))
        coarse = cv2.warpPerspective(gray, transform, (n, n), borderMode=cv2.BORDER_REPLICATE)
        if next(_edges(coarse.astype(np.float32)), None) is None:
            continue
        seen = None
        for samples, dx, dy in _measure(gray, corners, qr.known_patterns(n)):
            for distance in _edges(samples[0]):
                votes = []
                for values in samples:
                    read = _vote(values, distance)
                    if read is None:
                        continue
                    if seen is not None and not np.array_equal(seen, read.repaired):
                        raise ValueError("Conflicting repairs of the torn QR. Try a clearer photo.")
                    seen = read.repaired
                    votes.append(read)
                if len(votes) < 2:
                    continue
                read = votes[0]
                if steps.active():
                    steps.photo("outline", "Trace the torn edge",
                                "The grid follows the remaining corner squares and the internal markers.",
                                gray, highlight=corners)
                    square = qr.rectify(gray, corners, n * qr.STEP)
                    steps.straightened(square, n)
                    steps.grid(square, dx * qr.STEP, dy * qr.STEP,
                               "Where the pattern stops, the missing cells follow the tear in the paper.")
                    read.record()
                    qr.record_flattened(gray, corners, n, dx * qr.STEP, dy * qr.STEP, matrix=read.repaired)
                return read
    return None
