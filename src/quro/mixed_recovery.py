"""Read creased thermal receipts with both print-head gaps and a faded patch.

Along the paper feed the edges give the row spacing. Across the feed the
stripes themselves have sharp edges, so start with the alignment marks and
refine only where both dark-to-light and light-to-dark edges repeat.
"""
from itertools import islice

import cv2
import numpy as np

from . import dead_lines
from . import erasures
from . import local_grid
from . import marker_grid
from . import steps
from . import torn_edge


# Horizontal samples per module in each strip through the row centres.
SAMPLES = 12


def single_finder_grids(outline, sizes, finders):
    """Seed a close-up grid when glare and a tear leave only the top left finder."""
    if outline is None or not finders or finders[0][0] < 0.55 or not cv2.isContourConvex(outline):
        return
    _, centre, pitch = finders[0]
    distances = np.linalg.norm(outline - centre, axis=1)
    if distances.min() > 8 * pitch:
        return
    # A torn side is short. Use the longest side for scale and all four
    # edges for rotation, then let the internal marks constrain the bend.
    corners = np.roll(outline, -distances.argmin(), axis=0)
    edges = np.roll(corners, -1, axis=0) - corners
    side = np.linalg.norm(edges, axis=1).max()
    u, v = edges[1] - edges[3]
    right = edges[0] - edges[2] + np.float32([v, -u])
    length = np.linalg.norm(right)
    if length < side:
        return
    u, v = right / length
    axes = np.float32([[u, v], [-v, u]])
    for n in sizes:
        if 0.75 * pitch < side / n < 1.25 * pitch:
            yield centre + ((marker_grid._bounds(n) - 3) * side / n) @ axes, n


def _column_shift(rows):
    """Fractional column correction from edges shared across adjacent rows."""
    # Each strip covers a whole number of modules. Wrap the difference
    # so the outermost columns contribute at the same phase as the interior.
    gradient = np.roll(rows, -2, axis=1) - np.roll(rows, 2, axis=1)
    rising = cv2.blur(np.maximum(gradient, 0), (1, 15))
    falling = cv2.blur(np.maximum(-gradient, 0), (1, 15))
    # A permanent gap has the same edge polarity on every line. At a
    # real cell boundary the polarity depends on the two printed bits.
    edges = np.minimum(rising, falling) ** 0.7
    angle = (np.arange(rows.shape[1]) + 0.5) * (2 * np.pi / SAMPLES)

    def smooth(values):
        local = cv2.GaussianBlur(values, (16 * SAMPLES + 1, 15), 3 * SAMPLES, sigmaY=3)
        return local[:, SAMPLES // 2::SAMPLES]

    cosine = smooth(edges * np.cos(angle).astype(np.float32))
    sine = smooth(edges * np.sin(angle).astype(np.float32))
    shift = np.arctan2(sine, cosine) / (2 * np.pi)
    reliable = np.hypot(sine, cosine) > 0.15 * smooth(edges)
    return cv2.GaussianBlur(shift * reliable, (0, 0), 1)


def _grids(gray, candidates):
    """Rank marker support before spending time on the two best fits."""
    ranked = []
    for corners, n in islice(candidates, 12):
        if not 45 <= n <= 177 or n % 4 != 1:
            continue
        pitch = np.sqrt(cv2.contourArea(corners)) / n
        if pitch < 4:
            continue
        transform = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
        marks = np.asarray(list(marker_grid.target_matches(gray, transform, n, 4, 3)))
        # A faint nearby mark can constrain a bend at the edge of a highlight.
        # Larger displacements need a stronger match.
        distance = np.abs(marks[:, 2:4]).max(axis=1)
        keep = (marks[:, 4] > 0.32) & (distance < np.where(marks[:, 4] > 0.55, 3.5, 2.5))
        # The first three targets are finders. A torn finder can match a
        # nearby data patch and pull the entire corner out of alignment.
        keep[:3] &= marks[:3, 4] > 0.5
        if keep.sum() < 6 or np.count_nonzero(keep & (marks[:, 4] > 0.5)) < 5:
            continue
        # A neighbouring QR size can match a few data patches well but
        # usually requires larger corrections across the whole grid.
        score = (marks[keep, 4] / (1 + 0.5 * distance[keep])).sum() / len(marks)
        ranked.append((score, corners, n, pitch, transform, marks[keep]))
    return sorted(ranked, key=lambda item: -item[0])[:2]


def _extend_to_edge(offsets):
    """Continue the bend from intact print where the last markers are unreliable."""
    n = len(offsets)
    # A tear can take up to a quarter of the side. Fit a separate quadratic
    # on each line, retaining the measured offsets throughout its intact part.
    stop = 3 * n // 4
    x = np.linspace(-1, 1, n)
    curve = np.column_stack((x * x, x, np.ones(n)))
    fit = np.linalg.lstsq(curve[:stop], offsets[:, :stop].T, rcond=None)[0]
    result = offsets.copy()
    result[:, stop:] = (curve[stop:] @ fit).T
    return result


def _measure(gray, corners, n, pitch, transform, marks):
    """Fit each axis separately and sample distinct windows on the original print."""
    field = local_grid._offsets(marks[:, :2], marks[:, 2:4], n)
    if field is None:
        return
    dx = field[..., 0]
    square = cv2.GaussianBlur(marker_grid._square(gray, corners, n), (3, 3), 0.7)
    dy = marker_grid._phase(square.T, 9).T

    # Filter only the area occupied by the code. Window dimensions follow
    # the print even on a photo turned through a quarter turn.
    left, top = np.maximum(0, np.floor(corners.min(0) - 5 * pitch).astype(int))
    right, bottom = np.minimum(gray.shape[::-1], np.ceil(corners.max(0) + 5 * pitch).astype(int))
    if right <= left or bottom <= top:
        return
    patch = gray[top:bottom, left:right]
    u, v = corners[1] - corners[0]

    def sample(points, window):
        pixels = cv2.perspectiveTransform(points, transform) - np.float32([left, top])
        blurred = cv2.blur(patch, window[::-1] if abs(u) < abs(v) else window)
        return cv2.remap(blurred, pixels, None, cv2.INTER_LINEAR, borderValue=255).astype(np.float32)

    y, x = np.mgrid[:n, :n * SAMPLES].astype(np.float32)
    strips = np.stack([(x + 0.5) / SAMPLES - 0.5, y], axis=-1)
    strips += cv2.resize(np.stack([dx, dy], axis=-1), (n * SAMPLES, n))
    dx = dx + _column_shift(sample(strips, (1, 5)))
    y, x = np.mgrid[:n, :n].astype(np.float32)

    def odd(fraction):
        return 2 * int(pitch * fraction / 2) + 1

    # Rounding both fractions to the same odd number would leave only
    # one measurement at common pitches such as seven pixels per cell.
    wide, tall = odd(0.8), odd(0.55)
    widths = wide, min(wide - 2, odd(0.6))
    heights = tall, min(tall - 2, odd(0.4))

    def windows(sx, sy):
        centres = np.stack([x + sx, y + sy], axis=-1)
        return [sample(centres, (w, h)) for w in widths for h in heights]

    samples = windows(dx, dy)
    yield samples, dx, dy, None
    # The row phase is still measurable up to a bottom tear. At a right
    # tear, lost markers can also displace the last surviving columns.
    for distance in torn_edge._edges(samples[0]):
        lost = distance <= 0
        yield samples, dx, dy, lost
        if distance[0, -1] <= 0:
            sx = _extend_to_edge(dx)
            yield windows(sx, dy), sx, dy, lost


def _read(values, lost):
    """Rank doubtful cells by line contrast and surrounding ink, one vote per window."""
    from . import receipt_qr as qr

    clear = np.zeros_like(values, dtype=bool)
    if lost is None:
        lost = clear
        ink = np.maximum(np.percentile(values, 95) - values, 0).astype(np.float32)
        margin = ink - 0.42 * cv2.blur(ink, (1, 13)) - 1.8
        nearby = cv2.blur(ink, (9, 9))
        confidence = abs(margin) * np.clip((nearby - 4) / 20, 0.03, 1)
        # Flecks inside a washed-out patch can look convincingly dark.
        # Retry with all cells there ranked behind the intact print.
        ranks = (np.where(nearby < level, confidence * 0.0001, confidence) for level in (0, 14, 16))
    else:
        # The surface beyond a tear can be darker than the paper. Estimate
        # paper locally and reserve erasures for every cell past the tear.
        ink = cv2.dilate(values, np.ones((5, 5), np.uint8)) - values
        contrast = max(np.percentile(ink, 95), 1)
        margin = ink - 0.7 * cv2.blur(ink, (1, 13)) - 0.08 * contrast
        # In faded areas, flecks weaker than the minimum print threshold
        # carry little evidence even if they are darker than their column.
        visibility = np.clip((cv2.blur(ink, (5, 5)) / contrast - 0.08) / 0.25, 0.01, 1)
        ranks = (abs(margin) * visibility, abs(margin))
    for rank in ranks:
        layout = qr.restore_structure(margin > 0, lost | (rank < 2), upright=True)
        if layout is None:
            continue
        matrix, _, error, mask = layout
        repaired = dead_lines.repair(matrix, lost, rank, error, mask)
        if repaired is None or erasures.repair(repaired, clear, error, mask) is None:
            continue
        value = qr.read_matrix(repaired)
        if value is not None:
            return qr.MatrixRead(value, matrix, repaired, lost | (matrix != repaired))
    return None


def scan_mixed(gray, candidates):
    """Require the same complete matrix from two distinct windows on one grid."""
    from . import receipt_qr as qr

    if max(gray.shape) >= 32767:
        return None
    seen = confirmed = None
    for _, corners, n, pitch, transform, marks in _grids(gray, candidates):
        for samples, dx, dy, lost in _measure(gray, corners, n, pitch, transform, marks):
            matches = 0
            for values in samples:
                read = _read(values, lost)
                if read is None:
                    continue
                if seen is not None and not np.array_equal(seen, read.repaired):
                    raise ValueError("Conflicting QR repairs. Try a clearer photo of a single code.")
                seen = read.repaired
                matches += 1
                if matches == 2:
                    confirmed = read, corners, dx, dy, lost
                    break
            if matches == 2:
                break
    if confirmed is None:
        return None
    read, corners, dx, dy, lost = confirmed
    if steps.active():
        n = len(dx)
        steps.photo("outline", "Locate the surviving marks",
                    "The visible alignment marks locate the grid even where a corner has faded.",
                    gray, highlight=corners)
        dx, dy = dx * qr.STEP, dy * qr.STEP
        caption = ("Follow the curved rows and measure the ink in each print column separately."
                   if lost is None else "Continue the grid from intact paper and mark the torn cells as missing.")
        steps.grid(qr.rectify(gray, corners, n * qr.STEP), dx, dy, caption)
        read.record()
        qr.record_flattened(gray, corners, n, dx, dy, matrix=read.repaired)
    return read
