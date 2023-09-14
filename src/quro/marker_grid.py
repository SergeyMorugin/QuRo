"""Locate QR grids from printed markers, independently of the outer contour."""
from itertools import combinations

import cv2
import numpy as np
import zxingcpp as zx
from segno import consts

# Coordinates in the fitted grid refer to module centres, starting at (0, 0).
SCALE = 8
SIZES = np.arange(21, 178, 4)


def _finders(gray, diagonal=False):
    """Correlate an entire 1:1:3:1:1 finder with a pyramid of the photo.

    The white ring still identifies a finder whose black rim touches other ink.
    Keep distinct peaks so one good corner cannot crowd out the other two.
    """
    template = np.full((16, 16), 255, np.uint8)
    template[1:-1, 1:-1] = 0
    template[3:-3, 3:-3] = 255
    template[5:-5, 5:-5] = 0
    if diagonal:
        turn = cv2.getRotationMatrix2D((7.5, 7.5), 45, 1)
        template = cv2.warpAffine(template, turn, template.shape, borderValue=255)
    scale = min(1.0, 880 / max(gray.shape))
    view = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    candidates = []
    for level in range(14):
        if level and level % 4 == 0:
            view = cv2.pyrDown(view)
        ratio = 2 ** (-(level % 4) / 4)
        if min(view.shape) * ratio < 18:
            break
        small = cv2.resize(view, None, fx=ratio, fy=ratio) if level % 4 else view
        # pyrDown centres on even source pixels. resize instead aligns the
        # half-pixel boundaries, so undo the two transforms separately.
        stride = 2 ** (level // 4)
        zoom = scale * ratio / stride
        scores = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
        for _ in range(6):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.38:
                break
            point = (np.float32([x, y]) + 8) / ratio - 0.5
            centre = (point * stride + 0.5) / scale - 0.5
            candidates.append((score, centre, 2 / zoom))
            scores[max(0, y - 7):y + 8, max(0, x - 7):x + 8] = 0

    selected = []
    for score, point, pitch in sorted(candidates, key=lambda item: -item[0]):
        if all(np.linalg.norm(point - xy) > 2 * max(pitch, p) for _, xy, p in selected):
            selected.append((score, point, pitch))
        if len(selected) == 8:
            break
    return selected


def _triples(markers):
    """Order likely right triangles as top left, top right, bottom left."""
    ranked = []
    for trio in combinations(markers, 3):
        scores, points, pitch = map(np.asarray, zip(*trio))
        if pitch.max() > 1.8 * pitch.min():
            continue
        hypotenuse = np.linalg.norm(points[[1, 2, 0]] - points[[2, 0, 1]], axis=1).argmax()
        a, b, c = np.roll(points, -hypotenuse, axis=0)
        u, v = b - a, c - a
        x, y = np.linalg.norm(u), np.linalg.norm(v)
        if min(x, y) < 10 * pitch.min() or max(x, y) > 1.45 * min(x, y):
            continue
        skew = abs(u @ v) / (x * y)
        if skew > 0.3:
            continue
        if u[0] * v[1] < u[1] * v[0]:
            b, c = c, b
        score = scores.sum() - 0.6 * skew - 0.4 * abs(np.log(x / y))
        estimate = 7 + (x + y) / (2 * pitch.mean())
        ranked.append((score, np.array([a, b, c]), estimate))
    return sorted(ranked, key=lambda item: -item[0])[:2]


def _timing(gray, points, n):
    """Score the alternating stripe three cells in from the finder centres.

    For each perspective k, t*(1+k)/(1+k*t) leaves the endpoints fixed.
    A white cell should be lighter than both neighbouring black cells.
    """
    start, end, other = points
    t = (np.arange(8, n - 8, dtype=np.float32) - 3) / (n - 7)
    k = np.linspace(-0.3, 0.3, 61, dtype=np.float32)[:, None]
    x = t * (1 + k) / (1 + k * t)
    y = (3 / (n - 7)) / (1 + k * t)
    xy = start + (end - start) * x[..., None] + (other - start) * y[..., None]
    samples = cv2.remap(gray, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    contrasts = samples[:, 1::2] - (samples[:, 2::2] + samples[:, :-1:2]) / 2
    score = np.clip(contrasts, -90, 90).mean(axis=1)
    best = score.argmax()
    return score[best], k[best, 0]


def _project(quad, n):
    anchors = np.float32([[3, 3], [n - 4, 3], [3, n - 4], [n - 4, n - 4]])
    return cv2.getPerspectiveTransform(anchors, np.float32(quad))


def target_matches(gray, initial, n, radius, finder_radius=1):
    """Measure finder and alignment-pattern displacements in module units."""
    scale = 6
    pad = radius + 4
    offset = (pad + 0.5) * scale - 0.5
    size = (n + 2 * pad) * scale
    to_grid = np.float64([[scale, 0, offset], [0, scale, offset], [0, 0, 1]])
    patch = cv2.warpPerspective(gray, to_grid @ np.linalg.inv(initial), (size, size), borderValue=255)
    patch = cv2.GaussianBlur(patch, (5, 5), 1)
    positions = consts.ALIGNMENT_POS[(n - 17) // 4 - 2]
    targets = [(3, 3), (n - 4, 3), (3, n - 4)]
    targets += [(x, y) for y in positions for x in positions
                if (x, y) not in ((6, 6), (6, n - 7), (n - 7, 6))]
    for i, (x, y) in enumerate(targets):
        r, search = (3, finder_radius) if i < 3 else (2, radius)
        tile = np.zeros(((2 * r + 1) * scale,) * 2, np.uint8)
        tile[scale:-scale, scale:-scale] = 255
        tile[2 * scale:-2 * scale, 2 * scale:-2 * scale] = 0
        top, left = (y + pad - r - search) * scale, (x + pad - r - search) * scale
        side = len(tile) + 2 * search * scale
        roi = patch[top:top + side, left:left + side]
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(roi, tile, cv2.TM_CCOEFF_NORMED))
        yield x, y, u / scale - search, v / scale - search, score


def _align(gray, quad, n, *, pair=False):
    """Locate the internal 5×5 targets, then fit perspective with outlier rejection."""
    if n < 25:
        return None
    initial = _project(quad, n)
    matches = target_matches(gray, initial, n, 13 if pair else 4)
    expected, measured = [], []
    for i, (x, y, dx, dy, score) in enumerate(matches):
        if score < 0.48 and (i >= 3 or pair):
            continue
        expected.append([x, y])
        measured.append([x + dx, y + dy])
    minimum = 6 if pair else 4
    if len(expected) < minimum:
        return None
    adjustment, inliers = cv2.findHomography(np.float32(expected), np.float32(measured),
                                            cv2.RANSAC, 0.85 if pair else 0.6)
    if adjustment is not None and inliers.sum() >= minimum:
        return initial @ adjustment
    return None


def _pair_grids(gray, markers):
    """With two finders the intact line can be the top or the left of the QR."""
    (_, a, p), (_, b, other) = markers[:2]
    estimate = 7 + 2 * np.linalg.norm(b - a) / (p + other)
    if estimate < 40 or estimate > 210 or max(p, other) > 1.6 * min(p, other):
        return
    ranked = []
    blurred = cv2.blur(gray, (3, 3))
    for start, end in ((a, b), (b, a)):
        x, y = end - start
        third = start + np.float32([-y, x])
        quad = np.float32([start, end, third, third + end - start])
        # Version 7 (45 modules) is the first with enough internal targets
        # to constrain this fit without assuming a third visible corner.
        for size in SIZES[np.argsort(abs(SIZES - estimate))[:12]]:
            n = int(size)
            if n < 45:
                continue
            score, _ = _timing(blurred, quad[:3], n)
            if score > 20:
                ranked.append((score, quad, n))
    for _, quad, n in sorted(ranked, key=lambda item: -item[0])[:2]:
        for oriented in (quad, quad[[1, 3, 0, 2]]):
            yield _align(gray, oriented, n, pair=True), n


def _grids(gray, finders):
    markers = _finders(gray)
    if len(markers) < 2 or markers[1][0] < 0.48:
        rotated = _finders(gray, diagonal=True)
        if len(rotated) >= 2 and (len(markers) < 2 or rotated[1][0] > markers[1][0]):
            markers = rotated
    if finders is not None:
        finders.extend(markers)
    if len(markers) < 2 or markers[1][0] < 0.43:
        return
    for _, points, estimate in _triples(markers):
        a, b, c = points
        side = max(1, round(np.linalg.norm(b - a) / (estimate - 7) * 0.38))
        blurred = cv2.blur(gray, (side, side))
        ranked = []
        for size in SIZES[np.argsort(abs(SIZES - estimate))[:max(3, round(estimate * 0.1))]]:
            n = int(size)
            top, kx = _timing(blurred, points, n)
            left, ky = _timing(blurred, points[[0, 2, 1]], n)
            if top + left < 40:
                continue
            far = a + ((b - a) * (1 + kx) + (c - a) * (1 + ky)) / (1 + kx + ky)
            ranked.append((top + left, n, np.array([a, b, c, far])))
        for _, n, quad in sorted(ranked, key=lambda item: -item[0])[:2]:
            yield _project(quad, n), n
            yield _align(gray, quad, n), n
    yield from _pair_grids(gray, markers)


def _bounds(n):
    return np.float32([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]])


def _validated(gray, transforms):
    if min(gray.shape) * min(1, 800 / max(gray.shape)) < 21:
        return
    for transform, n in transforms:
        if transform is None:
            continue
        corners = cv2.perspectiveTransform(_bounds(n)[None], transform)[0]
        if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) <= 0:
            continue
        sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
        if sides.max() < 2 * sides.min() and sides.max() < 1.5 * max(gray.shape):
            yield corners, n


def grids(gray, *, finders=None):
    """Yield plausible upright quadrilaterals and QR sizes in order of evidence."""
    yield from _validated(gray, _grids(gray, finders))


def alternative_grids(gray, finders):
    """Rank neighbouring versions by internal targets when timing stripes are lost."""
    if len(finders) < 2 or finders[1][0] < 0.5:
        return
    (_, a, p), (_, b, other) = finders[:2]
    estimate = 7 + 2 * np.linalg.norm(b - a) / (p + other)
    if not 40 <= estimate <= 190 or max(p, other) > 1.6 * min(p, other):
        return

    # The pyramid quantises the measured pitch. Check five nearby sizes and
    # both interpretations of the visible pair (top row or left column).
    sizes = SIZES[np.argsort(abs(SIZES - estimate))[:5]]
    ranked = []
    for start, end in ((a, b), (b, a)):
        x, y = end - start
        down = np.float32([-y, x])
        quad = np.float32([start, end, start + down, end + down])
        centre = quad.mean(axis=0)
        if np.any(centre < 0) or np.any(centre >= gray.shape[::-1]):
            continue
        for size in sizes:
            n = int(size)
            if n < 45:  # Earlier versions have only one internal target.
                continue
            for oriented in (quad, quad[[1, 3, 0, 2]]):
                initial = _project(oriented, n)
                matches = np.asarray(list(target_matches(gray, initial, n, radius=4)))
                keep = matches[:, 4] >= 0.48
                if keep.sum() < 6:
                    continue
                points = matches[keep, :2].astype(np.float32)
                shifts = matches[keep, 2:4].astype(np.float32)
                adjustment, inliers = cv2.findHomography(
                    points, points + shifts, cv2.RANSAC, 0.85, maxIters=100,
                )
                if adjustment is None or inliers.sum() < 6:
                    continue
                # The two known finders score well for several versions. Only
                # internally consistent alignment targets distinguish the pitch.
                support = np.zeros(len(matches), bool)
                support[keep] = inliers.ravel()
                internal = matches[3:]
                distance = np.linalg.norm(internal[:, 2:4], axis=1)
                score = np.mean(support[3:] * (internal[:, 4] - 0.45) / (1 + 0.15 * distance))
                if score > 0.05:
                    ranked.append((score, initial @ adjustment, n))

    ranked.sort(key=lambda item: -item[0])
    yield from _validated(gray, ((transform, n) for _, transform, n in ranked[:4]))


def _phase(square, window):
    """Estimate the local displacement of module edges, measured in cells."""
    image = square.astype(np.float32)
    edges = np.abs(image - np.roll(image, 1, axis=1))
    n = len(image) // SCALE
    weights = edges.reshape(n, SCALE, n, SCALE).sum(axis=1)
    angle = np.arange(SCALE) * (2 * np.pi / SCALE)
    sine = cv2.GaussianBlur(weights @ np.sin(angle).astype(np.float32), (window, window), 0)
    cosine = cv2.GaussianBlur(weights @ np.cos(angle).astype(np.float32), (window, window), 0)
    shift = np.unwrap(np.arctan2(sine, cosine) / (2 * np.pi), period=1, axis=1)
    jumps = np.median(np.diff(shift, axis=0), axis=1)
    shift[1:] -= np.cumsum(np.rint(jumps))[:, None]
    shift -= np.rint(np.median(shift[:8, :8]))
    return cv2.medianBlur(shift, 3)


def _shift(square, dx, dy, pattern):
    """Anchor whole-cell offsets to the expected timing lines and fixed markers."""
    rows, cols = np.where(pattern != 2)
    x = (cols.astype(np.float32) + 0.5 + dx[rows, cols]) * SCALE - 0.5
    y = (rows.astype(np.float32) + 0.5 + dy[rows, cols]) * SCALE - 0.5
    v, u = np.mgrid[-1:2, -1:2].astype(np.float32).reshape(2, -1, 1)
    samples = cv2.remap(square, x + u * SCALE, y + v * SCALE, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    dark = pattern[rows, cols] == 1
    contrast = samples[:, ~dark].mean(axis=1) - samples[:, dark].mean(axis=1)
    j = contrast.argmax()
    return contrast[j], u[j, 0], v[j, 0]


def _square(gray, corners, n):
    size = n * SCALE
    dest = (_bounds(n) + 0.5) * SCALE - 0.5
    return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(corners, dest),
                               (size, size), borderMode=cv2.BORDER_REPLICATE)


def _samples(square, dx, dy, widths):
    n = len(dx)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    x, y = (x + 0.5 + dx) * SCALE - 0.5, (y + 0.5 + dy) * SCALE - 0.5
    samples = []
    for width in widths:
        density = cv2.remap(cv2.blur(square, (width, width)), x, y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        samples.append(density.astype(np.float32))
    return samples


def _label_offsets(gray, corners, n):
    """Fit a smooth displacement in cell units from the printed marker centres."""
    if n < 45:  # Version 7 introduces enough distributed alignment targets.
        return None
    initial = cv2.getPerspectiveTransform(_bounds(n), corners)
    targets = np.asarray(list(target_matches(gray, initial, n, radius=3, finder_radius=3)))
    targets = targets[targets[:, 4] >= 0.48]
    if len(targets) < 6:
        return None

    def basis(points):
        x, y = ((points - (n - 1) / 2) / (n / 2)).T
        return np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))

    fit, _, rank, singular = np.linalg.lstsq(basis(targets[:, :2]), targets[:, 2:4], rcond=None)
    if rank < 6 or singular[0] >= 100 * singular[-1]:
        return None
    y, x = np.mgrid[:n, :n]
    cells = np.column_stack((x.ravel(), y.ravel()))
    field = (basis(cells) @ fit).reshape(n, n, 2).astype(np.float32)
    # Reject extrapolations beyond the three-cell search radius.
    if np.max(np.abs(field)) > 3:
        return None
    return field[..., 0], field[..., 1]


def measure_label(inverted, corners, n):
    """Sample light print after inversion, with and without a surface fit."""
    square = _square(inverted, corners, n)
    offsets = _label_offsets(inverted, corners, n)
    widths = (1, 3, 5, 7)
    if offsets is not None:
        dx, dy = offsets
        yield _samples(square, dx, dy, widths), dx, dy
    # Flat labels and small codes can be sampled directly after rectification.
    zero = np.zeros((n, n), np.float32)
    yield _samples(square, zero, zero, widths), zero, zero


def measure(gray, corners, pattern):
    """Measure the same marker grid with three different sampling windows."""
    square = _square(gray, corners, len(pattern))
    smoothed = cv2.GaussianBlur(square, (5, 5), 0.95)
    for window in (5, 9):
        dx, dy = _phase(smoothed, window), _phase(smoothed.T, window).T
        contrast, u, v = _shift(smoothed, dx, dy, pattern)
        if contrast < 12:
            continue
        dx += u
        dy += v
        yield _samples(square, dx, dy, (3, 5, 7)), dx, dy
