"""Fit paper curvature to the observed positions of QR alignment targets."""
from itertools import islice

import cv2
import numpy as np

from . import marker_grid
from . import steps


def _controls(gray, candidates):
    """Keep one well-constrained grid, preferring small corrections at equal contrast."""
    best, chosen = 0.08, None
    for corners, n in islice(candidates, 6):
        # At least version 7 for distributed alignment targets. Bound the
        # full-resolution retry and the number of points in the spline fit.
        if not 45 <= n <= 129:
            continue
        initial = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
        points = np.asarray(list(marker_grid.target_matches(gray, initial, n, 13, 13)))
        distance = np.linalg.norm(points[:, 2:4], axis=1)
        # Large excursions need stronger evidence against accidental matches.
        keep = points[:, 4] >= np.where(distance < 2, 0.5, 0.6)
        if keep.sum() < max(6, len(points) // 2):
            continue
        shifts = points[keep, 2:4]
        score = np.mean((points[:, 4] - 0.45) * keep) / (1 + 0.1 * np.abs(shifts).mean())
        if score > best:
            best, chosen = score, (corners, n, points[keep, :2], shifts)
    return chosen


def _offsets(points, shifts, n):
    """Interpolate sparse marker displacements, in cells, across the print."""
    y, x = np.mgrid[:n, :n]
    cells = np.stack([x, y], axis=-1).reshape(-1, 2)
    # A rolled edge has no interior targets beyond the last row. When
    # the measured bend is smooth along one axis, extrapolate that curve.
    if len(points) >= 12 and np.max(np.abs(shifts)) > 2:
        def basis(coords):
            u, v = (coords.T / n - 0.5) * 2
            return np.column_stack([np.ones(len(u)), u, v, u*u, u*v, v*v, v**3, u*v*v, u*v**3])

        for axes in ((0, 1), (1, 0)):
            design = basis(points[:, axes])
            fit, _, rank, s = np.linalg.lstsq(design, shifts, rcond=None)
            if rank < 9 or s[0] > 100 * s[-1]:
                continue
            if np.mean((design @ fit - shifts) ** 2) < 0.01:
                return (basis(cells[:, axes]) @ fit).reshape(n, n, 2).astype(np.float32)

    # Thin-plate spline with affine tail. A small diagonal penalty smooths
    # out subpixel errors in locations measured by template matching.
    points = points / n

    def kernel(xy):
        r2 = np.sum((xy[:, None] - points) ** 2, axis=-1)
        return r2 * np.log(np.maximum(r2, 1e-10))

    affine = np.column_stack([np.ones(len(points)), points])
    if np.linalg.matrix_rank(affine) < 3:
        return None
    radial = kernel(points) + 0.001 * np.eye(len(points))
    system = np.block([[radial, affine], [affine.T, np.zeros((3, 3))]])
    weights = np.linalg.solve(system, np.pad(shifts, ((0, 3), (0, 0))))
    xy = cells / n
    field = kernel(xy) @ weights[:-3] + weights[-3] + xy @ weights[-2:]
    return field.reshape(n, n, 2).astype(np.float32)


def _stripe_reads(view, n):
    """Measure across printer streaks directly on the gently smoothed warp."""
    from . import receipt_qr as q

    scale = marker_grid.SCALE
    ink = q.residual_ink(view, 2 * scale + 1, 0.5)
    y, x = (np.mgrid[:n, :n].astype(np.float32) + 0.5) * scale - 0.5
    for horizontal in (False, True):
        for width in (3, 5):
            window = (width, 7) if horizontal else (7, width)
            density = cv2.remap(cv2.blur(ink, window), x, y, cv2.INTER_LINEAR)
            read = q.decode_streaked(density, horizontal)
            if read is not None:
                yield read


def scan_local(gray, candidates):
    """Try one nonlinear fit after the single-perspective grids have failed."""
    from . import receipt_qr as q

    chosen = _controls(gray, candidates)
    if chosen is None:
        return None
    corners, n, points, shifts = chosen
    field = _offsets(points, shifts, n)
    if field is None or np.max(np.abs(field)) > 16:
        return None
    # Resample a small view through the fitted warp. Residual phase on
    # that view tracks shorter creases between alignment targets.
    side = n * marker_grid.SCALE
    yy, xx = np.mgrid[:side, :side].astype(np.float32)
    source = (np.stack([xx, yy], axis=-1) + 0.5) / marker_grid.SCALE - 0.5
    source += cv2.resize(field, (side, side))
    transform = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
    pixels = cv2.perspectiveTransform(source, transform)
    view = cv2.remap(gray, pixels, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    seen = set()

    for samples, dx, dy in marker_grid.measure(view, marker_grid._bounds(side), q.known_patterns(n)):
        read = q.confirmed_read([r for v in samples if (r := q.read_marker_window(v)) is not None], seen)
        if read:
            if steps.active():
                y, x = np.mgrid[:n, :n].astype(np.float32)
                fine = cv2.remap(field, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                dx, dy = dx + fine[..., 0], dy + fine[..., 1]
            break
    else:
        # Streaks can bias the local phase. Sample across them directly
        # at the centres predicted by the alignment targets alone.
        dx, dy = field[..., 0], field[..., 1]
        read = q.confirmed_read(list(_stripe_reads(view, n)), seen)
        if read is None:
            # Preserve fine print detail with a final full-resolution pass.
            pad = int(np.ceil(np.max(np.abs(field)))) * q.STEP
            square = q.rectify(gray, corners, n * q.STEP, padding=pad)
            reads = list(q.streaked_reads(square, 0, dx * q.STEP + pad, dy * q.STEP + pad))
            read = q.confirmed_read(reads, seen)
            if read is None:
                return None
    if steps.active():
        steps.photo("outline", "Locate the alignment patterns",
                    "The small squares inside the QR show where the receipt bends.", gray, highlight=corners)
        square = q.rectify(gray, corners, n * q.STEP)
        steps.grid(square, dx * q.STEP, dy * q.STEP, "The grid follows local shifts between printed markers.")
        read.record()
        q.record_flattened(gray, corners, n, dx * q.STEP, dy * q.STEP, matrix=read.matrix)
    return read
