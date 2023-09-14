"""Reads a single receipt QR code locally, even with gaps in the print."""
import argparse
from dataclasses import dataclass, field
from itertools import chain, islice, permutations
from pathlib import Path

import cv2
import numpy as np
import segno
import zxingcpp as zx
from PIL import Image
from pillow_heif import register_heif_opener

from . import blur_grid
from . import color_recovery
from . import dead_lines
from . import dot_grid
from . import faded_url
from . import faint_ink
from . import local_grid
from . import marker_grid
from . import mixed_recovery
from . import print_profile
from . import smeared_grid
from . import steps
from . import structure
from . import torn_edge
from . import worn_print
from .erasures import remainder_modules, repair, uncertain_modules

register_heif_opener()

# Normalized grid step in pixels.
STEP = 20
# Extra modules around the estimated outline for sampling damaged edges.
MARGIN = 4
GRID_SIZES = marker_grid.SIZES  # QR Model 2, versions 1–40
PREVIEW = 900


def level(gray):
    """Normalize local paper brightness before looking for ink."""
    # Work on a thumbnail to avoid a large full-resolution filter on phone photos.
    h, w = gray.shape
    thumb = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    white = cv2.dilate(thumb, np.ones((13, 13), np.uint8))
    white = cv2.GaussianBlur(white, (7, 7), 0)
    paper = cv2.resize(white, (w, h))
    return cv2.divide(gray, np.maximum(paper, 1), scale=255)


def quadrilaterals(ink, side):
    """Try both the perspective outline and a box that spans any lost corners."""
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < ink.size * 0.01:
            continue
        hull = cv2.convexHull(contour)
        box = cv2.minAreaRect(hull)
        if min(box[1]) < 0.65 * max(box[1]):
            continue
        poly = cv2.approxPolyDP(hull, 0.015 * cv2.arcLength(hull, True), True)
        for pts in (poly[:, 0], cv2.boxPoints(box)):
            if len(pts) != 4:
                continue
            corners = np.roll(pts, -pts.sum(axis=1).argmin(), axis=0).astype(np.float32)
            if cv2.contourArea(corners, oriented=True) < 0:
                corners = corners[[0, 3, 2, 1]]
            yield corners


def candidates(gray, *, faded=False):
    """Locate squares in a thumbnail, returning corners at the original resolution."""
    scale = min(1.0, 1800 / max(gray.shape))
    if min(gray.shape) * scale < 1:
        return
    preview = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if faded:
        # A patchy receipt can disappear under a single global threshold.
        small = cv2.GaussianBlur(preview, (5, 5), 1)
        paper = cv2.dilate(small, np.ones((19, 19), np.uint8))
        contrast = cv2.subtract(paper, small)
        for threshold in (18, 25):
            _, binary = cv2.threshold(contrast, threshold, 255, cv2.THRESH_BINARY)
            for size in (23, 13):
                for corners in quadrilaterals(binary, size):
                    if 0.1 < cv2.contourArea(corners) / small.size < 0.8:
                        yield corners / scale
        return

    leveled = level(preview)
    _, ink = cv2.threshold(leveled, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    found = []
    for fraction in (0.01, 0.025, 0.045):
        side = int(min(ink.shape) * fraction) | 1
        for corners in quadrilaterals(ink, side):
            if any(np.max(abs(corners - c)) < 2 for _, c in found):
                continue
            # Reject paper boundaries and text boxes with large empty areas.
            patch = rectify(ink, corners, 96).astype(np.float32)
            coverage = patch.reshape(4, 24, 4, 24).mean(axis=(1, 3)) / 255
            if coverage.min() < 0.07 or coverage.max() >= 0.9:
                continue
            dx = np.abs(np.diff(patch, axis=1, append=patch[:, -1:]))
            dy = np.abs(np.diff(patch, axis=0, append=patch[-1:]))
            detail = np.minimum(dx, dy).reshape(4, 24, 4, 24).mean(axis=(1, 3))
            score = np.median(detail)
            if score > 0:
                found.append((score, corners))
    best = sorted(found, key=lambda item: -item[0])[:6]
    if steps.active():
        steps.photo(
            "level",
            "Even out the light",
            "A direct read failed. Shadows and paper tone are divided out so the ink stands out evenly.",
            leveled,
        )
        if not best:
            found_text = "but no square outline looks like a code"
        elif len(best) == 1:
            found_text = "and one square outline looks like a code"
        else:
            found_text = f"and {len(best)} square outlines look like a code"
        steps.photo(
            "ink",
            "Find printed squares",
            f"Ink is separated from paper, {found_text}.",
            255 - ink,
            outlines=[corners for _, corners in best],
        )
    for _, corners in best:
        yield corners / scale


def rectify(gray, corners, side, padding=0):
    dest = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    matrix = cv2.getPerspectiveTransform(corners, dest + padding)
    extent = side + 2 * padding
    return cv2.warpPerspective(gray, matrix, (extent, extent))


def global_spectrum(square):
    """Measure grid frequencies across the whole square."""
    edges = np.abs(np.diff(square.astype(np.float32), axis=0)).mean(axis=1)
    strength = np.abs(np.fft.rfft(edges))[GRID_SIZES]
    return strength / max(1, strength.mean())


def grid_size(square):
    """Measure the strongest QR module frequency and its prominence."""
    strength = global_spectrum(square)
    peak = strength.argmax()
    return int(GRID_SIZES[peak]), strength[peak]


def local_spectrum(preview):
    """Measure all 40 pitches without cancelling out edges on bent paper."""
    edges = np.abs(np.diff(preview.astype(np.float32), axis=0, append=preview[-1:]))
    # Average across narrow strips. Pool magnitudes after the transform so
    # the four sections of each strip can have different phases.
    strips = edges.reshape(4, PREVIEW // 4, 18, PREVIEW // 18).mean(axis=3)
    waves = np.fft.rfft(strips, n=PREVIEW, axis=1)
    strength = np.abs(waves[:, GRID_SIZES, :]).mean(axis=(0, 2))
    return strength / max(1, strength.mean())


def offsets(edges):
    """The local phase of the repeating edges gives the grid shift where the paper bends."""
    angle = 2 * np.pi * (np.arange(edges.shape[1]) + 1) / STEP

    def component(wave):
        weighted = np.multiply(edges, wave.astype(np.float32), order="C")
        local = cv2.blur(weighted, (230, 250), dst=weighted)
        # A view would keep the whole filtered photo alive for the next wave.
        return local[STEP // 2::STEP, STEP // 2::STEP].copy()

    return np.arctan2(component(np.sin(angle)), component(np.cos(angle))) * (STEP / (2 * np.pi))


def smooth(shift):
    shift = np.unwrap(shift, period=STEP, axis=1)
    # Keep neighbouring rows on the same period even on a slanted receipt.
    jumps = np.median(np.diff(shift, axis=0), axis=1)
    shift[1:] -= np.cumsum(np.rint(jumps / STEP))[:, None] * STEP
    anchor = np.median(shift[:8, 8:22])
    shift -= np.rint(anchor / STEP) * STEP
    return cv2.GaussianBlur(shift, (9, 9), 1, borderType=cv2.BORDER_REFLECT)


def sample_cells(square, aspect=None):
    """Try a bending grid, then equal pitches if streaks hid an outer column."""
    normalized = level(square)
    black, white = np.percentile(normalized[::5, ::5], (5, 90)).astype(np.float32)
    span = max(white - black, 10)
    ink = np.clip((white - 0.25 * span - normalized.astype(np.float32)) / (0.55 * span), 0, 1)
    # A boundary between two QR columns has transitions in both directions. A printer
    # defect gives a transition in only one direction along the whole streak.
    diff = np.roll(ink, 3, axis=1) - np.roll(ink, -3, axis=1)
    rising = np.maximum(diff, 0)
    cv2.blur(rising, (1, 221), dst=rising)
    np.negative(diff, out=diff)
    np.maximum(diff, 0, out=diff)
    cv2.blur(diff, (1, 221), dst=diff)
    np.minimum(rising, diff, out=rising)
    del diff
    dx = smooth(offsets(rising) - 0.5)
    del rising
    dy = smooth(offsets(np.abs(np.diff(ink.T, axis=1))).T)
    yield sample_at_offsets(ink, dx, dy, (17, 9)), dx, dy

    n = len(dx)
    if aspect is None or abs(aspect - 1) * n > 2 * MARGIN:
        return
    # On flat receipts the intact height predicts the width. Try offsets
    # in tenths of a module on the same blurred image, without another warp.
    y, x = cell_centres(n)
    stretch = (x - n * STEP / 2) * (aspect - 1)
    blurred = cv2.blur(ink, (17, 9))
    frame = function_patterns(n)
    fixed = frame != 2
    fits = []
    for shift in range(-2 * STEP, 2 * STEP + 1, STEP // 10):
        density = cv2.remap(blurred, x + stretch + shift, y + dy, cv2.INTER_LINEAR)
        mean = density.mean(axis=0)
        # Ignore fully lost columns when comparing the visible markers.
        observed = (density > mean).astype(np.uint8)
        observed[:, mean < 0.05] = 2
        views = (np.rot90(observed, k) for k in range(4))
        errors = min(np.count_nonzero(fixed & (view != 2) & (view != frame)) for view in views)
        fits.append((errors, shift, density))
    for _, shift, density in sorted(fits, key=lambda fit: fit[0])[:4]:
        yield density, stretch + shift, dy


def cell_centres(n):
    return np.mgrid[:n, :n].astype(np.float32) * STEP + (STEP - 1) / 2


def sample_at_offsets(ink, dx, dy, window):
    y, x = cell_centres(len(dx))
    density = cv2.blur(ink, window)
    return cv2.remap(density, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def function_patterns(n):
    return structure.function_patterns(n)


def fixed_modules(n):
    """Modules the QR standard defines, including the format bits."""
    frame = function_patterns(n)
    structure.add_format_info(frame, 0, 0)
    return frame != 2


def restore_structure(bits, missing, *, upright=False):
    """Match the three finder patterns before replacing damaged function modules."""
    n = len(bits)
    version = (n - 17) // 4
    frame = function_patterns(n)
    # Only one rotation puts the three finders into their canonical corners.
    corners = np.zeros_like(bits)
    corners[:8, :8] = corners[:8, -8:] = corners[-8:, :8] = True

    def mismatch(k):
        return np.count_nonzero(corners & (np.rot90(bits, k) != frame))

    rotation = 0 if upright else min(range(4), key=mismatch)
    bits = np.rot90(bits, rotation)
    missing = np.rot90(missing, rotation)
    fixed = frame != 2  # 2 marks a data or error-correction module
    # Require visible evidence for the QR layout before filling damaged patterns.
    visible = fixed & ~missing
    best = visible.sum() * 0.25
    restored = None
    for error in range(4):
        for mask in range(8):
            structure.add_format_info(frame, error, mask)
            distance = np.count_nonzero(visible & (frame != bits))
            if distance < best:
                best = distance
                restored = np.where(fixed, frame, bits), missing, error, mask
    return restored


def render(bits, scale=9):
    image = 255 - np.pad(np.asarray(bits, np.uint8), 4) * 255
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def read_matrix(bits):
    result = zx.read_barcode(render(bits, 7), formats=zx.BarcodeFormat.QRCode, is_pure=True)
    if result and result.valid:
        return result.bytes


@dataclass
class MatrixRead:
    value: bytes
    matrix: np.ndarray
    repaired: np.ndarray | None = None
    missing: np.ndarray | None = None

    def record(self):
        fixed = fixed_modules(len(self.matrix))
        steps.markers(self.matrix, fixed)
        if self.repaired is not None:
            solved = self.repaired != self.matrix if self.missing is None else self.missing & ~fixed
            steps.repaired(self.repaired, solved)

    def result(self):
        """ZXing's result for the matrix that decoded."""
        code = self.matrix if self.repaired is None else self.repaired
        return zx.read_barcode(render(code, 7), formats=zx.BarcodeFormat.QRCode, is_pure=True)

    def layout(self):
        """The version, error level and mask the code was printed with."""
        return matrix_layout(self.matrix if self.repaired is None else self.repaired)


def record_flattened(gray, corners, n, dx=0, dy=0, transpose=False, matrix=None):
    """Keep the photo straightened along the grid, with a margin, for the clean copy to fade into."""
    view = rectify(gray, corners, n * STEP, padding=MARGIN * STEP)
    if transpose:
        view = view.T
    shift = np.full((n, n), MARGIN * STEP, np.float32)
    steps.flattened(view, shift + dx, shift + dy, matrix)


def decode_cells(density, horizontal):
    """Try standard error correction first, then solve for entirely lost stripes."""
    mean = density.mean(axis=0)
    # Partial streaks can start and stop within a column. Compensate for local
    # ink loss as well as rows where the print is fainter than average.
    local = np.sqrt(cv2.blur(density, (1, 11)) * mean)
    local *= density.mean(axis=1, keepdims=True) / max(density.mean(), 1e-6)
    erased = np.broadcast_to(mean < 0.05, density.shape)
    if erased.mean() > 0.25:
        return None
    for threshold in (mean, 0.75 * local, 0.85 * mean, 1.15 * mean):
        bits = density > threshold
        if horizontal:
            layout = restore_structure(bits.T, erased.T)
        else:
            layout = restore_structure(bits, erased)
        if layout is None:
            continue
        matrix, missing, error, mask = layout
        result = read_matrix(matrix)
        if result is not None:
            return MatrixRead(result, matrix), erased
        if missing.any():
            repaired = repair(matrix, missing, error, mask)
            if repaired is not None:
                result = read_matrix(repaired)
                if result is not None:
                    return MatrixRead(result, matrix, repaired, missing), erased
    return None


def scan_streaks(gray, grids):
    for _, corners, n, horizontal in grids:
        sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        width, height = sides.reshape(2, 2).mean(axis=0)
        aspect = width / height if horizontal else height / width
        # The opposite corner gives a second phase anchor. The flat grid
        # already covers both directions, so only search it on the first pass.
        for origin in (0, 2):
            square = rectify(gray, np.roll(corners, origin, axis=0), n * STEP)
            view = square.T if horizontal else square
            for density, dx, dy in sample_cells(view, None if origin else aspect):
                decoded = decode_cells(density, horizontal)
                if decoded is None:
                    continue
                read, erased = decoded
                if steps.active():
                    with steps.attempt(transpose=horizontal, turns=origin) as attempt:
                        steps.photo(
                            "outline", "Pick the code",
                            "The spacing of the printed edges suggests a QR grid in this square.",
                            gray, highlight=corners,
                        )
                        steps.straightened(square, n)
                        steps.grid(view, dx, dy)
                        steps.density(density, erased)
                        read.record()
                        record_flattened(
                            gray, np.roll(corners, origin, axis=0), n, dx, dy, horizontal, read.matrix,
                        )
                        attempt.commit()
                return read
    return None


def faded_grids(gray, initial):
    """Rank sizes jointly across both axes, including when the two global peaks disagree."""
    seen = []
    ranked = []
    for corners in chain(initial, candidates(gray, faded=True)):
        if any(np.max(np.abs(corners - prev)) < 1 for prev in seen):
            continue
        seen.append(corners)
        preview = rectify(gray, corners, PREVIEW)
        scores = np.sqrt(local_spectrum(preview) * local_spectrum(preview.T))
        for index in scores.argsort()[::-1][:2]:
            if scores[index] >= 1.5:
                ranked.append((scores[index], corners, int(GRID_SIZES[index])))
    for _, corners, n in sorted(ranked, key=lambda grid: -grid[0]):
        yield corners, n


def normalize_faded(square):
    # Estimate the local range over roughly three modules. Even a very faint
    # edge contributes to the phase estimate in a washed-out patch.
    blurred = cv2.GaussianBlur(square.astype(np.float32), (0, 0), 2)
    kernel = np.ones((3 * STEP + 1, 3 * STEP + 1), np.uint8)
    white = cv2.dilate(blurred, kernel)
    black = cv2.erode(blurred, kernel)
    # Reuse the full-size buffers. At version 40 each one occupies 52 MiB.
    np.subtract(white, blurred, out=blurred)
    white -= black
    del black
    np.maximum(white, 6, out=white)
    blurred /= white
    return cv2.GaussianBlur(blurred, (5, 5), 1.2, dst=blurred)


def faded_offsets(image):
    phase = offsets(np.abs(np.diff(image, axis=1)))
    return smooth(phase[MARGIN:-MARGIN, MARGIN:-MARGIN]) + MARGIN * STEP


def align_faded(image):
    """Resolve whole-module shifts and rotation using the known QR patterns."""
    dx = faded_offsets(image)
    dy = faded_offsets(image.T).T
    density = sample_at_offsets(image, dx, dy, (11, 11))
    n = len(density)
    frame = function_patterns(n)
    dark, white = frame == 1, frame == 0
    best = 0.25
    alignment = None
    for rotation in range(4):
        rotated = np.rot90(density, rotation)
        for row in range(-2, 3):
            for col in range(-2, 3):
                shifted = np.roll(rotated, (row, col), axis=(0, 1))
                contrast = shifted[dark].mean() - shifted[white].mean()
                if contrast > best:
                    best = contrast
                    alignment = rotation, row, col
    if alignment is None:
        return None

    # Convert the shift back to the axes of the unrotated sampling grid.
    rotation, row, col = alignment
    for _ in range(rotation):
        row, col = col, -row
    indices = np.arange(n)
    source = np.ix_(np.clip(indices - row, 0, n - 1), np.clip(indices - col, 0, n - 1))
    return rotation, dx[source] - STEP * col, dy[source] - STEP * row


def residual_ink(square, width, sigma):
    blurred = cv2.GaussianBlur(square.astype(np.float32), (0, 0), sigma)
    white = cv2.dilate(blurred, np.ones((width, width), np.uint8))
    ink = cv2.GaussianBlur(white, (0, 0), 5)
    ink -= blurred
    return ink


def faded_reads(square, rotation, dx, dy):
    """Read from the original intensities using several estimates of paper brightness."""
    for width, sigma in ((31, 1), (41, 2), (51, 3)):
        ink = residual_ink(square, width, sigma)
        density = np.rot90(sample_at_offsets(ink, dx, dy, (11, 11)), rotation)
        del ink
        local = cv2.blur(density, (3, 3))
        missing = np.zeros_like(density, dtype=bool)
        for weight, threshold in ((0.2, 10), (0.1, 10), (0.1, 8), (0.3, 8), (0.2, 6), (0.1, 12)):
            bits = density > threshold + weight * local
            layout = restore_structure(bits, missing)
            if layout is not None:
                value = read_matrix(layout[0])
                if value is not None:
                    yield MatrixRead(value, layout[0])


def discount_edges(confidence, factor):
    """Reduce confidence in place where fewer neighbours support the grid fit."""
    confidence[:2] *= factor
    confidence[-2:] *= factor
    confidence[:, :2] *= factor
    confidence[:, -2:] *= factor


def decode_streaked(density, horizontal):
    """Combine local contrast with evidence along the printer streak."""
    area = cv2.blur(density, (5, 5))
    stripe = cv2.blur(density, (21, 1) if horizontal else (1, 21))
    # Prefer the surrounding patch and stripe equally. If blur has spread
    # ink across columns, give more weight to the stripe itself.
    for local, floor in (((area + stripe) / 2, 60), ((area + 2 * stripe) / 3, 30)):
        margin = (density - 6 - 0.5 * local) / (floor + local)
        bits = margin > 0
        layout = restore_structure(bits, np.zeros_like(bits), upright=True)
        if layout is None:
            continue
        matrix, _, error, mask = layout
        value = read_matrix(matrix)
        if value is not None:
            return MatrixRead(value, matrix)

        # A dark neighbour can bleed into a white module. Trust a dark
        # sample only as far as both contrast estimates support it. At
        # the rim the 5x5 patch has less evidence and phase is less stable.
        dark = (density - 6 - 0.8 * area) / (floor + area)
        confidence = np.where(bits, np.clip(dark, 0, margin), -margin)
        discount_edges(confidence, 0.75)
        missing = uncertain_modules(confidence, error)
        repaired = repair(matrix, missing, error, mask)
        if repaired is not None:
            value = read_matrix(repaired)
            if value is not None:
                return MatrixRead(value, matrix, repaired)
    return None


def streaked_reads(square, rotation, dx, dy, *, windows=((17, 9), (15, 9), (13, 7))):
    """Measure across stripes in either direction, at most one vote per window."""
    ink = residual_ink(square, 41, 1)
    for horizontal in (False, True):
        for window in windows:
            if horizontal != bool(rotation % 2):
                window = window[::-1]
            density = np.rot90(sample_at_offsets(ink, dx, dy, window), rotation)
            read = decode_streaked(density, horizontal)
            if read is not None:
                yield read


def scan_faded(gray, initial, history=None):
    # Bound the work for unrelated images with multiple square contours.
    grids = list(islice(faded_grids(gray, initial), 8))
    if history is not None:
        history.outlines = grids
    return read_faded_grids(gray, grids, history=history)


def confirmed_read(reads, seen):
    """Require two votes at this alignment. Earlier reads can veto, never confirm."""
    seen.update(read.value for read in reads)
    if len(seen) > 1:
        raise ValueError("Conflicting QR reads. Try a closer photo of a single code.")
    return reads[0] if len(reads) >= 2 else None


def read_faded_grids(gray, grids, turns=(0, 1), *, history=None):
    for corners, n in grids:
        square = rectify(gray, corners, n * STEP, padding=MARGIN * STEP)
        normalized = normalize_faded(square)
        seen = set()
        # Re-estimate phase from another edge in case one corner has faded.
        for turn in turns:
            alignment = align_faded(np.rot90(normalized, turn))
            if alignment is None:
                continue
            if history is not None:
                history.alignments.append((corners, n, turn, alignment))
            view = np.rot90(square, turn)
            reads = list(faded_reads(view, *alignment))
            if len(reads) < 2:
                reads.extend(streaked_reads(view, *alignment))
            # A turn can repeat exactly the same measurement. Use matching
            # singletons only as a reason to try a new, wider sampling window.
            if len(reads) == 1 and reads[0].value in seen:
                reads.extend(streaked_reads(view, *alignment, windows=((19, 11),)))
            read = confirmed_read(reads, seen)
            if read is None:
                continue
            if steps.active():
                steps.photo(
                    "outline", "Pick the faint code",
                    "Local edge spacing along both axes helps locate the grid on uneven paper.",
                    gray, highlight=corners,
                )
                steps.contrast(normalized)
                _, dx, dy = alignment
                with steps.attempt(turns=-turn) as attempt:
                    steps.grid(
                        view, dx, dy,
                        "The grid is aligned with the known QR markers, then two separate reads must agree.",
                    )
                    attempt.commit()
                read.record()
                steps.flattened(view, dx, dy, read.matrix)
            return read
        del normalized
    return None


def finder_centres(gray):
    """Locate the concentric 3- and 5-module squares inside intact finders."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    parents = hierarchy[0, :, 3]
    for index in np.flatnonzero((parents >= 0) & (parents[parents] >= 0)):
        if cv2.contourArea(contours[index]) < 36:
            continue
        centre, core, _ = cv2.minAreaRect(contours[index])
        outer, ring, _ = cv2.minAreaRect(contours[parents[index]])
        if min(core) < 0.75 * max(core) or min(ring) < 0.75 * max(ring):
            continue
        if not 1.35 * sum(core) < sum(ring) < 2.15 * sum(core):
            continue
        if np.linalg.norm(np.subtract(centre, outer)) < 0.1 * sum(core):
            yield np.float32(centre), (sum(core) + sum(ring)) / 16


def cropped_grids(gray):
    """Project a full grid from two finders, independent of the torn outline."""
    markers = list(islice(finder_centres(gray), 8))
    for (start, pitch), (end, other) in permutations(markers, 2):
        if not 0.8 < pitch / other < 1.25:
            continue
        # The finder centres are separated by n - 7 modules. Try neighbouring
        # versions because blur can change the apparent widths of the rings.
        estimate = 2 * np.linalg.norm(end - start) / (pitch + other) + 7
        for size in GRID_SIZES[np.argsort(abs(GRID_SIZES - estimate))[:3]]:
            n = int(size)
            across = (end - start) / (n - 7)
            if not 0.8 < np.linalg.norm(across) / pitch < 1.25:
                continue
            down = np.float32([-across[1], across[0]])
            side = 2 * round(np.linalg.norm(across) * 0.2) + 1
            blurred = cv2.blur(gray, (side, side))
            y, x = np.mgrid[:n, :n].astype(np.float32) - 3
            # Slight foreshortening can move the far edge by a whole module.
            for offset in (0, 0.5, -0.5, 1, -1):
                depth = down * (1 + offset / (n - 7))
                points = start + x[..., None] * across + y[..., None] * depth
                yield blurred, side, points, across, depth


def repair_crop(values, threshold, cut, right_edge):
    """Erase the cut, keeping its position separate from uncertain visible ink."""
    missing = np.zeros_like(values, bool)
    missing[cut:] = True
    corners = np.zeros_like(missing)
    # The corners next to a tear may have extra damage or overprinted ink.
    corners[cut - 7:cut, :2] = corners[cut - 7:cut, -2:] = True
    if right_edge:
        values, missing, corners = (np.rot90(grid) for grid in (values, missing, corners))
    # A cut near the last finder can also cover the unprotected remainder.
    # Its value comes from the QR standard, independent of the photographed ink.
    missing[remainder_modules(len(values))] = True
    bits = values < threshold
    layout = restore_structure(bits, missing, upright=True)
    if layout is None:
        return None
    matrix, _, error, mask = layout
    # First preserve every visible data bit. Only allow further erasures
    # if the visible samples conflict with the parity checks.
    lost = missing
    repaired = repair(matrix, lost, error, mask)
    if repaired is None:
        confidence = np.abs(values - threshold)
        for lost in (missing, missing | corners):
            # Never trade away a known missing bit to fit the check budget.
            erased = lost | uncertain_modules(np.where(lost, -1, confidence), error)
            repaired = repair(matrix, erased, error, mask)
            if repaired is not None:
                break
    if repaired is not None:
        value = read_matrix(repaired)
        if value is not None:
            return MatrixRead(value, matrix, repaired, lost | (matrix != repaired))
    return None


def scan_cropped(gray):
    """Recover a lost bottom or right edge in any camera orientation."""
    scale = min(1.0, 1400 / max(gray.shape))
    if min(gray.shape) * scale < 21:
        return None
    preview = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    finder = function_patterns(21)[:7, :7]  # identical in all standard versions
    expected = np.tile(finder, (1, 2)).astype(bool)
    for blurred, side, points, across, depth in cropped_grids(preview):
        n = len(points)
        # Measure the two intact finders before attempting parity recovery.
        values = cv2.remap(blurred, points, None, cv2.INTER_LINEAR, borderValue=255)
        pair = np.hstack((values[:7, :7], values[:7, -7:]))
        dark, light = pair[expected].mean(), pair[~expected].mean()
        threshold = (dark + light) / 2
        if light - dark < 40 or np.count_nonzero((pair < threshold) != expected) > 8:
            continue
        rows = np.flatnonzero((values < threshold).sum(axis=1) > n * 0.1)
        if not len(rows):
            continue
        cut = int(rows[-1]) + 1
        if not n / 2 < cut < n:
            continue
        # For a missing right edge the surviving pair runs from bottom left to top left.
        for right_edge in (False, True):
            read = repair_crop(values, threshold, cut, right_edge)
            if read is None:
                continue
            # Confirm the entire codeword matrix using a different sampling window.
            other = cv2.blur(preview, (side + 2, side + 2))
            values2 = cv2.remap(other, points, None, cv2.INTER_LINEAR, borderValue=255)
            check = repair_crop(values2, threshold, cut, right_edge)
            if check is None:
                continue
            if not np.array_equal(read.repaired, check.repaired):
                raise ValueError("Conflicting repairs of the cropped QR. Try a complete photo.")
            if steps.active():
                origin = points[0, 0] - (across + depth) / 2
                corners = np.array([origin, origin + n * across, origin + n * (across + depth),
                                    origin + n * depth], np.float32) / scale
                steps.photo("outline", "Project the missing edge",
                            f"Two corner markers locate a {n} × {n} grid. The last {n - cut} "
                            f"{'columns' if right_edge else 'rows'} are missing.", gray, highlight=corners)
                read.record()
                record_flattened(gray, np.roll(corners, -int(right_edge), axis=0), n, matrix=read.repaired)
            return read
    return None


def closeup_outline(gray):
    """Fit the four outer edges of a code filling most of the photo."""
    shade = level(gray)
    threshold, _ = cv2.threshold(shade, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Faint outer dots help locate the edge, but isolated specks are misleading.
    side = round(min(gray.shape) / 380) * 2 + 1
    ink = cv2.morphologyEx(np.uint8(shade < (2 * threshold + 255) / 3),
                           cv2.MORPH_OPEN, np.ones((side, side), np.uint8))

    def fit(view):
        length, span = view.shape
        x, y = view.argmax(axis=1), np.arange(length)
        visible = view.any(axis=1) & (x < 0.2 * span) & (y >= 0.08 * length) & (y < 0.92 * (length - 1))
        if visible.sum() < length / 4:
            return None
        visible &= abs(x - np.median(x[visible])) < 0.045 * span
        if visible.sum() < length / 4:
            return None
        slope, start = np.polyfit(y[visible], x[visible], 1)
        return np.array([start, start + slope * (length - 1)])

    edges = [fit(view) for view in (ink, ink[:, ::-1], ink.T, ink[::-1].T)]
    if any(edge is None for edge in edges):
        return None
    left, right, top, bottom = edges
    right = ink.shape[1] - 1 - right
    bottom = ink.shape[0] - 1 - bottom
    return np.float32([[left[0], top[0]], [right[0], top[1]],
                       [right[1], bottom[1]], [left[1], bottom[0]]])


def unbend(gray, corners, n, bend):
    """Vary the row pitch linearly while keeping the first and last edges fixed."""
    side, pad = n * STEP, MARGIN * STEP
    y, x = (np.mgrid[-pad:side + pad, -pad:side + pad].astype(np.float32) + 0.5) / side
    y += bend * y * (1 - y)
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), corners)
    points = cv2.perspectiveTransform(np.stack((x, y), axis=-1), transform)
    return cv2.remap(gray, points, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def known_patterns(n):
    """Exclude the still-unknown format strips when fitting the printed grid."""
    frame = function_patterns(n)
    frame[8, :9] = frame[8, -8:] = frame[:9, 8] = frame[-8:, 8] = 2
    return frame


def calibrated_reads(ink, alignment):
    """Learn how much neighbouring ink bleeds into a module from the known patterns."""
    rotation, dx, dy = alignment
    n = len(dx)
    y, x = cell_centres(n)
    y += dy
    x += dx
    centres = [sample_at_offsets(ink, dx, dy, (w, w)) for w in (7, 13)]
    blurred = cv2.blur(ink, (9, 9))
    frame = known_patterns(n)
    known = frame != 2
    target = frame[known] * 2.0 - 1
    for radii in ((7, 14), (5, 10, 15), (6, 12)):
        samples = [np.ones_like(x), *centres]
        for radius in radii:
            for u, v in ((radius, 0), (0, radius), (-radius, 0), (0, -radius)):
                samples.append(cv2.remap(blurred, x + u, y + v, cv2.INTER_LINEAR))
        # Ridge regression on this photo's fixed modules. Neighbouring
        # measurements are correlated, especially on heavily blurred edges.
        features = np.rot90(np.stack(samples, axis=-1), rotation).astype(np.float64)
        train = features[known]
        weights = np.linalg.solve(train.T @ train + np.eye(train.shape[1]), train.T @ target)
        scores = features @ weights
        layout = restore_structure(scores > 0, np.zeros_like(scores, bool), upright=True)
        if layout is None:
            continue
        matrix, _, error, mask = layout
        confidence = np.abs(scores)
        # A compressed edge can shift otherwise high-contrast cells. Retry
        # with a less trusted rim, allowing only one vote per sampling layout.
        for retry in (False, True):
            if retry:
                discount_edges(confidence, 0.5)
            missing = uncertain_modules(confidence, error)
            missing[remainder_modules(n)] = True
            repaired = repair(matrix, missing, error, mask)
            if repaired is not None:
                value = read_matrix(repaired)
                if value is not None:
                    yield MatrixRead(value, matrix, repaired)
                    break


def scan_curved(gray, history=None):
    """Trace blurred close-ups whose printed pitch changes across the photo."""
    scale = min(1.0, 1400 / max(gray.shape))
    if min(gray.shape) * scale < 100:
        return None
    preview = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners = closeup_outline(preview)
    if corners is None:
        return None
    # The less distorted axis has a consistent pitch across the whole frame
    # and in small patches. A bend can create a strong peak in just one.
    patch = rectify(preview, corners, PREVIEW)
    scores = np.stack([global_spectrum(v) * local_spectrum(v) for v in (patch.T, patch)])
    axis, index = np.unravel_index(scores.argmax(), scores.shape)
    n = int(GRID_SIZES[index])
    if history is not None:
        # Keep competing sizes on both axes for the smaller, tile-based retry.
        strengths = scores.max(axis=0)
        history.sizes = [int(GRID_SIZES[j]) for j in strengths.argsort()[::-1][:2]
                         if strengths[j] >= max(8, 0.45 * strengths.max())]
        history.closeup = corners / scale
    # Bound full-resolution remaps on unrelated photos and dense codes.
    if scores[axis, index] < 15 or n > 65:
        return None
    corners = np.roll(corners, -axis, axis=0) / scale
    for bend in (0.35, -0.35, 0.25, -0.25, 0.2, -0.2, 0.4, -0.4, 0):
        view = unbend(gray, corners, n, bend)
        normalized = normalize_faded(view)
        alignment = align_faded(normalized)
        if alignment is None:
            continue
        reads = list(calibrated_reads((normalized - 0.5) * 4, alignment))
        if len(reads) < 2:
            continue
        if any(not np.array_equal(read.repaired, reads[0].repaired) for read in reads[1:]):
            raise ValueError("Conflicting repairs of the blurred QR. Try a sharper photo.")
        read = reads[0]
        if steps.active():
            steps.photo(
                "outline", "Trace the printed edges",
                "The more evenly spaced axis gives the grid size. The other axis follows the paper.",
                gray, highlight=corners,
            )
            steps.contrast(normalized)
            _, dx, dy = alignment
            steps.grid(view, dx, dy, "Known QR patterns reveal how much ink spills between cells.")
            read.record()
            steps.flattened(view, dx, dy, read.repaired)
        return read
    return None


def read_marker_window(values, *, thresholds=None):
    """Try several thresholds, casting at most one vote per sampling window."""
    if thresholds is None:
        mean = cv2.blur(values, (7, 7))
        kernel = np.ones((5, 5), np.uint8)
        middle = (cv2.erode(values, kernel) + cv2.dilate(values, kernel)) / 2
        thresholds = (mean, middle, (mean + middle) / 2)
    for threshold in thresholds:
        bits = values < threshold
        layout = restore_structure(bits, np.zeros_like(bits), upright=True)
        if layout is None:
            continue
        matrix = layout[0]
        value = read_matrix(matrix)
        if value is not None:
            return MatrixRead(value, matrix)
    return None


def scan_inverted(gray):
    """Recover light-on-dark labels from their corner squares, with the contrast reversed."""
    inverted = cv2.bitwise_not(gray)
    for corners, n in marker_grid.grids(inverted):
        pattern = known_patterns(n)
        seen = set()
        for samples, dx, dy in marker_grid.measure_label(inverted, corners, n):
            reads = []
            for values in samples:
                # Calibrate against the label itself. Bright ink can spread
                # past cell edges, leaving very little of the dark background.
                ink = np.median(values[pattern == 1])
                paper = np.median(values[pattern == 0])
                if paper - ink < 12:
                    continue
                thresholds = (paper - fraction * (paper - ink) for fraction in (0.5, 0.7, 0.6, 0.8, 0.4, 0.3))
                vote = read_marker_window(values, thresholds=thresholds)
                if vote is not None:
                    reads.append(vote)
            read = confirmed_read(reads, seen)
            if read is None:
                continue
            if steps.active():
                steps.photo("outline", "Locate light print",
                            "The corner squares locate the light QR on its dark background.", gray, highlight=corners)
                square = rectify(inverted, corners, n * STEP)
                square = cv2.normalize(square, None, 0, 255, cv2.NORM_MINMAX)
                steps.photo("invert", "Reverse the contrast",
                            "The printed cells now appear dark. The QR markers set the brightness thresholds.", square)
                steps.grid(square, dx * STEP, dy * STEP, "Two sampling windows agree on the data.")
                read.record()
                record_flattened(inverted, corners, n, dx * STEP, dy * STEP, matrix=read.matrix)
            return read
    return None


@dataclass
class ScanHistory:
    """Candidate geometry and the strongest marker retry for one photo."""
    outlines: list[tuple[np.ndarray, int]] = field(default_factory=list)
    alignments: list[tuple[np.ndarray, int, int, tuple]] = field(default_factory=list)
    grids: list[tuple[np.ndarray, int]] = field(default_factory=list)
    finders: list[tuple[float, np.ndarray, float]] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    closeup: np.ndarray | None = None
    best_contrast: float = 40
    retry: tuple[np.ndarray, int, set[bytes]] | None = None

    def add_grid(self, corners, n):
        # Repeated fits below a fraction of a sampling pixel carry essentially
        # the same information. Keep different orientations and sizes.
        for previous, size in self.grids:
            if size != n:
                continue
            pitch = np.linalg.norm(corners[1] - corners[0]) / n
            if np.max(np.abs(corners - previous)) < 0.02 * pitch:
                return False
        self.grids.append((corners, n))
        return True


def _sample_markers(gray, grids, history):
    for corners, n in grids:
        if not history.add_grid(corners, n):
            continue
        pattern = known_patterns(n)
        seen = set()
        for samples, dx, dy in marker_grid.measure(gray, corners, pattern):
            reads = [r for values in samples if (r := read_marker_window(values)) is not None]
            read = confirmed_read(reads, seen)
            if read is None:
                # Keep at most one well-supported grid for the more expensive
                # faded/streaked sampler. The markers have resolved rotation.
                contrast = samples[1][pattern == 0].mean() - samples[1][pattern == 1].mean()
                if contrast > history.best_contrast:
                    history.best_contrast, history.retry = contrast, (corners, n, seen)
                continue
            if steps.active():
                steps.photo(
                    "outline", "Locate QR markers",
                    "The corner squares and internal patterns locate the code even when its edge is obscured.",
                    gray, highlight=corners,
                )
                square = rectify(gray, corners, n * STEP)
                steps.straightened(square, n)
                steps.grid(square, dx * STEP, dy * STEP, "Two different sampling windows must agree on the data.")
                read.record()
                record_flattened(gray, corners, n, dx * STEP, dy * STEP, matrix=read.matrix)
            return read
    return None


def scan_markers(gray, *, candidates=None, history=None):
    """Try the QR's internal geometry when external outlines have failed."""
    if history is None:
        history = ScanHistory()
    if candidates is not None:
        return _sample_markers(gray, candidates, history)
    grids = marker_grid.grids(gray, finders=history.finders)
    read = _sample_markers(gray, grids, history)
    if read is not None or history.retry is None:
        return read
    corners, n, seen = history.retry
    read = read_faded_grids(gray, [(corners, n)], turns=(0,), history=history)
    if read is not None and seen and read.value not in seen:
        raise ValueError("Conflicting QR reads. Try a closer photo of a single code.")
    return read


def scan_alternatives(gray, history):
    """Retry the strongest remaining sizes from the internal alignment targets."""
    start = len(history.grids)
    candidates = marker_grid.alternative_grids(gray, history.finders)
    read = _sample_markers(gray, candidates, history)
    grids = history.grids[start:]
    if read is not None or not grids:
        return read
    # The new perspective can expose a tear or allow a better surface fit.
    return (torn_edge.scan_torn(gray, grids, markers=[])
            or local_grid.scan_local(gray, grids)
            or print_profile.scan_profile(gray, grids, []))


def scan_blurred_tiles(gray, sizes):
    """Use local edge directions to recover a dense or compound curve."""
    for n in sizes:
        seen = set()
        for samples, square, xy in blur_grid.measure(gray, known_patterns(n)):
            reads = [r for values in samples if (r := read_marker_window(values)) is not None]
            read = confirmed_read(reads, seen)
            if read is None:
                continue
            if steps.active():
                zoom = STEP / marker_grid.SCALE
                view = cv2.resize(square, None, fx=zoom, fy=zoom)
                y, x = cell_centres(n)
                points = (xy + 0.5) * zoom - 0.5
                dx, dy = points[..., 0] - x, points[..., 1] - y
                steps.photo("outline", "Measure the changing grid",
                            "Small patches reveal how the spacing changes across the photo.", gray)
                steps.grid(view, dx, dy, "The known QR patterns anchor the curved grid.")
                read.record()
                steps.flattened(view, dx, dy, read.matrix)
            return read
    return None


# Segno numbers the error levels in the order of the QR format bits.
LEVELS = {1: "L", 0: "M", 3: "Q", 2: "H"}


def layout(gray, result):
    """The version, error level and mask of a code ZXing read straight from the photo.

    ZXing reports only where the code is. Sample it at every size that fits that
    outline and keep the size whose modules read back to the same bytes.
    """
    p = result.position
    corners = np.float32([(c.x, c.y) for c in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)])
    side = max(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1))
    # Work on the code's surroundings only; a photo can be many times larger.
    left, top = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 8, 0)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int) + 8
    gray = gray[top:bottom, left:right]
    corners -= (left, top)
    for version in range(1, 41):
        n = 17 + 4 * version
        if side / n < 1.5:
            break
        cells = np.float32([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]])
        transform = cv2.getPerspectiveTransform(cells, corners)
        y, x = np.mgrid[:n, :n].astype(np.float32)
        points = cv2.perspectiveTransform(np.dstack((x, y)).reshape(1, -1, 2), transform)[0]
        window = max(1, int(side / n / 3))
        blurred = cv2.blur(gray, (window, window))
        values = cv2.remap(blurred, points[:, 0].reshape(n, n), points[:, 1].reshape(n, n), cv2.INTER_LINEAR)
        # Otsu puts the threshold on the dark side of the split.
        threshold, _ = cv2.threshold(values.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bits = values <= threshold
        restored = restore_structure(bits, np.zeros_like(bits))
        if restored is not None and read_matrix(restored[0]) == result.bytes:
            return matrix_layout(restored[0])
    return None


def matrix_layout(bits):
    """The version, error level and mask of an upright matrix."""
    bits = np.asarray(bits, bool)
    restored = restore_structure(bits, np.zeros_like(bits), upright=True)
    if restored is None:
        return None
    _, _, error, mask = restored
    return (len(bits) - 17) // 4, LEVELS[error], mask


def scan(gray):
    """Returns the QR bytes."""
    return read_code(gray).bytes


def read_code(gray):
    """Returns ZXing's result for the code, read from the photo or from the recovered matrix."""
    return _read_with_grid(gray)[0]


def _read_with_grid(gray, load_color=None):
    """Return the decode, the original grid when fully verified by parity, and
    otherwise the version, error level and mask the code was printed with."""
    result = zx.read_barcode(gray, formats=zx.BarcodeFormat.QRCode)
    if result and result.valid:
        original = layout(gray, result)
        if steps.active():
            p = result.position
            corners = [(c.x, c.y) for c in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
            steps.photo(
                "found",
                "Find the code",
                "The photo is sharp enough to read directly, so nothing needs repair.",
                gray,
                highlight=corners,
            )
            # ZXing names the corners as the code is printed, so the flat photo comes out upright.
            if original:
                record_flattened(gray, np.float32(corners), 17 + 4 * original[0])
        return result, None, original

    if min(gray.shape) < 21:
        raise ValueError("Image is too small for a standard QR code.")
    # Brightness only chooses the order. A dark label can occupy a small
    # part of a bright photo, so keep the inverted retry for those too.
    h, w = gray.shape
    dark = gray[::max(1, h // 64), ::max(1, w // 64)].mean() < 128
    if dark:
        read = scan_inverted(gray)
        if read is not None:
            return read.result(), None, read.layout()
    outlines = list(candidates(gray))
    grids = []
    for corners in outlines:
        preview = rectify(gray, corners, PREVIEW)
        for horizontal, view in ((False, preview), (True, preview.T)):
            n, score = grid_size(view)
            if score > 3:
                grids.append((score, corners, n, horizontal))

    # A strong global peak is typical of regular printer streaks. When
    # evidence is weak, try the local spectrum before any large warps.
    ranked = sorted(grids, key=lambda g: -g[0])[:4]
    history = ScanHistory()
    read = None
    if ranked and ranked[0][0] >= 9:
        read = scan_streaks(gray, ranked[:1])
        ranked = ranked[1:]
    if read is None:
        read = scan_faded(gray, outlines, history)
    if read is None:
        read = scan_streaks(gray, ranked)
    if read is not None:
        return read.result(), None, read.layout()
    read = scan_cropped(gray)
    if read is None:
        read = scan_curved(gray, history)
    if read is not None:
        return read.result(), read.repaired, None
    read = scan_markers(gray, history=history)
    if read is None:
        read = torn_edge.scan_torn(gray, history.grids, history.finders)
        if read is not None:
            return read.result(), read.repaired, None
        read = dead_lines.scan_dead_lines(gray, history.grids)
        if read is not None:
            return read.result(), read.repaired, None
        read = smeared_grid.scan_smeared(gray, history.grids)
        if read is not None:
            return read.result(), read.repaired, None
    if read is None:
        read = local_grid.scan_local(gray, history.grids)
    if read is None:
        read = scan_blurred_tiles(gray, history.sizes)
    if read is not None:
        return read.result(), None, read.layout()
    read = (faint_ink.scan_faint(gray, history.alignments)
            or print_profile.scan_profile(gray, history.grids, history.outlines)
            or scan_alternatives(gray, history))
    if read is not None:
        return read.result(), read.repaired, None
    if not dark:
        read = scan_inverted(gray)
        if read is not None:
            return read.result(), None, read.layout()
    rgb = load_color() if load_color is not None else None
    if rgb is not None:
        read = color_recovery.scan_color(rgb, history.grids)
        if read is not None:
            return read.result(), None, read.layout()
    read = faded_url.scan_faded_url(gray, rgb, history.grids)
    if read is None:
        read = dot_grid.scan_dots(gray, grids)
    if read is None:
        read = worn_print.scan_worn(gray, history.grids)
    if read is None:
        positions = history.grids or mixed_recovery.single_finder_grids(
            history.closeup, history.sizes, history.finders)
        read = mixed_recovery.scan_mixed(gray, positions)
    if read is not None:
        return read.result(), read.repaired, None
    raise ValueError("Could not read the QR. Keep the whole code and a white margin in the frame.")


# Only what phone cameras and screenshots produce. Without this list Pillow tries
# dozens of decoders, and its EPS decoder runs Ghostscript on the file.
FORMATS = ("JPEG", "PNG", "HEIF")


def load_gray(source, max_pixels=None, scan_pixels=None):
    return _load_image(source, "L", max_pixels, scan_pixels)


def load_rgb(source, max_pixels=None, scan_pixels=None):
    """Decode colour only after the grayscale passes have failed."""
    return _load_image(source, "RGB", max_pixels, scan_pixels)


def scan_size(width, height, scan_pixels):
    """The size a photo is scanned at: at most scan_pixels, same aspect ratio."""
    if not scan_pixels or width * height <= scan_pixels:
        return width, height
    scale = (scan_pixels / (width * height)) ** 0.5
    return max(1, int(width * scale)), max(1, int(height * scale))


# EXIF orientation tag value -> the transpose that shows the photo upright.
ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _load_image(source, mode, max_pixels, scan_pixels=None):
    """Opens a HEIC, JPEG or PNG from a path or a file object.

    max_pixels refuses larger photos before decoding them. scan_pixels shrinks
    larger ones after decoding, which bounds the memory the scan itself needs;
    grayscale and colour loads of one photo come out the same size.
    """
    with Image.open(source, formats=FORMATS) as original:
        # Check the header before decoding: a tiny compressed file can expand
        # into gigabytes. Pillow on its own only warns below twice its limit.
        if max_pixels and original.width * original.height > max_pixels:
            raise Image.DecompressionBombError("Image resolution is too large.")
        if mode == "RGB" and original.mode in ("L", "1"):
            return None
        turn = ORIENTATION.get(original.getexif().get(0x0112))
        # No JPEG draft mode: decoding straight to grayscale shifts pixels by a
        # level or two, enough to change the outcome on borderline photos.
        image = original if original.mode == mode else original.convert(mode)
        # Shrink before turning: a 24 MP photo is never copied at full size.
        # Turning swaps both sides, so the scanned size does not depend on it.
        size = scan_size(image.width, image.height, scan_pixels)
        if size != image.size:
            # Area averaging, like cv2.INTER_AREA in the scanner's own previews.
            image = image.resize(size, Image.Resampling.BOX)
        if turn is not None:
            image = image.transpose(turn)
        if image is original:
            return np.asarray(image)
    # Release the full-size decode before this last copy.
    del original
    return np.asarray(image)


def recover(gray, record=None, *, load_color=None):
    """Returns the QR bytes and a clean copy of the code that has been read back.

    Pass a steps.Steps to collect the intermediate images along the way.
    """
    with steps.recording(record):
        result, matrix, original = _read_with_grid(gray, load_color)
        data = result.bytes
        if matrix is None:
            matrix, clean = reprint(data, original)
        else:
            # Keep even the original padding bits, which can vary between encoders.
            clean = render(matrix)
            check = zx.read_barcode(clean, formats=zx.BarcodeFormat.QRCode)
            if not check or not check.valid or check.bytes != data:
                raise ValueError("The recovered QR did not match when read back.")
        steps.clean(matrix)
    return data, cv2.imencode(".png", clean)[1].tobytes()


def reprint(data, original=None):
    """Make a new copy without print defects and compare the bytes when it is read back.

    The copy keeps the original's version, error level and mask, so its grid lines up
    with the receipt. Bytes that only fit the original in a more compact mode get a new
    layout at level M.
    """
    layouts = [{"error": "M"}]
    if original:
        version, error, mask = original
        layouts.insert(0, {"version": version, "error": error, "mask": mask, "boost_error": False})
    for options in layouts:
        try:
            code = segno.make_qr(data, mode="byte", **options)
        except ValueError:
            continue
        clean = render(code.matrix)
        check = zx.read_barcode(clean, formats=zx.BarcodeFormat.QRCode)
        if check and check.valid and check.bytes == data:
            return code.matrix, clean
    raise ValueError("The regenerated copy did not match the original when read back.")


def main():
    parser = argparse.ArgumentParser(prog="quro", description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path, default=Path("recovered"))
    args = parser.parse_args()
    try:
        data, png = recover(load_gray(args.photo), load_color=lambda: load_rgb(args.photo))
        args.out.mkdir(parents=True, exist_ok=True)
        base = args.out / args.photo.stem
        Path(f"{base}.txt").write_bytes(data)
        Path(f"{base}.png").write_bytes(png)
        print(f"Read {len(data)} bytes. Saved {base}.txt and {base}.png")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
