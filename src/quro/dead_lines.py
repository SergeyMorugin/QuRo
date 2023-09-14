"""Read a dense QR through dead print-head lines and a torn edge.

A thermal head with dead dots leaves white lines along the paper feed. Where
a line is only a dot wide, the rest of each dark cell still carries ink, so
every cell is read at its darkest point across the streaks. Lines without
any ink and rows past a tear are erased, then each Reed–Solomon block solves
its erasures and searches all visible bits for up to two remaining errors.
Blocks that solve first give known cells; their dark and light levels along
each print line set the threshold for the cells of the blocks still open.
"""
import cv2
import numpy as np

from . import marker_grid
from . import steps
from .erasures import _blocks, _checks, _module_order, _residual, remainder_modules
from .structure import MASKS

# Check bits kept free in each block to find wrong visible bits.
RESERVE = 32
# A print line along the streaks with less ink than this has lost its dots.
DEAD_SHARE = 0.12
# Offsets across the streaks, in cells, and along them, per cell sample.
ACROSS = np.float32([-0.35, -0.233, -0.117, 0, 0.117, 0.233, 0.35])
ALONG = np.float32([-0.25, 0, 0.25])


def solve_block(bits, erased, parity, depth=2):
    """Solve the erased bits, then find at most `depth` wrong visible bits.

    Returns the corrected block, or None when the checks conflict or more
    than one correction fits.
    """
    checks = _checks(len(bits) // 8, parity)
    syndrome = 0
    for i in np.flatnonzero(bits):
        syndrome ^= checks[i]
    unknown = np.flatnonzero(erased)
    if len(unknown) > 8 * parity - RESERVE:
        return None
    basis = {}
    for j, i in enumerate(unknown):
        column, flips = _residual(checks[i], basis)
        if not column:
            return None  # dependent erasures allow several solutions
        basis[column.bit_length()] = column, flips ^ (1 << j)
    target, flips = _residual(syndrome, basis)
    out = bits.copy()
    if target:
        visible = np.flatnonzero(~erased)
        reduced = [_residual(checks[i], basis) for i in visible]
        by_column = {}
        for k, (column, _) in enumerate(reduced):
            by_column.setdefault(column, []).append(k)
        fits = [(k,) for k in by_column.get(target, [])]
        if depth >= 2:
            for k, (column, _) in enumerate(reduced):
                fits += [(k, m) for m in by_column.get(target ^ column, []) if m > k]
        if len(fits) != 1:
            return None
        for k in fits[0]:
            flips ^= reduced[k][1]
            out[visible[k]] ^= 1
    j = 0
    while flips:
        if flips & 1:
            out[unknown[j]] ^= 1
        flips >>= 1
        j += 1
    return out


def _recalibrate(values, current, known, along_rows):
    """Threshold each open cell between known dark and light cells of its own print line."""
    v, cur, kn = (a.T if along_rows else a for a in (values, current, known))
    dark = (kn & cur).astype(np.float32)
    light = (kn & ~cur).astype(np.float32)
    bits = cur.copy()
    confidence = np.zeros(v.shape, np.float32)
    done = kn.copy()
    # The same line first, a few neighbouring lines where it has too few known cells.
    for radius, width in ((6, 1), (10, 1), (8, 3)):
        def box(a):
            return cv2.boxFilter(a, -1, (width, 2 * radius + 1), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)
        count_dark, count_light = box(dark), box(light)
        ready = (count_dark >= 2) & (count_light >= 2) & ~done
        level_dark = box(dark * v) / np.maximum(count_dark, 1)
        level_light = box(light * v) / np.maximum(count_light, 1)
        threshold = (level_dark + level_light) / 2
        bits[ready] = v[ready] < threshold[ready]
        confidence[ready] = (np.abs(v - threshold) / (np.abs(level_light - level_dark) + 1))[ready]
        done |= ready
    confidence[kn] = np.inf
    return (bits.T, confidence.T) if along_rows else (bits, confidence)


def repair(matrix, missing, confidence, error, mask, values=None, along_rows=False):
    """Solve by confidence, optionally recalibrating open blocks from line samples."""
    n = len(matrix)
    version = (n - 17) // 4
    rows, cols = _module_order(version)
    blocks, parity = _blocks(version, error)
    flips = MASKS[mask](rows, cols).astype(bool)
    length = sum(map(len, blocks)) * 8
    from . import receipt_qr as qr

    known = qr.function_patterns(n) != 2
    current = matrix.copy()
    solved = set()
    for _ in range(3):
        progress = False
        for b, block in enumerate(blocks):
            if b in solved:
                continue
            index = (8 * np.asarray(block)[:, None] + np.arange(8)).ravel()
            r, c = rows[index], cols[index]
            erased = missing[r, c].copy()
            room = 8 * parity - RESERVE - erased.sum()
            if room < 0:
                return None
            weakest = np.argsort(np.where(erased, np.inf, confidence[r, c]), kind="stable")[:room]
            erased[weakest] = True
            out = solve_block((current[r, c] ^ flips[index]).astype(np.uint8), erased, parity)
            if out is None:
                if values is None:
                    return None  # No second measurement can change the ranking.
                continue
            current[r, c] = out.astype(bool) ^ flips[index]
            known[r, c] = True
            solved.add(b)
            progress = True
        if len(solved) == len(blocks):
            # Remainder bits outside the parity blocks are zero before masking.
            current[rows[length:], cols[length:]] = flips[length:]
            return current
        if not progress:
            return None
        bits, confidence = _recalibrate(values, current, known, along_rows)
        current = np.where(known, current, bits)
    return None


def _darkest_across(square, dx, dy, along_rows):
    """Each cell's darkest position across the streaks, averaged along them."""
    scale = marker_grid.SCALE
    n = len(dx)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    x = (x + 0.5 + dx) * scale - 0.5
    y = (y + 0.5 + dy) * scale - 0.5
    lines = []
    for across in ACROSS * scale:
        samples = []
        for along in ALONG * scale:
            u, v = (along, across) if along_rows else (across, along)
            samples.append(cv2.remap(square, x + u, y + v, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE))
        lines.append(np.mean(samples, axis=0))
    return np.min(lines, axis=0)


def _erasures(values, bits, along_rows):
    """Dead print lines and the rows past a dark tear at any edge."""
    missing = np.zeros_like(bits)
    dead = bits.mean(axis=1 if along_rows else 0) < DEAD_SHARE
    if along_rows:
        missing[dead] = True
    else:
        missing[:, dead] = True
    paper = np.percentile(values, 90)
    for edge in range(4):
        view, shade, ink = (np.rot90(a, edge) for a in (missing, values, bits))
        torn = 0
        while torn < 8 and shade[torn].mean() < 0.75 * paper and ink[torn].mean() > 0.7:
            torn += 1
        if torn:
            # The ragged line itself crosses one more row of cells.
            view[:torn + 1] = True
    return missing, int(dead.sum())


def _reads(gray, corners, n):
    """Matrices from each sampling window and streak direction on one grid."""
    from . import receipt_qr as qr

    pattern = qr.known_patterns(n)
    square = marker_grid._square(gray, corners, n).astype(np.float32)
    # Divide out shadows over about three cells so edges and glare share one threshold.
    size = 3 * marker_grid.SCALE | 1
    paper = cv2.GaussianBlur(cv2.dilate(square, np.ones((size, size), np.uint8)), (0, 0), size / 2)
    square = square / np.maximum(paper, 1) * 200
    smoothed = cv2.GaussianBlur(square, (5, 5), 0.95)
    frame = qr.function_patterns(n)
    corner_cells = np.zeros((n, n), bool)
    corner_cells[:8, :8] = corner_cells[:8, -8:] = corner_cells[-8:, :8] = True
    for window in (5, 9):
        phase_x, phase_y = marker_grid._phase(smoothed, window), marker_grid._phase(smoothed.T, window).T
        for along_rows in (False, True):
            # Streak edges inside cells mislead the phase across the streaks, while
            # the print lines themselves stay straight: keep the projection there.
            dx, dy = (phase_x, np.zeros_like(phase_y)) if along_rows else (np.zeros_like(phase_x), phase_y)
            contrast, u, v = marker_grid._shift(smoothed, dx, dy, pattern)
            if contrast < 12:
                continue
            dx, dy = dx + u, dy + v
            values = _darkest_across(square, dx, dy, along_rows)
            threshold = cv2.blur(values, (9, 9))
            bits = values < threshold
            spread = cv2.blur(np.abs(values - threshold), (9, 9)) + 1
            confidence = np.abs(values - threshold) / spread
            missing, dead = _erasures(values, bits, along_rows)
            # The three finders fix the orientation.
            turn = min(range(4), key=lambda k: np.count_nonzero(corner_cells & (np.rot90(bits, k) != frame)))
            layout = qr.restore_structure(np.rot90(bits, turn), np.rot90(missing, turn), upright=True)
            if layout is None:
                continue
            matrix, upright_missing, error, mask = layout
            upright_missing = upright_missing.copy()
            upright_missing[remainder_modules(n)] = True
            repaired = repair(matrix, upright_missing, np.rot90(confidence, turn), error, mask,
                              np.rot90(values, turn), along_rows ^ (turn % 2 == 1))
            if repaired is None:
                continue
            value = qr.read_matrix(repaired)
            if value is not None:
                yield qr.MatrixRead(value, matrix, repaired), dx, dy, turn, dead


def scan_dead_lines(gray, candidates):
    """Return a read that two sampling layouts reconstruct identically, or None."""
    from . import receipt_qr as qr

    for corners, n in list(candidates)[:6]:
        if n < 21 or n % 4 != 1:
            continue
        votes = []
        for read, dx, dy, turn, dead in _reads(gray, corners, n):
            if votes and not np.array_equal(votes[0][0].repaired, read.repaired):
                raise ValueError("Conflicting repairs of the streaked QR. Try a clearer photo.")
            votes.append((read, dx, dy, turn, dead))
            if len(votes) < 2:
                continue
            if steps.active():
                steps.photo("outline", "Follow the print lines",
                            "The grid follows the corner squares. Dead print-head dots left white lines along the paper.",
                            gray, highlight=corners)
                square = qr.rectify(gray, corners, n * qr.STEP)
                steps.grid(square, dx * qr.STEP, dy * qr.STEP,
                           f"Each cell is read where its ink is darkest. {dead} empty print lines and any torn rows are erased.")
                read.record()
                qr.record_flattened(gray, corners, n, dx * qr.STEP, dy * qr.STEP, matrix=read.repaired)
            return read
    return None
