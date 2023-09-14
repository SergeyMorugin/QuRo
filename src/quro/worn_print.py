"""Read a dense QR from worn thermal print, where ink has only gone missing.

Dead print-head dots, faded patches and glare remove ink but never add it.
Three steps build on that:

1. The grid. Within one module column, every row has the same ink profile
   across the column, because a dead dot is dead all the way down. A window
   that sits exactly on the column is therefore rank one, and a window that
   straddles two columns is not. Tiles of rows find the shift that leaves the
   least energy outside rank one, and the same is done along rows. A
   local-linear blend of the tiles gives a smooth grid that follows bent
   paper and folds. The first search covers a whole module and is unwrapped
   outward from the most certain tile, so the grid keeps its module count.
2. Reading. Each module is read at photo resolution where its ink is darkest
   across the streaks. Dark readings are trusted. Light readings are erased
   first in weak print lines, in faint areas and where the grid is uncertain.
3. Solving. Each block solves its erasures and at most two wrong visible bits.
   The solved blocks show how often each kind of reading is wrong nearby, and
   the open blocks erase the modules most likely to be wrong next.
"""
import heapq

import cv2
import numpy as np

from . import dead_lines
from . import marker_grid
from . import smeared_grid
from . import steps
from .erasures import _blocks, _module_order
from .structure import MASKS, add_format_info

# The fitted start needs alignment patterns across the code: version 7 and up.
MIN_SIZE = 45
# Samples per module across a cell; each profile reaches one module either side.
STEPS = 16
# Rows and columns of a tile: large for the first whole-module search, small
# afterwards so the grid can bend at a fold. Tiles start every TILE_STEP cells.
COARSE = (16, 12)
FINE = (8, 8)
TILE_STEP = 4
# One whole-module search, then small corrections on the fine tiles.
ROUNDS = 4
# Below this rank-one depth the grid is too uncertain to trust dark readings.
DOUBT = 0.5
# Thresholds, as shares of the local contrast below the paper. Ink only
# fades, so they sit close to the paper; neighbouring ones give two votes.
SHARES = (0.25, 0.22, 0.3)
# Checks kept free in each block to find wrong visible bits (see dead_lines).
RESERVE = dead_lines.RESERVE


def _sample(gray, points):
    return cv2.remap(gray, np.ascontiguousarray(points[..., 0]), np.ascontiguousarray(points[..., 1]),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _axes(centres):
    return np.gradient(centres, axis=1), np.gradient(centres, axis=0)


def profiles(gray, centres, axis):
    """Brightness at STEPS samples per module across each cell, one module either side.

    axis 1 samples across columns, axis 0 across rows; returns (n, n, 2 * STEPS).
    """
    across, down = _axes(centres)
    if axis == 0:
        across, down = down, across
    out = []
    for u in np.arange(-STEPS, STEPS) / STEPS:
        total = 0
        for v in dead_lines.ALONG:
            total = total + _sample(gray, (centres + u * across + v * down).astype(np.float32))
        out.append(total / len(dead_lines.ALONG))
    return np.stack(out, -1)


def _starts(n, size):
    return np.array(sorted(set(range(0, n - size + 1, TILE_STEP)) | {n - size}))


def tile_curves(prof, tile, span, stride):
    """Share of energy outside rank one, per shift and tile of rows × columns.

    Columns 0 and n - 1 border the quiet zone, which fits any shift, so they
    only count inside the windows of their neighbours.
    """
    n = len(prof)
    rows, cols = tile
    half = STEPS // 2
    if span >= 0.5:
        shifts = np.arange(-half, half)
    else:
        shifts = np.arange(-int(span * STEPS), int(span * STEPS) + 1)
    r0s, c0s = _starts(n, rows), _starts(n, cols)
    usable = np.zeros(n, bool)
    usable[1:-1] = True
    offsets = np.arange(-half, half + 1, stride)
    curves = np.zeros((len(shifts), len(r0s), len(c0s)), np.float32)
    for k, j in enumerate(shifts):
        x = prof[:, :, STEPS + j + offsets]
        first = np.concatenate([np.zeros((1,) + x.shape[1:], np.float32), np.cumsum(x, 0)])
        second = np.cumsum(x[..., :, None] * x[..., None, :], 0)
        second = np.concatenate([np.zeros((1,) + second.shape[1:], np.float32), second])
        sums = first[r0s + rows] - first[r0s]
        gram = second[r0s + rows] - second[r0s] - sums[..., :, None] * sums[..., None, :] / rows
        values = np.linalg.eigvalsh(gram)
        total = np.where(usable, values.sum(-1), 0)
        rest = np.where(usable, total - values[..., -1], 0)
        total = np.concatenate([np.zeros((len(r0s), 1), np.float32), np.cumsum(total, 1)], 1)
        rest = np.concatenate([np.zeros((len(r0s), 1), np.float32), np.cumsum(rest, 1)], 1)
        curves[k] = (rest[:, c0s + cols] - rest[:, c0s]) / np.maximum(total[:, c0s + cols] - total[:, c0s], 1e-9)
    return r0s, c0s, shifts / STEPS, curves


def unwrap(best, depth):
    """Add whole modules so that neighbouring tile shifts stay close, most certain tiles first."""
    out = best.copy()
    done = np.zeros(best.shape, bool)
    start = np.unravel_index(np.argmax(depth), depth.shape)
    done[start] = True
    queue = []

    def neighbours(i, j):
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < best.shape[0] and 0 <= b < best.shape[1]:
                yield a, b

    def push(i, j):
        for a, b in neighbours(i, j):
            if not done[a, b]:
                heapq.heappush(queue, (-depth[a, b], a, b))

    push(*start)
    while queue:
        _, i, j = heapq.heappop(queue)
        if done[i, j]:
            continue
        weights = [(max(depth[a, b], 1e-3), out[a, b]) for a, b in neighbours(i, j) if done[a, b]]
        reference = sum(w * v for w, v in weights) / sum(w for w, _ in weights)
        out[i, j] = best[i, j] + np.round(reference - best[i, j])
        done[i, j] = True
        push(i, j)
    return out


def blend(values, weights, row_centres, col_centres, n, tile):
    """Weighted local-linear fit of tile values at every cell, so borders carry no bias."""
    rows, cols = tile
    cells = np.arange(n, dtype=np.float64)
    wr = np.exp(-2 * ((cells[:, None] - row_centres[None]) / rows) ** 2)
    wc = np.exp(-2 * ((cells[:, None] - col_centres[None]) / cols) ** 2)
    dr = (row_centres[None] - cells[:, None]) / rows
    dc = (col_centres[None] - cells[:, None]) / cols
    one_r, one_c = np.ones_like(dr), np.ones_like(dc)
    w = weights.astype(np.float64)
    v = values.astype(np.float64)

    def moment(fr, fc, x):
        return (wr * fr) @ x @ (wc * fc).T

    s, sr, sc = moment(one_r, one_c, w), moment(dr, one_c, w), moment(one_r, dc, w)
    srr, scc, src = moment(dr * dr, one_c, w), moment(one_r, dc * dc, w), moment(dr, dc, w)
    ridge = 0.01 * s
    a = np.stack([np.stack([s, sr, sc], -1), np.stack([sr, srr + ridge, src], -1),
                  np.stack([sc, src, scc + ridge], -1)], -2) + 1e-9 * np.eye(3)
    b = np.stack([moment(one_r, one_c, w * v), moment(dr, one_c, w * v), moment(one_r, dc, w * v)], -1)
    return np.linalg.solve(a, b[..., None])[..., 0, 0].astype(np.float32)


def shift_field(prof, tile, span=0.25, stride=2, whole=False):
    """Per-cell shift that best centres the windows, and the depth of its minimum.

    The curves repeat every module, so with `whole` the search covers a full
    module, wraps around at its ends and is unwrapped across the tiles.
    """
    n = len(prof)
    rows, cols = tile
    r0s, c0s, shifts, curves = tile_curves(prof, tile, span, stride)
    k = curves.argmin(0)
    count = len(shifts)
    if whole:
        left, right, centre = (k - 1) % count, (k + 1) % count, k
    else:
        centre = np.clip(k, 1, count - 2)
        left, right = centre - 1, centre + 1
    a, b, c = (np.take_along_axis(curves, i[None], 0)[0] for i in (left, centre, right))
    bend = a - 2 * b + c
    offset = np.where((k == centre) & (bend > 0), 0.5 * (a - c) / np.where(bend > 0, bend, 1), 0)
    best = shifts[k] + offset / STEPS
    middle = np.median(curves, 0)
    depth = (middle - curves.min(0)) / np.maximum(middle, 1e-9)
    if whole:
        best = unwrap(best, depth)
    row_centres, col_centres = r0s + (rows - 1) / 2, c0s + (cols - 1) / 2
    field = blend(best, np.maximum(depth, 0) ** 2, row_centres, col_centres, n, tile)
    cells = np.arange(n)
    wr = np.exp(-2 * ((cells[:, None] - row_centres[None]) / rows) ** 2)
    wc = np.exp(-2 * ((cells[:, None] - col_centres[None]) / cols) ** 2)
    reliability = (wr @ depth @ wc.T) / np.maximum(wr @ np.ones_like(depth) @ wc.T, 1e-9)
    return field, reliability.astype(np.float32)


class Grid:
    """Cell offsets in a code's marker square, mapped back to photo pixels."""

    def __init__(self, corners, n):
        scale = marker_grid.SCALE
        self.n = n
        to_square = cv2.getPerspectiveTransform(corners, (marker_grid._bounds(n) + 0.5) * scale - 0.5)
        self.to_photo = np.linalg.inv(to_square)
        self.y, self.x = np.mgrid[:n, :n].astype(np.float32)

    def centres(self, dx, dy):
        scale = marker_grid.SCALE
        square = np.stack([(self.x + 0.5 + dx) * scale - 0.5, (self.y + 0.5 + dy) * scale - 0.5], -1)
        points = cv2.perspectiveTransform(square.reshape(-1, 1, 2).astype(np.float64), self.to_photo)
        return points.reshape(self.n, self.n, 2).astype(np.float32)


def start(gray, corners, n):
    """Offsets of a cubic fit through the finder and alignment patterns."""
    bent = smeared_grid.bent_centres(gray, corners, n, 3)
    if bent is None:
        return None
    scale = marker_grid.SCALE
    to_square = cv2.getPerspectiveTransform(corners, (marker_grid._bounds(n) + 0.5) * scale - 0.5)
    placed = cv2.perspectiveTransform(bent.reshape(-1, 1, 2), to_square).reshape(n, n, 2)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    return (placed[..., 0] + 0.5) / scale - 0.5 - x, (placed[..., 1] + 0.5) / scale - 0.5 - y


def _whole_modules(gray, grid, dx, dy):
    """The whole-module offset that makes the fixed patterns read best."""
    from . import receipt_qr as qr

    pattern = qr.known_patterns(grid.n)
    dark, light = pattern == 1, pattern == 0
    best = None
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            values = _sample(gray, grid.centres(dx + ox, dy + oy))
            score = values[light].mean() - values[dark].mean()
            if best is None or score > best[0]:
                best = (score, ox, oy)
    return best[1], best[2]


def refine(gray, corners, n):
    """Grid offsets, cell centres in the photo and a per-cell reliability, or None."""
    begun = start(gray, corners, n)
    if begun is None:
        return None
    dx, dy = begun
    grid = Grid(corners, n)
    for round_ in range(ROUNDS):
        whole = round_ == 0
        tile, span = (COARSE, 0.5) if whole else (FINE, 0.25)
        field, _ = shift_field(profiles(gray, grid.centres(dx, dy), 1), tile, span, whole=whole)
        dx = dx + field
        field, _ = shift_field(profiles(gray, grid.centres(dx, dy), 0).transpose(1, 0, 2), tile, span, whole=whole)
        dy = dy + field.T
    ox, oy = _whole_modules(gray, grid, dx, dy)
    dx, dy = dx + ox, dy + oy
    centres = grid.centres(dx, dy)
    # How clearly each part of the final grid sits on the columns and rows.
    _, across = shift_field(profiles(gray, centres, 1), COARSE, 0.45, stride=1)
    _, along = shift_field(profiles(gray, centres, 0).transpose(1, 0, 2), COARSE, 0.45, stride=1)
    return dx, dy, centres, np.minimum(across, along.T)


def darkest(gray, centres, axis):
    """Each module's darkest line across the streaks (axis 1: streaks run down columns)."""
    across, down = _axes(centres)
    if axis == 0:
        across, down = down, across
    lines = []
    for u in dead_lines.ACROSS:
        total = 0
        for v in dead_lines.ALONG:
            total = total + _sample(gray, (centres + u * across + v * down).astype(np.float32))
        lines.append(total / len(dead_lines.ALONG))
    return np.min(lines, 0)


def orient(bits):
    """The rotation whose finders, timing, alignment and format bits match best, with its layout."""
    from . import receipt_qr as qr

    n = len(bits)
    best = None
    for k in range(4):
        turned = np.rot90(bits, k)
        layout = qr.restore_structure(turned, np.zeros_like(turned), upright=True)
        if layout is None:
            continue
        _, _, error, mask = layout
        frame = qr.function_patterns(n)
        add_format_info(frame, error, mask)
        distance = np.count_nonzero((frame != 2) & (turned != frame))
        if best is None or distance < best[0]:
            best = (distance, k, layout)
    return None if best is None else best[1:]


def learned_rate(wrong, base):
    """Share of `base` modules that are `wrong`, along lines and nearby, the highest of several windows."""
    n = len(wrong)
    rate = None
    for height, width in ((1, n), (n, 1), (31, 1), (1, 31), (31, 3), (3, 31), (15, 15), (7, 7), (5, 5)):
        count = cv2.boxFilter(wrong.astype(np.float32), -1, (width, height), normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
        total = cv2.boxFilter(base.astype(np.float32), -1, (width, height), normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
        share = (count + 0.5) / (total + 5)
        rate = share if rate is None else np.maximum(rate, share)
    return rate


def solve(values, doubt, axis, share):
    """Decode with a threshold `share` of the local contrast below the paper, or return None."""
    from . import receipt_qr as qr

    n = len(values)
    paper = cv2.dilate(values, np.ones((7, 7)))
    gap = np.maximum(paper - cv2.erode(values, np.ones((7, 7))), 15)
    contrast = cv2.blur(gap, (9, 9))
    contrast = contrast / np.median(contrast)
    threshold = paper - share * gap
    bits = values < threshold
    found = orient(bits)
    if found is None:
        return None
    turn, (matrix, _, error, mask) = found
    bits, values, threshold, contrast, doubt, gap = (
        np.rot90(a, turn) for a in (bits, values, threshold, contrast, doubt, gap))
    # Print lines run down columns (axis 0 of the means) or along rows after turning.
    lines = 0 if (axis == 1) == (turn % 2 == 0) else 1
    fixed = qr.function_patterns(n) != 2
    version = (n - 17) // 4
    rows, cols = _module_order(version)
    blocks, parity = _blocks(version, error)
    flips = MASKS[mask](rows, cols).astype(bool)
    margin = (values - threshold) / gap
    ratio = bits.mean(lines) / max(bits.mean(), 1e-6)
    weak = ratio < 0.7
    weak = weak[None, :] if lines == 0 else weak[:, None]
    prior = np.clip(ratio, 0.2, 2)
    prior = prior[None, :] if lines == 0 else prior[:, None]
    first = ~bits & (weak | (contrast < 0.7)) & ~fixed
    confidence = np.where(bits, np.inf, np.where(first, -1, margin * prior * contrast))
    confidence = np.where(doubt & ~fixed, np.minimum(confidence, -2 + 0.01 * np.abs(margin)), confidence)
    current, known, solved = matrix.copy(), fixed.copy(), set()

    def attempt(order):
        for b, block in enumerate(blocks):
            if b in solved:
                continue
            index = (8 * np.asarray(block)[:, None] + np.arange(8)).ravel()
            r, c = rows[index], cols[index]
            erased = np.zeros(len(index), bool)
            erased[np.argsort(order[r, c], kind="stable")[:8 * parity - RESERVE]] = True
            out = dead_lines.solve_block((current[r, c] ^ flips[index]).astype(np.uint8), erased, parity)
            if out is None:
                continue
            current[r, c] = out.astype(bool) ^ flips[index]
            known[r, c] = True
            solved.add(b)

    attempt(confidence)
    for _ in range(3):
        if not solved or len(solved) == len(blocks):
            break
        before = len(solved)
        dark, light = bits & known, ~bits & known
        rate = np.where(bits, learned_rate(dark & ~current, dark), learned_rate(light & current, light))
        attempt(np.where(known, np.inf, -rate + 1e-3 * np.minimum(np.abs(margin), 1)))
        if len(solved) == before:
            break
    if len(solved) < len(blocks):
        return None
    length = sum(map(len, blocks)) * 8
    current[rows[length:], cols[length:]] = flips[length:]
    value = qr.read_matrix(current)
    if value is None:
        return None
    return qr.MatrixRead(value, matrix, current), turn


def _reads(gray, corners, n):
    refined = refine(gray, corners, n)
    if refined is None:
        return
    dx, dy, centres, reliability = refined
    doubt = reliability < DOUBT
    for axis in (1, 0):
        values = darkest(gray, centres, axis)
        for share in SHARES:
            found = solve(values, doubt, axis, share)
            if found is not None:
                yield found[0], dx, dy, int(doubt.sum())


def scan_worn(gray, candidates):
    """Return a read that two decodes reconstruct identically, or None."""
    from . import receipt_qr as qr

    votes = []
    for corners, n in list(candidates)[:4]:
        if n < MIN_SIZE or n % 4 != 1:
            continue
        for read, dx, dy, doubtful in _reads(gray, corners, n):
            if votes and not np.array_equal(votes[0][0].repaired, read.repaired):
                raise ValueError("Conflicting repairs of the worn QR. Try a clearer photo.")
            votes.append((read, corners, n, dx, dy, doubtful))
            if len(votes) < 2:
                continue
            read, corners, n, dx, dy, doubtful = votes[0]
            if steps.active():
                steps.photo("outline", "Follow every module column",
                            "Inside one column every row shares the same print, so the grid can follow folds "
                            "even through dead print lines.", gray, highlight=corners)
                square = qr.rectify(gray, corners, n * qr.STEP)
                steps.grid(square, dx * qr.STEP, dy * qr.STEP,
                           f"Ink only fades, so dark modules are trusted. {doubtful} modules where the grid "
                           "is uncertain are erased first.")
                read.record()
                qr.record_flattened(gray, corners, n, dx * qr.STEP, dy * qr.STEP, matrix=read.repaired)
            return read
    return None
