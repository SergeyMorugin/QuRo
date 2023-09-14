"""Recover QR columns from the spacing of surviving thermal printer dots."""
import cv2
import numpy as np

from . import erasures
from . import marker_grid
from . import steps


# Samples per QR module across the print lines. A dot can be much narrower
# than a module, so keep more horizontal samples than the marker reader.
SCALE = 16


def _extend_sides(gray, corners, n):
    """Find the outermost printing when a white stripe split the outline."""
    scale = 7
    side, pad = n * scale, (n // 6) * scale
    dest = marker_grid._bounds(side) + np.float32([pad, 0])
    transform = cv2.getPerspectiveTransform(corners, dest)
    view = cv2.warpPerspective(gray, transform, (side + 2 * pad, side), borderValue=255)
    y = np.arange(side // 10, side - side // 10)
    ink, paper = np.percentile(view[y, pad:-pad], (4, 80))
    dark = view[y] < (ink + paper) / 2
    bounds = np.linspace(0, len(y), 10).astype(int)
    centres = (bounds[1:] + bounds[:-1]) / 2 + y[0]
    sides = []
    for image in (dark, dark[:, ::-1]):
        first = image.argmax(axis=1)
        # Within a band enough cells usually print to reveal the outer edge.
        x = np.array([np.percentile(first[a:b], 12) for a, b in zip(bounds, bounds[1:])])
        keep = x > 1
        for _ in range(2):
            if keep.sum() < 5:
                return None
            line = np.polyfit(centres[keep], x[keep], 1)
            keep = (x > 1) & (abs(x - np.polyval(line, centres)) < scale)
        sides.append(np.polyval(line, [-0.5, side - 0.5]) - 0.5)
    left, right = sides[0], view.shape[1] - 1 - sides[1]
    if np.any(abs(right - left - side) > 0.12 * side):
        return None
    points = np.float32([[left[0], -0.5], [right[0], -0.5],
                         [right[1], side - 0.5], [left[1], side - 0.5]])
    return cv2.perspectiveTransform(points[None], np.linalg.inv(transform))[0]


def _row_samples(gray, corners, n, height):
    """Follow row boundaries along the feed, retaining the full dot profile."""
    square = marker_grid._square(gray, corners, n)
    dy = marker_grid._phase(square.T, 9).T
    dy = cv2.GaussianBlur(dy, (0, 0), 3)
    side = n * SCALE
    dest = marker_grid._bounds(side) + np.float32([0, 2 * SCALE])
    transform = cv2.getPerspectiveTransform(corners, dest)
    strip = cv2.warpPerspective(gray, transform, (side, side + 4 * SCALE), borderValue=255)
    y, x = np.mgrid[:n, :side].astype(np.float32)
    y = (cv2.resize(dy, (side, n)) + y + 2.5) * SCALE - 0.5
    rows = cv2.remap(cv2.blur(strip, (1, height)), x, y, cv2.INTER_LINEAR, borderValue=255)
    paper = np.percentile(rows, 90, axis=1).astype(np.float32)
    ink = paper[:, None] - rows
    contrast = float(np.percentile(ink, 96))
    if contrast < 20:
        return None
    return ink / contrast, dy


def _align(rows):
    """Register the recurring pattern of working dots across bands of rows."""
    n, width = rows.shape
    y, x = np.mgrid[:n, :width].astype(np.float32)
    bands = cv2.blur(rows, (1, 13), borderType=cv2.BORDER_REPLICATE)[::4]
    radius = SCALE // 2 + 1
    padded = np.pad(bands, ((0, 0), (radius, radius)))

    def mean(values):
        # Normalized correlations in overlapping strips twelve modules wide.
        local = cv2.blur(values, (12 * SCALE + 1, 1), borderType=cv2.BORDER_CONSTANT)
        return local[:, 2 * SCALE::4 * SCALE]

    reference = rows[3 * n // 8:5 * n // 8].mean(axis=0, keepdims=True)
    for _ in range(2):
        average = mean(reference)
        variance = np.maximum(mean(reference**2) - average**2, 1e-4)
        scores = []
        for i in range(2 * radius + 1):
            band = padded[:, i:i + width]
            level = mean(band)
            covariance = mean(band * reference) - level * average
            scores.append(covariance / np.sqrt(np.maximum(mean(band**2) - level**2, 1e-4) * variance))
        # Interpolate the correlation maximum to subpixel precision.
        scores = np.stack(scores)
        peak = scores.argmax(axis=0)
        j, k = np.indices(peak.shape)
        left = scores[np.maximum(0, peak - 1), j, k]
        mid = scores[peak, j, k]
        right = scores[np.minimum(2 * radius, peak + 1), j, k]
        fraction = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-4)
        shifts = np.where(mid > 0.45, peak - radius + fraction.clip(-0.5, 0.5), 0).astype(np.float32)
        shifts = cv2.GaussianBlur(shifts, (3, 3), 0.65)
        dx = cv2.remap(shifts, (x / SCALE - 2) / 4, y / 4, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        aligned = cv2.remap(rows, x + dx, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        reference = aligned.mean(axis=0, keepdims=True)
    return aligned, dx


def _columns(rows, edges, dots, period, window):
    """Measure the local phase of dot edges. Try every grouping into modules."""
    n = len(rows)
    positions = np.arange(1, rows.shape[1])
    wave = edges * np.exp(2j * np.pi * positions / period)
    components = np.stack((wave.real, wave.imag), axis=-1)[None]
    smooth = cv2.GaussianBlur(components, (0, 1), window, borderType=cv2.BORDER_CONSTANT)[0]
    phase = np.unwrap(np.arctan2(smooth[:, 1], smooth[:, 0])) * period / (2 * np.pi)
    # Include two cells either side for print lost at the paper edges.
    centres = (np.arange(-2 * dots, (n + 2) * dots) + 0.5) * period
    centres += np.interp(centres, positions, phase) - 0.5
    x = np.broadcast_to(centres.astype(np.float32), (n, len(centres)))
    y = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None], x.shape)
    samples = cv2.remap(rows, x, y, cv2.INTER_LINEAR)
    # Use the same strongest surviving print dot for every row in a column.
    groups = np.lib.stride_tricks.sliding_window_view(samples.mean(axis=0), dots)
    best = groups.argmax(axis=1) + np.arange(len(groups))
    for start in range(4 * dots + 1):
        indices = best[start:start + n * dots:dots]
        yield samples[:, indices], centres[indices]


def _read(bits, dead, patterns):
    from . import receipt_qr as q

    missing = np.broadcast_to(dead, bits.shape)
    for turn, pattern in enumerate(patterns):
        # Even the visible format and version bits must be consistent.
        if np.any((pattern != 2) & (bits != pattern) & ~missing):
            continue
        upright = np.rot90(bits, turn)
        layout = q.restore_structure(upright, np.rot90(missing, turn), upright=True)
        if layout is None:
            continue
        matrix, lost, error, mask = layout
        if np.any((matrix != upright) & ~lost):
            continue
        # Entire missing columns are known erasures. Never flip a visible
        # bit here. Keep 12 independent checks per block and require a
        # second full reconstruction below before accepting the result.
        repaired = erasures.repair(matrix, lost, error, mask, reserve=12)
        if repaired is not None and (value := q.read_matrix(repaired)) is not None:
            return q.MatrixRead(value, matrix, repaired, lost)
    return None


def _measure(gray, corners, n, pitches, height, window, threshold):
    from . import receipt_qr as q

    samples = _row_samples(gray, corners, n, height)
    if samples is None:
        return
    rows, dy = samples
    aligned, drift = _align(rows)
    edges = abs(np.diff(aligned, axis=1)).mean(axis=0)
    frame = q.known_patterns(n)
    patterns = [np.rot90(frame, -turn) for turn in range(4)]
    # The outermost dots may be absent. Refine each nominal spacing by
    # looking for the strongest nearby frequency before unwrapping phase.
    length = 8 * n * SCALE
    spectrum = abs(np.fft.rfft(edges, n=length))
    for dots in pitches:
        centre = 8 * n * dots
        radius = int(centre * 0.04)
        peak = centre - radius + spectrum[centre - radius:centre + radius + 1].argmax()
        for values, x in _columns(aligned, edges, dots, length / peak, window):
            bits = values > threshold
            dead = bits.mean(axis=0) < 0.12
            if dead.mean() > 0.4:
                continue
            read = _read(bits, dead, patterns)
            if read is None:
                continue
            dx = drift[:, np.rint(x).astype(int).clip(0, aligned.shape[1] - 1)]
            dx = (x + dx + 0.5) / SCALE - np.arange(n) - 0.5
            yield read, dx.astype(np.float32), dy, dots, int(dead.sum())


def _outlines(gray, grids):
    """Keep the two strongest row pitches and try both feed directions."""
    eligible = (g for g in grids if g[0] >= 5)
    for _, corners, n, horizontal in sorted(eligible, key=lambda g: -g[0])[:2]:
        if horizontal:
            corners = np.roll(corners, 1, axis=0)
        width, height = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).reshape(2, 2).mean(0)
        if height / n < 4 or not 0.75 * height < width < 1.2 * height:
            continue
        # The phase of the first rows anchors the grid. If the outline
        # cropped one end, the other end can still provide a good anchor.
        for start in (corners, np.roll(corners, 2, axis=0)):
            if width < height * (1 - 3 / n):
                start = _extend_sides(gray, start, n)
                if start is None:
                    continue
            yield start, n


def scan_dots(gray, grids):
    """Last retry on outlines with a clear pitch along the paper feed."""
    from . import receipt_qr as q

    for corners, n in _outlines(gray, grids):
        # Many groupings can agree on the same samples. Only a new
        # measurement of the photo can confirm a previous reconstruction.
        pitches = range(2, 9)
        candidate = None
        for height, window, threshold in ((5, 28, 0.43), (9, 36, 0.48)):
            matches = {}
            for result in _measure(gray, corners, n, pitches, height, window, threshold):
                read, _, _, dots, _ = result
                if candidate is not None and not np.array_equal(candidate, read.repaired):
                    raise ValueError("Conflicting repairs of the striped QR. Try a clearer photo.")
                candidate = read.repaired
                matches[dots] = result
            if not matches:
                break
            pitches = sorted(matches)
        if not matches:
            continue
        read, dx, dy, dots, dead = matches[min(matches)]
        if steps.active():
            steps.photo("outline", "Locate the surviving print",
                        "The row spacing reveals the code even across gaps in the print.", gray,
                        highlight=corners)
            dx, dy = dx * q.STEP, dy * q.STEP
            steps.grid(q.rectify(gray, corners, n * q.STEP), dx, dy,
                       f"Each cell spans {dots} printer dots. {dead} whole columns have lost their ink.")
            read.record()
            q.record_flattened(gray, corners, n, dx, dy, matrix=read.repaired)
        return read
    return None
