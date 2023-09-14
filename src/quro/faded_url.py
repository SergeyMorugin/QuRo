"""Last retry for receipt URLs obscured by patches of washed-out print."""
import string
from itertools import islice
from urllib.parse import urlsplit

import cv2
import numpy as np

from . import marker_grid
from . import steps
from .erasures import repair_ranked


# These common URL characters influence the ranking only. The hostname,
# payload and length must come from the QR itself.
_CHARS = (string.ascii_letters + string.digits + "%:/.?=&_-").encode()
_BITS = np.unpackbits(np.frombuffer(_CHARS, np.uint8)).reshape(-1, 8).astype(float)


def _url_scores(data, version):
    """Use the other seven samples of each byte to refine a weak bit."""
    # In byte mode the header occupies 4 mode bits and 8 or 16 length bits.
    # The length itself may be washed out. Work back from alternating pad
    # words and leave the terminator and a possible extra zero byte alone.
    words = np.packbits(data > 0).tobytes()
    end = len(words)
    while end and words[end - 1] in (0xec, 0x11):
        if end < len(words) and words[end - 1] == words[end]:
            break
        end -= 1
    start = 12 if version < 10 else 20
    stop = end * 8 - 12
    if stop - start < 8 * len(b"http://a"):
        return False
    payload = data[start:stop].reshape(-1, 8)
    # Only try this prior if the legible bytes already look like ASCII.
    high = payload[:, 0]
    clear = high[abs(high) >= 8]
    if len(clear) < len(high) / 3 or (clear > 0).mean() > 0.05:
        return False
    payload[:, 0] = -20
    likelihood = payload @ _BITS.T
    for bit in range(1, 8):
        one = _BITS[:, bit] == 1
        margin = likelihood[:, one].max(axis=1) - likelihood[:, ~one].max(axis=1)
        payload[:, bit] += 0.75 * (margin - payload[:, bit])
    return True


def _grids(gray, candidates):
    """Rank cached marker fits without filtering the full camera image."""
    from . import receipt_qr as q

    ranked = []
    for corners, n in islice(candidates, 12):
        pitch = np.sqrt(cv2.contourArea(corners)) / n
        if pitch < 3:
            continue
        pattern = q.known_patterns(n)
        y, x = np.where(pattern != 2)
        transform = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
        centres = cv2.perspectiveTransform(np.float32([np.column_stack((x, y))]), transform)
        samples = cv2.remap(gray, centres, None, cv2.INTER_LINEAR, borderValue=255)[0]
        ink = pattern[y, x] == 1
        contrast = samples[~ink].mean() - samples[ink].mean()
        if contrast >= 15:
            ranked.append((contrast, corners, n, pitch))
    return sorted(ranked, key=lambda item: -item[0])[:2]


def _samples(gray, rgb, corners, n, pitch):
    from . import receipt_qr as q

    # Only adjust fractions of a module. A global phase unwrap can drift
    # by whole rows across a white patch. Smooth the surviving edge offsets.
    square = marker_grid._square(gray, corners, n)
    smoothed = cv2.GaussianBlur(square, (5, 5), 0.95)
    shift = np.stack((marker_grid._phase(smoothed, 9), marker_grid._phase(smoothed.T, 9).T), axis=-1)
    shift -= np.rint(shift)
    shift = cv2.GaussianBlur(shift, (0, 0), 10)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    transform = cv2.getPerspectiveTransform(marker_grid._bounds(n), corners)
    centres = cv2.perspectiveTransform(np.stack((x, y), axis=-1) + shift, transform)

    # Pale yellow paper can retain detail in blue when red and green clip.
    # Bound all floating-point image filters to a crop around the QR.
    height, width = gray.shape
    left, top = np.maximum(0, np.floor(corners.min(axis=0) - 5 * pitch).astype(int))
    right, bottom = np.minimum((width, height), np.ceil(corners.max(axis=0) + 5 * pitch).astype(int))
    if right <= left or bottom <= top:
        return
    source = gray if rgb is None else rgb[:, :, 2]
    patch = source[top:bottom, left:right]
    centres -= np.float32([left, top])
    # At nine pixels per cell the widest sample still avoids neighbouring
    # cells. Keep float32 coordinates for remap when resizing the crop.
    scale = np.float32(min(1, 1600 / max(patch.shape), 9 / pitch))
    if scale < 1:
        if min(patch.shape) * scale < 1:
            return
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        centres = (centres + 0.5) * scale - 0.5
        pitch *= scale
    density = q.residual_ink(patch, 33, 1)
    widths = dict.fromkeys(2 * int(pitch * fraction / 2) + 1 for fraction in (0.55, 0.35, 0.8))
    for width in widths:
        ink = cv2.remap(cv2.blur(density, (width, width)), centres, None, cv2.INTER_LINEAR)
        local = cv2.blur(ink, (3, 3))
        faint, strong = np.percentile(local, (10, 80))
        if strong < 15 or faint > strong * 0.4:
            continue
        # A blank cell surrounded by strong print is convincing. A blank
        # cell in the middle of a highlight has almost no weight.
        limit = 6 + 0.2 * local
        score = np.where(ink > limit, ink - 4, -0.38 * local * (1 - ink / limit))
        yield score, shift


def _read(scores):
    from . import receipt_qr as q

    n = len(scores)
    layout = q.restore_structure(scores > 0, np.zeros_like(scores, bool), upright=True)
    if layout is None:
        return None
    matrix, _, error, mask = layout
    repaired = repair_ranked(matrix, scores, error, mask, _url_scores)
    if repaired is None:
        return None
    value = q.read_matrix(repaired)
    if not value or not value.isascii() or any(b < 33 or b > 126 for b in value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme not in (b"http", b"https") or not url.hostname:
            return None
    except ValueError:
        return None
    return q.MatrixRead(value, matrix, repaired)


def scan_faded_url(gray, rgb, candidates):
    """Require the exact same parity-checked matrix from two different windows."""
    from . import receipt_qr as q

    if max(gray.shape) >= 32767:
        return None
    seen = None
    confirmed = None
    for _, corners, n, pitch in _grids(gray, candidates):
        matches = 0
        for scores, shift in _samples(gray, rgb, corners, n, pitch):
            read = _read(scores)
            if read is None:
                continue
            if seen is not None and not np.array_equal(seen.repaired, read.repaired):
                raise ValueError("Conflicting QR repairs. Try a clearer photo of a single code.")
            seen = read
            matches += 1
            if matches == 2 and confirmed is None:
                confirmed = read, corners, shift
    if confirmed is None:
        return None
    read, corners, shift = confirmed
    if steps.active():
        n = len(read.matrix)
        steps.photo("outline", "Find faded print",
                    "Traces of ink remain in the bright patches.", gray, highlight=corners)
        square = q.rectify(gray, corners, n * q.STEP)
        dx, dy = shift[..., 0] * q.STEP, shift[..., 1] * q.STEP
        steps.grid(square, dx, dy, "Two sampling windows agree on every corrected cell of the URL code.")
        read.record()
        q.record_flattened(gray, corners, n, dx, dy, matrix=read.repaired)
    return read
