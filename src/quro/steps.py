"""Optional record of the scanner's intermediate images, to show the process.

The scanner calls the helpers here only when a record is active, so the CLI
and the tests pay nothing. Each frame is downscaled before it is drawn on and
encoded at once, so a record holds a few hundred kilobytes at most.
"""
import base64
import contextvars
import io
from contextlib import contextmanager

import cv2
import numpy as np
from PIL import Image

# Photos go out as WebP at this size. Module grids have a handful of colours and
# compress to a few kilobytes as palette PNG, so they can stay sharp and larger.
SIZE = 520
CELLS = 600
# The scanner's grid step in pixels, and the paper around the clean copy in modules.
STEP = 20
QUIET = 4

# BGR. Thermal paper, thermal ink, the red of two-colour thermal rolls for what
# the scanner changed, and cobalt for the QR markers it rebuilt.
PAPER = np.array((252, 251, 251), np.uint8)
INK = np.array((43, 33, 35), np.uint8)
RED = (58, 31, 209)
RED_TINT = np.array((220, 215, 248), np.uint8)
BLUE = np.array((222, 111, 47), np.uint8)
BLUE_TINT = np.array((250, 236, 220), np.uint8)

_current = contextvars.ContextVar("steps", default=None)


class Steps:
    """Frames from one scan, in order."""

    def __init__(self):
        self.frames = []
        # The photo flattened onto the module grid, shown under the clean copy.
        self.flat = None
        self._attempt = None

    def add(self, key, title, caption, image, png=False, photo=None):
        url = _data_url(image, png)
        if url is None:
            return
        frame = {"key": key, "title": title, "caption": caption, "image": url}
        if photo is not None and (photo_url := _data_url(photo)):
            frame["photo"] = photo_url
        (self._attempt.frames if self._attempt else self.frames).append(frame)


def _data_url(image, png=False):
    if png:
        buffer = io.BytesIO()
        rgb = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
        rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=16).save(buffer, "PNG", optimize=True)
        kind, data = "png", buffer.getvalue()
    else:
        ok, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 68])
        if not ok:
            return None
        kind, data = "webp", encoded.tobytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


class Attempt:
    """Frames of one try at a candidate square, kept only if the try succeeds."""

    def __init__(self, steps, transpose, turns):
        self.steps = steps
        self.transpose = transpose
        self.turns = turns
        self.frames = []
        self.flat = None

    @property
    def active(self):
        return self.steps is not None

    def commit(self):
        if self.steps is not None:
            self.steps.frames.extend(self.frames)
            self.frames = []
            if self.flat is not None:
                self.steps.flat = self.flat


def active():
    return _current.get()


@contextmanager
def recording(steps):
    token = _current.set(steps)
    try:
        yield steps
    finally:
        _current.reset(token)


@contextmanager
def attempt(transpose=False, turns=0):
    """transpose and turns describe how the scanner sampled the square, so frames
    can be put back the way the code appears in the photo."""
    steps = _current.get()
    current = Attempt(steps, transpose, turns)
    if steps is None:
        yield current
        return
    outer, steps._attempt = steps._attempt, current
    try:
        yield current
    finally:
        steps._attempt = outer


def _oriented(image, transposed=True):
    """Undo the transpose and turn of the current attempt, so frames match the photo."""
    steps = _current.get()
    current = steps._attempt if steps is not None else None
    if current is None:
        return image
    if transposed and current.transpose:
        image = np.swapaxes(image, 0, 1)
    if current.turns:
        image = np.rot90(image, current.turns)
    return np.ascontiguousarray(image)


def _fit(gray):
    scale = min(1.0, SIZE / max(gray.shape[:2]))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def _bgr(gray):
    return cv2.cvtColor(np.ascontiguousarray(gray, np.uint8), cv2.COLOR_GRAY2BGR)


def _cell_scale(count):
    return max(2, CELLS // count)


def _cells(colors, quiet=2):
    """Scale an n×n colour grid to about SIZE, leaving a paper gap between modules."""
    colors = np.pad(colors, ((quiet, quiet), (quiet, quiet), (0, 0)), constant_values=0)
    colors[:quiet, :] = colors[-quiet:, :] = colors[:, :quiet] = colors[:, -quiet:] = PAPER
    scale = _cell_scale(len(colors))
    image = np.repeat(np.repeat(colors, scale, axis=0), scale, axis=1)
    if scale >= 5:
        image[::scale, :] = PAPER
        image[:, ::scale] = PAPER
    return image


def photo(key, title, caption, gray, outlines=(), highlight=None):
    steps = _current.get()
    if steps is None:
        return
    small, scale = _fit(gray)
    image = _bgr(small)
    width = max(2, round(max(image.shape) / 220))
    for corners in outlines:
        points = np.round(np.asarray(corners) * scale).astype(np.int32)
        cv2.polylines(image, [points], True, RED, max(1, width // 2), cv2.LINE_AA)
    if highlight is not None:
        points = np.round(np.asarray(highlight) * scale).astype(np.int32)
        cv2.polylines(image, [points], True, RED, width, cv2.LINE_AA)
    steps.add(key, title, caption, image)


def straightened(square, n):
    steps = _current.get()
    if steps is None:
        return
    small, _ = _fit(square)
    steps.add(
        "straighten",
        "Straighten the code",
        f"Perspective is removed so every module is the same size: {n} × {n} modules.",
        _oriented(_bgr(small), transposed=False),
    )


def grid(square, dx, dy, caption="The sampling grid bends with the paper instead of assuming it is flat."):
    steps = _current.get()
    if steps is None:
        return
    small, scale = _fit(square)
    image = _bgr(small)
    overlay = image.copy()
    n = len(dx)
    # Module centres at the scanner's grid step.
    y, x = np.mgrid[:n, :n].astype(np.float32) * STEP + (STEP - 1) / 2
    points = np.stack(((x + dx) * scale, (y + dy) * scale), axis=-1)
    # Every module would be too dense to see on a large code.
    every = max(1, round(n / 30))
    for i in range(0, n, every):
        for line in (points[i], points[:, i]):
            cv2.polylines(overlay, [np.round(line * 16).astype(np.int32)], False, RED, 1, cv2.LINE_AA, shift=4)
    image = cv2.addWeighted(overlay, 0.85, image, 0.15, 0)
    steps.add("grid", "Follow the paper", caption, _oriented(image))


def _turn(image, transpose, turns):
    return np.rot90(image.T if transpose else image, turns)


def flattened(view, dx, dy, matrix=None):
    """Resample the photo along the bent grid, so it lines up with the clean copy.

    view shows the code with QUIET modules of paper around it, and the module in row r,
    column c sits at its cell centre plus (dx[r, c], dy[r, c]). Pass the matrix read
    from these samples to turn the photo the way the code was read.
    """
    steps = _current.get()
    if steps is None:
        return
    n = len(dx)
    scale = _cell_scale(n + 2 * QUIET)
    size = (n + 2 * QUIET) * scale
    shrink = scale / STEP
    small = cv2.resize(view, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    # Offsets are known at module centres. The outermost ones carry on across the margin.
    fx, fy = (
        cv2.resize(np.pad(np.asarray(d, np.float32), QUIET, mode="edge"), (size, size)) * shrink
        for d in (dx, dy)
    )
    start = np.arange(size, dtype=np.float32) - QUIET * scale
    image = cv2.remap(small, fx + start, fy + start[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if matrix is not None:
        # Try the eight ways to turn and flip the photo; dark modules fall on the code's ink in one.
        inner = image[QUIET * scale:(QUIET + n) * scale, QUIET * scale:(QUIET + n) * scale]
        brightness = cv2.resize(inner, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
        printed = np.where(np.asarray(matrix, bool), 1.0, -1.0)
        ways = [(transpose, turns) for transpose in (False, True) for turns in range(4)]
        best = min(ways, key=lambda way: np.sum(_turn(brightness, *way) * printed))
        image = _turn(image, *best)
    # Bring the paper and ink close to the copy's, so only the modules change as they swap.
    dark, light = np.percentile(image, (2, 97))
    ink, paper = INK.mean(), PAPER.mean()
    image = (image - dark) * ((paper - ink) / max(light - dark, 1)) + ink
    (steps._attempt or steps).flat = _bgr(np.clip(image, 0, 255))


def density(values, erased):
    steps = _current.get()
    if steps is None:
        return
    ink = np.clip(values, 0, 1)[..., None]
    colors = (PAPER * (1 - ink) + INK * ink).astype(np.uint8)
    lost = np.asarray(erased, bool)
    colors[lost] = (colors[lost] * 0.55 + np.array(RED) * 0.45).astype(np.uint8)
    columns = int(np.asarray(erased, bool).all(axis=0).sum())
    caption = "How much ink each module holds."
    if columns:
        caption += f" Red columns lost their ink to the printer: {columns} of {len(values)}."
    steps.add("density", "Measure the ink", caption, _oriented(_cells(colors)), png=True)


def _matrix_colors(matrix, tint_mask=None, dark=None, tint=None):
    matrix = np.asarray(matrix, bool)
    colors = np.where(matrix[..., None], INK, PAPER).astype(np.uint8)
    if tint_mask is not None:
        colors[tint_mask & matrix] = dark
        colors[tint_mask & ~matrix] = tint
    return colors


def markers(matrix, fixed):
    steps = _current.get()
    if steps is None:
        return
    colors = _matrix_colors(matrix, np.asarray(fixed, bool), BLUE, BLUE_TINT)
    steps.add(
        "markers",
        "Rebuild the markers",
        "Corner squares, timing lines and format bits are redrawn from the QR standard.",
        _cells(colors),
        png=True,
    )


def repaired(matrix, solved):
    steps = _current.get()
    if steps is None:
        return
    solved = np.asarray(solved, bool)
    colors = _matrix_colors(matrix, solved, np.array(RED, np.uint8), RED_TINT)
    steps.add(
        "repair",
        "Recover the lost modules",
        f"Error correction recovered {int(solved.sum())} missing or damaged modules.",
        _cells(colors),
        png=True,
    )


def contrast(values):
    steps = _current.get()
    if steps is None:
        return
    small, _ = _fit(np.clip(values * 255, 0, 255).astype(np.uint8))
    steps.add(
        "contrast",
        "Boost the faint print",
        "Contrast is measured locally, so washed-out patches count as much as dark ones.",
        _bgr(255 - small),
    )


def clean(matrix):
    steps = _current.get()
    if steps is None:
        return
    image = _cells(_matrix_colors(matrix), quiet=QUIET)
    caption = "A new QR code is made from the decoded bytes and read back to check them."
    # The photo lines up only when the copy keeps the original's version.
    photo = steps.flat if steps.flat is not None and steps.flat.shape == image.shape else None
    if photo is not None:
        caption += " It takes turns with the photo, flattened onto the same grid."
    steps.add("clean", "Print a clean copy", caption, image, png=True, photo=photo)
