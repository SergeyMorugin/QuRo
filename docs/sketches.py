"""Small before-and-after pictures of each recovery step, for make_diagram.py.

Each sketch starts from the same QR code, adds the damage a step is made for,
then shows what the step does about it. They are drawn, not recorded, so they
stay readable at thumbnail size. Red marks what was recovered and blue what
was rebuilt, as in the scanner's own stage pictures.
"""
import cv2
import numpy as np
import segno
from PIL import Image, ImageDraw

CODE = np.array(segno.make_qr(b"QuRo receipt 2023-10", version=3, error="M", mask=2,
                              boost_error=False).matrix, bool)
N = len(CODE)
QUIET = 2
PX = 12  # working pixels per module
SIDE = (N + 2 * QUIET) * PX

PAPER = np.array((247, 245, 240), np.float32)
INK = np.array((38, 35, 40), np.float32)
TABLE = np.array((72, 76, 84), np.float32)
CELL_PAPER, CELL_INK = (251, 251, 252), (35, 33, 43)
RED, RED_TINT = (209, 31, 58), (248, 215, 220)
BLUE, BLUE_TINT = (47, 111, 222), (220, 236, 250)
GREEN = (26, 140, 60)

FINDERS = [(0, 0), (0, N - 7), (N - 7, 0)]
ALIGNMENT = (N - 9, N - 9)  # top-left module of version 3's 5 × 5 alignment pattern
TIMING = 6

rng = np.random.default_rng(2023)


def ink(bits=CODE):
    """1 where the code is printed, at PX pixels per module with a quiet zone."""
    return np.kron(np.pad(bits, QUIET).astype(np.float32), np.ones((PX, PX), np.float32))


def photo(amount, paper=PAPER, ink_colour=INK):
    """An RGB picture from ink coverage between 0 and 1."""
    amount = np.clip(amount, 0, 1)[..., None]
    return paper * (1 - amount) + ink_colour * amount


def axes():
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    return x, y


def warp(image, fx, fy):
    """Sample image at (fx, fy) for every output pixel."""
    return cv2.remap(np.ascontiguousarray(image, np.float32), fx.astype(np.float32), fy.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def blob(cx, cy, radius):
    x, y = axes()
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2))


def edge(module):
    """Working-pixel coordinate of a module boundary."""
    return (QUIET + module) * PX


def centre(module):
    return (QUIET + module + 0.5) * PX


class Sketch:
    """A thumbnail with overlays drawn in working-pixel coordinates."""

    def __init__(self, rgb, size):
        self.size = size
        self.f = size / SIDE
        image = cv2.resize(np.clip(rgb, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
        self.image = Image.fromarray(image).convert("RGBA")
        self.layer = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)
        self.w = max(1, round(size / 90))

    def p(self, x, y):
        return x * self.f, y * self.f

    def line(self, points, colour, alpha=255, width=None):
        self.draw.line([self.p(x, y) for x, y in points], fill=colour + (alpha,), width=width or self.w,
                       joint="curve")

    def rect(self, x0, y0, x1, y1, colour, alpha=255, fill=None, width=None):
        self.draw.rectangle([self.p(x0, y0), self.p(x1, y1)], outline=colour + (alpha,),
                            fill=fill, width=width or self.w)

    def cells(self, mask, colour, alpha=110):
        for r, c in zip(*np.nonzero(mask)):
            self.draw.rectangle([self.p(edge(c), edge(r)), self.p(edge(c + 1), edge(r + 1))],
                                fill=colour + (alpha,))

    def grid(self, colour=RED, alpha=150, rows=None, columns=None, steps=40):
        alpha = int(alpha * 0.6)
        """Module boundaries, optionally bent by functions of the other coordinate."""
        ts = np.linspace(edge(0), edge(N), steps)
        for k in range(N + 1):
            if columns is None:
                self.line([(edge(k), edge(0)), (edge(k), edge(N))], colour, alpha, 1)
            else:
                self.line([(columns(edge(k), t), t) for t in ts], colour, alpha, 1)
            if rows is None:
                self.line([(edge(0), edge(k)), (edge(N), edge(k))], colour, alpha, 1)
            else:
                self.line([(t, rows(t, edge(k))) for t in ts], colour, alpha, 1)

    def finders(self, colour=BLUE, which=FINDERS):
        for r, c in which:
            self.rect(edge(c) - 2, edge(r) - 2, edge(c + 7) + 2, edge(r + 7) + 2, colour, width=self.w + 1)

    def done(self):
        return Image.alpha_composite(self.image, self.layer).convert("RGB")


def matrix(colours, size, unknown=None):
    """The module grid as the scanner shows it, with a thin paper gap between modules."""
    image = Image.new("RGB", (size, size), CELL_PAPER)
    draw = ImageDraw.Draw(image)
    f = size / SIDE
    gap = max(1, size // 160)
    for r in range(N):
        for c in range(N):
            colour = colours[r][c]
            if colour == CELL_PAPER:
                continue
            draw.rectangle([edge(c) * f + gap / 2, edge(r) * f + gap / 2,
                            edge(c + 1) * f - gap / 2, edge(r + 1) * f - gap / 2], fill=colour)
    return image


def colours(recovered=None, rebuilt=None, unknown=None):
    """Cell colours: ink and paper, red where recovered, blue where rebuilt, grey where unknown."""
    out = [[CELL_INK if CODE[r, c] else CELL_PAPER for c in range(N)] for r in range(N)]
    for mask, dark, light in ((recovered, RED, RED_TINT), (rebuilt, BLUE, BLUE_TINT),
                              (unknown, (190, 194, 200), (226, 229, 233))):
        if mask is None:
            continue
        for r, c in zip(*np.nonzero(mask)):
            out[r][c] = dark if CODE[r, c] else light
    if unknown is not None:
        for r, c in zip(*np.nonzero(unknown)):
            out[r][c] = (178, 183, 190)
    return out


def function_mask():
    mask = np.zeros((N, N), bool)
    for r, c in FINDERS:
        mask[max(r - 1, 0):r + 8, max(c - 1, 0):c + 8] = True
    mask[TIMING, :] = mask[:, TIMING] = True
    r, c = ALIGNMENT
    mask[r:r + 5, c:c + 5] = True
    return mask


# --- The flow at the top ---------------------------------------------------------------

def receipt_photo(size, shadow=True):
    """The code on a strip of receipt paper, photographed at an angle on a table."""
    big = SIDE + 12 * PX
    canvas = np.empty((big, big, 3), np.float32)
    canvas[:] = TABLE + 26
    paper = np.zeros((big, big), np.float32)
    left, right = 3 * PX, big - 3 * PX
    paper[:, left:right] = 1
    code = np.zeros((big, big), np.float32)
    top = 7 * PX
    code[top:top + SIDE, (big - SIDE) // 2:(big + SIDE) // 2] = ink()
    for k, width in enumerate((0.7, 0.45, 0.6)):  # printed text lines above the code
        y = 2 * PX + k * PX * 1.4
        code[int(y):int(y + PX * 0.55), left + 2 * PX:left + 2 * PX + int((right - left - 4 * PX) * width)] = 0.85
    rgb = canvas * (1 - paper[..., None]) + photo(code) * paper[..., None]
    rotation = cv2.getRotationMatrix2D((big / 2, big / 2), 9, 1.0)
    rgb = cv2.warpAffine(rgb, rotation, (big, big), borderMode=cv2.BORDER_REPLICATE)
    if shadow:
        y, x = np.mgrid[:big, :big].astype(np.float32) / big
        rgb *= (0.55 + 0.45 * np.clip(x * 0.9 + y * 0.6, 0, 1))[..., None]
    return rgb, rotation, big


def flow_photo(size):
    rgb, _, big = receipt_photo(size)
    return Image.fromarray(cv2.resize(np.clip(rgb, 0, 255).astype(np.uint8), (size, size),
                                      interpolation=cv2.INTER_AREA))


def _quad(rotation, big, size, inset=0):
    top = 7 * PX
    x0, y0 = (big - SIDE) // 2 + QUIET * PX - inset, top + QUIET * PX - inset
    x1, y1 = x0 + N * PX + 2 * inset, y0 + N * PX + 2 * inset
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    moved = cv2.transform(corners[None], rotation)[0]
    return [tuple(p * size / big) for p in moved]


def flow_direct(size):
    rgb, rotation, big = receipt_photo(size)
    image = Image.fromarray(cv2.resize(np.clip(rgb, 0, 255).astype(np.uint8), (size, size),
                                       interpolation=cv2.INTER_AREA))
    draw = ImageDraw.Draw(image)
    quad = _quad(rotation, big, size, inset=PX // 2)
    draw.line(quad + quad[:1], fill=GREEN, width=max(2, size // 60), joint="curve")
    return image


def flow_prepare(size):
    rgb, rotation, big = receipt_photo(size)
    gray = rgb.mean(axis=2)
    background = cv2.dilate(gray, np.ones((25, 25), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), 20)
    level = np.clip(gray / np.maximum(background, 1) * 245, 0, 255)
    image = Image.fromarray(cv2.resize(level.astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA))
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    quad = _quad(rotation, big, size, inset=PX // 2)
    draw.line(quad + quad[:1], fill=RED, width=max(2, size // 60), joint="curve")
    return image


def flow_passes(size):
    """Four of the damaged codes the passes are made for."""
    half = size // 2
    image = Image.new("RGB", (size, size), CELL_PAPER)
    for k, make in enumerate((damage_streaks, damage_tear, damage_blur, damage_fold)):
        tile = Image.fromarray(cv2.resize(np.clip(make()[0], 0, 255).astype(np.uint8), (half - 1, half - 1),
                                          interpolation=cv2.INTER_AREA))
        image.paste(tile, ((k % 2) * (half + 1), (k // 2) * (half + 1)))
    return image


def flow_result(size):
    return matrix(colours(), size)


# --- Damage -----------------------------------------------------------------------------

def damage_streaks():
    amount = ink()
    for x in range(PX // 2, SIDE, 2 * PX + 5):
        amount[:, x:x + 4] = 0
    return photo(amount), amount


def damage_fade():
    amount = ink() * (1 - 0.85 * blob(SIDE * 0.68, SIDE * 0.35, SIDE * 0.17))
    amount *= 1 - 0.6 * blob(SIDE * 0.25, SIDE * 0.75, SIDE * 0.14)
    return photo(amount * 0.9), amount


def tear_line():
    xs = np.arange(SIDE, dtype=np.float32)
    steps = np.cumsum(rng.normal(0, 2.2, SIDE)).astype(np.float32)
    steps -= np.linspace(0, steps[-1], SIDE)
    return edge(N - 6) + steps + 12 * np.sin(xs / SIDE * 5)


TEAR = tear_line()


def damage_tear():
    amount = ink()
    rgb = photo(amount)
    x, y = axes()
    below = y > TEAR[None, :]
    rgb[below] = TABLE
    return rgb, amount


def damage_blur():
    x, y = axes()
    r = ((x - SIDE / 2) ** 2 + (y - SIDE / 2) ** 2) / (SIDE / 2) ** 2
    fx = SIDE / 2 + (x - SIDE / 2) * (1 - 0.09 * r)
    fy = SIDE / 2 + (y - SIDE / 2) * (1 - 0.09 * r)
    amount = cv2.GaussianBlur(warp(ink(), fx, fy), (0, 0), PX * 0.55)
    return photo(amount), amount


FOLD_X, FOLD_K = SIDE * 0.56, 0.17


def fold_rows(x, y):
    return y + FOLD_K * (abs(x - FOLD_X) - SIDE * 0.3)


def damage_fold():
    x, y = axes()
    amount = warp(ink(), x, y - FOLD_K * (np.abs(x - FOLD_X) - SIDE * 0.3))
    rgb = photo(amount)
    shade = 1 - 0.22 * np.exp(-((x - FOLD_X) / (PX * 0.9)) ** 2) - 0.12 * (x > FOLD_X)
    return rgb * shade[..., None], amount


def dead_dots(amount, share, seed=3):
    """White lines one printer dot wide down the paper feed."""
    local = np.random.default_rng(seed)
    dot = PX // 4
    out = amount.copy()
    for x in range(0, SIDE, dot):
        if local.random() < share:
            out[:, x:x + max(1, dot - 1)] = 0
    return out


# --- One sketch pair per pass -----------------------------------------------------------

def pass_streaks(size):
    rgb, _ = damage_streaks()
    before = Sketch(rgb, size).done()
    after = Sketch(rgb, size)
    after.grid(alpha=170)
    return before, after.done()


def pass_patchy(size):
    rgb, _ = damage_fade()
    before = Sketch(rgb, size).done()
    after = Sketch(photo(ink()), size)
    after.grid(alpha=110)
    for cx, cy in ((0.68, 0.35), (0.25, 0.75)):
        half = SIDE * 0.1
        after.rect(SIDE * cx - half, SIDE * cy - half, SIDE * cx + half, SIDE * cy + half, BLUE, width=after.w + 1)
    return before, after.done()


def pass_parity(size):
    lost = np.zeros((N, N), bool)
    lost[12:15, 9:] = True
    lost[9:, 20:22] = True
    lost &= ~function_mask()
    return matrix(colours(unknown=lost), size), matrix(colours(recovered=lost), size)


def pass_cut(size):
    rgb = photo(ink())
    cut = edge(N - 6)
    rgb[int(cut):] = TABLE
    before = Sketch(rgb, size).done()
    after = Sketch(rgb, size)
    after.finders(which=FINDERS[:2])
    after.grid(alpha=150)
    missing = np.zeros((N, N), bool)
    missing[N - 6:] = True
    after.cells(missing, RED, alpha=90)
    return before, after.done()


def pass_closeup(size):
    rgb, _ = damage_blur()
    return Sketch(rgb, size).done(), matrix(colours(), size)


def pass_markers(size):
    amount = ink()
    noise = cv2.GaussianBlur(rng.random((SIDE, SIDE)).astype(np.float32), (0, 0), PX * 0.8)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    outside = np.ones((N + 2 * QUIET,) * 2, np.float32)
    outside[QUIET:-QUIET, QUIET:-QUIET] = 0
    outside = np.kron(outside, np.ones((PX, PX), np.float32))
    amount = np.maximum(amount, outside * (0.35 + 0.45 * noise))
    rgb = photo(amount)
    after = Sketch(rgb, size)
    after.finders()
    after.line([(centre(7), centre(TIMING)), (centre(N - 8), centre(TIMING))], RED, width=after.w + 1)
    after.line([(centre(TIMING), centre(7)), (centre(TIMING), centre(N - 8))], RED, width=after.w + 1)
    return Sketch(rgb, size).done(), after.done()


def pass_tear(size):
    rgb, _ = damage_tear()
    after = Sketch(rgb, size)
    after.line(list(zip(range(0, SIDE, 4), TEAR[::4])), RED, width=after.w + 1)
    missing = np.zeros((N, N), bool)
    for c in range(N):
        tear = TEAR[int(centre(c))]
        for r in range(N):
            missing[r, c] = centre(r) > tear - PX * 0.3
    after.cells(missing, RED, alpha=110)
    return Sketch(rgb, size).done(), after.done()


def pass_dead_lines(size):
    amount = dead_dots(ink(), 0.4)
    before = Sketch(photo(amount), size).done()
    kept = cv2.resize(amount, (N + 2 * QUIET,) * 2, interpolation=cv2.INTER_AREA)[QUIET:-QUIET, QUIET:-QUIET]
    weak = CODE & (kept < 0.62)
    return before, matrix(colours(recovered=weak), size)


def pass_smear(size):
    x, y = axes()
    bent = warp(ink(), x - 0.05 * (y - SIDE / 2) ** 2 / SIDE, y)
    kernel = np.zeros((1, int(PX * 1.6)), np.float32)
    kernel[:] = 1 / kernel.size
    amount = cv2.filter2D(bent, -1, kernel)
    before = Sketch(photo(amount), size).done()
    after = Sketch(photo(bent), size)
    after.finders()
    r, c = ALIGNMENT
    after.rect(edge(c) - 2, edge(r) - 2, edge(c + 5) + 2, edge(r + 5) + 2, BLUE, width=after.w + 1)
    after.grid(alpha=110, columns=lambda x0, t: x0 + 0.05 * (t - SIDE / 2) ** 2 / SIDE)
    return before, after.done()


def pass_fold(size):
    rgb, _ = damage_fold()
    after = Sketch(rgb, size)
    after.grid(alpha=160, rows=fold_rows)
    return Sketch(rgb, size).done(), after.done()


PITCH = 1.6


def pass_pitch(size):
    x, y = axes()
    u, v = x / SIDE, y / SIDE
    amount = warp(ink(), SIDE * u ** PITCH, SIDE * v ** PITCH)
    amount = cv2.GaussianBlur(amount, (0, 0), PX * 0.3)
    rgb = photo(amount)
    after = Sketch(rgb, size)

    def out(s):
        return SIDE * (s / SIDE) ** (1 / PITCH)
    after.grid(alpha=160, rows=lambda t, b: out(b), columns=lambda b, t: out(b))
    return Sketch(rgb, size).done(), after.done()


def pass_uneven(size):
    fade = blob(SIDE * 0.62, SIDE * 0.6, SIDE * 0.15)
    amount = ink() * (1 - 0.92 * fade)
    before = Sketch(photo(amount), size).done()
    small = cv2.resize(fade, (N + 2 * QUIET,) * 2, interpolation=cv2.INTER_AREA)[QUIET:-QUIET, QUIET:-QUIET]
    return before, matrix(colours(recovered=CODE & (small > 0.35)), size)


def printer_strength():
    dot = PX // 4
    local = np.random.default_rng(11)
    per_dot = np.clip(local.choice([1.0, 0.95, 0.5, 0.25, 0.0], SIDE // dot + 1, p=[.4, .2, .2, .1, .1]), 0, 1)
    return np.repeat(per_dot, dot)[:SIDE], per_dot


def pass_worn_printer(size):
    strength, _ = printer_strength()
    rgb = photo(ink() * strength[None, :])
    after = Sketch(rgb, size)
    dot = PX // 4
    for x in range(edge(0), edge(N), dot):
        if strength[x] > 0.9:
            after.draw.rectangle([after.p(x, edge(0)), after.p(x + dot, edge(N))], fill=BLUE + (60,))
    return Sketch(rgb, size).done(), after.done()


def pass_timing(size):
    amount = ink()
    smudge = np.zeros_like(amount)
    smudge[int(edge(TIMING)) - 3:int(edge(TIMING + 1)) + 3, int(edge(8)):int(edge(N - 8))] = 1
    smudge[int(edge(8)):int(edge(N - 8)), int(edge(TIMING)) - 3:int(edge(TIMING + 1)) + 3] = 1
    smudge = cv2.GaussianBlur(smudge, (0, 0), PX * 0.6)
    smudge = np.clip(smudge * 1.6, 0, 1)
    amount = amount * (1 - smudge) + 0.62 * smudge
    before = Sketch(photo(amount), size).done()
    timing = np.zeros((N, N), bool)
    timing[TIMING, 8:N - 8] = timing[8:N - 8, TIMING] = True
    after = Sketch(np.asarray(matrix(colours(rebuilt=timing), SIDE), np.float32), size)
    r, c = ALIGNMENT
    after.rect(edge(c) - 3, edge(r) - 3, edge(c + 5) + 3, edge(r + 5) + 3, BLUE, width=after.w + 1)
    return before, after.done()


def pass_colour(size):
    rgb = photo(ink())
    x, y = axes()
    t = np.linspace(0, 1, 400)
    path = np.stack([SIDE * (0.1 + 0.8 * t), SIDE * (0.55 + 0.18 * np.sin(t * 9))], axis=1)
    pen = np.zeros((SIDE, SIDE), np.float32)
    cv2.polylines(pen, [np.round(path).astype(np.int32)], False, 1.0, int(PX * 0.9), cv2.LINE_AA)
    pen = cv2.GaussianBlur(pen, (0, 0), 1.2)[..., None]
    rgb = rgb * (1 - 0.9 * pen) + np.array((40, 70, 246), np.float32) * 0.9 * pen
    glare = blob(SIDE * 0.25, SIDE * 0.25, SIDE * 0.12)[..., None]
    rgb = rgb * (1 - 0.6 * glare) + 255 * 0.6 * glare
    brightest = rgb.max(axis=2, keepdims=True).repeat(3, axis=2)
    brightest = (brightest - brightest.min()) / (np.percentile(brightest, 99) - brightest.min()) * 215 + 32
    return Sketch(rgb, size).done(), Sketch(brightest, size).done()


def pass_faded_link(size):
    faint_ink = np.array((214, 196, 150), np.float32)  # thermal ink that has faded to a pale yellow-brown
    rgb = photo(ink() * 0.85, ink_colour=faint_ink)
    blue = rgb[..., 2]
    stretched = (blue - blue.min()) / (blue.max() - blue.min()) * 225 + 20
    after = Sketch(np.repeat(stretched[..., None], 3, axis=2), size)
    after.draw.rounded_rectangle([after.p(edge(6), edge(N - 4)), after.p(edge(N - 6), edge(N - 0.5))],
                                 radius=size // 24, fill=GREEN + (240,))
    from PIL import ImageFont
    try:
        face = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", max(8, size // 9))
    except OSError:
        face = ImageFont.load_default()
    label = "https://"
    box = after.draw.textbbox((0, 0), label, font=face)
    cx, cy = after.p(edge(N / 2), edge(N - 2.25))
    after.draw.text((cx - (box[2] - box[0]) / 2, cy - (box[3] - box[1]) / 2 - box[1]), label, font=face,
                    fill=(255, 255, 255, 255))
    return Sketch(rgb, size).done(), after.done()


def pass_stripes(size):
    amount = ink()
    lost = np.zeros((N, N), bool)
    for c0, c1 in ((1, 3), (11, 12), (24, 26)):
        amount[:, int(edge(c0)):int(edge(c1 + 1))] = 0
        lost[:, c0:c1 + 1] = True
    before = Sketch(photo(amount), size).done()
    finder = np.zeros((N, N), bool)
    for r, c in FINDERS:
        finder[r:r + 7, c:c + 7] = True
    return before, matrix(colours(recovered=lost & ~finder, rebuilt=finder & lost), size)


BEND = 1.8


def bend(y):
    return BEND * PX * np.sin(np.pi * y / SIDE)


def pass_worn_thermal(size):
    x, y = axes()
    amount = warp(dead_dots(ink(), 0.35, seed=5), x - bend(y), y)
    rgb = photo(amount)
    after = Sketch(rgb, size)
    after.grid(alpha=160, columns=lambda x0, t: x0 + bend(t))
    return Sketch(rgb, size).done(), after.done()


def pass_mixed(size):
    x, y = axes()
    feed = lambda t, b: b + 0.6 * PX * np.sin(np.pi * t / SIDE)  # rows bow along the paper feed
    amount = warp(dead_dots(ink(), 0.25, seed=9), x, y - 0.6 * PX * np.sin(np.pi * x / SIDE))
    rgb = photo(amount)
    crease = np.abs((x - SIDE * 0.15) * 0.45 - (y - SIDE * 0.1)) < PX * 0.35
    rgb[crease] *= 0.72
    glare = blob(SIDE * 0.72, SIDE * 0.3, SIDE * 0.1)[..., None]
    rgb = rgb * (1 - 0.7 * glare) + 255 * 0.7 * glare
    tear = edge(N - 4) + 10 * np.sin(np.arange(SIDE) / 13.0) + np.linspace(-14, 10, SIDE)
    rgb[y > tear[None, :]] = TABLE
    after = Sketch(rgb, size)
    after.grid(alpha=150, rows=feed)
    missing = np.zeros((N, N), bool)
    for c in range(N):
        missing[:, c] = np.array([centre(r) > tear[int(centre(c))] - PX * 0.3 for r in range(N)])
    after.cells(missing, RED, alpha=110)
    return Sketch(rgb, size).done(), after.done()


PASSES = {
    3: pass_streaks, 4: pass_patchy, 5: pass_parity, 6: pass_cut, 7: pass_closeup, 8: pass_markers,
    9: pass_tear, 10: pass_dead_lines, 11: pass_smear, 12: pass_fold, 13: pass_pitch, 14: pass_uneven,
    15: pass_worn_printer, 16: pass_timing, 17: pass_colour, 18: pass_faded_link, 19: pass_stripes,
    20: pass_worn_thermal, 21: pass_mixed,
}

FLOW = [flow_photo, flow_direct, flow_prepare, flow_passes]
