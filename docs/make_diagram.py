"""Draw the recovery steps from the README as one picture.

    python docs/make_diagram.py

Writes recovery.png and recovery-dark.png next to this script, for GitHub's
light and dark themes. The small pictures come from sketches.py.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import sketches

HERE = Path(__file__).parent
SCALE = 2  # draw at twice the layout size so text stays sharp
WIDTH = 900
MARGIN = 28
GAP = 14
THUMB = 150  # a pass's before and after pictures
FLOW_THUMB = 118

THEMES = {
    "recovery.png": {
        "page": "#ffffff", "card": "#f6f8fa", "line": "#d0d7de", "ink": "#1f2328",
        "muted": "#59636e", "accent": "#0969da", "good": "#1a7f37",
        "tags": {
            "streaks": "#0969da", "fading": "#9a6700", "parity": "#1a7f37", "tears": "#cf222e",
            "blur": "#8250df", "geometry": "#0e7c86", "colour": "#bf3989", "mixed": "#57606a",
        },
    },
    "recovery-dark.png": {
        "page": "#0d1117", "card": "#161b22", "line": "#30363d", "ink": "#e6edf3",
        "muted": "#9198a1", "accent": "#4493f8", "good": "#3fb950",
        "tags": {
            "streaks": "#4493f8", "fading": "#d29922", "parity": "#3fb950", "tears": "#f85149",
            "blur": "#ab7df8", "geometry": "#39c5cf", "colour": "#db61a2", "mixed": "#9198a1",
        },
    },
}

FLOW = [
    ("Photo", "", "HEIC, JPEG or PNG, or a grayscale image in memory"),
    ("1", "Direct read", "ZXing reads the photo as it is. Dark photos also try light print on a dark label"),
    ("2", "Prepare", "Even out shadows and paper tone, find square outlines and rank them"),
    ("3–21", "Recovery passes", "Tried in order until one of them verifies"),
]

# Step, title, damage it targets, what it does, module.
PASSES = [
    (3, "Printer streaks", "streaks",
     "An FFT of the cell edges gives the grid spacing. Follows bent paper and scores 41 offsets "
     "against the markers.", "receipt_qr.py"),
    (4, "Patchy fading", "fading",
     "Local edge spacing on both axes, scored against all 40 QR sizes. Two reads must agree.",
     "receipt_qr.py"),
    (5, "Parity repair", "parity",
     "Reed–Solomon fills in erased rows, columns or weak modules and rejects ambiguous solutions.",
     "erasures.py"),
    (6, "Cut-off edge", "tears",
     "Projects the grid from two intact corner markers and marks the missing rows as unknown.",
     "receipt_qr.py"),
    (7, "Blurred close-up", "blur",
     "Measures how ink spreads into neighbouring cells and tries several degrees of curvature.",
     "receipt_qr.py"),
    (8, "Corner markers", "geometry",
     "Finds the corner squares at several scales. Timing lines rank sizes, alignment patterns "
     "refine the fit.", "marker_grid.py"),
    (9, "Irregular tear", "tears",
     "Tracks where the alternating cells stop along the edge, even against a dark table.",
     "torn_edge.py"),
    (10, "Dead print-head dots", "streaks",
     "Reads each cell at its darkest point across the white lines, then solves block by block.",
     "dead_lines.py"),
    (11, "Motion smear", "blur",
     "A cubic map through every alignment pattern; a regression on the fixed patterns undoes the blur.",
     "smeared_grid.py"),
    (12, "Folded paper", "geometry",
     "Fits a smooth surface to how far the alignment patterns moved and samples along it.",
     "local_grid.py"),
    (13, "Changing pitch", "blur",
     "Overlapping patches give the local edge direction and spacing; a cubic fit straightens the grid.",
     "blur_grid.py"),
    (14, "Uneven fading", "fading",
     "A white sample may be a washed-out black cell, so the ink around each cell counts too.",
     "faint_ink.py"),
    (15, "Worn printer", "fading",
     "Ten samples across each cell, compared down the column. Strong print weighs the most.",
     "print_profile.py"),
    (16, "Damaged timing stripe", "geometry",
     "Checks nearby QR sizes against the alignment patterns and retries the passes on new grids.",
     "receipt_qr.py"),
    (17, "Pen marks and glare", "colour",
     "Decodes the colour channels: the brightest one, or the best contrast around each cell.",
     "color_recovery.py"),
    (18, "Washed-out link", "fading",
     "Ink from the blue channel; URL characters rank the uncertain bits. Must read as a web link.",
     "faded_url.py"),
    (19, "Stripes over the markers", "streaks",
     "Row spacing and printer dots, two to eight per cell, locate the grid. Lost columns are erased.",
     "dot_grid.py"),
    (20, "Worn thermal print", "fading",
     "A dead dot is dead all the way down: columns of identical ink profiles reveal the grid.",
     "worn_print.py"),
    (21, "Crease, dead lines and glare", "mixed",
     "Follows rows along the paper feed with a threshold per column and marks torn cells.",
     "mixed_recovery.py"),
]

CHECKS = [
    "Two sampling windows agree",
    "Every Reed–Solomon block checks out",
    "A clean copy is printed and read back by ZXing",
]


def font(size, style="regular"):
    candidates = {
        "regular": [("/System/Library/Fonts/Helvetica.ttc", 0), ("/Library/Fonts/Arial.ttf", 0),
                    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0)],
        "bold": [("/System/Library/Fonts/Helvetica.ttc", 1), ("/Library/Fonts/Arial Bold.ttf", 0),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)],
        "mono": [("/System/Library/Fonts/Menlo.ttc", 0),
                 ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0)],
    }[style]
    for path, index in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size * SCALE, index=index)
    return ImageFont.load_default(size * SCALE)


TITLE, BODY, SMALL, LABEL, MONO = font(15, "bold"), font(13), font(12), font(11, "bold"), font(11, "mono")


class Canvas:
    """Pillow drawing in layout units."""

    def __init__(self, height, theme):
        self.theme = theme
        self.image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), theme["page"])
        self.draw = ImageDraw.Draw(self.image)

    def box(self, x, y, w, h, fill=None, outline=None, radius=8, width=1):
        self.draw.rounded_rectangle(
            [x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE], radius * SCALE,
            fill=fill, outline=outline, width=width * SCALE)

    def text(self, x, y, text, face, colour):
        self.draw.text((x * SCALE, y * SCALE), text, font=face, fill=colour)

    def length(self, text, face):
        return self.draw.textlength(text, font=face) / SCALE

    def tick(self, x, y, colour):
        points = [(x, y + 6), (x + 4, y + 10), (x + 11, y + 1)]
        self.draw.line([(a * SCALE, b * SCALE) for a, b in points], fill=colour, width=2 * SCALE, joint="curve")

    def chip(self, x, y, text, colour):
        """A rounded tag whose right edge is at x. Returns its width."""
        w = self.length(text, LABEL) + 14
        self.box(x - w, y, w, 18, outline=colour, radius=9)
        self.text(x - w + 7, y + 3.5, text, LABEL, colour)
        return w

    def paste(self, picture, x, y):
        """A thumbnail made at SCALE, with a hairline frame."""
        self.image.paste(picture, (round(x * SCALE), round(y * SCALE)))
        w, h = picture.size[0] / SCALE, picture.size[1] / SCALE
        self.box(x - 0.5, y - 0.5, w + 1, h + 1, outline=self.theme["line"], radius=2)

    def arrow(self, x0, y0, x1, y1, colour):
        self.draw.line([x0 * SCALE, y0 * SCALE, x1 * SCALE, y1 * SCALE], fill=colour, width=2 * SCALE)
        if x1 != x0:
            d = 1 if x1 > x0 else -1
            head = [(x1, y1), (x1 - 7 * d, y1 - 4.5), (x1 - 7 * d, y1 + 4.5)]
        else:
            d = 1 if y1 > y0 else -1
            head = [(x1, y1), (x1 - 4.5, y1 - 7 * d), (x1 + 4.5, y1 - 7 * d)]
        self.draw.polygon([(a * SCALE, b * SCALE) for a, b in head], fill=colour)


def wrap(text, face, width, measure):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if measure(candidate, face) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def layout(c):
    """Draw everything, returning the height used. Run once to measure, once to draw."""
    t = c.theme
    y = MARGIN

    # The main flow, left to right.
    count = len(FLOW)
    arrow = 26
    w = (WIDTH - 2 * MARGIN - (count - 1) * arrow) / count
    texts = [wrap(about, SMALL, w - 24, c.length) for _, _, about in FLOW]
    text_h = max(len(lines) for lines in texts) * 17
    h = 48 + text_h + 12 + FLOW_THUMB + 14
    for i, ((number, title, _), lines) in enumerate(zip(FLOW, texts)):
        x = MARGIN + i * (w + arrow)
        last = i == count - 1
        c.box(x, y, w, h, fill=t["card"], outline=t["accent"] if last else t["line"], width=2 if last else 1)
        if title:
            c.text(x + 12, y + 12, f"STEP {number}", LABEL, t["muted"])
            c.text(x + 12, y + 27, title, TITLE, t["ink"])
        else:
            c.text(x + 12, y + 27, number, TITLE, t["ink"])
        for k, line in enumerate(lines):
            c.text(x + 12, y + 50 + k * 17, line, SMALL, t["muted"])
        c.paste(picture("flow", i, FLOW_THUMB), x + (w - FLOW_THUMB) / 2, y + 48 + text_h + 12)
        if not last:
            c.arrow(x + w + 4, y + h / 2, x + w + arrow - 4, y + h / 2, t["muted"])
    # A direct read goes straight to the result.
    direct = MARGIN + w + arrow + w / 2
    y += h
    shortcut = y + 22
    c.draw.line([direct * SCALE, y * SCALE, direct * SCALE, shortcut * SCALE], fill=t["good"], width=2 * SCALE)
    c.text(direct + 8, y + 5, "read at once", SMALL, t["good"])
    passes_x = MARGIN + 3 * (w + arrow) + w / 2
    y = shortcut + 10

    # The passes, two per row in the order they run.
    columns = 2
    cw = (WIDTH - 2 * MARGIN - GAP) / columns
    rows = [PASSES[i:i + columns] for i in range(0, len(PASSES), columns)]
    title_y = y
    c.text(MARGIN, y, "Recovery passes, in the order they run", TITLE, t["ink"])
    note = ("The first pass whose read verifies wins. Each card shows the damage the pass is made for, "
            "then what it does about it.")
    c.text(MARGIN, y + 22, note, SMALL, t["muted"])
    c.arrow(passes_x, title_y - 32, passes_x, title_y - 4, t["muted"])
    y += 48
    for row in rows:
        bodies = [wrap(about, SMALL, cw - 36, c.length) for _, _, _, about, _ in row]
        h = 42 + THUMB + 12 + max(len(lines) for lines in bodies) * 17 + 6 + 16 + 12
        for i, ((step, title, tag, _, module), lines) in enumerate(zip(row, bodies)):
            x = MARGIN + i * (cw + GAP)
            colour = t["tags"][tag]
            c.box(x, y, cw, h, fill=t["card"], outline=t["line"])
            c.draw.rounded_rectangle(
                [x * SCALE, y * SCALE, (x + 5) * SCALE, (y + h) * SCALE], 3 * SCALE, fill=colour)
            c.text(x + 18, y + 12, str(step), TITLE, colour)
            c.text(x + 18 + max(22, c.length(str(step), TITLE) + 8), y + 12, title, TITLE, t["ink"])
            c.chip(x + cw - 12, y + 12, tag.upper(), colour)
            before, after = picture("pass", step, THUMB)
            left = x + 5 + (cw - 5 - 2 * THUMB - 34) / 2
            c.paste(before, left, y + 42)
            c.arrow(left + THUMB + 7, y + 42 + THUMB / 2, left + THUMB + 27, y + 42 + THUMB / 2, t["muted"])
            c.paste(after, left + THUMB + 34, y + 42)
            top = y + 42 + THUMB + 12
            for k, line in enumerate(lines):
                c.text(x + 18, top + k * 17, line, SMALL, t["muted"])
            c.text(x + 18, top + len(lines) * 17 + 6, module, MONO, t["muted"])
        if len(row) < columns:
            # The free cell explains the colours.
            x = MARGIN + len(row) * (cw + GAP) + 18
            c.text(x, y + 12, "The colour shows what a pass is for", TITLE, t["ink"])
            right, line = x, 0
            for tag, colour in t["tags"].items():
                w = c.length(tag.upper(), LABEL) + 14
                if right + w > MARGIN + WIDTH - 2 * MARGIN:
                    right, line = x, line + 1
                c.chip(right + w, y + 40 + line * 26, tag.upper(), colour)
                right += w + 8
        y += h + GAP

    # Every read is verified the same way before it is reported.
    c.arrow(WIDTH / 2, y - 6, WIDTH / 2, y + 16, t["muted"])
    y += 22
    h = 44 + len(CHECKS) * 24 + 30
    c.box(MARGIN, y, WIDTH - 2 * MARGIN, h, fill=t["card"], outline=t["good"], width=2)
    c.paste(picture("result", 0, h - 28), WIDTH - MARGIN - 14 - (h - 28), y + 14)
    c.text(MARGIN + 16, y + 14, "Verified read", TITLE, t["good"])
    c.text(MARGIN + 16 + c.length("Verified read", TITLE) + 10, y + 16,
           "from step 1, or from the first pass that succeeds", SMALL, t["muted"])
    for k, check in enumerate(CHECKS):
        c.tick(MARGIN + 16, y + 46 + k * 24, t["good"])
        c.text(MARGIN + 34, y + 44 + k * 24, check, BODY, t["ink"])
    c.text(MARGIN + 16, y + 44 + len(CHECKS) * 24 + 4,
           "Result: the code's exact bytes and a clean PNG of the QR code, like the one on the right.", SMALL,
           t["muted"])
    # The shortcut from a direct read joins here.
    c.draw.line([direct * SCALE, shortcut * SCALE, (MARGIN + 6) * SCALE, shortcut * SCALE],
                fill=t["good"], width=2 * SCALE)
    c.draw.line([(MARGIN - 12) * SCALE, shortcut * SCALE, (MARGIN + 6) * SCALE, shortcut * SCALE],
                fill=t["good"], width=2 * SCALE)
    c.draw.line([(MARGIN - 12) * SCALE, shortcut * SCALE, (MARGIN - 12) * SCALE, (y + h / 2) * SCALE],
                fill=t["good"], width=2 * SCALE)
    c.arrow(MARGIN - 12, y + h / 2, MARGIN - 1, y + h / 2, t["good"])
    return y + h + MARGIN


_pictures = {}


def picture(kind, key, size):
    """Sketches are the same in both themes, so draw each one once."""
    if (kind, key, size) not in _pictures:
        pixels = size * SCALE
        if kind == "flow":
            made = sketches.FLOW[key](pixels)
        elif kind == "pass":
            made = sketches.PASSES[key](pixels)
        else:
            made = sketches.flow_result(pixels)
        _pictures[kind, key, size] = made
    return _pictures[kind, key, size]


def main():
    for name, theme in THEMES.items():
        height = layout(Canvas(4000, theme))
        canvas = Canvas(height, theme)
        layout(canvas)
        out = HERE / name
        canvas.image.save(out, optimize=True)
        print(f"{out.name}: {canvas.image.width} × {canvas.image.height}, {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
