"""Animate how the scanner reads a damaged receipt, stage by stage.

    python docs/make_gifs.py

Writes one GIF per photo in PHOTOS next to this script. The frames are the
stages the scanner records with quro.Steps on the way to a verified read,
and each one fades into the next.
"""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import quro

HERE = Path(__file__).parent
IMAGES = HERE.parent / "tests" / "images"

# Photo, GIF name, what is wrong with the receipt.
PHOTOS = [
    ("097-mixed-IMG_3858.jpg", "torn-and-creased.gif",
     "Torn bottom edge, a crease, dead print lines and glare"),
    ("083-streaks-IMG_3840.jpg", "streaks-over-markers.gif",
     "White streaks from dead printer dots run through the corner markers"),
    ("033-streaks-IMG_3851.jpg", "worn-printer.gif",
     "A worn print head: some dot columns print weakly, others not at all"),
    ("018-folded-photo.heic", "fold-and-glare.gif",
     "A folded receipt under a lamp: one corner marker is washed out"),
    ("072-blurred.jpg", "blurred-closeup.gif",
     "An out-of-focus close-up of curled paper"),
]

WIDTH, HEIGHT = 560, 660
BOX = 520
INK, PAPER, MUTED, GREEN = (36, 33, 35), (251, 251, 249), (150, 148, 146), (31, 128, 72)
PHOTO, STAGE, CLEAN, FLAT = 2200, 1800, 2600, 2000  # frame durations in milliseconds
FADE, FADE_STEPS = 50, 6  # each fade: this many in-between frames of this many milliseconds


def font(size, bold=False):
    names = ["Helvetica.ttc", "Arial Bold.ttf" if bold else "Arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    folders = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
               "/usr/share/fonts/truetype/dejavu"]
    for folder in folders:
        for name in names:
            path = Path(folder) / name
            if path.exists():
                return ImageFont.truetype(str(path), size, index=1 if bold and name.endswith(".ttc") else 0)
    return ImageFont.load_default(size)


TITLE, BODY, SMALL = font(19, True), font(15), font(13)


def decode(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def wrap(text, face, width, draw):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=face) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def frame(picture, heading, caption, counter, colour=MUTED):
    """One GIF frame: a heading, the picture, and a caption below it."""
    canvas = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 16), heading, font=TITLE, fill=INK)
    draw.text((WIDTH - 20 - draw.textlength(counter, font=SMALL), 21), counter, font=SMALL, fill=colour)
    image = picture.copy()
    image.thumbnail((BOX, BOX))
    x, y = 20 + (BOX - image.width) // 2, 52 + (BOX - image.height) // 2
    draw.rectangle((x - 1, y - 1, x + image.width, y + image.height), outline=(222, 220, 216))
    canvas.paste(image, (x, y))
    for i, line in enumerate(wrap(caption, BODY, BOX, draw)[:3]):
        draw.text((20, 52 + BOX + 14 + i * 20), line, font=BODY, fill=INK)
    return canvas


def animate(name, label, damage):
    path = IMAGES / name
    photo = Image.fromarray(quro.load_rgb(path, quro.MAX_PIXELS, quro.SCAN_PIXELS))
    record = quro.Steps()
    result = quro.read(path, record=record)

    stages = [f for f in record.frames if f["key"] != "clean"]
    clean = next(f for f in record.frames if f["key"] == "clean")
    total = len(stages) + 2
    frames, durations = [], []

    def show(picture, heading, caption, number, ms, colour=MUTED):
        frames.append(frame(picture, heading, caption, f"{number} / {total}", colour))
        durations.append(ms)

    show(photo, label, f"{damage}. ZXing cannot read the photo as it is.", 1, PHOTO)
    for number, stage in enumerate(stages, 2):
        show(decode(stage["image"]), f"{label}: {stage['title']}", stage["caption"], number, STAGE)
    caption = (f"Read {len(result.data)} bytes. The clean copy is read back by ZXing "
               "and matches every parity block before the scanner reports it.")
    show(decode(clean["image"]), f"{label}: {clean['title']}", caption, total, CLEAN, GREEN)
    if "photo" in clean:
        show(decode(clean["photo"]), f"{label}: the photo, straightened",
             "The photo flattened onto the same grid, for comparison with the clean copy.", total, FLAT, GREEN)
    return frames, durations


def blend(current, following, t):
    """The picture dissolves into the next one, while the text fades out and the next fades in."""
    blank = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    image = Image.blend(current, blank, 2 * t) if t < 0.5 else Image.blend(blank, following, 2 * t - 1)
    box = (19, 51, 21 + BOX, 53 + BOX)
    image.paste(Image.blend(current, following, t).crop(box), box[:2])
    return image


def crossfade(frames, durations):
    """Fade each frame into the next, and the last back into the first as the GIF loops."""
    faded, times = [], []
    for i, (current, ms) in enumerate(zip(frames, durations)):
        following = frames[(i + 1) % len(frames)]
        faded.append(current)
        times.append(ms)
        for step in range(1, FADE_STEPS + 1):
            t = step / (FADE_STEPS + 1)
            faded.append(blend(current, following, t * t * (3 - 2 * t)))  # ease in and out
            times.append(FADE)
    return faded, times


def save(frames, durations, out):
    # One palette for the whole GIF, so unchanged areas stay identical between frames.
    # The sample includes halfway blends, so the fades get their in-between shades.
    picks = np.linspace(0, len(frames) - 1, min(6, len(frames))).astype(int)
    halves = [blend(frames[k], frames[(k + 1) % len(frames)], 0.5) for k in picks]
    sample = Image.new("RGB", (WIDTH, HEIGHT * 2 * len(picks)))
    for i, image in enumerate([frames[k] for k in picks] + halves):
        sample.paste(image, (0, i * HEIGHT))
    palette = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames, durations = crossfade(frames, durations)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(out, save_all=True, append_images=indexed[1:], duration=durations, loop=0, optimize=True)
    return len(frames), sum(durations)


def main():
    for name, gif, damage in PHOTOS:
        label = f"Photo {name.split('-')[0]}"
        frames, durations = animate(name, label, damage)
        out = HERE / gif
        count, ms = save(frames, durations, out)
        print(f"{out.name}: {count} frames, {ms / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
