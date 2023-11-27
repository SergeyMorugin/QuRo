# QuRo

A Python library that reads a single QR code on a receipt or a dark label through fading, streaks, cropped edges or blur. It accepts HEIC, JPEG and PNG photos, or a grayscale image already in memory. Nothing is sent anywhere, and links found in a code are never opened.

To try it without installing anything, upload a receipt photo at [quro.gram-ai.org](https://quro.gram-ai.org/).

## Watching it read

Each animation follows one photo from `tests/images` through the stages the scanner records on its way to a verified read: the photo, the levelled light, the outline it picked, the grid bent to the paper, the rebuilt markers and recovered modules, and the clean copy that was read back.

**A torn bottom edge, a crease, dead print lines and glare.** The grid continues from the intact paper along the paper feed, and the cells past the tear are marked as missing and rebuilt from parity.

![Photo 097 read step by step](docs/torn-and-creased.gif)

**White streaks run through the corner markers.** The row spacing locates the code across the gaps, each cell turns out to span five printer dots, and the 19 columns without ink are rebuilt from parity.

![Photo 083 read step by step](docs/streaks-over-markers.gif)

**A worn print head.** Some dot columns print weakly, others not at all. The alignment marks show which cells share a printer column, and the parts of each column that still print strongly carry more weight.

![Photo 033 read step by step](docs/worn-printer.gif)

**A fold under a lamp.** Glare washes out one corner marker. Pale areas are checked against neighbouring cells and the QR parity.

![Photo 018 read step by step](docs/fold-and-glare.gif)

**An out-of-focus close-up of curled paper.** Small patches show how the grid spacing changes across the photo, and the known QR patterns anchor the curved grid.

![Photo 072 read step by step](docs/blurred-closeup.gif)

To draw them again after changing the scanner:

```sh
.venv/bin/python docs/make_gifs.py
```

## Installing

Python 3.11. zxing-cpp has no wheels for Python 3.12 yet, so on 3.12 pip builds it from source, which needs CMake and a C++ compiler.

```sh
pip install git+https://github.com/SergeyMorugin/QuRo.git
```

In `requirements.txt`:

```
quro @ git+https://github.com/SergeyMorugin/QuRo.git
```

To work on the library itself, clone it and install it in editable mode:

```sh
git clone https://github.com/SergeyMorugin/QuRo.git
cd QuRo
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
```

## Usage

```python
import quro

result = quro.read("receipt.heic")
print(result.text)        # the code's bytes as UTF-8 text
raw = result.data         # the exact bytes
png = result.png          # a clean copy of the code, already read back and checked
```

`read()` takes a path, the file's bytes, or a binary file object. Errors are subclasses of `ValueError`:

- `quro.ImageError`: not a JPEG, PNG or HEIF file, or the file cannot be decoded. Other formats are refused before any decoder runs, so EPS files never reach Ghostscript.
- `quro.ImageTooLarge` (an `ImageError`): more than `max_pixels`, checked in the file header before decoding.
- `quro.ReadError`: the image opened but no QR code could be read.

A missing file raises `FileNotFoundError` as usual.

By default `read()` refuses photos over 25 MP (`quro.MAX_PIXELS`) and shrinks photos over 12.5 MP (`quro.SCAN_PIXELS`) before scanning, which bounds memory use and leaves the usual 4032 × 3024 photo untouched. Pass `max_pixels=None` or `scan_pixels=None` to turn either off. A hostile image peaks at about 0.7 GB and a few seconds of CPU, so limit how many scans run at once when reading untrusted uploads.

For an image already in memory, such as one from OpenCV:

```python
import cv2
import quro

gray = cv2.imread("receipt.png", cv2.IMREAD_GRAYSCALE)
data = quro.scan(gray)                # the bytes only
data, png = quro.recover(gray)        # the bytes and the clean copy
```

`recover()` takes `load_color`, a function returning the RGB image, which it calls only when every grayscale pass has failed. `read()` passes it for you.

### Intermediate images

Pass a `quro.Steps` to record how the code was read: the levelled photo, the outline it picked, the straightened code, the grid, the ink in each module, the rebuilt markers and recovered modules, then a clean copy.

```python
steps = quro.Steps()
try:
    quro.read("receipt.heic", record=steps)
finally:
    for frame in steps.frames:
        print(frame["key"], frame["title"])
```

Each frame is a dict with `key`, `title`, `caption` and `image` (a WebP or PNG data URL). The last frame, `clean`, also has `photo`: the photo flattened onto the same module grid. Only the stages of the attempt that succeeded are kept. A failed read keeps the stages it reached. Without a record the scanner draws nothing.

## Command line

```sh
quro receipt.heic
python -m quro receipt.heic --out results
```

The `recovered/` folder (or the one given with `--out`) gets a `.txt` file with the raw bytes and a `.png` with a regenerated QR code. Running again overwrites files with the same name.

## How recovery works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/recovery-dark.png">
  <img alt="The scanner tries a direct read, prepares the photo, then runs recovery passes 3 to 21 in order until one of them verifies. Each pass is shown with a sketch of the damage it handles and what it does about it" src="docs/recovery.png">
</picture>

<details>
<summary>Each step in detail</summary>

1. ZXing tries the original photo first. A successful read skips the recovery steps. On dark photos the scanner next tries light print on a dark background. On bright photos it saves this attempt until the other grayscale passes have failed.

   For light print, the scanner looks for the corner squares on the photo with its contrast reversed and samples each grid they suggest. The known QR patterns set the brightness thresholds. On grids of 45 × 45 and larger, the scanner can fit a quadratic surface to the marker shifts to follow a bent label. It also tries a flat grid. At least two different sampling windows on one alignment must decode to the same bytes.
2. The scanner estimates the paper brightness, compensates for shadows and looks for QR outlines using several sizes of morphological closing. It ranks candidate squares by how evenly the printed detail is distributed.
3. A strong peak in the FFT of row or column edges gives the first estimate of grid spacing for streaked print. This path compensates for bent paper and can measure from the opposite corner. If streaks hid an outer column on a flat receipt, the intact side predicts the width. The scanner scores 41 horizontal offsets against the QR markers and decodes the four best fits. It also handles streaks running the other way.
4. For patchy fading, the scanner measures local edge spacing on both axes and scores all 40 standard QR sizes. It tries up to two sizes per outline and eight combinations overall, then returns to the remaining streak candidates, up to four in total. The faded pass tests several local contrast settings and three sampling windows across streaks in both directions. A single read repeated after rotation triggers an extra, wider window. Two reads must agree at the same alignment. Conflicting reads on the same grid invalidate the result.
5. ZXing tries to decode the matrix with its QR function patterns restored. When this fails, `erasures.py` can use Reed–Solomon parity to recover unknown bits. For missing stripes it marks whole rows or columns and reserves at least 24 check bits per block. For a mix of fading and streaks, the scanner ranks individual modules by confidence within each block and reserves 32 check bits. The solver preserves all other data bits and rejects inconsistent or ambiguous solutions. ZXing must also decode the repaired grid.
6. If the bottom or right edge of the upright QR is cut off, the scanner can project the grid from the two intact corner markers in any camera orientation. It tries nearby grid sizes and spacings, marks the missing rows or columns as unknown, then checks the surviving bits against each parity block. Two sampling windows must recover the same complete matrix. The output preserves that matrix, including the original padding bits.
7. For blurred close-ups that fill most of the frame, the scanner estimates the grid size along the more evenly spaced axis and tries several degrees of curvature along the other. It uses the known QR patterns to measure how ink from nearby cells affects each sample. Two different sampling layouts must recover the same complete matrix and pass the parity checks. This pass handles grids up to 65 × 65 to limit processing time.
8. If all previous steps fail, `marker_grid.py` looks for corner patterns at multiple scales, even when the outer border merges with the background. The alternating timing lines rank possible sizes and perspective corrections. Internal alignment patterns refine the fit and can locate a missing corner on grids of 45 × 45 and larger. Two sampling windows must decode to the same bytes. The scanner can also retry the faded and streaked readers on one high-contrast grid.
9. For irregular tears, `torn_edge.py` looks for the loss of alternating dark and light cells near the edge. It tracks changes in the depth of the tear along the print, even against a dark table. Two sampling windows must reconstruct the same complete matrix using parity.
10. For dense codes from a head with dead dots, `dead_lines.py` reads each cell at its darkest point across the streaks, so a line one dot wide no longer hides the rest of the cell. The grid keeps the plain projection across the streaks, where the white lines mislead the edge phase. Print lines with almost no ink and dark rows past a tear are erased. Each parity block solves its erasures and searches all visible bits for up to two remaining errors, with 32 check bits to spare. Blocks solved first set the dark and light levels along each print line for the blocks still open. Two sampling layouts must reconstruct the same complete matrix.
11. For dense codes smeared by motion or a soft lens, `smeared_grid.py` locates the finders and every alignment pattern and fits a quadratic or cubic map from cells to the photo, so the grid follows bent paper instead of one perspective through the corners. Each cell is then read from the 5 × 5 or 7 × 7 cells around it: a ridge regression on the photo's own fixed patterns learns how the blur mixes neighbouring cells and undoes it. This pass needs version 7 (45 × 45) or larger. Two different fits must reconstruct the same parity-checked matrix.
12. For folded paper, `local_grid.py` measures how far the internal alignment patterns moved. It fits a smooth surface to the displacements and samples the cells in the corrected image. If streaks make the grid spacing unreliable, the scanner also measures ink directly across the predicted centres. This pass tries one well-supported grid of 45 to 129 modules per side.
13. For a blurred close-up with changing pitch along both axes, `blur_grid.py` tries up to two plausible sizes from step 7, including dense grids above 65 × 65. Overlapping patches give the local directions and spacing of edges. A cubic fit straightens the grid, then the fixed QR patterns determine its position and orientation. Two of four sampling windows must agree.
14. On unevenly faded paper, `faint_ink.py` revisits up to two outlines using the alignments from step 4. A white sample can be a washed-out black cell. The reader estimates reliability from surviving ink both in the cell and around it.
15. For a worn printer, `print_profile.py` samples ten positions across each cell and compares them down the entire column. It gives the most weight to positions where the printer still produces strong contrast. It tries a flat fit, a curved fit and a fresh marker search on a straightened outline. The final measurements use the original photo.
16. A damaged timing stripe can hide the correct grid size. The scanner checks up to five nearby QR sizes against the internal alignment patterns, keeps at most four supported projections and retries marker, tear, fold and stripe recovery on new grids.
17. If the grayscale passes fail, `read()` and the CLI decode the colour channels when available. `color_recovery.py` uses the brightest channel to reduce coloured pen marks. For local glare it can also select the channel with the most contrast in a 5 × 5 neighbourhood around each cell. This pass tests up to two grids and requires matching data from separate sampling windows.
18. For washed-out receipt links, `faded_url.py` revisits up to two marker grids. It measures surviving ink in the blue channel or the available grayscale image. When the readable bytes suggest ASCII, common URL characters help rank uncertain bits. After erasing the weakest bits in each block, the scanner searches for up to four more errors among 112 candidates, then up to six among 64 candidates if needed. Two distinct sampling windows on one grid must recover the same complete matrix. All parity checks must pass and ZXing must read an HTTP or HTTPS URL. The scanner neither needs a known domain nor opens the link.
19. When white stripes hide the finder squares, `dot_grid.py` uses the row spacing from the outline search. It follows the surviving print lines across bands of rows, measures the spacing of printer dots and tries groupings of two to eight dots per QR cell. Only whole missing columns are erased. Each block must have a unique solution with at least 12 independent check bits left. Two different sampling windows must agree on the dot spacing and the entire recovered matrix. This pass works with binary payloads as well as links.
20. For dense codes on worn thermal print, `worn_print.py` relies on ink only going missing. A dead print-head dot is dead all the way down, so every row of one module column has the same ink profile across it. A window placed exactly on a column is therefore rank one, and a window across two columns is not. Tiles of rows find the shift that leaves the least energy outside rank one, the same is done along rows, and a local-linear blend gives a smooth grid that bends at folds. The first search spans a whole module and is unwrapped from the most certain tile outward, so the grid keeps its module count. Cells are read at photo resolution where their ink is darkest across the streaks, against thresholds close to the paper. Dark readings are trusted. Light readings in weak print lines and faint areas are erased first, and so is every reading where the grid is uncertain. Blocks solved first show how often each kind of reading is wrong nearby, and the open blocks erase the likeliest errors next. This pass needs version 7 (45 × 45) or larger. Two thresholds or grids must reconstruct the same complete matrix.
21. For a crease combined with dead print lines and glare, `mixed_recovery.py` retries the two best-supported marker grids. When the marker search yields no grid, a close-up outline and a single surviving finder can give the initial position. Internal marks still have to support that fit. It follows row boundaries along the paper feed and refines the column positions where edges of both polarities recur. Each column gets its own ink threshold. Faint patches lower confidence even in dark flecks. If transitions stop at a torn edge, the scanner marks the missing cells and estimates paper brightness locally. At a right-hand tear it can also extend the bend from the intact columns. Two distinct sampling windows on the same grid must recover identical matrices. The scanner rechecks all parity blocks and reads the result with ZXing.

</details>

The picture is drawn by `docs/make_diagram.py`, and the before-and-after sketches in it by `docs/sketches.py`.

Steps 14 and 15 can combine partial reads on the same alignment. Each Reed–Solomon block must be solvable unambiguously and match across at least two distinct window sizes. Different QR sizes, error levels and masks are kept separate. A disagreement between verified copies of a block stops the scan. The scanner checks the assembled matrix against all parity blocks again and requires ZXing to decode it.

`read()`, `recover()` and the CLI run these steps automatically. No saved receipt data or manual corner selection is required.

`recover()` reads the clean QR back and compare its bytes with the decode. This checks the output PNG. It does not verify that a receipt is genuine. The crop, torn-edge, dead-line, smeared-grid, worn-print, mixed-damage, single-axis blur and block recovery passes preserve the recovered matrix. Other paths can regenerate a copy with the receipt's version, error correction level and mask. When the bytes fit that version only in a more compact mode than byte mode, the copy is made at level M instead. Keep one complete QR in the frame with some surrounding paper when possible. Heavy blur, missing markers or a cut that exhausts even one parity block can prevent a read.

## Testing

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest -v
```

A single test:

```sh
.venv/bin/python -m unittest tests.test_receipt_qr.ReceiptTests.test_uneven_fading
```

The tests build their photos from generated codes, so no receipt is needed to run them.

## License

MIT, see [LICENSE](LICENSE). You may use, change and redistribute the code, including in commercial projects, as long as the copyright notice stays with it. The software comes as is, without any warranty, and the authors are not liable for any damage or claims arising from its use.
