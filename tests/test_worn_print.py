"""Tests for dense codes on worn print: dead head lines, a fold and a faded corner."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import segno

from quro import steps, worn_print
from quro import receipt_qr as q

DOTS = 5  # print-head dots per module, as on dense receipt codes
PIXELS = 2  # photo pixels per dot


def worn(seed=7, dead=0.3, fold=0.08, fade=0.12):
    """A version 15 code from a worn head, folded and faded in one corner.

    About a third of the head's dots print nothing, often several side by
    side. Past a slanted crease the paper turns away from the lens and looks
    shorter, and the top right corner keeps only a ghost of its ink.
    Returns the photo, payload, matrix, outer corners and true module centres.
    """
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, 375, dtype=np.uint8))
    code = segno.make_qr(payload, version=15, error="L", mask=5, boost_error=False)
    matrix = np.array(code.matrix, bool)
    n, quiet = len(matrix), 4
    dots = np.kron(np.pad(matrix, quiet), np.ones((DOTS, DOTS), bool))
    gone = rng.random(dots.shape[1]) < dead
    gone |= np.roll(gone, 1) & (rng.random(dots.shape[1]) < 0.4)
    dots[:, gone] = False
    side = dots.shape[0]
    y, x = np.mgrid[:side, :side].astype(np.float32) / side
    ink = dots * (fade + (1 - fade) * np.clip((np.hypot(x - 1, y) - 0.3) / 0.12, 0, 1))
    paper = cv2.resize(225 - 155 * ink, None, fx=PIXELS, fy=PIXELS, interpolation=cv2.INTER_NEAREST)
    size = paper.shape[0]
    normal = np.float32([0.5, -0.866])
    crease = np.float32([0.5, 0.6]) * size

    def to_paper(px, py):
        # About a pixel past the crease, paper distance grows faster than photo distance.
        beyond = (px - crease[0]) * normal[0] + (py - crease[1]) * normal[1]
        stretch = 3 * np.logaddexp(0, beyond / 3) * fold / (1 - fold)
        return px + stretch * normal[0], py + stretch * normal[1]

    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    photo = cv2.remap(paper.astype(np.float32), *to_paper(xx, yy), cv2.INTER_LINEAR, borderValue=225)
    photo = cv2.GaussianBlur(photo, (0, 0), 0.8) + rng.normal(0, 3, photo.shape)

    def to_photo(px, py):
        qx, qy = px.copy(), py.copy()
        for _ in range(60):
            fx, fy = to_paper(qx, qy)
            qx, qy = qx - (fx - px), qy - (fy - py)
        return np.stack([qx, qy], -1).astype(np.float32)

    pitch = DOTS * PIXELS
    outline = np.float64([[0, 0], [n, 0], [n, n], [0, n]]) + quiet
    corners = to_photo(*(outline * pitch - 0.5).T)
    cy, cx = (np.mgrid[:n, :n].astype(np.float64) + quiet + 0.5) * pitch - 0.5
    return np.clip(photo, 0, 255).astype(np.uint8), payload, matrix, corners, to_photo(cx, cy)


class WornPrintTests(unittest.TestCase):
    def test_folded_worn_code_keeps_priority_over_mixed_recovery(self):
        photo, payload, matrix, _, _ = worn()
        record = steps.Steps()
        data, _ = q.recover(photo, record)
        self.assertEqual(data, payload)
        self.assertIn("Follow every module column", [frame["title"] for frame in record.frames])
        # The later mixed-damage pass can independently recover this print.
        with patch.object(worn_print, "scan_worn", return_value=None):
            fallback, copy = q.recover(photo)
        self.assertEqual(fallback, payload)
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(copy, np.uint8), 0), q.render(matrix))

    def test_grid_follows_the_fold(self):
        photo, _, matrix, corners, centres = worn()
        n = len(matrix)
        pitch = DOTS * PIXELS
        grid = worn_print.Grid(corners, n)
        fitted = grid.centres(*worn_print.start(photo, corners, n))
        refined = worn_print.refine(photo, corners, n)[2]
        before = np.hypot(*(fitted - centres).transpose(2, 0, 1)) / pitch
        after = np.hypot(*(refined - centres).transpose(2, 0, 1)) / pitch
        self.assertGreater(np.median(before), 0.1)
        self.assertLess(np.median(after), 0.03)
        self.assertLess(np.percentile(after, 99), 0.15)

    def test_unwrap_keeps_whole_modules(self):
        # A shift that grows past half a module, as the criterion sees it: modulo one module.
        ramp = np.add.outer(np.linspace(0, 0.9, 6), np.linspace(0, 1.2, 7))
        wrapped = (ramp + 0.5) % 1 - 0.5
        depth = np.ones_like(ramp)
        depth[0, 0] = 2  # unwrap from the corner where the shift is smallest
        np.testing.assert_allclose(worn_print.unwrap(wrapped, depth), ramp, atol=1e-9)

    def test_blend_follows_a_slope_up_to_the_borders(self):
        n = 61
        centres = np.arange(0, n - 8 + 1, 4) + 3.5
        plane = 0.2 + 0.01 * centres[:, None] - 0.004 * centres[None, :]
        weights = np.random.default_rng(1).uniform(0.2, 1, plane.shape)
        field = worn_print.blend(plane, weights, centres, centres, n, (8, 8))
        cells = np.arange(n)
        expected = 0.2 + 0.01 * cells[:, None] - 0.004 * cells[None, :]
        # A weighted average of the tiles lags behind the slope at the borders.
        near = np.exp(-2 * ((cells[:, None] - centres[None]) / 8) ** 2)
        average = (near @ (weights * plane) @ near.T) / (near @ weights @ near.T)
        self.assertGreater(np.abs(average - expected).max(), 0.03)
        # The small ridge on the slopes costs about a hundredth at the far corners.
        self.assertLess(np.abs(field - expected).max(), 0.015)

    def test_orientation_does_not_need_every_finder(self):
        code = segno.make_qr(b"worn finder" * 20, version=10, error="L", mask=3, boost_error=False)
        matrix = np.array(code.matrix, bool)
        faded = matrix.copy()
        faded[:9, -9:] = False  # the top right finder faded away
        for k in range(4):
            turn, layout = worn_print.orient(np.rot90(faded, -k))
            self.assertEqual(turn % 4, k % 4)
            self.assertEqual(layout[2:], (1, 3))

    def test_small_codes_are_left_to_other_passes(self):
        code = segno.make_qr(b"small", version=5, error="L", boost_error=False)
        photo = q.render(code.matrix, 8)
        side = len(code.matrix) * 8
        corners = np.float32([[0, 0], [side, 0], [side, side], [0, side]]) + 4 * 8 - 0.5
        self.assertIsNone(worn_print.scan_worn(photo, [(corners, len(code.matrix))]))

    def test_reads_must_agree_on_every_module(self):
        photo, payload, matrix, corners, _ = worn()
        n = len(matrix)
        zero = np.zeros((n, n), np.float32)
        first = q.MatrixRead(payload, matrix, matrix)
        other = q.MatrixRead(payload, matrix, ~matrix)
        reads = iter([(first, zero, zero, 0), (other, zero, zero, 0)])
        with patch.object(worn_print, "_reads", return_value=reads):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                worn_print.scan_worn(photo, [(corners, n)])


if __name__ == "__main__":
    unittest.main()
