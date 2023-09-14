"""Estimate a curved QR lattice from the spacing of edges in overlapping tiles."""

import cv2
import numpy as np

from . import marker_grid


def _basis(x, y, axis=None):
    """Cubic coordinates or their derivatives on a centred, unit-size image."""
    one, zero = np.ones_like(x), np.zeros_like(x)
    if axis == 0:
        terms = (one, zero, 2*x, y, zero, 3*x*x, 2*x*y, y*y, zero)
    elif axis == 1:
        terms = (zero, one, zero, x, 2*y, zero, x*x, 2*x*y, 3*y*y)
    else:
        terms = (x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3)
    return np.stack(terms, axis=-1)


def _spectrum(tiles, window, axis, fy, fx):
    """Keep only frequencies near the expected pitch. Bound FFT scratch space."""
    result = np.empty((len(tiles), len(fx)), np.float32)
    for start in range(0, len(tiles), 32):
        batch = slice(start, start + 32)
        edges = np.abs(np.gradient(tiles[batch], axis=axis))
        if axis == 1:
            edges = edges.transpose(0, 2, 1)
        edges = (edges - edges.mean(axis=(1, 2), keepdims=True)) * window
        result[batch] = np.abs(np.fft.rfft2(edges, s=(96, 96), axes=(-2, -1))[:, fy, fx])
    return result


def _fit(gray, n):
    # Six pixels per cell puts the expected grid at bin 16 of the 96-point FFT.
    # Search a band around it, allowing sloped lines and a changing pitch.
    side = 6 * n
    small = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA)
    ink = cv2.GaussianBlur(small.astype(np.float32), (5, 5), 0.7)
    ink -= cv2.GaussianBlur(ink, (0, 0), 2)
    radius = 24 if n <= 65 else 36
    centres = np.linspace(radius, side - radius, min(n // 2, 23)).astype(int)
    cx, cy = (v.ravel() for v in np.meshgrid(centres, centres))
    size = 2 * radius
    tiles = np.lib.stride_tricks.sliding_window_view(ink, (size, size))[cy - radius, cx - radius]
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    x, y = cx / side - 0.5, cy / side - 0.5
    design = np.vstack((_basis(x, y, 0), _basis(x, y, 1)))
    fy, fx = np.mgrid[-12:13, 11:25].reshape(2, -1)
    coefficients = []
    for axis in (2, 1):
        spectrum = _spectrum(tiles, window, axis, fy, fx)
        # The weighted centre of a peak gives sub-bin precision. Suppress
        # isolated text and glare by downweighting inconsistent slopes.
        peaks = spectrum.max(axis=1)
        power = spectrum.astype(np.float64) ** 7
        power /= np.maximum(1, power.sum(axis=1, keepdims=True))
        u, v = power @ fx * (side / 96), power @ fy * (side / 96)
        slopes = np.r_[u, v] if axis == 2 else np.r_[v, u]
        weight = np.tile(np.clip(peaks / max(np.median(peaks), 1), 0.01, 1), 2)
        fit = weight
        for _ in range(6):
            coef = np.linalg.lstsq(design * fit[:, None], slopes * fit, rcond=None)[0]
            residual = (design @ coef - slopes) / max(1, 0.03 * n)
            fit = weight / np.sqrt(1 + residual**2)
        coefficients.append(coef)
    return np.stack(coefficients, axis=1)


def _warp(gray, n, coef):
    # Invert the fitted map once per cell, then interpolate between centres.
    # Include a margin for the unknown translation of the code in the frame.
    extent = n + 2 * (n // 9 + 4)
    y, x = np.mgrid[:extent, :extent].astype(float) - (extent - 1) / 2
    target = np.stack((x, y), axis=-1)
    pos = target / n
    for _ in range(5):
        x, y = pos[..., 0], pos[..., 1]
        error = target - _basis(x, y) @ coef
        dx = _basis(x, y, 0) @ coef
        dy = _basis(x, y, 1) @ coef
        det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
        delta = np.stack((error[..., 0] * dy[..., 1] - error[..., 1] * dy[..., 0],
                          error[..., 1] * dx[..., 0] - error[..., 0] * dx[..., 1]), axis=-1)
        pos += np.clip(delta / np.maximum(1, det[..., None]), -0.15, 0.15)
        np.clip(pos, -0.6, 0.6, out=pos)
    xy = ((pos + 0.5) * gray.shape[::-1] - 0.5).astype(np.float32)
    scale = marker_grid.SCALE
    return cv2.remap(gray, cv2.resize(xy, None, fx=scale, fy=scale), None,
                     cv2.INTER_LINEAR, borderValue=255)


def measure(gray, pattern):
    """Resolve the unknown translation and quarter-turn using only fixed cells."""
    n = len(pattern)
    scale = marker_grid.SCALE
    square = _warp(gray, n, _fit(gray, n))
    ink = cv2.GaussianBlur(square, (5, 5), 0.9).astype(np.float32)
    ink -= cv2.GaussianBlur(ink, (0, 0), 2.6)
    template = np.where(pattern == 2, 0, 1 - 2 * pattern.astype(np.float32))
    size = len(square) // scale
    y, x = np.mgrid[:size, :size].astype(np.float32)
    for window in (9, 11):
        dx = marker_grid._phase(ink, window)
        dy = marker_grid._phase(ink.T, window).T
        points = (np.stack((x + dx, y + dy), axis=-1) + 0.5) * scale - 0.5
        values = cv2.remap(ink, points, None, cv2.INTER_LINEAR)
        scores = np.stack([cv2.matchTemplate(np.rot90(values, k), template, cv2.TM_CCORR) for k in range(4)])
        turn, row, col = np.unravel_index(scores.argmax(), scores.shape)
        if scores[turn, row, col] < 2 * np.count_nonzero(template):
            continue
        xy = np.rot90(points, turn)[row:row+n, col:col+n].copy()
        samples = [cv2.remap(cv2.blur(square, (w, w)), xy, None, cv2.INTER_LINEAR).astype(np.float32)
                   for w in (1, 3, 5, 7)]
        # Decoding needs upright samples. The replay extrapolates offsets
        # into the margins in image order, then turns the whole photo upright.
        yield samples, square, np.rot90(xy, -int(turn))
