"""The fixed parts of a QR symbol and the order of its data bits.

ISO/IEC 18004:2015, sections 6.3 and 7.7 to 7.10. Values follow Segno's matrix:
0 and 1 are light and dark function modules, 2 marks a data or error-correction
module. Error levels use Segno's numbers, which are the two format bits
(L = 1, M = 0, Q = 3, H = 2).
"""
from functools import lru_cache

import numpy as np
from segno import consts

DATA = 2

# Data mask conditions for row i and column j, Table 10.
MASKS = (
    lambda i, j: (i + j) % 2 == 0,
    lambda i, j: i % 2 == 0,
    lambda i, j: j % 3 == 0,
    lambda i, j: (i + j) % 3 == 0,
    lambda i, j: (i // 2 + j // 3) % 2 == 0,
    lambda i, j: (i * j) % 2 + (i * j) % 3 == 0,
    lambda i, j: ((i * j) % 2 + (i * j) % 3) % 2 == 0,
    lambda i, j: ((i + j) % 2 + (i * j) % 3) % 2 == 0,
)

_FINDER = np.array([
    [1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
], np.uint8)

_ALIGNMENT = np.ones((5, 5), np.uint8)
_ALIGNMENT[1:4, 1:4] = 0
_ALIGNMENT[2, 2] = 1


def _bch(value, generator, bits):
    """Append the remainder of value * x^bits divided by the generator polynomial."""
    remainder = value << bits
    for shift in range(remainder.bit_length() - generator.bit_length(), -1, -1):
        if remainder >> (shift + generator.bit_length() - 1) & 1:
            remainder ^= generator << shift
    return value << bits | remainder


def format_bits(error, mask):
    """The 15 format bits, most significant first in the returned integer."""
    return _bch(error << 3 | mask, 0b10100110111, 10) ^ 0b101010000010010


def version_bits(version):
    return _bch(version, 0b1111100100101, 12)


def _function_patterns(n):
    frame = np.full((n, n), DATA, np.uint8)
    # Finders with their light separators.
    for top, left in ((0, 0), (0, n - 8), (n - 8, 0)):
        frame[top:top + 8, left:left + 8] = 0
    frame[:7, :7] = frame[:7, -7:] = frame[-7:, :7] = _FINDER
    # Format areas stay light until the format bits are written.
    frame[8, :9] = frame[:9, 8] = 0
    frame[8, -8:] = frame[-8:, 8] = 0
    # Timing lines.
    frame[6, 8:n - 8] = frame[8:n - 8, 6] = np.arange(n - 16) % 2 == 0
    version = (n - 17) // 4
    if version >= 2:
        positions = consts.ALIGNMENT_POS[version - 2]
        corners = {(positions[0], positions[0]), (positions[0], positions[-1]), (positions[-1], positions[0])}
        for row in positions:
            for col in positions:
                if (row, col) not in corners:
                    frame[row - 2:row + 3, col - 2:col + 3] = _ALIGNMENT
    if version >= 7:
        bits = version_bits(version)
        block = np.array([bits >> i & 1 for i in range(18)], np.uint8).reshape(6, 3)
        frame[:6, n - 11:n - 8] = block
        frame[n - 11:n - 8, :6] = block.T
    return frame


@lru_cache(maxsize=16)
def _cached(n):
    frame = _function_patterns(n)
    frame.flags.writeable = False
    return frame


def function_patterns(n):
    """A new n × n matrix with every function pattern and the version bits drawn."""
    return _cached(n).copy()


def add_format_info(frame, error, mask):
    """Write the format bits and the dark module into frame."""
    n = len(frame)
    bits = format_bits(error, mask)
    low = [bits >> i & 1 for i in range(15)]
    # Bits 0 to 7 run down column 8 by the top-left finder and along row 8 at the right.
    for i, row in enumerate((0, 1, 2, 3, 4, 5, 7, 8)):
        frame[row, 8] = low[i]
        frame[8, n - 1 - i] = low[i]
    # Bits 8 to 14 run along row 8 by the top-left finder and up column 8 at the bottom.
    for i, col in enumerate((7, 5, 4, 3, 2, 1, 0)):
        frame[8, col] = low[8 + i]
        frame[n - 7 + i, 8] = low[8 + i]
    frame[n - 8, 8] = 1


@lru_cache(maxsize=8)
def data_order(version):
    """Rows and columns of the data modules in the order the bit stream fills them."""
    n = 17 + 4 * version
    free = _cached(n) == DATA
    rows, cols = [], []
    upwards = True
    right = n - 1
    while right > 0:
        if right == 6:
            right -= 1  # The vertical timing line takes a whole column.
        span = range(n - 1, -1, -1) if upwards else range(n)
        for row in span:
            for col in (right, right - 1):
                if free[row, col]:
                    rows.append(row)
                    cols.append(col)
        upwards = not upwards
        right -= 2
    return np.array(rows), np.array(cols)
