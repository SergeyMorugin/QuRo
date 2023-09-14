"""Reed–Solomon parity checks for erased and low-confidence QR modules."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from segno import consts

from .structure import MASKS
from .structure import data_order as _module_order


def remainder_modules(n):
    """Coordinates of the zero fill after the last complete codeword, before masking."""
    rows, cols = _module_order((n - 17) // 4)
    start = len(rows) - len(rows) % 8
    return rows[start:], cols[start:]


def _blocks(version, error):
    """Undo interleaving of unequal data groups followed by equal parity groups."""
    groups = consts.ECC[version][error]
    sizes = [g.num_data for g in groups for _ in range(g.num_blocks)]
    parity = groups[0].num_total - groups[0].num_data
    blocks = [[] for _ in sizes]
    offset = 0
    for lengths in (sizes, [parity] * len(sizes)):
        for column in range(max(lengths)):
            for block, length in zip(blocks, lengths):
                if column < length:
                    block.append(offset)
                    offset += 1
    return blocks, parity


@lru_cache(maxsize=16)
def _checks(size, parity):
    """Pack each bit's contribution to all Reed–Solomon syndromes into an int."""
    # QR checks the polynomial at alpha**i for i in [0, parity). In GF(256),
    # alpha = 2, so each byte's eight bits add exponents 7 down to 0.
    positions = np.arange(8 * size - 1, -1, -1)[:, None]
    exponents = (positions // 8) * np.arange(parity) + positions % 8
    checks = np.asarray(consts.GALIOS_EXP, dtype=np.uint8)[exponents % 255]
    return tuple(int.from_bytes(row) for row in checks)


def _solve(bits, missing, parity, reserve=24):
    """Solve for flips of missing bits by binary elimination, rejecting any ambiguity."""
    unknown = np.flatnonzero(missing)
    # Leave independent checks for bad samples instead of fitting every input.
    if len(unknown) > 8 * parity - reserve:
        return False
    checks = _checks(len(bits) // 8, parity)
    syndrome = 0
    for i in np.flatnonzero(bits):
        syndrome ^= checks[i]
    basis = {}
    for j, i in enumerate(unknown):
        value, flips = checks[i], 1 << j
        while value:
            pivot = value.bit_length()
            if pivot not in basis:
                basis[pivot] = value, flips
                break
            vector, combination = basis[pivot]
            value ^= vector
            flips ^= combination
        else:
            return False  # Dependent columns allow multiple valid solutions.
    solution = 0
    while syndrome:
        pivot = syndrome.bit_length()
        if pivot not in basis:
            return False  # A visible bit conflicts with the checks.
        vector, combination = basis[pivot]
        syndrome ^= vector
        solution ^= combination
    for j, i in enumerate(unknown):
        bits[i] ^= (solution >> j) & 1
    return True


def uncertain_modules(confidence, error):
    """Choose the least reliable data modules within each block's parity budget."""
    version = (len(confidence) - 17) // 4
    rows, cols = _module_order(version)
    blocks, parity = _blocks(version, error)
    # Multiple sampling windows are tried. Retain 32 independent check bits
    # in every block even if one region of the photo is completely washed out.
    budget = 8 * parity - 32
    missing = np.zeros_like(confidence, dtype=bool)
    for block in blocks:
        indices = (8 * np.asarray(block)[:, None] + np.arange(8)).ravel()
        scores = confidence[rows[indices], cols[indices]]
        unknown = indices[np.argsort(scores, kind="stable")[:budget]]
        missing[rows[unknown], cols[unknown]] = True
    return missing


def repair(bits, missing, error, mask, *, reserve=24):
    """Solve only erased bits, keeping at least reserve check bits per block."""
    n = len(bits)
    if (not 21 <= n <= 177 or n % 4 != 1 or bits.shape != (n, n)
            or missing.shape != bits.shape or error not in range(4) or mask not in range(8)):
        return None
    version = (n - 17) // 4
    rows, cols = _module_order(version)
    pattern = MASKS[mask]
    flips = pattern(rows, cols)
    stream = bits[rows, cols] ^ flips
    erased = missing[rows, cols]
    blocks, parity = _blocks(version, error)
    length = sum(map(len, blocks)) * 8
    words = stream[:length].reshape(-1, 8)
    unknown = erased[:length].reshape(-1, 8)
    for block in blocks:
        values = words[block]
        if not _solve(values.ravel(), unknown[block].ravel(), parity, reserve):
            return None
        words[block] = values
    # Remainder bits outside the parity blocks are zero before masking.
    stream[length:][erased[length:]] = 0
    result = bits.copy()
    result[rows, cols] = stream ^ flips
    return result


def _residual(value, basis):
    """Split a syndrome into unsatisfied checks and flips of the erased bits."""
    remaining = flips = 0
    while value:
        pivot = value.bit_length()
        if pivot in basis:
            column, changes = basis[pivot]
            value ^= column
            flips ^= changes
        else:
            bit = 1 << (pivot - 1)
            remaining |= bit
            value ^= bit
    return remaining, flips


def _extra_flips(target, moves, depth):
    """Join two small sets by syndrome. Zero means no match, None means ambiguity."""
    seen = {0: 0}
    solution = 0
    for size in range(1, depth + 1):
        for group in combinations(moves, size):
            value = flips = 0
            for column, changes in group:
                value ^= column
                flips ^= changes
            needed = target ^ value
            if needed in seen:
                other = seen[needed]
                if other is None:
                    return None
                candidate = flips ^ other
                if solution and solution != candidate:
                    return None
                solution = candidate
            # A later group that needs this syndrome could use either set.
            seen[value] = None if value in seen else flips
    return solution


def _ranked_block(scores, parity):
    """Erase the weakest bits, then search a bounded set of nearby errors."""
    bits = (scores > 0).astype(np.uint8)
    checks = _checks(len(bits) // 8, parity)
    syndrome = 0
    for i in np.flatnonzero(bits):
        syndrome ^= checks[i]
    order = np.argsort(abs(scores), kind="stable")
    # Reserve check bits for the search. Pairs find up to four extra errors.
    # Triples cover six over a smaller set of candidates with more checks.
    for reserve, count, depth in ((32, 112, 2), (36, 64, 3)):
        lost = 8 * parity - reserve
        if lost <= 0 or scores[order[lost]] == 0:
            return None
        basis = {}
        for j, i in enumerate(order[:lost]):
            column, changes = _residual(checks[i], basis)
            if not column:
                return None
            basis[column.bit_length()] = column, changes ^ (1 << j)
        target, flips = _residual(syndrome, basis)
        if target:
            moves = []
            for j, i in enumerate(order[lost:lost + count], lost):
                column, changes = _residual(checks[i], basis)
                moves.append((column, changes ^ (1 << j)))
            extra = _extra_flips(target, moves, depth)
            if extra is None:
                return None
            if not extra:
                continue
            flips ^= extra
        while flips:
            j = flips.bit_length() - 1
            bits[order[j]] ^= 1
            flips ^= 1 << j
        return bits
    return None


def repair_ranked(matrix, scores, error, mask, adjust_data):
    """Unmask signed ink scores and apply a content prior to data words only."""
    version = (len(matrix) - 17) // 4
    rows, cols = _module_order(version)
    blocks, parity = _blocks(version, error)
    flips = MASKS[mask](rows, cols)
    length = sum(map(len, blocks)) * 8
    raw = scores[rows, cols] * np.where(flips, -1, 1)
    words = np.clip(raw[:length], -20, 20).reshape(-1, 8)
    data_order = np.concatenate([block[:-parity] for block in blocks])
    data = words[data_order]
    if not adjust_data(data.ravel(), version):
        return None
    words[data_order] = data
    stream = np.zeros(len(rows), np.uint8)
    corrected = stream[:length].reshape(-1, 8)
    for block in blocks:
        bits = _ranked_block(words[block].ravel(), parity)
        if bits is None:
            return None
        corrected[block] = bits.reshape(-1, 8)
    # The prior must never overrule strong evidence in the actual photograph.
    if np.any((abs(raw[:length]) >= 12) & ((raw[:length] > 0) != stream[:length])):
        return None
    result = matrix.copy()
    result[rows, cols] = stream ^ flips
    return repair(result, np.zeros_like(result, bool), error, mask)


class BlockRecovery:
    """Accumulate verified blocks from different windows on one aligned QR.

    A failed block contributes nothing. Only complete, unambiguous solutions
    are retained, and every block must agree across two distinct windows.
    """

    def __init__(self):
        self._formats = {}

    def observe(self, matrix, missing, error, mask, window):
        n = len(matrix)
        version = (n - 17) // 4
        rows, cols = _module_order(version)
        blocks, parity = _blocks(version, error)
        flips = MASKS[mask](rows, cols)
        bits = matrix[rows, cols] ^ flips
        unknown = missing[rows, cols]
        key = n, error, mask
        if key not in self._formats:
            self._formats[key] = [None] * len(blocks)
        accepted = self._formats[key]
        length = sum(map(len, blocks)) * 8
        words = bits[:length].reshape(-1, 8)
        erasures = unknown[:length].reshape(-1, 8)
        for index, block in enumerate(blocks):
            values = words[block]
            lost = erasures[block]
            # Keep the same 32 independent check bits as uncertain_modules.
            if lost.sum() > 8 * parity - 32 or not _solve(values.ravel(), lost.ravel(), parity):
                continue
            previous = accepted[index]
            if previous is None:
                accepted[index] = values, {window}
            elif np.array_equal(previous[0], values):
                previous[1].add(window)
            else:
                raise ValueError("Conflicting QR blocks. Try a clearer photo of a single code.")

        if any(entry is None or len(entry[1]) < 2 for entry in accepted):
            return None
        for block, (values, _) in zip(blocks, accepted):
            words[block] = values
        bits[length:] = 0  # Unmasked remainder bits are defined by the QR layout.
        result = matrix.copy()
        result[rows, cols] = bits ^ flips
        # Check the assembled stream once more without erasing any data.
        return repair(result, np.zeros_like(missing), error, mask)
