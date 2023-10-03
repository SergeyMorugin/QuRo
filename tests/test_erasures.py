import unittest

import numpy as np
import segno
from segno import consts

from quro.erasures import BlockRecovery, _blocks, _module_order, repair, repair_ranked, uncertain_modules


class BlockRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.error = consts.ERROR_LEVEL_M
        self.mask = 2
        self.original = self.code("different windows lose different blocks")
        self.none = np.zeros_like(self.original, bool)

    def code(self, payload, mask=2):
        return np.array(segno.make_qr(payload, version=10, error="M", mask=mask, boost_error=False).matrix)

    def test_complementary_partial_reads_need_two_windows_per_block(self):
        blocks, _ = _blocks(10, self.error)
        rows, cols = _module_order(10)
        recovery = BlockRecovery()
        # No single sample can be repaired. Each window has a visible
        # error in a different block and a separate correctable erasure.
        for window in (0, 0, 1, 2):
            sample = self.original.copy()
            lost = self.none.copy()
            index = blocks[window][0] * 8
            sample[rows[index], cols[index]] ^= 1
            spot = blocks[-1][0] * 8 + window
            lost[rows[spot], cols[spot]] = True
            sample[lost] ^= 1
            self.assertIsNone(repair(sample, lost, self.error, self.mask))
            result = recovery.observe(sample, lost, self.error, self.mask, window)
            if window < 2:
                self.assertIsNone(result)
        np.testing.assert_array_equal(result, self.original)

    def test_repeating_window_and_other_mask_do_not_confirm_a_block(self):
        recovery = BlockRecovery()
        for _ in range(2):
            self.assertIsNone(recovery.observe(self.original, self.none, self.error, self.mask, 7))
        other = self.code("other mask", mask=4)
        self.assertIsNone(recovery.observe(other, self.none, self.error, 4, 9))
        result = recovery.observe(self.original, self.none, self.error, self.mask, 11)
        np.testing.assert_array_equal(result, self.original)

    def test_contradictory_valid_blocks_are_rejected(self):
        recovery = BlockRecovery()
        self.assertIsNone(recovery.observe(self.original, self.none, self.error, self.mask, 7))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            recovery.observe(self.code("another receipt"), self.none, self.error, self.mask, 9)

    def test_excessive_loss_is_never_accepted_by_repetition(self):
        recovery = BlockRecovery()
        for window in (7, 9, 11):
            self.assertIsNone(recovery.observe(self.original, ~self.none, self.error, self.mask, window))


class ErasureTests(unittest.TestCase):
    def test_ranked_repair_finds_six_errors_beyond_the_missing_cells(self):
        code = segno.make_qr(b"ranked repair trial data -%00", mode="byte", version=5,
                             error="L", mask=1, boost_error=False)
        original = np.array(code.matrix)
        types = np.array(list(code.matrix_iter(border=0, verbose=True)))
        data = np.isin(types, [consts.TYPE_DATA_DARK, consts.TYPE_DATA_LIGHT])
        positions = np.random.default_rng(9).permutation(np.argwhere(data))
        confidence = np.full(original.shape, 20.)
        confidence[tuple(positions.T)] = np.linspace(0.1, 22, len(positions))
        confidence[tuple(positions[:130].T)] = 0
        scores = confidence * (2.0 * original - 1)
        # Version 5-L has a single block. All six errors are outside the
        # erased region even with the larger of the two erasure budgets.
        scores[tuple(positions[183:189].T)] *= -1
        observed = (scores > 0).astype(np.uint8)
        error = consts.ERROR_LEVEL_L
        self.assertIsNone(repair(observed, confidence == 0, error, 1))
        restored = repair_ranked(observed, scores, error, 1, lambda data, version: True)
        np.testing.assert_array_equal(restored, original)

    def test_uncertainty_is_budgeted_per_block(self):
        # Version 23-M has both long and short blocks. Concentrate low
        # confidence in a patch, including the finder and format bits.
        code = segno.make_qr("PATCH", version=23, error="M", mask=5, boost_error=False)
        original = np.array(code.matrix)
        confidence = np.random.default_rng(31).random(original.shape)
        confidence[:40, :60] *= 0.01
        missing = uncertain_modules(confidence, consts.ERROR_LEVEL_M)
        self.assertEqual(missing.sum(), 18 * (28 * 8 - 32))
        types = np.array(list(code.matrix_iter(border=0, verbose=True)))
        self.assertTrue(np.isin(types[missing], [consts.TYPE_DATA_DARK, consts.TYPE_DATA_LIGHT]).all())
        damaged = original ^ missing
        repaired = repair(damaged, missing, consts.ERROR_LEVEL_M, 5)
        np.testing.assert_array_equal(repaired, original)

    def test_lost_rows_and_columns(self):
        for mask, version in enumerate((1, 2, 5, 7, 10, 16, 20, 40)):
            error = "LMQH"[mask % 4]
            code = segno.make_qr("TEST", version=version, error=error, mask=mask, boost_error=False)
            original = np.array(code.matrix)
            types = np.array(list(code.matrix_iter(border=0, verbose=True)))
            data = np.isin(types, [consts.TYPE_DATA_DARK, consts.TYPE_DATA_LIGHT])
            for horizontal in (False, True):
                with self.subTest(version=version, horizontal=horizontal):
                    missing = np.zeros_like(data)
                    missing[:, len(data) // 2] = True
                    if horizontal:
                        missing = missing.T
                    # Finder, timing, and alignment modules were restored upstream.
                    damaged = original.copy()
                    damaged[missing & data] = 0
                    before = damaged.copy()
                    result = repair(damaged, missing, consts.ERROR_MAPPING[error], mask)
                    np.testing.assert_array_equal(damaged, before)
                    np.testing.assert_array_equal(result, original)

    def test_rejects_conflicting_visible_bit(self):
        code = segno.make_qr("TEST", version=10, error="L", mask=1, boost_error=False)
        damaged = np.array(code.matrix)
        missing = np.zeros_like(damaged, dtype=bool)
        missing[-1, -1] = True
        damaged[-1, -2:] ^= 1
        self.assertIsNone(repair(damaged, missing, consts.ERROR_LEVEL_L, 1))

    def test_rejects_two_solutions_even_with_spare_checks(self):
        def matrix(text):
            code = segno.make_qr(text, version=2, error="L", mask=2, mode="byte", boost_error=False)
            return np.array(code.matrix)

        first = matrix("AA")
        missing = first != matrix("AB")
        self.assertLess(missing.sum(), 80 - 24)  # 10 parity bytes in version 2-L
        self.assertIsNone(repair(first, missing, consts.ERROR_LEVEL_L, 2))

    def test_rejects_excessive_loss(self):
        bits = np.array(segno.make_qr("TEST", version=1, error="L", mask=5, boost_error=False).matrix)
        missing = np.ones_like(bits, dtype=bool)
        self.assertIsNone(repair(bits, missing, consts.ERROR_LEVEL_L, 5))


if __name__ == "__main__":
    unittest.main()
