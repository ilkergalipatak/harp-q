import unittest
import numpy as np

from harpq.sensitivity_allocation import (
    DEFAULT_CAP,
    allocate_exact_two_price,
    allocate_protected,
    canonical_prices,
    compare_paired_documents,
    mask_summary,
)


class SensitivityAllocationTests(unittest.TestCase):
    def test_exact_two_price_matches_exhaustive_search_on_small_grid(self):
        rng = np.random.default_rng(20261207)
        scores = rng.uniform(0.0, 10.0, size=(4, 3))
        prices = np.where((np.arange(4) % 2)[:, None] == 0, 5, 7)
        prices = np.broadcast_to(prices, (4, 3)).copy()
        cap = 26

        got = allocate_exact_two_price(scores, prices, cap)
        got_val = float(scores[got].sum())
        got_cost = int(prices[got].sum())
        self.assertLessEqual(got_cost, cap)

        # Brute-force all 2^12 = 4096 masks
        best_val = -1.0
        for bits in range(1 << 12):
            m = np.array([(bits >> k) & 1 for k in range(12)], dtype=bool).reshape(4, 3)
            if int(prices[m].sum()) <= cap:
                best_val = max(best_val, float(scores[m].sum()))
        self.assertAlmostEqual(got_val, best_val, places=12)

    def test_protected_preserves_exact_quotas_and_budget(self):
        rng = np.random.default_rng(7)
        scores = rng.uniform(0.0, 5.0, size=(32, 14))
        mask = allocate_protected(scores, (84, 133))
        info = mask_summary(mask)
        self.assertEqual(info["even_count"], 84)
        self.assertEqual(info["odd_count"], 133)
        self.assertEqual(info["marginal_bytes"], DEFAULT_CAP)
        self.assertEqual(info["spare_bytes"], 0)

    def test_exact_two_price_can_trade_even_for_odd_within_strict_cap(self):
        scores = np.zeros((32, 14), dtype="f8")
        scores[0::2] = 0.1
        scores[1::2] = 10.0
        mask = allocate_exact_two_price(scores, canonical_prices(), DEFAULT_CAP)
        info = mask_summary(mask)
        # 208 * 1,101,824 = 229,179,392 <= 229,462,016
        self.assertEqual(info["even_count"], 0)
        self.assertEqual(info["odd_count"], 208)
        self.assertLessEqual(info["marginal_bytes"], DEFAULT_CAP)

    def test_rejects_nan_negative_and_overbudget(self):
        s = np.ones((4, 2))
        s[0, 0] = -1.0
        with self.assertRaises(ValueError):
            allocate_protected(s, (1, 1))
        with self.assertRaises(ValueError):
            allocate_exact_two_price(np.full((4, 2), np.nan))
        with self.assertRaises(ValueError):
            mask_summary(np.ones((32, 14), dtype=bool))

    def test_compare_paired_documents_requires_both_halves_and_negative_ci(self):
        base = np.full((32, 63), 2.5)
        # Half improves, half worsens -> zero mean, not confirmed
        split = base + np.repeat([-0.05, 0.05], 16)[:, None]
        res_split = compare_paired_documents(base, split)
        self.assertAlmostEqual(res_split["delta_nll"], 0.0)
        self.assertEqual(res_split["better_docs"], 16)
        self.assertFalse(res_split["confirmed"])
        # Uniform real improvement across both halves -> confirmed
        better = base - 0.02
        res_ok = compare_paired_documents(base, better)
        self.assertTrue(res_ok["confirmed"])
        self.assertEqual(res_ok["total_targets"], 2016)
        self.assertLess(res_ok["ci95"][1], 0.0)
        with self.assertRaises(ValueError):
            compare_paired_documents(base[:31], better[:31])


if __name__ == "__main__":
    unittest.main()
