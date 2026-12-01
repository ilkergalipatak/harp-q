import itertools
import unittest

import numpy as np

from harpq.mc1_history_shape import all_draws_upper, paired_summary, shape_terms, history_suffix


class HistoryShape(unittest.TestCase):
    def test_multiset_weights_reproduce_brute_force_linear_quantile(self):
        for blocks in [[-2, 3], [1, 1, 9], [-7, 0, 2, 15]]:
            brute = [np.mean(x) for x in itertools.product(blocks, repeat=len(blocks))]
            self.assertAlmostEqual(all_draws_upper(blocks), np.quantile(brute, .95, method='linear'))
        self.assertEqual(all_draws_upper([2.0]*8), 2.0)
        with self.assertRaises(ValueError):
            all_draws_upper([0, np.nan])

    def test_windows_in_order_and_never_pooled_over_tokens(self):
        x = np.zeros((32, 48)); x[:4] = 1
        result = paired_summary(x)
        self.assertEqual(result['block_means'], [1.0]+[0.0]*7)
        self.assertEqual(result['exact_upper_nll'], 3/8)
        for bad in (x.ravel(), x[:, :47], np.rollaxis(x, 1)):
            with self.assertRaises(ValueError):
                paired_summary(bad)

    def test_shape_identity_uses_q4_with_opposite_sign(self):
        h = np.full((32, 48), 2.5); q = h-.125
        offsets = np.arange(32) / 64
        native = (h-q) + offsets[:, None] - .25
        report = shape_terms(h, q, native, offsets, np.full(32, .25))
        self.assertEqual(report['q4_incremental_minus_dense'], .25)
        self.assertEqual(report['native_minus_q4'], native.mean())
        with self.assertRaises(ValueError):
            shape_terms(h, q, native, offsets[::-1], np.full(32, .25))

    def test_incomplete_history_or_shifted_comparator_cannot_be_a_suffix(self):
        r = dict(row=7, position_deltas=[6.0]*16+[.125]*48, spans={'decode': dict(
            targets=48, nll_h=3., nll_q=2.875, delta=.125,
            harp_vs_dense_mean=.5, q4_vs_dense_mean=.875)})
        h, q = np.full(48, 2.5), np.full(48, 2.)
        np.testing.assert_array_equal(history_suffix(r, 7, h, q)[0], np.full(48, .125))
        for row, index, other in [(r, 8, q), (r, 7, q+.25),
                                  ({**r, 'position_deltas': r['position_deltas'][:-1]}, 7, q)]:
            with self.assertRaises(ValueError):
                history_suffix(row, index, h, other)
