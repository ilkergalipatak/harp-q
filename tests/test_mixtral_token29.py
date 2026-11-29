import unittest

import numpy as np

from harpq.mixtral_token29 import combine, factorial


class FrozenExpertTest(unittest.TestCase):
    def test_changing_id_preserves_rank_weights_and_shared_expert(self):
        x = np.array([1., 2.], dtype=np.float32)
        experts = {0: x, 2: x * 2, 3: x * 3}
        np.testing.assert_array_equal(combine(x, experts, [3, 0], [.75, .25]) -
                                      combine(x, experts, [2, 0], [.75, .25]), .75 * x)
        for ids, weights in [([0, 0], [.5, .5]), ([3, 0], [.5, .7]), ([3, 0], [-.1, 1.1])]:
            with self.assertRaises(ValueError):
                combine(x, experts, ids, weights)

    def test_nonadditive_error_and_nonzero_upstream_remainder(self):
        ref = np.array([2., 0.])
        cells = {k: ref + [v, 0] for k, v in
                 zip(('baseline', 'ids', 'weights', 'both'), (20, 4, 6, 2))}
        out = factorial(ref, cells)
        self.assertEqual(out['rel_l2']['both'], 1)
        self.assertEqual(out['error_reduction'], {'ids': 8, 'weights': 7, 'both': 9})
        self.assertEqual(out['interaction'], 6)
        with self.assertRaises(ValueError):
            factorial(ref * 0, cells)
