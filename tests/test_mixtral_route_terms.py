import unittest

import numpy as np

from harpq.mixtral_route_terms import route_grid, route_oracle


class RouteTerms(unittest.TestCase):
    def test_eight_cells_change_unweighted_vectors_and_weight_pair_independently(self):
        from harpq.mixtral_route_terms import expert62_cube
        # Orthogonal expert outputs make ID/rank swaps and double weighting visible.
        q = (np.array([4., 0]), np.array([0., 8]), np.array([.75, .25]))
        b = (np.array([8., 0]), np.array([0., 16]), np.array([.5, .5]))
        expected = {'000': [3, 2], '100': [6, 2], '010': [3, 4], '001': [2, 4],
                    '110': [6, 4], '101': [4, 4], '011': [2, 8], '111': [4, 8]}
        actual = expert62_cube(q, b)
        self.assertEqual(set(actual), set(expected))
        for key, values in expected.items():
            np.testing.assert_array_equal(actual[key], values)

    def test_block0_swaps_add_the_same_embedding_once(self):
        from harpq.mixtral_route_terms import block0_grid
        e = np.array([1, -2], dtype='f4')
        a, m = np.array([3, 4]), np.array([10, 20])
        b, n = np.array([30, 40]), np.array([100, 200])
        cells = block0_grid(e, (b, n), (a, m))
        for label, expected in dict(quantized=[14, 22], fix_attention=[41, 58],
                                    fix_experts=[104, 202], both=[131, 238]).items():
            np.testing.assert_array_equal(cells[label], expected)

    def test_block0_sums_in_decoder_order(self):
        from harpq.mixtral_route_terms import block0_grid
        embedding = np.array([2**26], dtype='f4')
        pair = (-embedding, np.ones_like(embedding))
        np.testing.assert_array_equal(block0_grid(embedding, pair, pair)['both'], [1.])

    def test_swaps_touch_only_one_summand(self):
        grid = route_grid(('bf input', 'bf attention'), ('q input', 'q attention'))
        self.assertEqual(grid, dict(quantized=('q input', 'q attention'),
                                    fix_block0=('bf input', 'q attention'),
                                    fix_attention=('q input', 'bf attention'),
                                    both=('bf input', 'bf attention')))

    def test_margin_is_3_minus_2_and_both_terms_share_one_rms(self):
        x, a = np.array([1., 3.]), np.array([2., -2.])
        scale = np.array([2., 3.])
        gate = np.zeros((8, 2))
        gate[2], gate[3] = [1., 0.], [0., 1.]
        logits, parts = route_oracle(x, a, scale, gate, .25)
        self.assertEqual(parts, (7., -10.))
        np.testing.assert_allclose(logits[[2, 3]], np.array([6., 3.]) / np.sqrt(5.25))
        with self.assertRaises(ValueError):
            route_oracle(x, a * np.nan, scale, gate, .25)
