import unittest

import numpy as np

from harpq.mixtral_route_terms import route_grid, route_oracle


class RouteTerms(unittest.TestCase):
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
