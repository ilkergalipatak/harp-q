import itertools
import unittest

import numpy as np

from harpq.residual_tile_bound import optimum


class TileBound(unittest.TestCase):
    def test_matches_exhaustive_subsets_and_price_to_reach_target(self):
        e = np.array([[9., 1.], [4., 8.], [3., 2.]])
        for paired, unit in ((True, 8), (False, 4)):
            groups = e.sum(1) if paired else e.ravel()
            all_min = [min(groups.sum() - sum(groups[list(which)])
                           for which in itertools.combinations(range(len(groups)), k))
                       for k in range(len(groups) + 1)]
            got = optimum(e, target=11, cap=20, parent=4, role_bytes=4, paired=paired)
            self.assertEqual(sum(got["remaining"]), all_min[16//unit])
            self.assertEqual(got["min_payload"], 4+unit*next(k for k,v in enumerate(all_min) if v<=11))

    def test_ties_keep_wire_order_and_zero_or_excess_budget_is_safe(self):
        e = np.array([[2., 2.], [2., 2.]])
        got = optimum(e, 8, 5, 1, 4, False)
        self.assertEqual(got["remaining"], [2., 4.])
        self.assertEqual(got["min_count"], 0)
        self.assertEqual(optimum(e, 0, 99, 1, 4, True)["min_count"], 2)
        with self.assertRaises(ValueError):
            optimum(e, 0, 0, 1, 4, True)
