import itertools
import unittest
import numpy as np
from harpq.middle_budget import alloc


class MiddleBudget(unittest.TestCase):
    def test_exact_fixed_fit_frontier_matches_every_subset_with_two_prices(self):
        price=np.array([2,2,2,3,3]); val=np.array([2.,1.,4.,4.,3.])
        for cap in range(13):
            m=alloc(price,val,cap)
            best=max(sum(val[list(s)]) for n in range(6) for s in itertools.combinations(range(5),n)
                     if sum(price[list(s)])<=cap)
            self.assertLessEqual(price[m].sum(),cap)
            self.assertEqual(val[m].sum(),best)
