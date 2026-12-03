import itertools
import unittest
from harpq.gate_frontier import best_flat,minimum_omissions


class GateFrontier(unittest.TestCase):
    def test_equal_tier_solver_matches_exhaustive_placement_including_ties(self):
        r=[(0,6,5),(1,6,5),(2,4,4),(3,4,4),(4,4,4)]
        for cap in range(26):
            used,gain,items=best_flat(r,cap)
            choices=(v for n in range(len(r)+1) for v in itertools.combinations(r,n)
                     if sum(x[1] for x in v)<=cap)
            self.assertEqual(gain,max(sum(x[2] for x in v) for v in choices))
            self.assertEqual(used,sum(r[i][1] for i in items))
    def test_five_percent_does_not_round_or_credit_nonexistent_omissions(self):
        self.assertEqual(minimum_omissions(1000,1001,[25,24]),(None,1))
        self.assertEqual(minimum_omissions(1000,1001,[25,25]),(2,0))
        self.assertEqual(minimum_omissions(949,1000,[1]),(0,0))
