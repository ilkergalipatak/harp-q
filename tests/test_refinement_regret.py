import unittest
import numpy as np
from harpq.refinement_regret import down_depth,decision


class RefinementRegret(unittest.TestCase):
    def test_true_margins_can_be_negative_and_upgrade_must_have_parent(self):
        e=np.array([[12,10,10,3],[2,0,7,4],[1,0,0,0]],float)
        # W4 gains 10,10,3,-1. Within the selected pair, W6 gains 1,0.
        np.testing.assert_array_equal(down_depth(e,2,1),[2,1,0,0])
        np.testing.assert_array_equal(down_depth(np.ones((3,4)),2,1),[2,1,0,0])
        with self.assertRaises(ValueError):down_depth(e,1,2)
        with self.assertRaises(ValueError):down_depth(e*np.nan,2,1)

    def test_decision_needs_both_halves_confidence_and_size(self):
        for rel,upper,halves,want in [(-1,0,[-1,-1],False),(-.99,-1,[-1,-1],False),
                                      (-2,-1,[-4,.1],False),(-1,-.001,[-.4,-1.6],True)]:
            self.assertEqual(decision(dict(relative_ppl_pct=rel,upper95_nll=upper,half_ppl_pct=halves)),want)
