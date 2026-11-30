import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class WholeBaseBound(unittest.TestCase):
    def test_indivisible_complete_base_and_zero_cost_donors(self):
        from k_base_budget_bound import frontier, saving
        v=frontier([(4,9),(3,6),(3,6)])
        self.assertEqual(saving(v,2),0)
        self.assertEqual(saving(v,5),9)
        self.assertEqual(saving(v,6),12)
        self.assertEqual(saving(v,10),21)

    def test_minimum_bytes_for_mean_can_choose_different_recipients_each_step(self):
        from k_base_budget_bound import frontier, minimum
        v=[frontier([(4,30),(3,5)]),frontier([(4,8),(3,30)])]
        self.assertEqual(minimum(v,7,60),4)
        self.assertIsNone(minimum(v,7,75))
        self.assertEqual(minimum(v,7,0),0)
