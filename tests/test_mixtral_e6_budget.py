import unittest
from harpq.mixtral_e6_budget import visits, donor, placement


class BudgetTests(unittest.TestCase):
    def test_grouped_prefill_and_decode_count_differ(self):
        self.assertEqual(visits([[1,2],[1,3],[1,3],[2,3]],2), [0,2,2,3,0,0,0,0])
        with self.assertRaises(ValueError): visits([[6,6]],1)

    def test_outcome_blind_tie_break_and_budget(self):
        self.assertEqual(donor([8,3,4,3,9,4,0,5]),1)
        normal=placement(1,False); swap=placement(1,True)
        self.assertEqual(sum(normal.values()),5120)
        self.assertEqual(sum(swap.values()),sum(normal.values()))
        self.assertEqual({k:swap[k]-v for k,v in normal.items() if swap[k]!=v},
                         {'att0':-56,'att1':-56,'e1':-176,'e6':288})
        with self.assertRaises(ValueError): placement(6,True)
