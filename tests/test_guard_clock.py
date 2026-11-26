import unittest
from harpq.guard_clock import paired_clock


class GuardClockTests(unittest.TestCase):
    def test_authenticated_opening_primary_excludes_the_all_hot_control(self):
        from harpq.guard_clock import expert_open_clock
        eager=[[100,100,90] for _ in range(4)]
        demand=[[110,80,180] for _ in range(4)]
        result=expert_open_clock(eager,demand)
        self.assertEqual(result['opening_pair']['demand_ns'],[190]*4)
        self.assertTrue(result['opening_pair']['all_clear_five_percent'])
        self.assertFalse(result['hot']['all_clear_five_percent'])
        for bad in ([[1,2]]*4,[[0,2,3]]*4,[[True,2,3]]*4):
            with self.assertRaises(ValueError):expert_open_clock(bad,demand)

    def test_each_pair_must_clear_five_percent(self):
        result=paired_clock([100,200,300,400],[95,190,285,380])
        self.assertTrue(result['all_clear_five_percent'])
        self.assertFalse(paired_clock([100]*4,[60,60,60,96])['all_clear_five_percent'])
        for bad in ([1], [2,0,2,2], [True]*4):
            with self.assertRaises(ValueError):paired_clock(bad,[1]*4)
