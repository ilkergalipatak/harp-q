import unittest
from harpq.guard_clock import paired_clock


class GuardClockTests(unittest.TestCase):
    def test_each_pair_must_clear_five_percent(self):
        result=paired_clock([100,200,300,400],[95,190,285,380])
        self.assertTrue(result['all_clear_five_percent'])
        self.assertFalse(paired_clock([100]*4,[60,60,60,96])['all_clear_five_percent'])
        for bad in ([1], [2,0,2,2], [True]*4):
            with self.assertRaises(ValueError):paired_clock(bad,[1]*4)
