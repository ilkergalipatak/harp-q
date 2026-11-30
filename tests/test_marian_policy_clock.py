import unittest

from harpq.marian_cache_clock import policy_schedule


class PolicyClockTests(unittest.TestCase):
    def test_both_policies_visit_each_direction_and_occupy_each_slot(self):
        self.assertEqual([policy_schedule(p) for p in range(4)],
                         [("wide", False), ("folded", False), ("folded", True), ("wide", True)])
        for bad in (-1, 4, True):
            with self.assertRaises(ValueError):
                policy_schedule(bad)
