import unittest
from harpq.stage_source import opening_count,matched_decode


class StageSourceTests(unittest.TestCase):
    def test_warm_all_hit_base_does_not_open_a_stage_source(self):
        # Two matrices with 2 and 3 chunks; only the first has all its bases resident.
        inv=({'a':6,'b':9},{'a':1,'b':1},{'a':1})
        self.assertEqual([opening_count(inv,w,m) for w in (False,True) for m in ('packet','stage')],[15,6,12,5])

    def test_gate_uses_each_pairs_median_not_first_token_or_best_sample(self):
        self.assertTrue(matched_decode([500,100,99],[95,95,94])['passed'])
        self.assertFalse(matched_decode([100,101,100],[70,97,96])['passed'])
        for bad in ([1,1],[-1,1,1],[True,1,1]):
            with self.assertRaises(ValueError):matched_decode(bad,[1,1,1])
