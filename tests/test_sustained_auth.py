import unittest
from harpq import repaired_envelope as study


class SustainedAuthTests(unittest.TestCase):
    def test_first_output_and_finish_can_have_different_winners(self):
        from harpq.demand_witness import response32_contrast
        def row(ttft,tail):return dict(tokens=[7,8,2],launch_to_token_ns=ttft,decode_ns=tail)
        r=response32_contrast(dict(fast=row(12,[2,2]),serial=row(10,[5,5]),helper=row(9,[4,4])))
        self.assertEqual(r['first_fast_ahead_of_helper'],3)
        self.assertEqual(r['earliest_by_token'],[['helper'],['helper'],['fast']])
        self.assertAlmostEqual(r['helper_decode_reduction_pct'],20)
        self.assertEqual(r['completion_ns'],dict(fast=16,serial=20,helper=17))

    def test_one_eos_keeps_ties_and_has_no_warm_latency(self):
        from harpq.demand_witness import response32_contrast
        row=dict(tokens=[2],launch_to_token_ns=8,decode_ns=[])
        r=response32_contrast(dict(fast=row,serial=row,helper=row))
        self.assertEqual(r['earliest_by_token'],[['fast','serial','helper']])
        self.assertIsNone(r['helper_decode_reduction_pct'])
        self.assertIsNone(r['first_fast_ahead_of_helper'])
        with self.assertRaises(ValueError):response32_contrast(dict(fast=row,serial=row,helper=dict(row,tokens=[7])))

    def test_two_registered_prompts_get_all_three_lanes_in_reversed_order(self):
        expected=[(r,lane,rep) for r in (7,31) for lane,rep in
                  [('fast','A'),('serial','A'),('helper','A'),('helper','B'),('serial','B'),('fast','B')]]
        self.assertEqual(list(study.auth32_cases()),expected)
        self.assertEqual(len({study.auth32_name(*c) for c in expected}),12)
        with self.assertRaises(ValueError):study.auth32_name(0,'helper','A')
