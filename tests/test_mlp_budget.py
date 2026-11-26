import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mistral_mlp_budget import decide, route, stage_bill


class MlpBudgetTests(unittest.TestCase):
    def test_promote_only_after_base_segment_and_finance_from_gate(self):
        parts=('gate_proj','up_proj','down_proj','q_proj')
        for policy,expected in [('standard',[3,3,3,3]),('down',[2,3,4,3]),('up',[2,4,3,3])]:
            for part,late in zip(parts,expected,strict=True):
                self.assertEqual(route(policy,part),[(0,8,2),(8,64,late)])
        with self.assertRaises(ValueError):route('down','unknown')

    def test_stage_bill_preserves_logical_and_per_packet_padding(self):
        self.assertEqual(stage_bill([1,4097]),(2,4098,12288))
        for bad in ([],[0],[-1]):
            with self.assertRaises(ValueError):stage_bill(bad)

    def test_no_pass_for_only_suppressing_sentinel_at_cost_of_other_severe_events(self):
        old=np.ones((32,64)); better=old-.01
        self.assertTrue(decide(old,better,(10,5),(8,4))['advance'])
        self.assertFalse(decide(old,better,(10,5),(8,6))['advance'])
        self.assertFalse(decide(old,old+.03,(10,5),(8,4))['advance'])
        self.assertFalse(decide(old,better,(10,5),(10,4))['advance'])
        with self.assertRaises(ValueError):decide(old[:1],better[:1],(10,5),(8,4))
