import unittest
import numpy as np

from harpq.history_lookup import confirmation_cases


class ConfirmationTests(unittest.TestCase):
    def test_score_comparison_stops_at_first_different_history_not_before_decision(self):
        from harpq.confirmation import paired_scores
        def logits(tokens):
            x=np.zeros((15+len(tokens),32000),np.float32)
            for j,v in enumerate(tokens,15):x[j,v]=1
            return x
        a,b=[4,6,2],[4,8,9,2]
        s=paired_scores(a,b,logits(a),logits(b))
        self.assertFalse(s['equal']);self.assertEqual((s['first_difference'],s['comparable_positions']),(2,17))
        self.assertFalse(s['allclose']);self.assertEqual(s['max_abs'],1)
        x=logits(a);y=x.copy();y[0,12]=.01
        self.assertFalse(paired_scores(a,a,x,y)['equal'])
        self.assertTrue(paired_scores(a,a,x,x)['equal'])
        x[-1,2]=np.nan
        with self.assertRaises(ValueError):paired_scores(a,a,x,y)

    def test_gate_is_ratio_of_totals_and_counts_worst_pair_or_missing_observation(self):
        from harpq.confirmation import gate
        rows={str(r):dict(serial_ns=100,verify_ns=92,equal=True) for r in range(3,64,8)}
        self.assertTrue(gate(rows)['passed'])
        rows['3']=dict(serial_ns=1000,verify_ns=1000,equal=True)
        self.assertFalse(gate(rows)['aggregate_gate'])
        rows['3']=dict(serial_ns=1000,verify_ns=500,equal=True)
        rows['11']['verify_ns']=106
        self.assertFalse(gate(rows)['passed'])
        rows['11']['verify_ns']=105
        self.assertTrue(gate(rows)['passed'])
        rows['11']['equal']=False
        self.assertFalse(gate(rows)['passed'])
        rows['11']={'failure':'scope missing'}
        self.assertFalse(gate(rows)['passed']);self.assertIsNone(gate(rows)['aggregate_gate'])
        del rows['11']
        with self.assertRaises(ValueError):gate(rows)

    def test_all_eight_pairs_have_frozen_order_and_no_favourability_filter(self):
        rows=[3,11,19,27,35,43,51,59]
        self.assertEqual(confirmation_cases(),[(row,lane,'A') for i,row in enumerate(rows)
            for lane in (('verify','serial') if i%2 else ('serial','verify'))])
