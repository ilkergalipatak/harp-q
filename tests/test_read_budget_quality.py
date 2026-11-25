import unittest
import numpy as np
from harpq.read_budget_quality import fresh_starts, paired_gate


class ReadBudgetQualityTests(unittest.TestCase):
    def test_new_disjoint_positions_and_refuse_old_overlap(self):
        prior=[i*(292994-129)//7 for i in range(8)]
        starts=fresh_starts(292994,prior)
        self.assertEqual((len(starts),len(set(starts))),(32,32))
        self.assertTrue(all(s+65<=t or t+129<=s for s in starts for t in prior))
        with self.assertRaises(ValueError):fresh_starts(292994,[starts[0]-128,*prior[1:]])

    def test_paired_windows_not_pooled_token_bootstrap(self):
        a=np.full((32,64),3.0); b=a.copy();b[:24,8:]-=.25
        g=paired_gate(a,b)
        self.assertTrue(g['pass']);self.assertEqual(g['wins'],24)
        self.assertEqual(g['first8_delta'],0)
        self.assertAlmostEqual(g['mean_delta'],g['last56_delta']*56/64)
        self.assertEqual(g,paired_gate(a,b))
        b[23]=a[23];self.assertFalse(paired_gate(a,b)['pass'])
        b[0,0]=np.nan
        with self.assertRaises(ValueError):paired_gate(a,b)

    def test_teacher_forcing_reads_truth_without_skips_or_repetition(self):
        from harpq.read_budget_quality import teacher_span
        tokens=list(range(19))
        self.assertEqual([tokens[teacher_span(i)] for i in range(5)],
                         [list(range(8)),list(range(8,16)),[16],[17],[18]])
        for bad in (-1,5,True):
            with self.assertRaises(ValueError):teacher_span(bad)
