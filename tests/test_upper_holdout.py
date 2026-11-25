import unittest

import numpy as np

from harpq.upper_holdout import upper_starts, upper_gate, score_input


class UpperHoldoutTests(unittest.TestCase):
    def test_only_conventional_controls_may_use_each_32_window_half(self):
        p=dict(ids='main',halves=['first','second'])
        self.assertEqual(score_input(p,'native',None),('ids.npy','main'))
        self.assertEqual(score_input(p,'q6_k',1),('half1.npy','second'))
        for mode,half in [('repaired',1),('original',None),('q4_k_m',-1),('q6_k',2),('other',0)]:
            with self.subTest(mode=mode,half=half),self.assertRaises(ValueError):
                score_input(p,mode,half)

    def test_excludes_both_generations_of_test_with_a_guard(self):
        old=[(475,540),(1476,1605)]
        prior=[2467,3468]
        starts=upper_starts(64000,old,prior)
        self.assertEqual(len(starts),64)
        for j,s in enumerate(starts):
            self.assertTrue(j*1000<=s and s+65<=(j+1)*1000)
            self.assertTrue(all(s+129<=a or b+64<=s for a,b in old+[(p,p+65) for p in prior]))
        self.assertEqual(starts[4],4468)
        with self.assertRaises(ValueError):upper_starts(64000,[(0,1000)],[])

    def test_uncertainty_uses_text_adjacent_pairs_not_independent_rows(self):
        a=np.full((64,64),3.);b=a.copy();b[::2]+=.2;b[1::2]-=.2
        r=upper_gate(a+1,a,a-1,b,a-1)
        np.testing.assert_allclose(r['w6']['ci95'],[0.,0.],atol=1e-14)
        self.assertTrue(r['pass'])
        self.assertFalse(upper_gate(a+1,a,a-1,b,a-.94)['pass'])
        with self.assertRaises(ValueError):upper_gate(a[:32],a,a-1,b,a-1)
