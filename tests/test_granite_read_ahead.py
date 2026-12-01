import unittest
import numpy as np

class AheadStudy(unittest.TestCase):
    def test_replication_requires_a_passing_pilot_and_disjoint_scored_prompts(self):
        from harpq.granite_read_ahead import admit_repeat
        original=list(range(10));other=[0,1,*range(10,18)]
        self.assertIsNone(admit_repeat(True,original,other))
        for passed,panel in ((False,other),(True,other[:-1]),(True,[*other[:-1],2]),
                             (True,[*other[:-1],10]),(True,[1,0,*other[2:]])):
            with self.subTest(passed=passed,panel=panel), self.assertRaises(ValueError):
                admit_repeat(passed,original,panel)

    def test_exclude_layer_first_and_w6_hits_but_include_held_w8(self):
        from harpq.granite_read_ahead import expected_staged
        # Sorted execution order; W8 for experts 7 and 0.
        order=np.array([[[7,0,1,2,3,4,5,6]]])
        raw=np.zeros((1,1,8,2,8),dtype="i8")
        for e in range(8):
            d=4 if e in (0,7) else 3
            for p in (0,1):
                raw[0,0,e,p]=[0,e,p,d,d,4096 if e!=2 else 0,0,1 if e in (2,7) else 0]
        self.assertEqual(expected_staged(raw,order).tolist(),[6])
        raw[0,0,2,:,5]=4096
        with self.assertRaises(ValueError):expected_staged(raw,order)

    def test_gate_detects_period_reversal_even_if_pooled_latency_falls(self):
        from harpq.granite_read_ahead import compare
        a=np.full((8,16),100)
        self.assertTrue(compare([a,.9*a,.92*a,a],"tight")["passes"])
        self.assertFalse(compare([a,.7*a,1.1*a,a],"tight")["passes"])
        self.assertTrue(compare([.9*a,a,a,.93*a],"wide")["passes"])
