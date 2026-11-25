import unittest
import numpy as np
from harpq.suffix_gate import suffix_gate


class SuffixGateTests(unittest.TestCase):
    def test_both_noninferiority_bounds_and_both_precision_steps_required(self):
        f=lambda x:np.full((32,64),x)
        self.assertTrue(suffix_gate(f(4),f(3),f(2),f(3.04),f(2.04))['pass'])
        self.assertFalse(suffix_gate(f(4),f(3),f(2),f(3.06),f(2.01))['pass'])
        self.assertFalse(suffix_gate(f(2.5),f(3),f(2),f(3.01),f(2))['pass'])
        self.assertFalse(suffix_gate(f(4),f(2),f(3),f(2.03),f(2.9))['pass'])

    def test_window_uncertainty_can_fail_even_when_mean_passes(self):
        a=np.full((32,64),3.);b=a.copy();b[:16]-=.3;b[16:]+=.3
        r=suffix_gate(a+1,a,a-1,b,a-1)
        self.assertAlmostEqual(r['w6']['mean'],0.)
        self.assertGreater(r['w6']['ci95'][1],.05);self.assertFalse(r['pass'])
        with self.assertRaises(ValueError):suffix_gate(a[:31],a,a,b,a)
