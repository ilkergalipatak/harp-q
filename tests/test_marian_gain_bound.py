import unittest
import numpy as np
from harpq.marian_local_parent import gain_bound


class GainBound(unittest.TestCase):
    def test_two_band_near_tie_attains_supremum(self):
        low=[8.,12.]; high=[6.,4.]
        bound=gain_bound(low,high)
        self.assertEqual(bound['pair'],[0,1])
        self.assertAlmostEqual(bound['fraction'],(8.-2.)/(6.+12.))
        for x in np.linspace(0,1,25):
            initial=6.+12.*x; alt=8.+4.*x
            self.assertLessEqual((initial-alt)/initial,bound['fraction']+1e-15)
    def test_uniform_gains_have_no_headroom(self):
        self.assertEqual(gain_bound([7.,9.],[5.,7.])['fraction'],0.)
    def test_not_a_nonnegative_gain_problem(self):
        for low,high in [([4.,3.],[2.,4.]),([1.],[1.]),([2.,3.],[2.,0.]),([2.,np.nan],[1.,1.])]:
            with self.assertRaises(ValueError):gain_bound(low,high)
