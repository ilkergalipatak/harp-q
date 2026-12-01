import unittest
import numpy as np
from harpq.mc1_down_bands import masks, errors, replacement, verdict
from harpq.mc1_down_bands import development


class DownBands(unittest.TestCase):
    def test_development_uses_paired_windows_not_pooled_tokens(self):
        x=np.linspace(1.,3.,64)
        self.assertTrue(development(x,x)['advance'])
        self.assertFalse(development(x+.011,x)['advance'])
        # One failing window is correlated within its own 64-token history.
        y=x.copy();y[4]+=.48
        self.assertLess(development(y,x)['delta_nll'],np.log1p(.01))
        self.assertFalse(development(y,x)['advance'])
        with self.assertRaises(ValueError):development(x[1:],x[1:])

    def test_top_energy_and_independent_fixed_fit(self):
        a=np.array([[0,0,0,0,2,1,0,0],[0,0,0,0,0,0,0,0]],dtype='f4')
        b=np.array([[0,0,0,4,0,0,0,5]],dtype='f4')
        dyn,fixed=masks(a,b,width=2,keep=2)
        np.testing.assert_array_equal(dyn,[[1,0,1,0],[1,1,0,0]])
        np.testing.assert_array_equal(fixed,[[0,1,0,1]]*2)

    def test_missing_refinement_equals_endpoint_projection_difference(self):
        x=np.arange(1,9,dtype='f4')[None];delta=np.arange(-8,8,dtype='f4').reshape(2,8)
        keep=np.array([[0,1,0,1]],bool);all_on=np.ones_like(keep)
        actual=errors(x,delta,keep,all_on)
        partial=(x*np.repeat(keep,2,axis=1))@delta.T
        self.assertEqual(actual[0,1],np.square(x@delta.T-partial).sum())
        self.assertEqual(actual[0,2],0.)
        self.assertEqual(actual[0,0],np.square(x@delta.T).sum())

    def test_charge_catalog_and_selection_and_require_both_controls(self):
        self.assertEqual(replacement(),(112*65536+12288,112*65536+4096))
        self.assertTrue(verdict([[2,.90,1],[2,.90,1]]))
        self.assertFalse(verdict([[2,.91,1]]))
        self.assertFalse(verdict([[1,.51,1]]))
        with self.assertRaises(ValueError):verdict([[0,0,0]])
