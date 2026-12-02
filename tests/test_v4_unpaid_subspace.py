import unittest
import numpy as np
from harpq.v4_unpaid_subspace import summarize,factor_bill


class SubspaceTest(unittest.TestCase):
    def test_holdout_is_paired_by_layer_and_whole_window(self):
        m=np.ones((32,32,2));m[:,:,1]=.85
        self.assertTrue(summarize(m)['advance'])
        m[:,24:,1]=1.01
        self.assertFalse(summarize(m)['advance'])
        m[:,24:,1]=.86;m[:9,16:,1]=1.01
        self.assertFalse(summarize(m)['advance'])
        m[0,:,0]=0
        with self.assertRaises(ValueError):summarize(m)

    def test_both_factors_are_priced_and_each_stripe_fits(self):
        z=factor_bill()
        self.assertEqual(z['useful_per_layer'],(4096+14336)*8*2)
        self.assertEqual(z['max_per_stripe'],(128+64)*8*2)
        self.assertLess(z['max_per_stripe'],z['slack_per_stripe'])
