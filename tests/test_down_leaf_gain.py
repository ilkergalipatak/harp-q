import unittest
import numpy as np
from harpq.down_leaf_gain import gains, ranked, verdict


class DownLeafGain(unittest.TestCase):
    def test_signed_gain_prefers_the_band_that_moves_output_toward_bf16(self):
        lo=np.zeros((2,4));hi=np.array([[2,0,1,0],[0,0,0,1]])
        ref=np.array([[0,0,1,0],[0,0,0,1]])
        c=gains(ref,lo,hi)
        np.testing.assert_equal(c,[-4,0,1,1])
        self.assertEqual(ranked([[2,0,1,1]],c,2,1).tolist(),[[1]])
        self.assertEqual(ranked([[1,1,1,1]],np.ones(4),2,1).tolist(),[[0]])
        with self.assertRaises(ValueError):ranked([[1,1,np.nan,1]],c,2,1)

    def test_both_paired_outcomes_must_pass(self):
        a=np.ones((32,64));e=np.ones((32,2))
        self.assertTrue(verdict(a,a-.01,e,e*.99)['advance'])
        self.assertFalse(verdict(a,a,e,.9*e)['advance'])
        self.assertFalse(verdict(a,a-.01,e,e)['advance'])
        with self.assertRaises(ValueError):verdict(a,a[:,:32],e,e)
