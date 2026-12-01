import unittest
import numpy as np
from harpq.anchor_packets import decode_stripe, encode_stripe


class MagnitudeCells(unittest.TestCase):
    def test_legacy_base_and_nested_cells_including_endpoints_and_ties(self):
        from harpq.mistral_cells import encode, decode
        w=np.zeros((128,128),dtype='f4')
        w[0,:8]=[0,7,-2.375,2.12,0.25,6.75,-0.25,1.5]
        old=encode_stripe(w);parts=encode(w)
        self.assertEqual(parts[:2],old[:2])
        self.assertEqual(list(map(len,parts)),list(map(len,old)))
        for d in (1,2):
            np.testing.assert_array_equal(decode(parts[:d],128),decode_stripe(old[:d],128))
        np.testing.assert_array_equal(decode(parts[:3],128)[0,:8],
            [0,7,-2.375,2.125,.3125,6.8125,-.3125,1.625])
        np.testing.assert_array_equal(decode(parts,128)[0,:8],
            [0,7,-2.40625,2.09375,.265625,6.765625,-.265625,1.53125])
        self.assertEqual(encode(w),parts)
        for d in range(1,5):self.assertTrue(np.isfinite(decode(parts[:d],128)).all())
        with self.assertRaises(ValueError):decode([parts[0],b''],128)

    def test_development_promotion_requires_natural_effect_and_fixed_control(self):
        from harpq.mistral_cells import verdict
        ref=np.full(64,3.)
        self.assertTrue(verdict(ref,ref-.01,ref,ref-.01)['advance'])
        self.assertFalse(verdict(ref,ref+.01,ref,ref-.01)['advance'])
        self.assertFalse(verdict(ref,ref-.01,ref,ref-.001)['advance'])
        with self.assertRaises(ValueError):verdict(ref,ref,ref,np.full(64,np.nan))
