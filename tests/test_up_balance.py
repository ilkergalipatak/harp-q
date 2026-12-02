import unittest
import numpy as np
from harpq.up_balance import fit,pack,unpack,reduce_screen,STRIPES


class Balance(unittest.TestCase):
    def test_identity_and_embedded_exponents(self):
        r=np.ones(4096);r[:3]=[16,.0625,0]
        exp=fit(r);self.assertEqual(exp[:3].tolist(),[2,-2,0])
        p=pack(exp);self.assertEqual(len(p),1536);np.testing.assert_array_equal(unpack(p),exp)
        with self.assertRaises(ValueError):unpack(bytes([255])*1536)
        np.testing.assert_array_equal(fit(np.ones(4096)),0)
        self.assertFalse(set(STRIPES[0])&set(STRIPES[1]))

    def test_both_exposure_panels_and_halves_must_pass(self):
        e=np.ones((32,2,32,2,2));e[...,0,1]=.95
        self.assertTrue(reduce_screen(e)['advance'])
        e[:,1,24:,1,1]=1.02
        self.assertFalse(reduce_screen(e)['advance'])
