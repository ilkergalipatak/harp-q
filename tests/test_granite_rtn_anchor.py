import unittest
from dataclasses import replace
import numpy as np
from harpq.granite_intervals import rtn
from harpq.granite_rtn_anchor import encode,decode


class RTNAnchorTests(unittest.TestCase):
    def test_four_stages_recover_independent_rtn8_including_signed_zeros(self):
        w=np.random.default_rng(620419).normal(size=(128,128)).astype("f4")
        w[:4,:32]=np.float32(-0.);w[4,0]=np.float32(-1e-6)
        packets=encode(w)
        self.assertEqual([len(x.body) for x in packets],[5120,4096,4096,4096])
        for k in range(1,5):
            out=decode(packets[:k],128)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_array_equal(out,decode(encode(w)[:k],128))
        np.testing.assert_array_equal(out.view("u4"),rtn(w,8,32).view("u4"))
        other=encode(np.zeros_like(w))
        for broken in ([],[packets[1]],(packets[0],packets[2]),(packets[0],other[1]),
                       packets[:2]+(replace(packets[2],body=bytes(4096)),)):
            with self.assertRaises(ValueError):decode(broken,128)

    def test_same_four_low_bits_refine_the_W4_cell_in_place(self):
        # Exactly representable scale = 1. Every magnitude and both signs.
        w=np.tile(np.arange(128,dtype="f4"),(128,1));w[:,31::32]=127;w[::2]*=-1
        p=encode(w)
        for s in range(1,5):
            missing=8-2*s
            q=np.abs(w).astype("i4")
            expected=np.copysign((q>>missing)*(1<<missing)+((1<<missing)-1)/2,w)
            np.testing.assert_array_equal(decode(p[:s],128),expected)
