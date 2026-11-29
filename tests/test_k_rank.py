import unittest
import numpy as np
from harpq.k_rank import encode_pair,decode_pair,role_gain,canonical


class RankCorrectionTests(unittest.TestCase):
    def test_packet_binds_order_dimensions_parent_and_padding(self):
        u=np.linspace(-1,1,128,dtype='<f2');v=np.arange(256,dtype='<f2')
        p='a0'*32;n='blk.0.attn_v.weight';raw=encode_pair(n,p,u,v)
        self.assertEqual(len(raw),8192)
        vec=decode_pair(raw,n,p,128,256)
        for a,b in zip(vec,(u,v)):np.testing.assert_array_equal(a,b)
        for bad,args in [(raw,(n,'af'*32,128,256)),(raw,(n,p,256,128)),
                         (raw[:-1]+b'x',(n,p,128,256)),(raw,('other',p,128,256)),
                         (raw[:4097]+bytes([raw[4097]^1])+raw[4098:],(n,p,128,256))]:
            with self.assertRaises(ValueError):decode_pair(bad,*args)

    def test_shared_resampling_respects_projection_scale_and_sign(self):
        initial=np.arange(1,9)[:,None]*np.arange(1,65)[None,:]
        for rate in (.16,-.1):
            g=role_gain(initial,initial*(1-rate))
            self.assertAlmostEqual(g['median'],rate)
            self.assertAlmostEqual(g['lower'],rate)
        with self.assertRaises(ValueError):role_gain(initial,initial[:,:5])

    def test_deterministic_sign_of_singular_direction(self):
        np.testing.assert_array_equal(canonical(np.array([.6,-.8])),[-.6,.8])
        with self.assertRaises(ValueError):canonical(np.zeros(4))
