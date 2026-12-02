import unittest
import numpy as np
from harpq.q4_endpoint_split import split,restore,midpoint,split_affine,restore_affine,midpoint_affine,paid_values

class EndpointSplit(unittest.TestCase):
    def test_affine_child_recovers_every_scale_bit_and_cannot_affect_unpaid_value(self):
        rng=np.random.default_rng(511);raw=rng.integers(0,256,(16,144),dtype='u1')
        raw[:,:4]=np.frombuffer(np.array([1.,2.],'<f2').tobytes(),'u1')
        p,c=split_affine(raw);np.testing.assert_array_equal(restore_affine(p,c,16),raw)
        q=raw.copy();q[:,4:12]^=3;q[:,12:16]^=51;q[:,16:]^=51
        self.assertEqual(split_affine(q)[0],p)
        self.assertEqual(len(c),68*16)
        self.assertTrue(np.isfinite(midpoint_affine(p,16)).all())
        with self.assertRaises(ValueError):restore_affine(p,c+b'x',16)
    def test_paid_decoder_uses_original_scale_min_and_unshuffles_both_nibbles(self):
        raw=np.zeros((1,144),'u1');raw[0,:4]=np.frombuffer(np.array([1.,2.],'<f2').tobytes(),'u1')
        raw[0,4:8]=7;raw[0,8:12]=3;raw[0,16:]=0x92
        w=paid_values(raw)[0]
        self.assertEqual(w[:32].tolist(),[8.]*32);self.assertEqual(w[32:64].tolist(),[57.]*32)
    def test_every_nibble_pair_survives_and_high_plane_does_not_read_child(self):
        raw=np.zeros((2,144),'u1')
        raw[:,0:2]=np.frombuffer(np.float16(1).tobytes(),'u1');raw[:,4:16]=255
        raw[:,16:]=np.arange(256,dtype='u1').reshape(2,128)
        p,c=split(raw);np.testing.assert_array_equal(restore(p,c,2),raw)
        a=midpoint(p,2);self.assertEqual(a.shape,(2,256))
        q=raw.copy();q[:,16:]^=51
        self.assertEqual(p,split(q)[0]);self.assertTrue(np.isfinite(a).all())
        self.assertFalse(np.array_equal(restore(p,split(q)[1],2),raw))
    def test_truncated_surplus_or_wrong_count_rejected(self):
        p,c=split(np.zeros((3,144),'u1'))
        for bad,n in ((p[:-1],3),(p+b'x',3),(p,2)):
            with self.assertRaises(ValueError):restore(bad,c,n)
        with self.assertRaises(ValueError):restore(p,c[:-1],3)
