import unittest
import numpy as np
from harpq.down_quad_layout import fit, order, repack

class DownQuadLayout(unittest.TestCase):
    def test_stable_rank_and_original_order_inside_halves(self):
        e=np.zeros((2,32));e[1,1::2]=1
        mask=fit(e)
        self.assertEqual(mask.tolist(),[0xffff,0xaaaaaaaa])
        p=order(mask).reshape(2,32,4)
        np.testing.assert_array_equal(p[0].ravel(),np.arange(128))
        np.testing.assert_array_equal(p[1,:16,0],128+np.arange(1,32,2)*4)
        np.testing.assert_array_equal(p[:,:,3]-p[:,:,0],np.full((2,32),3))
        for k in [0,1,0xffffffff]:
            with self.assertRaises(ValueError):order(np.array([k],dtype='<u4'))
        with self.assertRaises(ValueError):fit(np.full((2,32),np.nan))

    def test_one_byte_per_quad_is_lossless_and_never_crosses_scale_groups(self):
        rng=np.random.default_rng(17);m=fit(rng.random((3,32)))
        b=rng.integers(256,size=(5,96),dtype='u1')
        packed=repack(b,m);self.assertEqual(packed.nbytes,b.nbytes)
        digits=lambda x: ((x[:,:,None]>>np.arange(0,8,2,dtype='u1'))&3).reshape(5,-1)
        np.testing.assert_array_equal(digits(packed),digits(b)[:,order(m)])
        np.testing.assert_array_equal(repack(packed,m,inverse=True),b)
        with self.assertRaises(ValueError):repack(b[:,:-1],m)

    def test_whole_bank_checks_payload_and_padding_and_counts_moved_quads(self):
        from harpq.down_quad_layout import inspect_bank
        m=np.full((32,112),0xffff,dtype='<u4');m[0,0]=0x1fffe
        raw=m.tobytes()+bytes(2048)
        self.assertEqual(inspect_bank(raw),(1,1))
        for bad in (raw[:-1],raw[:-1]+b'x',bytes(len(raw))):
            with self.assertRaises(ValueError):inspect_bank(bad)
