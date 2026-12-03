import unittest
import numpy as np
from harpq.anchor_parent import parent_context, unpack_parent, pack_parent


class AnchorParent(unittest.TestCase):
    def test_contexts_follow_q4k_interleaving_and_coarse_roundtrip(self):
        meta=np.zeros((2,16),'u1')
        meta[:,:4]=np.array([[1.,1.]],'<f2').view('u1')
        meta[:,4:8]=1; meta[:,8:12]=[6,7,8,9]
        meta[:,12:16]=[0x91,0x81,0x71,0x61]
        meta[1,4]=0
        ctx=parent_context(meta).reshape(2,4,32,2)
        self.assertEqual(ctx[0,:,0].tolist(),[[0,1],[2,3],[3,2],[1,0]])
        self.assertTrue((ctx[1,0,:,0]==1).all())
        q=(np.arange(512,dtype='u1')%4).reshape(2,256)
        blocks=np.column_stack((meta,((q[:,::2]<<2)|(q[:,1::2]<<6))))
        enc=lambda digits,hi: (digits|(hi<<2)).tobytes()
        def dec(hi,payload):
            v=np.frombuffer(payload,'u1')
            if not np.array_equal(v>>2,hi):raise ValueError('context')
            return v&3
        body=pack_parent(blocks,enc)
        np.testing.assert_array_equal(unpack_parent(body,2,dec),blocks)
        for bad in (body[:3],bytes(4)+body[4:],body[:-1]):
            with self.assertRaises(ValueError):unpack_parent(bad,2,dec)
