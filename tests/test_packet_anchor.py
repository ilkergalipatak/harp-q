import unittest
import numpy as np

from harpq.packet_anchor import encode, decode
from harpq.q4_endpoint_split import paid_values


class PacketAnchor(unittest.TestCase):
    def test_parent_runs_alone_and_full_child_restores_every_original_byte(self):
        rng=np.random.default_rng(55)
        a=rng.integers(0,256,size=(2201,144),dtype='u1')
        a[:,:4]=np.tile(np.array([.5,.25],'<f2').view('u1'),(len(a),1))
        p,c=encode(a,7)
        self.assertEqual((len(p)%4096,len(c)%4096),(0,0))
        self.assertTrue(np.isfinite(decode(p,None,7)).all())
        self.assertTrue(np.array_equal(decode(p,c,7,raw=True),a))
        self.assertTrue(np.array_equal(decode(p,c,7),paid_values(a)))

    def test_corrupt_dependency_chunk_and_padding_fail_closed(self):
        a=np.zeros((25,144),'u1')
        p,c=encode(a,3)
        other=a.copy();other[:,0]=1
        wrong,_=encode(other,3)
        for pp,cc,k in [(wrong,c,3),(p,c,2),(p,c[:-1]+b'x',3),(p[:-1],c,3)]:
            with self.assertRaises(ValueError):decode(pp,cc,k)
