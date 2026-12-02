import unittest
import numpy as np
from harpq.w2_sparse import largest,page,unpage

class SparseDiagnostic(unittest.TestCase):
    def test_optional_page_demand_load_authentication_and_exact_compact_bill(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hashlib import sha256
        from harpq.w2_sparse import load_page
        n='model.layers.0.mlp.down_proj';pin='a'*64;i=np.arange(256,dtype='<u4');v=np.full(256,0x3f80,'<u2')
        blob=page(n,pin,1024,'top',i,v);digest=sha256(blob).hexdigest()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/(n+'.top')
            self.assertIsNone(load_page(p,n,pin,1024,digest,direct=False))
            p.write_bytes(blob);self.assertEqual(load_page(p,n,pin,1024,digest,direct=False),i.tobytes()+v.tobytes())
            p.write_bytes(blob[:-1]+b'x')
            with self.assertRaises(ValueError):load_page(p,n,pin,1024,digest,direct=False)
    def test_stable_top_matches_whole_array_across_stripes_including_negative_sign(self):
        w=np.array([3,8,32768+8,5,4,8,7,9,8,8],dtype='<u2')
        pos,mag=largest(w[:4],0,3)
        pos,mag=largest(w[4:],4,3,pos,mag)
        self.assertEqual(pos.tolist(),[7,1,2]);self.assertEqual(mag.tolist(),[9,8,8])
    def test_page_binds_address_space_lane_and_parent_and_rejects_padding(self):
        n='model.layers.0.mlp.up_proj';p='a'*64
        ix=np.arange(256,dtype='<u4')*3;v=np.arange(256,dtype='<u2')+0x3800
        f=page(n,p,1024,'top',ix,v);self.assertEqual(len(f),4096)
        a,b=unpage(f,n,p,1024,'top');np.testing.assert_equal(a,ix);np.testing.assert_equal(b,v)
        for args in [(n,p,1024,'random'),(n,'b'*64,1024,'top'),('other',p,1024,'top')]:
            with self.assertRaises(ValueError):unpage(f,*args)
        with self.assertRaises(ValueError):unpage(f[:-1]+b'x',n,p,1024,'top')
        with self.assertRaises(ValueError):page(n,p,512,'top',ix,v)
