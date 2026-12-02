import unittest
from hashlib import sha256
import numpy as np
from harpq.v4_prefix import table_frame,open_table,encode_tile,decode_body,frame,open_frame,tile_coords


class V4Tests(unittest.TestCase):
    def setUp(self):
        self.cb=np.random.default_rng(1).normal(size=(256,4)).astype('<f2')

    def test_residual_stages_are_finite_and_ancestry_bound(self):
        ref=np.random.default_rng(7).normal(size=(128,128)).astype('f4')
        book=table_frame(self.cb);table=open_table(book);self.assertEqual(len(book),4096)
        root=sha256(book).digest();t=root;out=np.zeros_like(ref);last=np.linalg.norm(ref)
        for j in range(4):
            body=encode_tile(ref-out,table,j);self.assertEqual(len(body),128*(36 if not j else 34))
            raw=frame('M',0,0,j,root,t,body);self.assertEqual(len(raw)%4096,0)
            part=open_frame(raw,'M',0,0,j,root,t,len(body));out+=decode_body(part,128,128,table,j)
            self.assertLess(np.linalg.norm(ref-out),last);last=np.linalg.norm(ref-out)
            with self.assertRaises(ValueError):open_frame(raw,'Z',0,0,j,root,t,len(body))
            with self.assertRaises(ValueError):open_frame(raw,'M',0,0,j,root,bytes(32),len(body))
            t=sha256(raw).digest()
        with self.assertRaises(ValueError):open_table(book[:-1]+b'\x01')

    def test_zero_is_exact_and_coordinates_are_fixed_and_disjoint(self):
        x=np.zeros((128,128),'f4');raw=encode_tile(x,self.cb,0)
        np.testing.assert_array_equal(decode_body(raw,128,128,self.cb,0),x)
        for n,m in ((112,32),(32,112)):
            coords=tile_coords(31,n,m)
            self.assertEqual(len(set(coords)),8)
            self.assertTrue(all(0<=i<n and 0<=j<m for i,j in coords))

    def test_purchased_prefix_failure_is_atomic(self):
        from harpq.v4_prefix import purchased
        from harpq.channel_bands import LEAF
        book=bytes.fromhex('ab'*32);uproot=sha256(b'parent').digest();downroot=sha256(b'column').digest()
        fs=[frame('up',256,0,1,book,uproot,bytes(34*4096))];root=downroot
        for j in (1,2,3):
            f=frame('down',0,2,j,book,root,bytes([j])*(34*4096));fs.append(f);root=sha256(f).digest()
        raw=b''.join(fs);pins=[downroot.hex(),sha256(raw).hexdigest(),*[sha256(f).hexdigest() for f in fs]]
        self.assertEqual(len(raw),4*LEAF)
        for h in (3,4):self.assertEqual(len(purchased(raw[:h*LEAF],pins,'up','down',2,h,book,uproot,downroot)),h)
        broken=raw[:2*LEAF]+bytes(LEAF)
        self.assertIsNone(purchased(broken,pins,'up','down',2,3,book,uproot,downroot))
        self.assertIsNone(purchased(raw[:3*LEAF],pins,'up','down',2,3,book,uproot,uproot))

    def test_receipt_repricing_does_not_accept_overreading_a_shallow_slot(self):
        from harpq.v4_prefix import reprice
        from harpq.channel_bands import LEAF
        rank=list(range(30,0,-1))
        calls=[[k,4 if s<2 else 3,(4 if s<2 else 3)*LEAF,'ok'] for s,k in sorted(enumerate(rank),key=lambda v:v[1])]
        self.assertEqual(reprice(rank,calls,'ok'),92*LEAF)
        calls[0][2]+=LEAF
        with self.assertRaises(ValueError):reprice(rank,calls,'ok')

    def test_physical_column_bodies_decode_without_other_columns(self):
        from harpq.v4_prefix import column_body
        x=np.random.default_rng(4).normal(size=(5,256)).astype('f4')
        for j in (0,1,2,3):
            raw=encode_tile(x,self.cb,j);z=decode_body(raw,5,256,self.cb,j)
            for k in (0,1):
                b=column_body(raw,5,256,k,j)
                np.testing.assert_array_equal(decode_body(b,5,128,self.cb,j),z[:,128*k:128*(k+1)])
