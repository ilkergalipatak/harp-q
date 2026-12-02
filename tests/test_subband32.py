import unittest
from hashlib import sha256
import numpy as np
from harpq.subband32 import cut_up,cut_down,subframe,open_subframe,sub_bill,QUOTAS,decode
from harpq.v4_prefix import decode_body


class Subband32Tests(unittest.TestCase):
    def test_quarters_reproduce_every_source_coordinate(self):
        rng=np.random.default_rng(1);cb=rng.normal(size=(256,4)).astype('f2')
        def body(r,c):
            return rng.uniform(size=r*c//128).astype('<f2').tobytes()+rng.integers(0,256,r*c//4,dtype='u1').tobytes()
        u=body(128,4096);blocks=[body(128,128) for _ in range(32)]
        gold=[decode_body(u,128,4096,cb,1),np.vstack([decode_body(b,128,128,cb,1) for b in blocks])]
        for j in range(4):
            for role,b,ref in [('up',cut_up(u,j),gold[0][32*j:32*(j+1)]),
                               ('down',cut_down(b''.join(blocks),j),gold[1][:,32*j:32*(j+1)])]:
                parent=sha256(b'parent').digest();f=subframe(role,j,1,parent,b)
                self.assertEqual(len(f),(9 if role=='up' else 11)*4096)
                np.testing.assert_array_equal(decode(open_subframe(f,role,j,1,parent),role,cb),ref)
                with self.assertRaises(ValueError):open_subframe(f,role,j+1,1,parent)
                with self.assertRaises(ValueError):open_subframe(f[:-1]+b'Z',role,j,1,parent)

    def test_duplicate_scales_and_padding_are_not_free(self):
        for q in QUOTAS.values():self.assertEqual(sub_bill(q),422051840)
        with self.assertRaises(ValueError):sub_bill((84,48,176,0))

    def test_rejoining_is_exact_and_inconsistent_copies_are_not_averaged(self):
        from harpq.subband32 import join
        rng=np.random.default_rng(4);raw=rng.bytes(34*4096)
        for role,cut in [('up',cut_up),('down',cut_down)]:
            parts=[cut(raw,j) for j in range(4)];self.assertEqual(join(parts,role),raw)
            if role=='down':
                parts[0]=bytes([parts[0][0]^1])+parts[0][1:]
                with self.assertRaises(ValueError):join(parts,role)

    def test_direct_range_does_not_buy_a_sibling_and_seals_the_whole_chain(self):
        from harpq.subband32 import small_span,verified,UP,DN,BUNDLE
        root=sha256(b'parent').digest();b=4;part=bytes(40960);d1=subframe('down',b,1,root,part)
        d2=subframe('down',b,2,sha256(d1).digest(),part)
        pins=bytes(32)+sha256(d1).digest()+sha256(d2).digest()+bytes(32)
        self.assertEqual(small_span(b,'down',2),(b*BUNDLE+UP,2*DN,448*BUNDLE))
        self.assertEqual(verified(d1+d2,pins,'down',b,'down',2,root),[part,part])
        self.assertIsNone(verified(d2+d1,pins,'down',b,'down',2,root))
