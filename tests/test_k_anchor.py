from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
from harpq.k_anchor import split, join, put, get


class KAnchorTest(unittest.TestCase):
    def test_all_codes_rejoin_and_partial_prefixes_do_not_leak_low_bits(self):
        rng=np.random.default_rng(938)
        for kind,width,depth in [('Q4_K',144,2),('Q6_K',210,3)]:
            x=rng.integers(0,256,(5,width),dtype='u1')
            parts=split(kind,x)
            self.assertEqual(len(parts),depth)
            np.testing.assert_array_equal(join(kind,parts),x)
            qs=x[:,16:] if depth==2 else x[:,:128]
            for d in range(1,depth):
                y=join(kind,parts[:d]); yy=y[:,16:] if depth==2 else y[:,:128]
                expected=(qs&204)|34 if depth-d==1 else np.full_like(qs,136)
                np.testing.assert_array_equal(yy,expected)
                if depth==3:np.testing.assert_array_equal(y[:,128:],x[:,128:])
            with self.assertRaises(ValueError):join(kind,[])

    def test_missing_optional_and_wrong_ancestry_are_distinct(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); x=np.arange(144,dtype='u1')[None].repeat(128*256//256,0)
            meta=put(root,'blk.0.attn_q.weight','Q4_K',128,256,split('Q4_K',x))
            name='blk.0.attn_q.weight'
            bodies,bill=get(root,name,meta,2)
            np.testing.assert_array_equal(join('Q4_K',bodies),x)
            self.assertEqual(bill%4096,0)
            p=root/(name+'.1');raw=p.read_bytes()
            damage=bytearray(raw);damage[64]^=1;p.write_bytes(damage)
            meta['sha'][1]=sha256(damage).hexdigest()
            with self.assertRaises(ValueError):get(root,name,meta,2)
            p.unlink();self.assertEqual(len(get(root,name,meta,2)[0]),1)
            (root/(name+'.0')).unlink()
            with self.assertRaises(FileNotFoundError):get(root,name,meta,2)
