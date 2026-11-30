from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from harpq.k_anchor import put,split
from harpq.k_resident import allocate,StageReader


class ResidentKTests(unittest.TestCase):
    def test_nested_slots_leave_common_ram_and_gpu_untouched(self):
        costs={'a':(12,7),'b':(12,7),'c':(12,7),'d':(10,8)}
        self.assertEqual(allocate(costs,7,7,0),{'a':'ram','b':'gpu'})
        self.assertEqual(allocate(costs,7,7,7),{'a':'ram','b':'gpu','c':'gpu'})
        with self.assertRaises(ValueError):allocate(costs,0,-1,0)

    def test_last_ram_extension_never_displaces_an_existing_gpu_or_host_slot(self):
        costs={n:(16,8) for n in 'abcde'}
        old=allocate(costs,8,8,8)
        self.assertEqual(allocate(costs,8,8,8,tail_ram=8),{**old,'d':'ram'})
        self.assertEqual(allocate(costs,8,8,8,tail_ram=7),old)

    def test_reader_matches_planes_retries_absent_residual_and_rejects_corruption(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);n='blk.0.attn_v.weight'
            blob=split('Q6_K',np.random.default_rng(64).integers(0,256,(128,210),dtype='u1'))
            m=put(root,n,'Q6_K',128,256,blob);reader=StageReader(root,{n:m},direct=False)
            last=root/(n+'.2');saved=last.read_bytes();last.unlink()
            spans=[]
            self.assertEqual(reader.load(n,3,span=lambda *v:spans.append(v)),(blob[:2],sum(m['size'][:2])))
            self.assertEqual([v[:3] for v in spans],[(n,i,m['size'][i]) for i in range(2)])
            self.assertTrue(all(0 < a <= b <= c for _,_,_,a,b,c in spans))
            last.write_bytes(saved);self.assertEqual(reader.load(n,3),(blob,sum(m['size'])))
            last.write_bytes(saved[:4096]+bytes([saved[4096]^1])+saved[4097:])
            with self.assertRaises(ValueError):reader.load(n,3)
            (root/(n+'.0')).unlink()
            with self.assertRaises(FileNotFoundError):reader.load(n,3)
