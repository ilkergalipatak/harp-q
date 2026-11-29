import os,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


@unittest.skipUnless(os.environ.get('HARPQ_RESIDENCY_CUDA_LIB'),'requires physical CUDA device and ext4 O_DIRECT')
class CacheDeviceTests(unittest.TestCase):
    def test_cache_hits_after_files_disappear_and_partial_prefix_retries(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from k_cache_device import Resident
        from harpq.k_anchor import put,split
        from harpq.integrity import crc32c
        import torch
        with TemporaryDirectory() as tmp:
            root=Path(tmp);idx={};g='blk.1.attn_v.weight';r='blk.0.attn_v.weight'
            for i,n in enumerate([r,g]):
                x=np.random.default_rng(i).integers(0,256,(128,210),dtype='u1')
                x[:,-2:]=np.array([.25],dtype='<f2').view('u1')
                idx[n]=put(root,n,'Q6_K',128,256,split('Q6_K',x))
            size=128*210;e=Resident(root,idx,{},crc32c,ram=size,gpu=size,extra=0)
            self.assertEqual(e.slots,{r:'ram',g:'gpu'})
            tail=root/(r+'.2');tail.rename(root/'later')
            e.matrix(r,3);self.assertNotIn(r,e.host);self.assertEqual(e.traffic[-1][1],2)
            (root/'later').rename(tail)
            want={n:e.matrix(n,3).cpu() for n in idx}
            for n in idx:
                for j in range(3):(root/f'{n}.{j}').unlink()
            e.reset()
            for n in idx:torch.testing.assert_close(e.matrix(n,3).cpu(),want[n],atol=0,rtol=0)
            self.assertEqual(e.traffic,[[r,3,0,size],[g,3,0,0]])
            self.assertEqual(e.sources,['ram','gpu'])
