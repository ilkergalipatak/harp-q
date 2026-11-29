"""Opt-in physical GPU 0 proof: cached values survive unavailable source, cold misses cannot."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class DeviceResidency(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('HARPQ_RESIDENCY_CUDA_LIB'),
                         'requires WSL physical RTX 4090 GPU 0, ext4 O_DIRECT and compiled HQRA library')
    def test_demand_fill_partial_retry_and_independent_tiers(self):
        import numpy as np
        import torch
        from anchor_device import DirectEngine
        from harpq import mixtral_wsl as wsl
        from harpq.anchor_packets import frame,encode_stripe,decode_stripe
        from harpq.integrity import crc32c
        from screen_mistral_gram import GPU

        lib=Path(os.environ['HARPQ_RESIDENCY_CUDA_LIB']);plan=dict.fromkeys('abc',2)
        rng=np.random.default_rng(9174)
        bodies={n:encode_stripe(rng.standard_normal((128,128),dtype='f4')*.1) for n in plan}
        x=rng.standard_normal((1,1,128),dtype='f4')
        with wsl.gpu_lock(GPU),torch.inference_mode(),TemporaryDirectory() as temp:
            wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
            root=Path(temp);empty=root/'no-weights';empty.mkdir();index={};frames={}
            for n,parts in bodies.items():
                parent=bytes(32);blobs=[]
                for i,body in enumerate(parts):
                    blob=frame(n,0,128,i,parent,body);parent=sha256(blob).digest();blobs.append(blob)
                index[n]=dict(shape=[128,128],size=list(map(len,blobs)),sha=[sha256(b).hexdigest() for b in blobs])
                frames[n]=blobs
            dev=torch.from_numpy(x).cuda()
            # Construct while the backing directory has NO weights. No eager loading.
            row=sum(map(len,bodies['a'][:2]))
            e=DirectEngine(root,index,lib,crc32c,plan=plan,gpu_bytes=row,ram_bytes=row)
            def run(n,depth,source,read,copy):
                actual=e.linear(n,dev,plan).cpu().numpy()
                np.testing.assert_allclose(actual,x@decode_stripe(bodies[n][:depth],128).T,atol=2e-4,rtol=1e-4)
                self.assertEqual(e.history[-1],(n,depth,read,copy))
                self.assertEqual(e.sources[-1],source)
            for n in plan:
                (root/f'{n}.0').write_bytes(frames[n][0])
                # A stage after the gap must not be used.
                (root/f'{n}.2').write_bytes(frames[n][2])
                run(n,1,'disk',len(frames[n][0]),len(bodies[n][0]))
            self.assertEqual(e.filled,set())
            for n in plan:
                (root/f'{n}.1').write_bytes(frames[n][1])
                run(n,2,'disk',sum(index[n]['size'][:2]),row)
            self.assertEqual(e.filled,{'a','b'})
            e.reader.root=empty
            run('a',2,'gpu',0,0);run('b',2,'ram',0,row)
            with self.assertRaises(FileNotFoundError):e.linear('c',dev,plan)
            with self.assertRaises(ValueError):e.linear('a',dev,dict(plan,a=1))
