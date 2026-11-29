"""Opt-in physical GPU 0 proof: cached values survive unavailable source, cold misses cannot."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class DeviceResidency(unittest.TestCase):
    def _assert_corrupt_residual_rejected(self,lib,fenced=False):
        # Called from the already-admitted physical GPU session, while its lock is held.
        import numpy as np
        import torch
        from unittest.mock import patch
        from anchor_device import DirectEngine
        from harpq.anchor_packets import frame,encode_stripe
        from harpq.integrity import crc32c

        rng=np.random.default_rng(4139)
        with TemporaryDirectory() as temp:
            root=Path(temp);parts=[bytearray() for _ in range(4)]
            for stripe in range(4):
                parent=bytes(32)
                for i,body in enumerate(encode_stripe(rng.standard_normal((128,128),dtype='f4'))):
                    blob=frame('q',128*stripe,128,i,parent,body);parts[i].extend(blob);parent=sha256(blob).digest()
            idx={'q':dict(shape=[512,128],size=list(map(len,parts)),sha=[sha256(b).hexdigest() for b in parts])}
            for i,b in enumerate(parts):(root/f'q.{i}').write_bytes(b)
            e=DirectEngine(root,idx,lib,crc32c,auth_workers=4,fenced_upload=fenced);plan={'q':2}
            try:
                x=torch.from_numpy(rng.standard_normal((1,1,128),dtype='f4')).cuda()
                admitted=e.linear('q',x,plan).cpu()
                stage=root/'q.1';bad=parts[1].copy();bad[-1]^=1;stage.write_bytes(bad)
                with patch.object(e,'upload',wraps=e.upload) as copy,patch.object(e,'op',wraps=e.op) as op:
                    with self.assertRaisesRegex(ValueError,'admitted'):e.linear('q',x,plan)
                    copy.assert_not_called();op.assert_not_called()
                self.assertEqual(len(e.history),1)
                stage.write_bytes(parts[1]);self.assertTrue(torch.equal(admitted,e.linear('q',x,plan).cpu()))
            finally:e.close()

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
            e.reader.close()
            for fenced in (False,True):
                with self.subTest(corrupt_residual=True,fenced=fenced):
                    self._assert_corrupt_residual_rejected(lib,fenced)
            # No .cpu() or synchronization between projections. Back-to-back writes
            # target the same pinned bytes and the same GPU scratch each time.
            for depth in (1,2,3,4):
                fixed=dict.fromkeys(plan,depth);size=sum(map(len,bodies['a'][:depth]))
                q=DirectEngine(root,index,lib,crc32c,plan=fixed,gpu_bytes=size,ram_bytes=size,
                               auth_workers=4,fenced_upload=True,observe_fence=True)
                try:
                    seq='abccbacab'
                    # For depth four the first call falls back to three; the next must retry.
                    outs=[q.linear(n,dev,fixed) for n in seq]
                    used=min(3,depth)
                    for n,out in zip(seq,outs,strict=True):
                        np.testing.assert_allclose(out.cpu().numpy(),x@decode_stripe(bodies[n][:used],128).T,
                                                   atol=2e-4,rtol=1e-4)
                    if depth==4:
                        self.assertFalse(q.filled)
                        (root/'a.3').write_bytes(frames['a'][3])
                        out=q.linear('a',dev,fixed)
                        np.testing.assert_allclose(out.cpu().numpy(),x@decode_stripe(bodies['a'],128).T,
                                                   atol=2e-4,rtol=1e-4)
                        self.assertEqual(q.filled,{'a'})
                    else:self.assertEqual(set(q.sources),{'disk','gpu','ram'})
                finally:q.close()
                self.assertEqual(q.fence_counts['uploads'],q.fence_counts['releases'])
