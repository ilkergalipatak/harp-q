import os
from pathlib import Path
import sys
import unittest
import numpy as np
from harpq.mc1_band_device import leaf_wire
from harpq.mistral_cells import encode,decode
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


@unittest.skipUnless(os.environ.get('HARPQ_MBL1_LIB'),'needs explicitly admitted GPU 0 and SM89 MBL1 kernel')
class BandKernel(unittest.TestCase):
    def test_selected_full_missing_and_bad_prefix(self):
        import torch
        from mc1_band_device import BandGEMV
        from harpq.mixtral_wsl import verify_cuda_mask,gpu_lock
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        with gpu_lock(gpu),torch.inference_mode():
            verify_cuda_mask(gpu)
            op=BandGEMV(Path(os.environ['HARPQ_MBL1_LIB']))
            rng=np.random.default_rng(819256)
            w=rng.normal(0,.05,(256,384)).astype('f4');w[0]=0
            w[1]=np.resize(np.array([-7,0,7,-1,1],'f4'),384)
            stripes=[encode(a) for a in np.split(w,2)]
            x=rng.normal(size=384).astype('f4')
            devx=torch.from_numpy(x).cuda()
            def move(b):return torch.from_numpy(np.frombuffer(b,'u1').copy()).cuda()
            for d in (3,4):
                p=move(b''.join(v[s] for s in range(d-1) for v in stripes))
                codes=np.frombuffer(b''.join(v[d-1] for v in stripes),'u1').reshape(256,6,16)
                full,lo=[np.vstack([decode(v[:dep],384) for v in stripes]) for dep in (d,d-1)]
                for ids in ([],[1,3,5],list(range(6))):
                    wire=leaf_wire({i:codes[:,i].tobytes() for i in ids},256,384)
                    b=move(wire)
                    ref=np.where(np.repeat(np.isin(range(6),ids),64),full,lo).astype('f8')@x
                    np.testing.assert_allclose(op(p,b,devx,256,384,d).cpu().numpy(),ref,atol=3e-5,rtol=2e-5)
                with self.assertRaises(RuntimeError):op(p[:-1],b,devx,256,384,d)
