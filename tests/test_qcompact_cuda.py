import os
from pathlib import Path
import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe,decode_stripe

@unittest.skipUnless(os.environ.get("HARPQ_PAGE_CUDA_LIB"),"requires explicitly built SM89 mixed-page CUDA library")
class PageDevice(unittest.TestCase):
    def setUp(self):
        from harpq import mixtral_wsl as wsl
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]
        lock=wsl.gpu_lock(gpu);lock.__enter__();self.addCleanup(lock.__exit__,None,None,None)
        wsl.verify_cuda_mask(gpu)

    def test_native_selected_and_absent_pages_match_independent_numpy_at_group_edges(self):
        import torch
        from harpq.qcompact_kernel import Mixed
        lib=Path(os.environ["HARPQ_PAGE_CUDA_LIB"]);op=Mixed(lib)
        rng=np.random.default_rng(63490);c=4096
        blocks=[encode_stripe(rng.normal(0,.035,(128,c)).astype("f4")) for _ in range(2)]
        def dev(v):return torch.from_numpy(np.frombuffer(v,dtype="u1").copy()).cuda()
        base=dev(b"".join(b[d] for d in (0,1) for b in blocks));raw=b"".join(b[2] for b in blocks)
        ids=[0,3,31,32,61,63];devpages=dev(b"".join(raw[4096*i:4096*i+4096] for i in ids))
        slot=torch.full((64,),-1,dtype=torch.int32,device="cuda")
        slot[ids]=torch.arange(len(ids),dtype=torch.int32,device="cuda")
        x=rng.normal(size=c).astype("f4");tx=torch.from_numpy(x).cuda().reshape(1,1,c)
        hi=np.vstack([decode_stripe(b[:3],c) for b in blocks])
        lo=np.vstack([decode_stripe(b[:2],c) for b in blocks])
        keep=np.repeat(np.isin(np.arange(64),ids),4)
        with torch.inference_mode():
            actual=op(base,devpages,slot,tx,256).cpu().numpy().ravel()
            np.testing.assert_allclose(actual,np.where(keep[:,None],hi,lo).astype("f8")@x,rtol=1e-5,atol=2e-5)
            slot.fill_(-1)
            np.testing.assert_allclose(op(base,devpages,slot,tx,256).cpu().numpy().ravel(),lo.astype("f8")@x,rtol=1e-5,atol=2e-5)
            with self.assertRaises(ValueError):op(base,devpages[:-1],slot,tx,256)
