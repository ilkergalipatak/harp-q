import os
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from launch_k_host import head_design


class HeadTest(unittest.TestCase):
    def test_matched_arms_in_reverse_order_and_disjoint_from_host_selection(self):
        jobs=list(head_design())
        self.assertEqual(len(jobs),24)
        for g in (2,4):
            for row,history in ((1,"own"),(3,"common")):
                j=[(k,a,head) for k,r,h,a,v,head in jobs if (v,r,h)==(g,row,history)]
                self.assertEqual(len(j),6)
                first=[v[1:] for v in j[:3]]
                self.assertEqual(set(first),{("pair",False),("host-q8x2",False),("host-q8x2",True)})
                self.assertEqual(first,[v[1:] for v in reversed(j[3:])])
        self.assertEqual(len({v[0] for v in jobs}),24)

    @unittest.skipUnless(os.environ.get("HARPQ_K_FUSED_LIB"),"requires the real fused K kernel on physical GPU 0")
    def test_exactly_one_packed_call_per_decode_but_none_for_lookup_or_prefill(self):
        import torch
        from harpq.k_anchor import split,WIDTH
        from k_aux_device import PackedAux
        from k_fused_device import PackedProject
        from run_k_cache import GPU,wsl
        from test_k_fused_device import reference_weights
        rng=np.random.default_rng(620362);rows,cols=256,512
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU)
            project=PackedProject(os.environ["HARPQ_K_FUSED_LIB"])
            x=rng.normal(size=(1,3,cols)).astype("f");t=torch.from_numpy(x).cuda()
            for kind,widths in WIDTH.items():
                raw=rng.integers(256,size=(rows*cols//256,sum(widths)),dtype="u1")
                scales=slice(0,4) if kind=="Q4_K" else slice(-2,None)
                raw[:,scales]=np.array([.007]*(2 if kind=="Q4_K" else 1),"<f2").view("u1")
                pp=[torch.tensor(np.frombuffer(p,"u1").copy(),device="cuda").reshape(-1,w)
                    for p,w in zip(split(kind,raw),widths)]
                for depth in range(1,len(pp)+1):
                    w=reference_weights(kind,raw,depth).reshape(rows,cols)
                    head=PackedAux(kind,(rows,cols),pp[:depth],False,project=project)
                    got=head(t).cpu().numpy()
                    np.testing.assert_allclose(got,x@w.T,rtol=.0003,atol=.002)
                    first=head(t[:,:1]).cpu().numpy()
                    np.testing.assert_allclose(first,got[:,:1],rtol=.0003,atol=.002)
                    self.assertEqual((head.expanded_rows,head.fused_calls),(rows,1))
                    lookup=PackedAux(kind,(rows,cols),pp[:depth],True,project=project)
                    np.testing.assert_array_equal(lookup(torch.tensor([[7]],device="cuda")).cpu().numpy()[0,0],w[7])
                    self.assertEqual((lookup.expanded_rows,lookup.fused_calls),(1,0))
