import sys
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,'PyTorch unavailable for compressed auxiliary weights')
class CompactAuxTests(unittest.TestCase):
    def test_lookup_keeps_duplicate_ids_and_head_scores_every_class(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from k_aux_device import PackedAux
        from k_anchor_device import expand
        from harpq.k_anchor import WIDTH
        rng=np.random.default_rng(620333);r,c=256,512
        for kind,lookup in [('Q4_K',True),('Q6_K',False)]:
            data=[rng.integers(0,256,(r*c//256,w),dtype='u1') for w in WIDTH[kind]]
            if lookup:data[0][:,:4]=np.full((r*c//256,2),.125,'<f2').view('u1')
            else:data[0][:,-2:]=np.full((r*c//256,1),-.125,'<f2').view('u1')
            parts=[torch.from_numpy(q) for q in data];mod=PackedAux(kind,(r,c),parts,lookup)
            dense=expand(kind,parts).reshape(r,c)
            if lookup:
                ids=torch.tensor([[255,0,127],[42,255,0]])
                torch.testing.assert_close(mod(ids),dense[ids],rtol=0,atol=0)
                self.assertEqual(mod.expanded_rows,6)
            else:
                x=torch.ones((1,3,c));torch.testing.assert_close(mod(x),x@dense.T)
                self.assertEqual(mod.expanded_rows,256)
            self.assertLessEqual(mod.peak_rows,128)
            self.assertEqual(sum(t.nbytes for t in mod.buffers()),sum(q.nbytes for q in parts))
