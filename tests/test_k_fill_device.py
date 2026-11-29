import sys
import unittest
from pathlib import Path
import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,'PyTorch unavailable for packed Q6 expansion')
class FractionalExpansionTests(unittest.TestCase):
    def test_fractional_shift_uses_signed_group_scale_and_only_truncated_q6(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from k_anchor_device import expand
        rng=np.random.default_rng(179)
        base=rng.integers(0,256,(3,82),dtype='u1')
        d=np.array([-.25,.125,.5],dtype='<f2');base[:,-2:]=d.view('u1').reshape(3,2)
        hi=torch.tensor(rng.integers(0,256,(3,64),dtype='u1'))
        prefix=[torch.tensor(base),hi]
        delta=torch.tensor([-.5,.25,-1.25]).reshape(3,1,1)
        result=expand('Q6_K',prefix,delta)
        slope=(d.astype('f4')[:,None]*base[:,64:80].view('i1'))[:,:,None]
        expected=expand('Q6_K',prefix).numpy()+delta.numpy()*slope
        np.testing.assert_array_equal(result.numpy(),expected)
        for kind,parts in [('Q6_K',prefix+[hi]),('Q4_K',[hi]),('Q6_K',prefix[:1])]:
            with self.assertRaises(ValueError): expand(kind,parts,delta)
