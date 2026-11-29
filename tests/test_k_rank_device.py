import sys
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,'PyTorch unavailable for activation-weighted rank fit')
class DirectionTests(unittest.TestCase):
    def test_both_gram_orientations_match_dense_svd_and_unseen_inputs(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from run_k_rank import spectrum
        rng=np.random.default_rng(620331)
        for count,rows in [(17,7),(5,9)]:
            d=rng.normal(size=(rows,11));x=rng.normal(size=(count,11));e=x@d.T
            vals,u=spectrum(torch.tensor(e),True)
            s=np.linalg.svd(e,compute_uv=False)
            np.testing.assert_allclose(vals,s**2,rtol=1e-10)
            _,_,v=np.linalg.svd(e,full_matrices=False)
            np.testing.assert_allclose(np.outer(u,u),np.outer(v[0],v[0]),atol=1e-12)
            t=rng.normal(size=(4,11));a=t@(d.T@u)
            np.testing.assert_allclose(a[:,None]*u,((t@d.T)@u)[:,None]*u,atol=1e-12)
            np.testing.assert_allclose(spectrum(torch.tensor(e),False)[0],vals)
