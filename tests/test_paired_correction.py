import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.paired_correction import frame,decode,optional,SIZE,fit_factors
from harpq.integrity import sha256_file


class PairedCorrection(unittest.TestCase):
    def test_funded_factors_are_bound_to_layer_and_parent_or_fall_back(self):
        a=np.ones((4096,8),'f2');p='11'*32
        raw=frame(1,p,a,-a);self.assertEqual(len(raw),135168)
        with TemporaryDirectory() as td:
            f=Path(td)/'L01.hqc';self.assertIsNone(optional(f,1,p,'22'*32))
            f.write_bytes(raw);h=sha256_file(f)
            b,v=optional(f,1,p,h);np.testing.assert_array_equal(b,a);np.testing.assert_array_equal(v,-a)
            self.assertIsNone(optional(f,1,p,h,complete=False))
            self.assertIsNone(optional(f,0,p,h));self.assertIsNone(optional(f,1,'22'*32,h))
            f.write_bytes(raw[:-1]);self.assertIsNone(optional(f,1,p,h))
            with self.assertRaises(ValueError):decode(raw[:-1]+b'!',1,p)
            self.assertEqual(SIZE%4096,0)

    def test_closed_form_ridge_matches_direct_primal_predictions(self):
        import importlib.util
        if importlib.util.find_spec('torch') is None:self.skipTest('torch required for fit oracle; target WSL includes torch')
        import torch
        rng=np.random.default_rng(4);x=rng.normal(size=(17,7));y=rng.normal(size=(17,5))
        b,v,metrics=fit_factors(torch.from_numpy(x),torch.from_numpy(y),2)
        sv=np.linalg.svd(y,full_matrices=False)[2][:2].T
        ref=np.linalg.solve(x.T@x+np.eye(7)*np.mean(np.sum(x*x,axis=1)),x.T@y@sv)@sv.T
        np.testing.assert_allclose((b@v.T).numpy(),ref,rtol=1e-8,atol=1e-11)
        self.assertLess(metrics['fit_ratio'],1.)
