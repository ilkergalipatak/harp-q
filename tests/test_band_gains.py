import unittest
import numpy as np
from harpq.band_gains import fit_down,fit_up,gain_frame,read_gains


class BandGains(unittest.TestCase):
    def test_down_matches_explicit_ridge_not_independent_weight_slopes(self):
        rng=np.random.default_rng(184);x=rng.normal(size=(10,4));w=rng.normal(size=(3,4))
        target=(x*[.8,1.3,.9,1.1])@w.T
        a=np.stack([np.outer(x[:,i],w[:,i]).ravel() for i in range(4)],axis=1)
        want=1+np.linalg.solve(a.T@a+.1*np.diag((a*a).sum(0)),a.T@(target-x@w.T).ravel())
        np.testing.assert_allclose(fit_down(x,w,target),want,atol=1e-10)

    def test_up_masks_unobserved_channels_and_centers_ridge_on_one(self):
        lo=np.array([[1.,0,1],[1,0,1]])
        hi=np.array([[1.4,25,20],[1000,25,20]])
        valid=np.array([[1,1,1],[0,1,1]])
        np.testing.assert_allclose(fit_up(lo*valid,hi*valid),[1+.4/1.1,1,2])
        np.testing.assert_array_equal(fit_down(lo,np.eye(3),lo),np.ones(3))

    def test_aligned_gain_page_binds_layer_bank_and_both_vectors(self):
        pin='ac'*32;a=np.linspace(.5,2,14336).astype('<f2');b=a[::-1]
        f=gain_frame(5,pin,a,b);self.assertEqual(len(f),61440)
        x,y=read_gains(f,5,pin);np.testing.assert_array_equal(x,a);np.testing.assert_array_equal(y,b)
        for raw,i,h in [(f,4,pin),(f,5,'fc'*32),(f[:-1]+b'x',5,pin),(f[:100]+bytes([f[100]^1])+f[101:],5,pin)]:
            with self.assertRaises(ValueError):read_gains(raw,i,h)
