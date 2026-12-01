import itertools
import unittest
import numpy as np

class Quotas(unittest.TestCase):
    def test_exact_dp_matches_all_feasible_allocations_even_when_nonmonotone(self):
        from harpq.granite_layer_quota import allocate
        rng=np.random.default_rng(4024)
        c=rng.integers(0,9,(15,4,5)).astype(float);c[0]=5
        got=allocate(c,6)
        for k,row in enumerate(c):
            choices=(q for q in itertools.product(range(5),repeat=4) if sum(q)==6)
            winner=min(choices,key=lambda q:(sum(row[i,x] for i,x in enumerate(q)),q))
            self.assertEqual(tuple(got[k]),winner)
        with self.assertRaises(ValueError):allocate(c,17)
        with self.assertRaises(ValueError):allocate(c,True)

    def test_curve_endpoints_and_q2_match_explicit_depth_masks(self):
        from harpq.granite_layer_quota import curves
        rng=np.random.default_rng(32);r,lo,hi=rng.normal(size=(3,5,8,7));g=np.full((5,8),.125)
        got=curves(g,r,lo,hi)
        for k in range(9):
            x=np.concatenate((hi[:,:k],lo[:,k:]),axis=1)
            np.testing.assert_allclose(got[:,k],((g[:,:,None]*(x-r)).sum(axis=1)**2).sum(axis=-1))
