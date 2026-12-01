import unittest
import numpy as np

class Centroids(unittest.TestCase):
    def test_centroid_weights_keep_signs_and_require_an_explicit_valid_table(self):
        from harpq.granite_centroids import weight, MID
        from harpq.granite_rtn_mixed import midpoint
        x=np.random.default_rng(73).normal(size=(16,64)).astype("<f4");x[0,:32]=-0.
        expected=midpoint(x,3)
        np.testing.assert_array_equal(weight(x,MID.astype("<f2")).view("u4"),expected.view("u4"))
        bad=MID.astype("<f2");bad[4]=0
        with self.assertRaises(ValueError):weight(x,bad)

    def test_weight_unit_objective_and_missing_bin_fallback(self):
        from harpq.granite_centroids import moments,table,error,index_scale
        w=np.random.default_rng(36).normal(size=(128,64)).astype("<f4")
        w[:32]*=100;w[32:64]=0
        m=moments(w);t=table(m);b,s=index_scale(w)
        self.assertEqual(t.dtype,np.float16)
        for c in (4*np.arange(32)+1.5,t):
            direct=np.square(np.abs(w.reshape(-1,32).astype(float))-s*c.astype(float)[b]).sum()
            self.assertAlmostEqual(error(m,c)/direct,1,places=10)
        self.assertLessEqual(error(m,t),error(m,4*np.arange(32)+1.5))
        np.testing.assert_array_equal(table(np.zeros((3,32))),4*np.arange(32)+1.5)
        with self.assertRaises(ValueError):moments(np.ones((4,33)))
