import unittest
import numpy as np
from harpq.granite_intervals import interval, rtn
from harpq.granite_progressive import dense_weight,quality_delta


class GraniteIntervalsTests(unittest.TestCase):
    def test_group32_changes_only_scale_domain_and_charges_extra_bytes(self):
        from harpq.granite_intervals import traffic
        w=np.full((128,128),.02,dtype="f4");w[:,0]=9
        for bits in (6,8):
            self.assertLess(abs(interval(w,bits//2,32)-w)[:,32:].mean(),
                            abs(interval(w,bits//2,128)-w)[:,32:].mean())
            f,h=traffic(bits//2,32);bf,bh=traffic(bits//2,128)
            self.assertEqual((f-bf,h-bh),(18<<20,27*(1<<19)))

    def test_development_bound_uses_all_sixteen_blocks(self):
        b=np.ones((64,64));a=b.copy();a[-4:]+=.1
        d=quality_delta(a,b,64)
        self.assertAlmostEqual(d["ratio"],np.exp(.1/16))
        self.assertGreater(d["upper95_ratio"],d["ratio"])

    def test_w4_anchor_unchanged_and_child_errors_bounded_at_zeros_and_maxima(self):
        w=np.tile(np.linspace(-7,7,128,dtype="f4"),(128,1));w[0]=0
        np.testing.assert_array_equal(interval(w,2),dense_weight(w,2))
        for d,tol in ((3,.125),(4,.03125)):
            y=interval(w,d)
            self.assertLessEqual(abs(y-w).max(),tol+1e-5)
            np.testing.assert_array_equal(y[0],0)
            self.assertTrue(np.all(np.signbit(y[1])==np.signbit(w[1])))

    def test_separate_rtn_has_its_own_scale_and_exact_zero(self):
        w=np.zeros((128,128),dtype="f4");w[:,0]=31;w[:,1]=-2
        np.testing.assert_array_equal(rtn(w,6),w)
