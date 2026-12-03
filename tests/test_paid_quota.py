import unittest
import numpy as np
from harpq.paid_quota import gain_estimate, with_quotas


class PaidQuota(unittest.TestCase):
    def test_group_prior_is_modulated_by_paid_current_energy_only(self):
        current=np.array([[[20.,7.,0.],[10.,0.,2.]]])
        out=gain_estimate(np.array([[3.,4.,5.]]),np.array([[10.,0.,1.]]),current)
        np.testing.assert_array_equal(out,[[[6.,4.,0.],[3.,4.,10.]]])

    def test_extreme_quotas_and_deterministic_tie(self):
        score=np.ones((3,2,3));m=with_quotas(score,np.array([0,1,3]))
        self.assertFalse(m[0].any());self.assertTrue(m[2].all())
        np.testing.assert_array_equal(m[1],[[1,0,0],[1,0,0]])
        with self.assertRaises(ValueError):with_quotas(score,np.array([0,1,4]))
