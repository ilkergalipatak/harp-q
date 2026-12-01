import unittest
import numpy as np

from harpq.physical_cohort import forecast


class PolicyFloor(unittest.TestCase):
    def test_oracle_mixes_within_strata_but_never_claims_success(self):
        from harpq.physical_cohort import window_policy_floor
        q=np.full(64,3.0);dyn=q+np.tile([0.2,-0.1],32);fixed=q+np.tile([-0.1,0.2],32)
        r=window_policy_floor(dyn,fixed,q)
        self.assertEqual(r['strict_dynamic_fixed_ties'],[32,32,0])
        self.assertEqual(r['oracle'],forecast(np.minimum(dyn,fixed)-q))
        self.assertEqual(r['decision'],'not_ruled_out')
        self.assertLess(r['oracle']['dense_upper_nll'],r['dynamic']['dense_upper_nll'])

    def test_floor_can_exclude_every_chooser_even_allowing_physical_drift(self):
        from harpq.physical_cohort import window_policy_floor
        q=np.full(64,2.0);both=q+0.02
        r=window_policy_floor(both,both,q)
        self.assertEqual(r['decision'],'ruled_out')
        self.assertEqual(r['strict_dynamic_fixed_ties'],[0,0,64])
        with self.assertRaises(ValueError):window_policy_floor(both[:-1],both,q)
        with self.assertRaises(ValueError):window_policy_floor(both,both,np.full(64,np.nan))
