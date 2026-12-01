import unittest
import numpy as np


class Effects(unittest.TestCase):
    def test_disjoint_groups_distinguish_suffix_order_and_active_set(self):
        from harpq.granite_routing_effects import classify
        a=np.tile(np.arange(8),(5,2,1));b=a.copy()
        b[1,0,:2]=[1,0]; b[2,1,:3]=[2,1,0]
        b[3,0,-1]=9; b[4,0,:3]=[2,1,0];b[4,1,-1]=9
        np.testing.assert_array_equal(classify(a,b),range(5))
        b[0,0,0]=7
        with self.assertRaises(ValueError):classify(a,b)

    def test_symmetric_effects_sum_per_target_even_for_interaction(self):
        from harpq.granite_routing_effects import contrast
        x=np.linspace(1,2,4096).reshape(64,64)
        a=contrast(dict(MM=x,MC=x+.02,CM=x-.04,CC=x-.01))
        for name,expected in dict(weight=-.035,router=.025,interaction=.01,total=-.01).items():
            self.assertAlmostEqual(a[name]["mean"],expected)
            np.testing.assert_allclose(a[name]["ci95"],[expected]*2)
