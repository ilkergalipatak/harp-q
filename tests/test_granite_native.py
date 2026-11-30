import unittest
import numpy as np
from harpq.granite_native import check_routing,inventory_lines


class NativeGraniteTests(unittest.TestCase):
    def test_precision_sets_not_within_tier_order_define_admission(self):
        a=np.arange(8)[None,:]
        self.assertTrue(check_routing(a,a[:,[1,0,3,2,4,5,7,6]])[0])
        self.assertFalse(check_routing(a,a[:,[2,1,0,3,4,5,6,7]])[0])
        with self.assertRaises(ValueError):check_routing(a,np.zeros((1,8),int))

    def test_incomplete_index_must_not_reach_native_worker(self):
        with self.assertRaises(ValueError):list(inventory_lines({}))
