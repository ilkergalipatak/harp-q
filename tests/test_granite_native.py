import unittest
import numpy as np
from harpq.granite_native import check_routing,inventory_lines,check_routing_controls


class NativeGraniteTests(unittest.TestCase):
    def test_precision_sets_not_within_tier_order_define_admission(self):
        a=np.arange(8)[None,:]
        self.assertTrue(check_routing(a,a[:,[1,0,3,2,4,5,7,6]])[0])
        self.assertFalse(check_routing(a,a[:,[2,1,0,3,4,5,6,7]])[0])
        with self.assertRaises(ValueError):check_routing(a,np.zeros((1,8),int))

    def test_incomplete_index_must_not_reach_native_worker(self):
        with self.assertRaises(ValueError):list(inventory_lines({}))

    def test_tie_selftest_rejects_stable_sort_substitution(self):
        measured=[[7,6,4,5,1,0,2,3],[23,20,14,17,5,2,8,11]]
        check_routing_controls(measured)
        with self.assertRaises(ValueError):check_routing_controls([list(range(8)),measured[1]])
