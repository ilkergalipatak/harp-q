import unittest

import numpy as np
from harpq.middle_purchase import pick, fit_fixed, unpaid, byte_range
from harpq.middle_dual import fixed_dual


class MiddlePurchase(unittest.TestCase):
    def test_paid_mask_and_oracle_are_not_interchangeable(self):
        score = np.array([[4., 4, 2, 1], [2, 1, 4, 4]])
        error = np.array([[1., 0, 4, 9], [5, 3, 1, 0]])
        np.testing.assert_array_equal(pick(score, 1), [[1,0,0,0],[0,0,1,0]])
        np.testing.assert_array_equal(fit_fixed(error[:1], 1), [0,0,0,1])
        self.assertEqual(unpaid(error, pick(error, 2)).tolist(), [1, 1])
        with self.assertRaises(ValueError):
            pick(np.array([[1., np.nan]]), 1)

    def test_low_call_cost_is_independent_per_layer_and_respects_dependencies(self):
        # Two groups per layer, one optional purchase per layer. The first
        # layer never refunds its middle, the second cannot buy a terminal.
        extra = np.array([[3, 3], [7, 11]], dtype=np.int64)
        self.assertEqual(byte_range(1000, extra, 1, 5), (930, 950))

    def test_dual_version_charges_storage_and_never_overpays_an_expensive_low_view(self):
        # If the high record is cheaper, it can still reconstruct the low endpoint.
        s=np.array([100,110,120,130]); low=np.array([40,150,80,70])
        fixed=np.array([False,False,True,True])
        wire, extra=fixed_dual(10_000,s,low,fixed,5)
        self.assertEqual((wire,extra),(9700,190))
