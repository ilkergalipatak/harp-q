import unittest
import numpy as np


class NativeDigitPartition(unittest.TestCase):
    def test_zero_weight_ties_return_the_canonical_contiguous_layout(self):
        from harpq.native_digit_partition import solve
        groups,c = solve(np.zeros(16))
        np.testing.assert_array_equal(groups,np.arange(16).reshape(4,4))
        np.testing.assert_array_equal(c,[1.5,5.5,9.5,13.5])

    def test_four_heavy_adjacent_symbols_can_be_exact_even_without_a_child(self):
        from harpq.native_digit_partition import solve, lookup
        weights=np.zeros(16)
        weights[:4]=[13.,7.,11.,5.]
        groups,c=solve(weights)
        self.assertEqual(c.dtype,np.dtype("<f2"))
        ids=lookup(groups)
        self.assertTrue(np.array_equal(np.sort(groups.ravel()),np.arange(16)))
        np.testing.assert_array_equal(groups[ids//4,ids%4],np.arange(16))
        np.testing.assert_array_equal(c[ids[:4]//4],np.arange(4))
        with self.assertRaises(ValueError):
            solve(weights-1)

    def test_affine_bucket_has_an_explicit_zero_step_and_exact_boundaries(self):
        from harpq.native_digit_partition import affine_bucket
        np.testing.assert_array_equal(affine_bucket([0,1,1,2,1],[3,1.99,2,28,80]),[0,0,1,7,7])
        with self.assertRaises(ValueError):
            affine_bucket([1],[-1])
