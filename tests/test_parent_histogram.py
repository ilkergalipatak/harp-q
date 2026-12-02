import unittest
import numpy as np


class ParentHistogram(unittest.TestCase):
    def test_lookup_uses_only_the_32_high_digits_and_inclusive_boundaries(self):
        from harpq.parent_histogram import cell_ids
        x = np.array([[0]*4+[1]*8+[2]*12+[3]*8,[3]*32],dtype="u1")
        s = cell_ids(x)
        self.assertEqual(s.shape,x.shape)
        # First group sum=56; cell = high*24 + occupancy_bin*3 + sum_bin.
        np.testing.assert_array_equal(s[0,[0,4,12,24]], [8,38,65,86])
        np.testing.assert_array_equal(s[1], np.full(32,95))
        with self.assertRaises(ValueError):
            cell_ids(x.reshape(4,16))

    def test_weighted_fit_backs_off_without_counting_an_absent_child(self):
        from harpq.parent_histogram import fit, errors
        h = np.zeros((4,8,3,4))
        h[1,0,0,[0,3]] = [1,3]
        h[1,1,0,0] = 4
        context, plain = fit(h)
        self.assertEqual(context.dtype,np.dtype("<f2"))
        self.assertEqual(context[1,0,0],2.25)
        self.assertEqual(plain[1],1.125)
        self.assertEqual(context[1,7,1],plain[1])
        self.assertEqual(context[3,7,2],1.5)
        self.assertLess(errors(h,context),errors(h,plain[:,None,None]))
        with self.assertRaises(ValueError):
            fit(h-1)
