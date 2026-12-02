import unittest
import numpy as np
from harpq.v4_unpaid_scale import refit


class UnpaidScaleTest(unittest.TestCase):
    def test_only_nonzero_weighted_examples_and_rounded_old_slots(self):
        phi=np.array([[1.,0.],[1.,0.],[0.,7.]])
        scale=np.array([1.,0.],'<f2');y=np.array([4.,-30.,9.])
        s=refit(phi,scale,y,np.array([1.,0.,0.]))
        self.assertEqual(s.dtype,scale.dtype);self.assertEqual(s.tolist(),[1.125,0.])
        np.testing.assert_array_equal(refit(phi,scale,y,np.zeros(3)),scale)
        with self.assertRaises(ValueError):refit(phi,scale,y,np.array([-1.,0.,0.]))
