import unittest
import numpy as np
from harpq.v4_unpaid_scale import refit, merge_child


class UnpaidScaleTest(unittest.TestCase):
    def test_rebase_keeps_scale_and_its_32_codewords_together(self):
        a=np.arange(3*34,dtype='u1');b=255-a
        got=np.frombuffer(merge_child(a.tobytes(),b.tobytes(),np.array([False,True,False])),'u1')
        np.testing.assert_array_equal(got[:6],np.r_[a[:2],b[2:4],a[4:6]])
        np.testing.assert_array_equal(got[6:],np.r_[a[6:38],b[38:70],a[70:]])
        for invalid in (np.ones(3),np.zeros(2,bool),np.zeros((1,3),bool)):
            with self.assertRaises(ValueError):merge_child(a.tobytes(),b.tobytes(),invalid)
    def test_only_nonzero_weighted_examples_and_rounded_old_slots(self):
        phi=np.array([[1.,0.],[1.,0.],[0.,7.]])
        scale=np.array([1.,0.],'<f2');y=np.array([4.,-30.,9.])
        s=refit(phi,scale,y,np.array([1.,0.,0.]))
        self.assertEqual(s.dtype,scale.dtype);self.assertEqual(s.tolist(),[1.125,0.])
        np.testing.assert_array_equal(refit(phi,scale,y,np.zeros(3)),scale)
        with self.assertRaises(ValueError):refit(phi,scale,y,np.array([-1.,0.,0.]))
