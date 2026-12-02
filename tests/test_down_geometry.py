import unittest
import numpy as np
from harpq.down_geometry import compare,metrics


class DownGeometry(unittest.TestCase):
    def test_cross_term_can_cancel_and_diagonal_is_not_total_error(self):
        # one layer, three windows; a candidate's two partition errors cancel
        old=np.broadcast_to(np.array([1,1,0,2,1,1,4,2,1,5.]),(1,3,10)).copy()
        new=old.copy();new[:,:,2]=-1.5;new[:,:,3]=.5
        s=compare(old,new,draws=20)
        self.assertAlmostEqual(s['ratio'],.25)
        self.assertEqual(s['terms'],dict(unpaid_diag=0.,paid_diag=0.,unpaid_offdiag=0.,paid_offdiag=0.,cross=-.75))
        self.assertEqual(s['ci95'],[.25,.25])
        bad=new.copy();bad[:,:,3]=1
        with self.assertRaises(ValueError):metrics(bad)

    def test_equal_layer_weight_not_a_pooled_norm(self):
        old=np.zeros((2,4,10));old[0]=[2,1,0,3,2,1,6,3,1,9]
        old[1]=100*old[0]
        new=old.copy();new[0,:,:9]*=2;new[1,:,:9]*=.5
        r=compare(old,new,draws=20)
        self.assertAlmostEqual(r['ratio'],1.25);self.assertLess(r['pooled_ratio'],.52)
