import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe
from harpq.mistral_cells import encode


class Distortion(unittest.TestCase):
    def test_weighted_actual_depth_mse_uses_each_layer_once(self):
        from harpq.mistral_cell_distortion import down_summary
        table=np.ones((32,3,9),'f8')
        table[:,:,0]=[1,14336*4096-2,1]
        table[:,:,1:5]=[8,4,2,.5]
        depths=[4 if i in (1,24,29,30) else 3 for i in range(32)]
        v=down_summary(table,depths)
        self.assertEqual(v['count'],32*14336*4096)
        self.assertAlmostEqual(v['change_pct'],100*((28*4+4*.5)/(28*8+4*2)-1))
        with self.assertRaises(ValueError):down_summary(table,depths[:-1])

    def test_anchor_bins_and_signed_error_have_a_scalar_oracle(self):
        from harpq.mistral_cell_distortion import stripe
        w=np.zeros((128,128),'f4');w[:,0]=7;w[:,1]=-2.375;w[:,2]=.25
        old=encode_stripe(w);new=encode(w);v=stripe(w,old,new)
        np.testing.assert_array_equal(v[:,0],[128*126,128,128])
        self.assertEqual(v[1,1],128*.125**2)
        self.assertEqual(v[1,2],0)
        self.assertEqual(v[1,5],-128*.125)
        self.assertEqual(v[1,6],0)
        self.assertEqual(v[0,2],128*.0625**2)
        bad=list(new);bad[1]=bytes(len(new[1]))
        with self.assertRaises(ValueError):stripe(w,old,bad)
