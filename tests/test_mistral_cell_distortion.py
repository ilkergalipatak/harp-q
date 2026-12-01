import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe
from harpq.mistral_cells import encode


class Distortion(unittest.TestCase):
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
