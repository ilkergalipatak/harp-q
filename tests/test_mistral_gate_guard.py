import unittest
import numpy as np
from harpq.anchor_packets import _encode_groups,decode_stripe
from harpq.mistral_gate_guard import select_groups


class GateGuard(unittest.TestCase):
    def test_same_group_mask_at_every_prefix_even_with_incompatible_tails(self):
        w=np.tile(np.array([0.,.1,.35,.65,1.,2.,3.,6.5],dtype='f4'),(128,16))
        w[0::3]=0;w[2::3]=-w[2::3]
        scales=np.ones(128,dtype='<f2')
        # Make one scale exact for a whole group across the four prefixes.
        w[1::3]=np.linspace(.04,.07,128,dtype='f4');alt=scales.copy();alt[1::3]=.01;alt[2::3]=.25
        old,new=(_encode_groups(w,s) for s in (scales,alt))
        parts,mask,scores=select_groups(w,old,new)
        self.assertTrue(mask[1::3].all());self.assertFalse(mask[0::3].any());self.assertFalse(mask[2::3].any())
        self.assertTrue((scores[2]<=scores[0]).all())
        for d in range(1,5):
            fixed=decode_stripe(parts[:d],128)
            np.testing.assert_array_equal(fixed,np.where(mask[:,None],decode_stripe(new[:d],128),decode_stripe(old[:d],128)))
            self.assertEqual(len(parts[d-1]),len(old[d-1]))
        self.assertEqual(select_groups(w,old,old)[0],old)
        with self.assertRaises(ValueError):select_groups(w,old[:3],new)
