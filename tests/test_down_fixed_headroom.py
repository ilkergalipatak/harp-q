import unittest
import numpy as np
from harpq.down_fixed_headroom import decode_tape, coupled, headroom


class FixedDown(unittest.TestCase):
    def test_ordered_physical_bands_return_to_original_up_channels(self):
        ids=np.array([[[2,0]]],'<u2');p=np.array([4,3,1,0,2,5])
        order,mask=decode_tape(ids.tobytes(),(1,1,2),3,2,p)
        self.assertEqual(order.tolist(),[[[2,0]]])
        np.testing.assert_equal(np.flatnonzero(mask),[2,3,4,5])
        for raw in (ids.tobytes()[:-1],np.array([3,0],'<u2').tobytes(),bytes(4)):
            with self.assertRaises(ValueError):decode_tape(raw,(1,1,2),3,2,p)

    def test_disjoint_corrections_recover_the_exact_matrix(self):
        x=np.array([1.,2.,3.,4.]);lo=np.zeros((2,4));hi=np.full((2,4),.5)
        ref=np.arange(8).reshape(2,4);keep=np.array([1,0,1,0],bool)
        y=coupled(x,lo,hi,ref,keep)
        np.testing.assert_equal(y['selected'],np.where(keep,ref,lo)@x)
        np.testing.assert_equal(y['omitted'],np.where(keep,hi,ref)@x)
        np.testing.assert_equal(y['selected']+y['omitted']-y['control'],ref@x)

    def test_headroom_uses_window_pairs_not_absolute_ppl(self):
        c=np.full((32,64),2.)
        self.assertEqual(headroom(c,c-.01)['suffix']['direction'],'benefit')
        self.assertEqual(headroom(c,c+.01)['suffix']['direction'],'harm')
        self.assertEqual(headroom(c,c)['suffix']['direction'],'unresolved')
        with self.assertRaises(ValueError):headroom(c,c[:,:63])

    def test_split_is_additive_in_nats_and_compares_contributions_directly(self):
        from harpq.down_fixed_headroom import split
        a=np.full((32,64),3.)
        z=split(a,a-.01,a-.03,a-.05)['suffix']
        self.assertAlmostEqual(z['selected_mnat'][0],-15)
        self.assertAlmostEqual(z['omitted_mnat'][0],-35)
        self.assertAlmostEqual(z['selected_minus_omitted_mnat'][0],20)
        self.assertAlmostEqual(z['interaction_mnat'][0],-10)
