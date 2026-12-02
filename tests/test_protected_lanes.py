import unittest
import numpy as np
from harpq.protected_lanes import choose, encode, decode


class ProtectedLanes(unittest.TestCase):
    def test_selection_is_fit_only_stable_and_sorted_for_the_wire(self):
        x=np.zeros((2,64),"f4")
        x[0,31]=7
        x[:,16]=[-3,3]
        np.testing.assert_array_equal(choose(x),[[16,31],[0,1]])
        with self.assertRaises(ValueError): choose(x[:,:63])

    def test_non_byte_aligned_fields_roundtrip_and_reject_invalid_lanes(self):
        rows=np.array([[0,31],[2,7],[9,18],[4,15]],"u1")
        raw=encode(rows)
        self.assertEqual(len(raw),5)
        np.testing.assert_array_equal(decode(raw,rows.shape),rows)
        for bad in ([[3,3]],[[31,0]],[[0,32]]):
            with self.assertRaises(ValueError): encode(np.tile(bad,(4,1)))

    def test_middle_is_exact_only_on_paid_lanes_and_terminal_requires_middle(self):
        from harpq.protected_lanes import split, restore
        digits=np.random.default_rng(121).integers(4,size=(8,128),dtype="u1")
        lanes=np.array([[0,31],[15,22],[4,8],[12,21]],dtype="u1")
        mid,tail=split(digits,lanes)
        self.assertEqual((len(mid),len(tail)),(136,120))
        expected=(digits&2).astype("f4")+.5
        for i,(a,b) in enumerate(lanes):
            for j in (a,b): expected[:,32*i+j]=digits[:,32*i+j]
        np.testing.assert_array_equal(restore(mid,None,lanes,digits.shape),expected)
        np.testing.assert_array_equal(restore(mid,tail,lanes,digits.shape),digits)
        for bad in (None,mid[:-1]):
            with self.assertRaises(ValueError): restore(bad,tail,lanes,digits.shape)
