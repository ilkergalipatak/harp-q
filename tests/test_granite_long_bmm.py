import unittest
import numpy as np
from harpq.granite_bmm import reduce_lanes,triple_batches


class BmmTests(unittest.TestCase):
    def test_real_cancellation_distinguishes_lane_order_and_odd_lengths(self):
        row=np.array([[2**22,.03125,-(2**22)]],dtype="f4")
        self.assertEqual(reduce_lanes(row,1,"strided","half").item(),0)
        self.assertEqual(reduce_lanes(row,2,"strided","half").item(),.03125)
        np.testing.assert_array_equal(reduce_lanes(np.ones((2,13),"f4"),4,"contiguous","adjacent"),[13,13])
        with self.assertRaises(ValueError):reduce_lanes(row,3,"strided","half")

    def test_virtual_zero_lanes_may_change_association_without_new_tokens(self):
        row=np.array([[2**22,0,0,-2**22,.03125]],"f4")
        self.assertEqual(reduce_lanes(row,2,"contiguous","half",pad_power=True).item(),.03125)
        self.assertEqual(reduce_lanes(row,2,"contiguous","half").item(),0)

    def test_triples_are_measured_exactly_once_without_changing_live_bmm_geometry(self):
        chunks=list(triple_batches(24));rows=[row for group in chunks for row in group]
        self.assertEqual(len(set(rows)),2024);self.assertEqual(len(rows),2024)
        self.assertTrue(all(len(group)*3<=16*64 for group in chunks))
        self.assertEqual(rows[0],(0,1,2));self.assertEqual(rows[-1],(21,22,23))
