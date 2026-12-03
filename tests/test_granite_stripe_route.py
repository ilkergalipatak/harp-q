import unittest
import numpy as np
from harpq.granite_stripe_route import pick, rows_for, runs


class StripeRoute(unittest.TestCase):
    def test_pair_gate_and_up_and_tie_order(self):
        self.assertEqual(pick([0,0,1,3,9,0,0,0], 0), (0,3,4,7))
        self.assertEqual(pick([0]*8, 1), (0,1,2,3))
        with self.assertRaises(ValueError): pick([np.nan]*8, 1)

    def test_equal_optional_payload_and_contiguous_io(self):
        choice=(0,3,4,7)
        for arm,nbytes in (("A",0),("B",786432),("C",786432)):
            charge=sum(len(rows_for(arm,k,choice))*(32768+16384) for k in range(8))
            self.assertEqual(charge,nbytes)
        self.assertEqual(runs(choice),[(0,1),(3,2),(7,1)])
        self.assertEqual(runs(range(8)),[(0,8)])
        with self.assertRaises(ValueError): runs([1,1])
