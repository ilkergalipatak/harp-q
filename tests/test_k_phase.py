import unittest
from harpq.k_phase import exclusive


class PhaseTests(unittest.TestCase):
    def test_nested_calls_sum_to_whole_forward_without_double_counting(self):
        # direct, auth, inclusive planes, inclusive expansion, inclusive linear
        self.assertEqual(exclusive([[3,2,9,13,18],[0,0,1,5,9]],40),[3,2,5,8,9,13])
        for bad in ([[2,3,4,7,8]],[[0,0,3,2,5]],[[0,0,1,2,45]]):
            with self.assertRaises(ValueError):exclusive(bad,40)
