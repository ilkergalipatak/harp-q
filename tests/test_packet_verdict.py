import unittest

from harpq.packet_verdict import paired_result


class PacketVerdict(unittest.TestCase):
    def test_identical_map_is_not_a_win_even_if_summation_rounds_down(self):
        self.assertEqual(paired_result([(3,3)]*32,3,1.9,1.9000000000000001),'same-map')
        with self.assertRaises(ValueError):paired_result([(3,3)]*32,3,1.7,1.9)
        self.assertEqual(paired_result([(2,4)]*32,3,1.7,1.9),'win')
