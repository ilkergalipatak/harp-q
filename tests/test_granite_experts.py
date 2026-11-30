import unittest
from harpq.granite_experts import offsets, expert_indices


class GraniteExpertsTests(unittest.TestCase):
    def test_top_eight_are_consumed_in_expert_order_with_noncontiguous_slices(self):
        ids = [0,3,4,7,10,13,30,31]
        self.assertEqual(expert_indices([int(i in ids) for i in range(32)]),ids)
        self.assertEqual(offsets(480, [32,1024,512], 31), (480+31*1048576,1048576))
        with self.assertRaises(ValueError):
            expert_indices([2]*4+[0]*28)
        with self.assertRaises(ValueError):
            offsets(0,[32,1024,512],32)
