import unittest
from harpq.fallback_history import depth,extents

class CompactHistory(unittest.TestCase):
    def test_parent_depth_and_gate_depth_are_not_the_older_gate_w4_plan(self):
        self.assertEqual(depth('model.layers.0.mlp.gate_proj'),3)
        self.assertEqual(depth('model.layers.0.mlp.down_proj'),2)
        self.assertEqual(depth('model.layers.24.mlp.down_proj'),3)
        self.assertEqual(depth('model.layers.31.self_attn.o_proj'),4)
        self.assertEqual(depth('model.layers.4.mlp.up_proj'),2)
        with self.assertRaises(ValueError):depth('model.layers.33.mlp.down_proj')

    def test_extents_require_exact_quota_and_never_charge_holes(self):
        ids=list(range(56))+list(range(112,168))
        self.assertEqual(extents(ids),[(0,12288),(12288,56*65536),(12288+112*65536,56*65536)])
        for bad in (ids[:-1],ids[:-1]+[0],ids[:-1]+[224]):
            with self.assertRaises(ValueError):extents(bad)
