import unittest
from harpq.mixtral_plan import block_tensors, block_shards


class MixtralPlanTests(unittest.TestCase):
    def test_block_0_includes_router_all_experts_both_norms_and_attention(self):
        names=block_tensors(0)
        self.assertEqual(len(names),31)
        self.assertEqual(sum('.experts.' in n for n in names),24)
        self.assertIn('model.layers.0.block_sparse_moe.gate.weight',names)
        sources={n:'part1' for n in names}
        sources.update({n:'part2' for n in block_tensors(10)})
        self.assertEqual(block_shards(sources,0),['part1'])
        del sources['model.layers.0.block_sparse_moe.experts.7.w3.weight']
        with self.assertRaises(ValueError):block_shards(sources,0)

    def test_reject_unexpected_block_member_or_invalid_block(self):
        with self.assertRaises(ValueError):block_tensors(True)
        with self.assertRaises(ValueError):block_tensors(32)
        data={n:'part1' for n in block_tensors(0)}
        data['model.layers.0.unmapped.weight']='part1'
        with self.assertRaises(ValueError):block_shards(data,0)
