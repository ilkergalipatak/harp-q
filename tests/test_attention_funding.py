import unittest
from harpq.attention_funding import attention_depth,group_count


class AttentionFunding(unittest.TestCase):
    def test_swap_prices_only_registered_prefixes_and_causal_groups(self):
        for arm,k,depths in [('w6-23',23,[3]*4),('qo-21',21,[3,4,4,3]),
                             ('w8-23',23,[4]*4),('w8-8',8,[4]*4),('w6-full',112,[3]*4)]:
            self.assertEqual(group_count(arm),k)
            self.assertEqual([attention_depth(arm,'model.layers.7.self_attn.'+n+'_proj') for n in 'qkvo'],depths)
        for arm,n in [('w6-24','model.layers.0.self_attn.k_proj'),('w6-23','model.layers.0.mlp.up_proj')]:
            with self.assertRaises(ValueError):attention_depth(arm,n)
