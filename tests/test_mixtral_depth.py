import unittest
import numpy as np
from harpq.mixtral_depth import layer_keys, depth_summary
from harpq.mixtral_plan import FIRST, block_tensors


class DepthTest(unittest.TestCase):
    def test_retention_audit_accounts_for_each_request_and_resets_at_layer_boundary(self):
        from harpq.mixtral_depth import compulsory_reads
        extent=('harpq_extent',5,7,0,4096); other=('harpq_extent',5,8,0,4096)
        begin=('harpq_moe_begin',32,0); seen=set()
        self.assertEqual(list(compulsory_reads([begin,extent,extent,other],seen,[3,1,8192])),[begin,extent,other])
        self.assertEqual(list(compulsory_reads([extent],seen,[1,1,0])),[])
        with self.assertRaises(ValueError):list(compulsory_reads([extent],set(),[1,1,0]))
    def test_extension_uses_block_two_not_zero_as_baseline(self):
        from harpq.mixtral_depth import extended_summary
        high=np.ones((5,8,56)); mixed=high.copy()
        mixed[0]+=.5; mixed[2]+=.125; mixed[3]+=.08; mixed[4]+=.25
        r=extended_summary(mixed,high)
        self.assertEqual(r['net']['interval'],[.125,.125])
        self.assertEqual(r['direction'],'increase')
        self.assertLess(r['adjacent'][2]['mean'],0)

    def test_new_contexts_reject_repeated_old_text_and_wrong_offsets(self):
        from harpq.mixtral_depth import fresh_tokens,STARTS
        corpus=np.random.default_rng(87).integers(0,32000,334660)
        starts=[3000+5000*i for i in range(64)]
        old=np.stack([corpus[i:i+65] for i in starts])
        self.assertEqual(fresh_tokens(corpus,starts,old).shape,(9,62))
        with self.assertRaises(ValueError):fresh_tokens(corpus,starts,old[::-1])
        corpus[STARTS[1]:STARTS[1]+12]=old[1,:12]
        with self.assertRaises(ValueError):fresh_tokens(corpus,starts,old)

    def test_layer_inventory_cannot_substitute_block_zero_or_third_shard(self):
        second='model-00002-of-00019.safetensors'
        keys=sorted(block_tensors(1))
        m={k:(FIRST if j<19 else second) for j,k in enumerate(keys)}
        selected=layer_keys(m,1)
        self.assertEqual(set(selected),block_tensors(0))
        self.assertEqual(set(selected.values()),set(keys))
        for bad in ({**m,keys[-1]:'third'},dict(list(m.items())[:-1])):
            with self.assertRaises(ValueError):layer_keys(bad,1)

    def test_depth_is_paired_across_layers_not_token_time(self):
        high=np.ones((3,8,56))
        mixed=high+np.arange(8)[None,:,None]/16
        mixed[1]+=0.25
        mixed[2]+=0.125
        out=depth_summary(mixed,high)
        self.assertEqual(out['net']['interval'],[.125,.125])
        self.assertEqual(out['adjacent'][1]['mean'],-.125)
        self.assertEqual(out['direction'],'increase')
        with self.assertRaises(ValueError):depth_summary(mixed[:,:7],high)

    def test_depth_can_shrink_or_have_no_clear_direction(self):
        high=np.ones((3,8,56));mixed=high.copy()
        mixed[2,:,::2]-=.25
        self.assertEqual(depth_summary(mixed,high)['direction'],'decrease')
        mixed[2,:4,::2]+=.5
        result=depth_summary(mixed,high)
        self.assertEqual(result['direction'],'uncertain')
        self.assertEqual(result['net']['mean'],0.)
        self.assertLess(result['net']['interval'][0],0.)
        self.assertGreater(result['net']['interval'][1],0.)
