import unittest
import numpy as np
from harpq.mixtral_depth import layer_keys, depth_summary
from harpq.mixtral_plan import FIRST, block_tensors


class DepthTest(unittest.TestCase):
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
