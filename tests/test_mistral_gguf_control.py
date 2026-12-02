import unittest

import numpy as np

from harpq.mistral_gguf_control import layout, hf_row_order, agreement


class SameWeightControl(unittest.TestCase):
    def test_inventory_is_bijective(self):
        spec = layout()
        self.assertEqual(len(spec), 291)
        self.assertEqual(len({v[0] for v in spec.values()}), 291)
        self.assertEqual(spec['model.layers.31.self_attn.k_proj'], ('blk.31.attn_k.weight', (1024,4096), 8))
        self.assertEqual(spec['model.layers.0.mlp.down_proj'], ('blk.0.ffn_down.weight', (4096,14336), 0))

    def test_rotary_interleave_is_undone_per_head_not_across_kv_groups(self):
        for heads in (8,32):
            hf = np.arange(heads*128).reshape(heads,128)
            wire = np.stack((hf[:,:64],hf[:,64:]),axis=-1).ravel()
            np.testing.assert_array_equal(wire[hf_row_order(heads*128,heads)],hf.ravel())
        with self.assertRaises(ValueError): hf_row_order(1024,32)

    def test_small_mean_must_not_hide_token_disagreement(self):
        zero=np.ones((64,64)); top=np.zeros((64,64),dtype='u2')
        altered=zero.copy(); altered[:,16::2]+=.1; altered[:,17::2]-=.1
        self.assertFalse(agreement(altered,zero,top,top)['pass'])
        diff=top.copy(); diff[:,20:22]=1
        self.assertFalse(agreement(zero,zero,diff,top)['pass'])
        altered=zero.copy(); altered[:,:16]=4
        self.assertTrue(agreement(altered,zero,top,top)['pass'])
