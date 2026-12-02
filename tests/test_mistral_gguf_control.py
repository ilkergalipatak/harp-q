import unittest

import numpy as np

from harpq.mistral_gguf_control import layout, hf_row_order, agreement


class SameWeightControl(unittest.TestCase):
    def test_replay_receipt_binds_content_not_transient_unit(self):
        from harpq.mistral_gguf_control import inventory_digest
        a={'a':['one','F32',1,'1'*64],'b':['two','Q4_K',4,'2'*64]}
        self.assertEqual(inventory_digest(a),inventory_digest(dict(reversed(list(a.items())))))
        changed={**a,'a':['one','F32',1,'3'*64]}
        self.assertNotEqual(inventory_digest(a),inventory_digest(changed))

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

    def test_factorial_shares_interactions_without_double_counting(self):
        from harpq.mistral_gguf_control import breakdown, ARMS
        panel={k:np.full((64,64),1+.01*k[0]+.03*k[1]+.06*k[0]*k[1]) for k in ARMS}
        v=breakdown(panel)
        self.assertAlmostEqual(v['aux']['shapley_nats'],.04)
        self.assertAlmostEqual(v['attention']['shapley_nats'],.06)
        self.assertAlmostEqual(v['ffn']['shapley_nats'],0)
        self.assertAlmostEqual(v['aux']['at_q_nats'],.01)
        self.assertAlmostEqual(v['aux']['at_h_nats'],.07)
        del panel[(0,0,0)]
        with self.assertRaises(ValueError):breakdown(panel)

    def test_ffn_factorial_uses_incumbent_attention_and_independent_roles(self):
        from harpq.mistral_gguf_control import conventional_ffn
        for k,expected in [('000',(True,True,True)),('101',(False,True,False)),('111',(False,False,False))]:
            names=['model.layers.8.mlp.'+v+'_proj' for v in ('gate','up','down')]
            self.assertEqual(tuple(conventional_ffn(n,k) for n in names),expected)
            self.assertFalse(conventional_ffn('model.layers.8.self_attn.q_proj',k))
