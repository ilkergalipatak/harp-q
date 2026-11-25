import unittest
import numpy as np
from harpq.mistral_signal import slices,prefix,fit_rule,choose,assess


class SignalTests(unittest.TestCase):
    def test_fresh_windows_and_split_protection(self):
        n=65536; starts,a=slices(np.arange(n),'fit',[])
        self.assertEqual((starts[0],a.shape),(192,(32,129)))
        with self.assertRaises(ValueError):slices(np.arange(n),'gate',[704+128])

    def test_family_boundaries_not_block_string_prefixes(self):
        a='model.layers.1.self_attn.q_proj';m='model.layers.0.mlp.up_proj'
        self.assertEqual([prefix(k,a) for k in ('attn','mlp','head','w4','w6')],[3,2,3,2,3])
        self.assertEqual([prefix(k,m) for k in ('attn','mlp','head')],[2,3,3])
        self.assertEqual(prefix('head','model.layers.10.self_attn.q_proj'),2)
        with self.assertRaises(ValueError):prefix('attn','lm_head')

    def test_rule_only_uses_scalar_during_inference_and_ignores_weak_splits(self):
        f=np.arange(32,dtype=float);m=np.where(f<16,1.,3.);s=4-m
        r=fit_rule(f,m,s);self.assertEqual(r,dict(low='mid',high='stride',cut=15.5,baseline='mid'))
        self.assertEqual(choose(r,15.5),'mid');self.assertEqual(choose(r,15.6),'stride')
        self.assertIsNone(fit_rule(f,1+m*.001,1+s*.001)['cut'])
        with self.assertRaises(ValueError):choose(r,float('nan'))

    def test_equal_cost_gate_fails_for_constant_or_only_one_beaten_baseline(self):
        f=np.arange(32,dtype=float);m=np.where(f<16,1.,3.);s=4-m
        r=fit_rule(f,m,s);g=assess(r,f,m,s,np.full(32,4.))
        self.assertTrue(g['passed']);self.assertEqual(g['counts'],{'mid':16,'stride':16})
        self.assertFalse(assess(r,f,s,m,np.full(32,4.))['passed'])
        self.assertFalse(assess(fit_rule(f,m,m),f,m,s,np.full(32,4.))['passed'])
