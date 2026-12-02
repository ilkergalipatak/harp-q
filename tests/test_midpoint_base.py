import unittest
import numpy as np
from harpq.midpoint_base import shift_pair, replace_words, choose_strength
from harpq.w2_first import encode,decode


class MidpointTests(unittest.TestCase):
    def test_midpoint_exact_after_quantization_and_clipping(self):
        a=np.array([.01,1,0,1],'<f2');b=np.array([.04,3,0,1],'<f2')
        lo,hi=shift_pair(a,b,np.array([.002,100,1,-2.]),1.)
        np.testing.assert_array_equal(lo.astype('f8')+hi.astype('f8'),a.astype('f8')+b.astype('f8'))
        self.assertEqual((lo[1],hi[1]),(.5,3.5));self.assertGreater(hi[0],b[0])
        with self.assertRaises(ValueError):shift_pair(b,a,np.zeros(4),1.)
        with self.assertRaises(ValueError):shift_pair(a,b,np.full(4,np.nan),1.)

    def test_changed_base_leaves_every_higher_prefix_bit_exact(self):
        w=np.random.default_rng(44).normal(size=(128,128)).astype('f4')
        p=encode(w,'t',np.array([[.1,.3,.6,.9],[.05,.3,.6,.9]],'<f4'))
        a,b=np.frombuffer(p[0],'<f2',count=256).reshape(2,128)
        new=replace_words(p[0],128,*shift_pair(a,b,np.full(128,.08),.5))
        self.assertEqual(new[512:],p[0][512:]);self.assertFalse(np.array_equal(decode([new],'t',128),decode(p[:1],'t',128)))
        for h in (2,3,4):np.testing.assert_array_equal(decode([new,*p[1:h]],'t',128),decode(p[:h],'t',128))
        with self.assertRaises(ValueError):replace_words(p[0],128,a,b+1)

    def test_choose_only_on_first_eight_confirm_separately(self):
        old=np.ones(16);a=old.copy();b=old.copy();a[:8]-=.1;b[:8]-=.01;b[8:] -= .6
        self.assertEqual(choose_strength(old,a,b),('half',False))
        a[8:] -= .02
        self.assertEqual(choose_strength(old,a,b),('half',True))

    def test_causal_interventions_require_breadth_and_are_capped(self):
        from harpq.midpoint_base import GROUPS,select_groups,applies
        old=np.ones(16);loss={g:old.copy() for g in GROUPS}
        for g in GROUPS[:6]:loss[g]-=.02
        loss[GROUPS[-1]][:8]-=.3
        self.assertEqual(select_groups(old,loss),sorted(GROUPS[:6])[:4])
        self.assertTrue(applies('model.layers.3.mlp.up_proj',['b0-up']))
        self.assertFalse(applies('model.layers.4.mlp.up_proj',['b0-up']))
        self.assertFalse(applies('model.layers.3.mlp.down_proj',['b0-up']))
