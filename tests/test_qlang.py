import unittest
import numpy as np
from harpq.qlang import depth,compare,layout,static_plan,diagnostic_depth,factor_effects


class LanguageGate(unittest.TestCase):
    def test_factor_interaction_is_signed_on_the_same_windows(self):
        v=np.linspace(1,3,64)
        r=factor_effects(dict(control=v,gate=v-.03,down=v+.01,both=v-.04),v-.02)
        self.assertAlmostEqual(r["interaction"]["delta_nll"],-.02)
        self.assertAlmostEqual(r["against_control"]["gate"]["delta_nll"],-.03)
        self.assertAlmostEqual(r["against_external"]["both"]["delta_nll"],-.02)

    def test_factorial_changes_only_one_named_feedforward_projection_per_factor(self):
        roles=["self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
        for arm,wanted in (("control",[4,2,3,3]),("gate",[4,3,3,3]),("down",[4,2,3,4]),("both",[4,3,3,4])):
            self.assertEqual([diagnostic_depth("model.layers.0."+r,arm) for r in roles],wanted)
        with self.assertRaises(ValueError):diagnostic_depth("model.layers.1.mlp.gate_proj","adjusted")

    def test_fixed_pages_are_ranked_after_permutation_and_ranks_are_stable(self):
        p=np.array([4,5,6,7,0,1,2,3,8,9,10,11],dtype="<u2")
        energy=np.array([2]*4+[1]*4+[2]*4,dtype="f8")
        np.testing.assert_array_equal(static_plan(energy,p,2),[1,2])
        inv=layout(p,static_plan(energy,p,2),12,2)
        np.testing.assert_array_equal(np.repeat([False,True,True],4)[inv],
                                      [True]*4+[False]*4+[True]*4)
        with self.assertRaises(ValueError):layout(p,np.array([1,1],dtype="<u2"),12,2)
        with self.assertRaises(ValueError):layout(p[::-1]*0,np.array([1,2],dtype="<u2"),12,2)

    def test_non_up_precisions_unchanged_between_comparators(self):
        for arm in ("base","static","dynamic","full","fit"):
            self.assertEqual([depth(n,arm) for n in ("model.layers.2.self_attn.v_proj",
                "model.layers.2.mlp.gate_proj","model.layers.2.mlp.down_proj")],[4,2,3])
        self.assertEqual(depth("model.layers.2.mlp.up_proj","base"),2)
        self.assertEqual(depth("model.layers.2.mlp.up_proj","dynamic"),3)
        with self.assertRaises(ValueError):depth("model.layers.2.mlp.up_proj","tuned")

    def test_both_external_equivalence_and_causal_advantage_required(self):
        data={n:np.ones(64)*v for n,v in (("dynamic",3.0),("external",3.001),("static",3.004),
                                           ("base",3.03),("full",2.998))}
        self.assertTrue(compare(data)["passed"])
        data["external"]-=.04
        self.assertFalse(compare(data)["passed"])
