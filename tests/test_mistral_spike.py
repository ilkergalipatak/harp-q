from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mistral_spike import common_case, projection_family, target_spans, effects


class SpikeTests(unittest.TestCase):
    def test_shared_decision_includes_prompt_and_five_previous_outputs_only(self):
        prompt = [1, 801]
        lo, hi = [1, 2, 3, 4, 5, 13], [1, 2, 3, 4, 5, 21984]
        self.assertEqual(common_case(prompt,lo,hi), prompt + lo[:5])
        for bad in ([0, 2, 3, 4, 5, 13], lo[:5], hi):
            with self.assertRaises(ValueError):
                common_case(prompt,bad,hi)

    def test_span_clipping_keeps_the_prefix_history_of_each_layer(self):
        steps = [dict(columns=3,w6_layers=[0]),dict(columns=2,w6_layers=[1])]
        self.assertEqual(target_spans(0,steps,5,4),[(0,3,3),(3,4,2)])
        self.assertEqual(target_spans(1,steps,5,3),[(0,3,2)])
        with self.assertRaises(ValueError):
            target_spans(0,steps,5,6)

    def test_attention_and_mlp_are_disjoint_exact_projection_sets(self):
        self.assertEqual(projection_family('model.layers.31.self_attn.v_proj'),'attention')
        self.assertEqual(projection_family('model.layers.0.mlp.gate_proj'),'mlp')
        for bad in ('model.layers.32.mlp.up_proj','model.layers.0.mlp.q_proj','lm_head'):
            with self.assertRaises(ValueError):
                projection_family(bad)

    def test_non_additive_factorial_keeps_interaction(self):
        z=effects({'OO':-10.,'QO':-6.,'OQ':-7.,'QQ':3.})
        self.assertEqual(z,dict(attention=4.,mlp=3.,interaction=6.,total=13.))
