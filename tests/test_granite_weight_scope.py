import unittest
import numpy as np
from harpq.granite_weight_scope import experts,effects


class WeightScope(unittest.TestCase):
    def test_paired_attribution_sums_and_cancels_common_history_shift(self):
        from harpq.granite_weight_scope import history_contrast
        cold={k:np.full((64,64),v) for k,v in dict(B=2.,E=3.,S=4.,Q=5.).items()}
        warm={k:v+5-(.5 if k in 'EQ' else 0) for k,v in cold.items()}
        r=history_contrast(cold,warm)
        self.assertEqual(r['expert'],dict(delta=-.5,upper95=-.5))
        self.assertEqual(r['shared'],dict(delta=0.,upper95=0.))
        with self.assertRaises(ValueError):history_contrast(cold,dict(warm,B=warm['B'].T[:32]))

    def test_past_score_rejects_shift_even_with_correct_length(self):
        from harpq.granite_weight_scope import validated_scores
        ids=np.arange(73)[None,:].repeat(64,axis=0)
        rec=np.zeros((64,64),dtype=[('target','<i4'),('pred','<i4'),('loss','<f8')]);rec['target']=ids[:,9:]
        self.assertEqual(validated_scores(rec,ids).shape,(64,64))
        rec['target']=ids[:,8:-1]
        with self.assertRaises(ValueError):validated_scores(rec,ids)

    def test_router_is_shared_all_three_expert_arrays_are_not(self):
        names=experts()
        self.assertEqual(len(names),72)
        self.assertIn('blk.23.ffn_down_exps.weight',names)
        self.assertNotIn('blk.0.ffn_gate_inp.weight',names)

    def test_interaction_is_split_and_not_counted_twice(self):
        r=effects(dict(B=1.,E=1.1,S=1.3,Q=1.8))
        self.assertAlmostEqual(r['expert'],.3);self.assertAlmostEqual(r['shared'],.5)
        self.assertAlmostEqual(r['interaction'],.4)
        self.assertAlmostEqual(r['expert']+r['shared'],r['total'])
        self.assertIsNone(r['dominant'])
        self.assertIsNone(effects(dict(B=1.,E=.8,S=1.8,Q=1.6))['dominant'])
