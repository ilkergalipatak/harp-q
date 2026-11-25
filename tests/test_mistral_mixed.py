import unittest
import numpy as np
from harpq.mistral_mixed import choose_blocks, frozen_windows, precision, stage_costs


class MixedTests(unittest.TestCase):
    def test_live_budget_uses_proven_residency_only_and_never_rounds_up(self):
        from harpq.mistral_mixed import budget_arm
        tiers=('w4','cal8','cal16','w6')
        self.assertEqual(budget_arm(4<<30,False,tiers),('cal8',4270325760))
        self.assertEqual(budget_arm(4<<30,True,tiers),('cal16',4241489920))
        self.assertEqual(budget_arm(4241489919,True,tiers)[0],'cal8')
        self.assertEqual(budget_arm(3795845120,False,tiers)[0],'w4')
        with self.assertRaises(ValueError): budget_arm(3795845119,False,tiers)

    def test_never_silent_fallback_to_noneligible_precision(self):
        from harpq.mistral_mixed import budget_arm
        self.assertEqual(budget_arm(4<<30,False,['w4','cal16'])[0],'w4')
        self.assertEqual(budget_arm(4<<30,True,['w4','cal16'])[0],'cal16')
        for tiers in ([],['w6'],['wrong'],['w4','w4']):
            with self.assertRaises(ValueError): budget_arm(4<<30,False,tiers)
    def test_improving_only_over_w4_fails_matched_budget_gate(self):
        from harpq.mistral_mixed import paired_quality
        baseline=np.full(32,5.0)
        stride=np.full(32,2.0)
        self.assertFalse(paired_quality(np.full(32,3.0),stride,baseline)['passed'])
        result=paired_quality(np.full(32,1.9),stride,baseline)
        self.assertTrue(result['passed']);self.assertEqual(result['wins_vs_stride'],32)
    def test_runtime_schedule_restores_state_even_on_interruption(self):
        from types import SimpleNamespace
        from harpq.mistral_mixed import block_schedule
        class Layer:
            def register_forward_pre_hook(self,callback):
                self.hook=callback
                return SimpleNamespace(remove=lambda:setattr(self,'hook',None))
        layers=[Layer() for _ in range(32)]
        state=SimpleNamespace(prefix=1)
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with block_schedule(layers,state,[10]):
                layers[10].hook(None,());self.assertEqual(state.prefix,3)
                layers[1].hook(None,());self.assertEqual(state.prefix,2)
                raise RuntimeError('interrupted')
        self.assertEqual(state.prefix,1)
        self.assertTrue(all(x.hook is None for x in layers))
        for bad in ([1,1],[32],[-1],[True]):
            with self.assertRaises(ValueError):
                with block_schedule(layers,state,bad): pass

    def test_largest_reduction_not_largest_original_error(self):
        a=np.ones((32,16)); b=a.copy()
        a[0]=99; b[0]=99
        a[17:]=4; a[31]=12
        result=choose_blocks(a,b,8)
        self.assertEqual(result, [17,18,19,20,21,22,23,31])
        b[0,1]=np.nan
        with self.assertRaises(ValueError): choose_blocks(a,b,8)

    def test_frozen_midpoints_and_disjoint_targets(self):
        starts,rows=frozen_windows(np.arange(10000),32)
        self.assertEqual(rows.shape,(32,129))
        self.assertTrue(np.all(np.diff(starts)>=129))
        np.testing.assert_array_equal(rows[:,0],starts)
        self.assertGreater(starts[0],0); self.assertLess(starts[-1]+128,9999)
        with self.assertRaises(ValueError): frozen_windows(np.arange(50),16)

    def test_layer_map_not_text_prefix(self):
        self.assertEqual(precision('model.layers.1.mlp.up_proj',[1]),3)
        self.assertEqual(precision('model.layers.10.mlp.up_proj',[1]),2)
        with self.assertRaises(ValueError): precision('lm_head',[1])

    def test_actual_layout_cost_not_nominal_bits(self):
        from harpq.mistral_spec import names
        entries=[]
        for n in names(True)[0]:
            entries.append(dict(id=n,original_shape=[128,128],group_size=128,total_stage_count=4,
                                chunk_tile_columns=1))
        costs=stage_costs(entries)
        self.assertEqual(costs, [(7,7*4372,7*8192)]*32)
        with self.assertRaises(ValueError): stage_costs(entries[:-1])
