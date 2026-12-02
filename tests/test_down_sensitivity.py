import unittest
import numpy as np
from harpq.down_sensitivity import modes,use_alt,summary


class Sensitivity(unittest.TestCase):
    def test_worker_direction_never_overwrites_the_side_packet_folder(self):
        from pathlib import Path
        from scripts.score_down_sensitivity import arguments
        a=arguments(['inputs','pack','shared','lib','fit','out','bank','side-packets','maps','vbank','alternate','pin','add'])
        self.assertEqual(a.side,Path('side-packets'))
        self.assertEqual(a.direction,'add')

    def test_every_single_and_contiguous_block_has_an_opposite_background(self):
        for mode in modes():
            for side in ('add','remove'):
                mask=[use_alt(mode,f'model.layers.{i}.mlp.down_proj',side) for i in range(32)]
                self.assertEqual(sum(mask) if side=='add' else 32-sum(mask),0 if mode=='base' else 8 if mode.startswith('b') else 1)
                self.assertFalse(use_alt(mode,'model.layers.0.mlp.up_proj',side))
        self.assertTrue(use_alt('s31','model.layers.31.mlp.down_proj','add'))
        self.assertFalse(use_alt('b3','model.layers.28.mlp.down_proj','remove'))

    def test_centered_simultaneous_interval_for_constant_additive_effect(self):
        # All columns are oriented in the same direction before analysis.
        delta=np.full((2,36,64),.01);delta[:,32:]=.08
        out=summary(delta,np.full(64,.32),np.linspace(-.2,.2,32))
        self.assertAlmostEqual(out['add']['sum_single_minus_full'],0)
        self.assertAlmostEqual(out['remove']['block']['b3']['mean'],.08)
        self.assertEqual(out['same_sign_layers'],32)
        self.assertLess(out['simultaneous_radius'],1e-12)
