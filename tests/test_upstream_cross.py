import unittest
import numpy as np
from harpq.upstream_cross import ARMS,is_original,effects


class UpstreamCross(unittest.TestCase):
    def test_switches_reach_only_the_intended_matrices(self):
        self.assertTrue(is_original('100','model.layers.0.mlp.down_proj'))
        self.assertFalse(is_original('100','model.layers.1.self_attn.o_proj'))
        self.assertTrue(is_original('010','model.layers.1.mlp.up_proj'))
        self.assertFalse(is_original('010','model.layers.1.mlp.down_proj'))
        self.assertTrue(is_original('001','model.layers.1.mlp.down_proj'))
        self.assertFalse(is_original('111','model.layers.2.mlp.gate_proj'))

    def test_paired_differences_remove_common_upstream_loss(self):
        x={k:np.arange(64)/10+int(k[:2],2)*.5+int(k[2])*(1-int(k[:2],2)) for k in ARMS}
        z=effects(x)
        np.testing.assert_allclose(z['interaction_11']['ci'],[-3,-3],atol=1e-12)
        self.assertAlmostEqual(z['down_00']['mean'],1)
