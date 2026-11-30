import unittest
import numpy as np
from harpq.granite_route_probe import summarize


class RouterFactorTests(unittest.TestCase):
    def test_combined_effect_is_not_sum_of_simple_effects(self):
        losses={k:np.full((64,64),v) for k,v in
                dict(bf16=1.,native=1.5,sets=1.3,gates=1.4,both=1.1).items()}
        x=summarize(losses)
        self.assertAlmostEqual(x["interaction_nll"],-.1)
        self.assertAlmostEqual(x["residual_nll"],.1)
        self.assertAlmostEqual(x["external_oracle_recovery_fraction"],.8)
        self.assertTrue(x["cells"]["both"]["vs_native"]["upper95_ratio"]<1)
