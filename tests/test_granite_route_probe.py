import unittest
import numpy as np
from harpq.granite_route_probe import summarize, validate_counts, same_control


class RouterFactorTests(unittest.TestCase):
    def test_combined_effect_is_not_sum_of_simple_effects(self):
        losses={k:np.full((64,64),v) for k,v in
                dict(bf16=1.,native=1.5,sets=1.3,gates=1.4,both=1.1).items()}
        x=summarize(losses)
        self.assertAlmostEqual(x["interaction_nll"],-.1)
        self.assertAlmostEqual(x["residual_nll"],.1)
        self.assertAlmostEqual(x["external_oracle_recovery_fraction"],.8)
        self.assertTrue(x["cells"]["both"]["vs_native"]["upper95_ratio"]<1)

    def test_intervention_claim_requires_all_oracle_routes(self):
        n=98304
        calls=dict.fromkeys(("bf16","native","sets","gates","both"),n)
        sets={**calls,"native":n-15,"gates":n-2}
        validate_counts(calls,sets)
        for modified in ({"both":n-1},{"sets":0},{"native":n+1}):
            with self.assertRaises(ValueError):
                validate_counts(calls,{**sets,**modified})

    def test_live_control_rejects_one_different_gate_order_or_target_loss(self):
        x=(np.zeros((2,2)),np.ones((2,2)),np.arange(8))
        same_control(x,x)
        for i in (0,1,2):
            y=list(x);y[i]=y[i]+1
            with self.assertRaises(ValueError):same_control(x,y)
