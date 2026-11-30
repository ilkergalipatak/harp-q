import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class GateStripeTest(unittest.TestCase):
    def test_mask_has_known_budget_stable_ties_and_no_label_input(self):
        from q_gate_stripes import top
        scores=np.array([[3.,5.,5.,8.],[9.,4.,0.,2.]])
        self.assertEqual(top(scores,2).tolist(),[[False,True,False,True],[True,True,False,False]])
        with self.assertRaises(ValueError):top(scores*np.nan,2)

    def test_static_control_never_sees_its_evaluation_history(self):
        from q_gate_stripes import masks
        x=np.array([[9.,1.,2.,3.],[8.,2.,3.,1.],[0.,9.,2.,1.],[1.,8.,3.,0.]])
        m=masks(x,x,1,2)
        self.assertTrue((m["static"][:2,1]).all() and (m["static"][2:,0]).all())
        self.assertTrue((m["causal"]==m["oracle"]).all())

    def test_full_output_agreement_cannot_rescue_diffuse_hidden_refinement(self):
        from q_gate_stripes import grade, top, POLICIES
        signal=np.ones((14,112));full=np.zeros((14,4096),"f")
        data=dict(signal=signal,error=signal,frozen=top(signal,28),full=full,base=full+1,
                  **{k:full for k in POLICIES})
        for v in grade(data).values():
            self.assertFalse(v["passed"])
            self.assertEqual(v["hidden"]["oracle"],.25)
            self.assertEqual(v["down"]["causal"],1.)
