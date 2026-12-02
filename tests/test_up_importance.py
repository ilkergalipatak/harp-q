import unittest

import numpy as np

from harpq.up_importance import decide, role_decision, prefix_choice


class ImportanceTest(unittest.TestCase):
    def test_prefix_selects_one_complete_suffix_without_looking_ahead(self):
        gate,flat=np.full(64,2.),np.ones(64)
        first=np.ones(64); first[:2]=[0.,2.]
        x=prefix_choice(first,np.ones(64),gate,flat,flat)
        self.assertEqual(x['gate_histories'],1)
        self.assertAlmostEqual(x['ppl']['chosen'],np.exp(1+1/64))
        self.assertAlmostEqual(x['ppl']['oracle'],np.exp(1))

    def test_role_swap_needs_internal_improvement_and_q4_noninferiority(self):
        base=np.ones(64)
        self.assertTrue(role_decision(base,base+.02,base)['advance'])
        self.assertFalse(role_decision(base,base,base)['advance'])
        self.assertFalse(role_decision(base,base+.02,base-.03)['advance'])

    def test_credit_needs_flat_control_and_external_margin(self):
        losses = {key: np.full(64, val) for key, val in
                  [('diag', 2.), ('flat', 2.01), ('plain', 2.04), ('q4', 2.)]}
        self.assertTrue(decide(losses)['advance'])
        losses['q4'] -= .02
        self.assertTrue(decide(losses)['activation_gain'])
        self.assertFalse(decide(losses)['advance'])
        losses['q4'] += .02
        losses['flat'][:] = losses['diag']
        self.assertFalse(decide(losses)['activation_gain'])

    def test_opposite_half_cannot_be_hidden_by_good_pooled_score(self):
        z = np.full(64, 2.)
        v = decide(dict(plain=z+.05, flat=np.r_[z[:32]+.09,z[32:]-.001],
                        q4=z, diag=z))
        self.assertLess(v['diag_vs_flat']['upper95_pct'],0)
        self.assertFalse(v['advance'])
        with self.assertRaises(ValueError):
            decide(dict(plain=z, flat=z, q4=z, diag=z[:32]))
