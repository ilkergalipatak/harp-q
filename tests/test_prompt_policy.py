import unittest
import numpy as np
from harpq import physical_cohort as cohort


class PromptPolicy(unittest.TestCase):
    def test_prefix_choices_never_require_the_first_future_target(self):
        d=np.ones((64,15));f=d.copy();f[:4,14]=0
        m=cohort.prompt_choices(d,f)
        np.testing.assert_array_equal(m,np.arange(64)<4)
        with self.assertRaises(ValueError):cohort.prompt_choices(np.ones((64,16)),np.ones((64,16)))

    def test_measures_disjoint_suffix_with_the_sealed_choices_even_when_they_hurt(self):
        m=np.arange(64)<32;d=np.ones((64,49));f=d.copy();f[m,-1]=2
        r=cohort.prompt_policy_result(m,d,f)
        self.assertEqual(r['switches'],32);self.assertEqual(r['wins_ties_losses'],[0,32,32])
        self.assertAlmostEqual(r['delta_nll'],.5/49);self.assertFalse(r['advance'])
        self.assertTrue(cohort.prompt_policy_result(m,f,d)['advance'])
        with self.assertRaises(ValueError):cohort.prompt_policy_result(m,d[:,:48],f[:,:48])
