import unittest
import numpy as np
from harpq import physical_cohort as cohort


class PromptPolicy(unittest.TestCase):
    def test_external_chunk_draws_four_intact_groups_and_preserves_bad_source(self):
        m=np.ones(64,dtype=bool);d=np.full((64,49),3.);f=d.copy()
        f[:48]-=.01;f[48:]+=.002
        r=cohort.prompt_chunk_result(m,d,f,d)
        self.assertTrue(r['advance'])
        np.testing.assert_allclose(r['vs_dynamic']['strata'],[-.01,-.01,-.01,.002])
        self.assertEqual(r['vs_dynamic']['draws'],256)
        self.assertFalse(cohort.prompt_chunk_result(m,d,f,d-.05)['advance'])
        with self.assertRaises(ValueError):cohort.prompt_chunk_result(m,d,f,d[:63])

    def test_two_corpora_cannot_reuse_prefix_or_prior(self):
        frozen=[cohort.prompt_pins(k) for k in ('dev','wiki','play')]
        for column in zip(*frozen):self.assertEqual(len(set(column)),3)
        with self.assertRaises(ValueError):cohort.prompt_pins('wiki-7')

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
