import itertools
import unittest
import numpy as np


class Headroom(unittest.TestCase):
    def test_capture_words_recover_bfloat_precision_and_reject_nonfinite(self):
        from harpq.granite_headroom import bf16_values
        np.testing.assert_array_equal(bf16_values(np.array([0x3f80,0xc020,0],dtype="<u2")),[1,-2.5,0])
        for x in (np.array([0x7fc0],"<u2"),np.array([1],"<i4")):
            with self.assertRaises(ValueError):bf16_values(x)

    def test_pairs_match_direct_mixtures_including_cancellation(self):
        from harpq.granite_headroom import counterfactuals
        rng=np.random.default_rng(314)
        g=rng.uniform(size=(5,8));g/=g.sum(1,keepdims=True)
        ref,lo,hi=rng.integers(-8,8,(3,5,8,11))
        err,benefit=counterfactuals(g,ref,lo,hi)
        for j,pair in enumerate(itertools.combinations(range(8),2)):
            x=lo.copy();x[:,pair]=hi[:,pair]
            expect=np.square(np.sum(g[:,:,None]*(x-ref),axis=1)).sum(1)
            np.testing.assert_allclose(err[:,j],expect,atol=1e-12)
        np.testing.assert_array_equal(benefit,((lo-ref)**2-(hi-ref)**2).sum(2))

    def test_negative_sensitivity_and_fallback_use_opposite_panel_counts(self):
        from harpq.granite_headroom import fit,choose
        ids=np.array([list(range(8)),list(range(7,15))])[:,None,:]
        gain=-np.arange(1,17).reshape(2,1,8)
        table=fit(ids,gain)
        self.assertEqual(table[0,7],-8.5)
        self.assertEqual(table[0,31],gain.mean())
        ids=np.array([[31,30,29,28,27,26,25,24]])[:,None,:]
        proxy,oracle=choose(ids,np.ones_like(ids)/8,table,np.zeros((1,1,28)))
        self.assertEqual((proxy.item(),oracle.item()),(27,27))
        with self.assertRaises(ValueError):fit(np.zeros_like(ids),np.zeros_like(ids))

    def test_zero_oracle_gap_is_not_a_promotion(self):
        from harpq.granite_headroom import summarize
        s=summarize(np.ones((8,4,3)),np.zeros((8,4),bool),np.zeros((8,4),bool))
        self.assertIsNone(s["gap_closed"]);self.assertFalse(s["passes"])

    def test_equal_local_quota_is_scored_using_only_the_other_panels_fit(self):
        from harpq.granite_headroom import score_panel
        ids=np.broadcast_to(np.arange(8),(8,1,1,8));g=np.full(ids.shape,.125)
        errors=np.ones((8,1,1,28));errors[...,27]=.6
        table=np.arange(32)[None,:]
        decision=score_panel(ids,g,errors,table)
        self.assertEqual(decision["windows_improved"],8)
        self.assertAlmostEqual(decision["gap_closed"],1)
        self.assertTrue(decision["passes"])
