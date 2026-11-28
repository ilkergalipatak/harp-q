import unittest
import numpy as np

from harpq import mixtral_horizon as h


class HorizonTests(unittest.TestCase):
    def test_new_requests_warmup_and_all_56_decode_positions_are_fixed(self):
        source=np.arange(64*65,dtype=np.int64).reshape(64,65)
        ids=h.choose(source)
        self.assertEqual(ids.shape,(9,62))
        np.testing.assert_array_equal(ids,source[[63,3,11,19,27,36,43,51,59],:62])
        self.assertTrue(set(ids.ravel()).isdisjoint(source[[0,5,15,25,35,45,55]].ravel()))
        source[3]=source[11]
        with self.assertRaises(ValueError):h.choose(source)

    def test_error_is_per_token_and_keeps_the_last_position(self):
        gold=np.tile([3.,4.],(62,1));arm=gold.copy()
        arm[:6]*=99;arm[6]*=2;arm[-1]*=3
        err=h.token_errors(arm,gold)
        np.testing.assert_array_equal(err[[0,-1]], [1.,2.])
        self.assertEqual(len(err),56)
        for bad in [gold[:-1],gold*np.nan,gold*0]:
            with self.assertRaises(ValueError):h.token_errors(arm,bad)

    def test_signed_paired_drift_does_not_confuse_harder_tokens_with_policy_drift(self):
        err=np.tile(np.linspace(.1,.3,56),(8,1))
        r=h.fidelity(err,err+.005,err)
        self.assertTrue(r['advance'])
        np.testing.assert_allclose(r['excess_growth']['per_context'],0.,atol=1e-14)
        growing=err.copy();growing[:,-8:]+=.07
        r=h.fidelity(err,growing,err)
        self.assertFalse(r['advance'])
        self.assertAlmostEqual(r['excess_growth']['mean'],.07)
        np.testing.assert_allclose(r['excess_growth']['paired_interval'],[.07,.07])
        with self.assertRaises(ValueError):h.fidelity(err[:7],growing,err)
