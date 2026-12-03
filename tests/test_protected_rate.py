import unittest

import numpy as np

from harpq.protected_rate import protected_buy, protected_step, evaluate
from harpq.protected_rate import LayerBuyer
from harpq.paid_quota import gain_estimate


class ProtectedRateTest(unittest.TestCase):
    def test_stream_matches_independent_per_token_replay(self):
        rng = np.random.default_rng(3)
        prior, mean = rng.random((2, 7, 4))
        mean[1, 1] = 0
        obs = rng.random((7, 8, 4))
        scores = gain_estimate(prior, mean, obs)
        want = np.stack([protected_buy(prior, scores[:, t], (7, 5)) for t in range(8)])
        run = LayerBuyer(prior, mean, (7, 5), 8)
        for layer, paid in enumerate(obs):
            np.testing.assert_equal(run.commit(layer, paid), want[:, layer])
        run.finish()

    def test_stream_rejects_out_of_order_bad_signal_and_partial_panel(self):
        f = np.ones((4, 2))
        run = LayerBuyer(f, f, (2, 2), 3)
        paid = np.ones((3, 2))
        for layer, x in ((1, paid), (0, paid.T), (0, paid*np.nan)):
            with self.assertRaises(ValueError):
                run.commit(layer, x)
        with self.assertRaises(ValueError):
            run.finish()
        for layer in range(4):
            run.commit(layer, paid)
        with self.assertRaises(ValueError):
            run.commit(4, paid)
        run.finish()
    def test_pooled_improvement_cannot_hide_regression_and_quota_is_mandatory(self):
        # The buyer always purchases column 1 instead of 0. Even layers lose
        # 1 unit, odd layers gain 7. Neither chronological half may rescue parity.
        errors = np.tile([[2., 1.], [1., 8.]], (4, 1, 1))
        fixed = np.array([[True, False], [True, False]])
        picks = np.broadcast_to(~fixed, errors.shape).copy()
        rec = evaluate(errors, fixed, picks, (1, 1))
        self.assertAlmostEqual(rec["halves"][0], 2/3)
        self.assertEqual(rec["parity"], [-1., 0.875])
        self.assertFalse(rec["pass"])
        self.assertEqual(rec["oracle"], 8.)
        picks[1, 0] = False
        with self.assertRaises(ValueError):
            evaluate(errors, fixed, picks, (1, 1))

    def test_moves_within_but_never_between_families_or_from_future(self):
        fit = np.array([[1, 2], [9, 8], [3, 4], [7, 6]], dtype=float)
        obs = fit.copy()
        obs[0] = [100, 99]
        picks = protected_buy(fit, obs, (1, 2))
        np.testing.assert_equal(picks, [[1, 0], [1, 1], [0, 0], [0, 0]])
        for layer in range(4):
            changed = obs.copy()
            changed[layer+1:] = 1000
            again = protected_buy(fit, changed, (1, 2))
            np.testing.assert_equal(again[:layer+1], picks[:layer+1])
        obs[1::2] = 10000
        np.testing.assert_equal(protected_buy(fit, obs, (1, 2))[::2], picks[::2])

    def test_fixed_ties_exact_bytes_and_step_has_no_future_input(self):
        f = np.zeros((32, 14))
        picked = protected_buy(f, f, (84, 133))
        self.assertEqual(picked[::2].sum() * 987136 + picked[1::2].sum() * 1101824, 229462016)
        for p, k in enumerate((84, 133)):
            np.testing.assert_equal(picked[p::2].ravel(), np.arange(224) < k)
        np.testing.assert_equal(protected_step(np.array([1., 4.]), np.array([[2., 3.]]), 2), [0, 1])

    def test_reject_unspendable_negative_fractional_or_nonfinite_inputs(self):
        f = np.ones((3, 2))
        for quota in ((5, 1), (1, -1), (1, True), (2.5, 0)):
            with self.assertRaises(ValueError):
                protected_buy(f, f, quota)
        with self.assertRaises(ValueError):
            protected_step(np.array([np.nan]), np.ones((1, 1)), 1)
