import unittest
import numpy as np

from harpq.down_swap_probe import auroc, down_swap_features, evaluate_signal
from harpq.odd_swap_probe import summarize


class DownSwapProbeTests(unittest.TestCase):
    def test_down_swap_features_preserve_algebraic_identities_and_cross_term(self):
        rng = np.random.default_rng(20261207)
        w_down = rng.standard_normal((8, 6))
        z_fixed = rng.standard_normal((2, 3, 6))
        z_alt = z_fixed.copy()
        # Donor slice 0:3, receiver slice 3:6
        z_alt[..., 0:3] += rng.standard_normal((2, 3, 3)) * 0.5
        z_alt[..., 3:6] += rng.standard_normal((2, 3, 3)) * 0.4
        h_skip = rng.standard_normal((2, 3, 8))
        grad = rng.standard_normal((2, 3, 8))

        y_mlp = z_fixed @ w_down.T
        dd = (z_alt[..., 0:3] - z_fixed[..., 0:3]) @ w_down[:, 0:3].T
        dr = (z_alt[..., 3:6] - z_fixed[..., 3:6]) @ w_down[:, 3:6].T
        feats = down_swap_features(dd, dr, h_skip, y_mlp, grad=grad)

        # Joint norm^2 must equal norm_d2 + norm_r2 + cross
        np.testing.assert_allclose(
            feats["down_joint_norm2"],
            feats["down_norm_d2"] + feats["down_norm_r2"] + feats["down_cross"],
            rtol=1e-12,
            atol=1e-12,
        )
        # Non-trivial cross term exists after down_proj unlike orthogonal gate/up slices
        self.assertGreater(np.abs(feats["down_cross"]).max(), 1e-3)
        # Exact residual norm^2 delta identity
        h_before = h_skip + y_mlp
        h_after = h_skip + (z_alt @ w_down.T)
        expected_resid_delta = np.sum(h_after**2, axis=-1) - np.sum(h_before**2, axis=-1)
        np.testing.assert_allclose(
            feats["resid_delta_norm2"], expected_resid_delta, rtol=1e-11, atol=1e-11
        )
        # Exact linear gradient additivity: grad_dot == grad_dot_d + grad_dot_r
        np.testing.assert_allclose(
            feats["grad_dot"],
            feats["grad_dot_d"] + feats["grad_dot_r"],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_auroc_matches_bruteforce_pairwise_oracle_with_ties(self):
        scores = np.array([0.1, 0.4, 0.4, 0.8, -0.2, 0.4, 0.9])
        labels = np.array([False, True, False, True, False, True, True])
        # Brute-force Mann-Whitney U
        pos = scores[labels]
        neg = scores[~labels]
        wins = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        expected = wins / (len(pos) * len(neg))
        self.assertAlmostEqual(auroc(scores, labels), expected, places=12)
        self.assertIsNone(auroc(scores, np.zeros_like(labels)))

    def test_evaluate_signal_agrees_with_g34_summarize_and_rejects_bad_inputs(self):
        s = np.array([[[-2.0, 1.0], [-1.0, -2.0]]])
        n = np.array([[[0.1, 0.2], [-0.2, 1e-6]]])
        g34 = summarize([(1, 1, 0)], s, n)[0]
        ev = evaluate_signal(s, n)
        self.assertEqual(ev["pred_better"], g34["local_better"])
        self.assertEqual(ev["opposite_given_better"], g34["opposite"])
        self.assertEqual(ev["neutral_given_better"], g34["nll_tie_given_better"])
        self.assertAlmostEqual(ev["mean_nll_given_better"], g34["nll_when_local_better"])
        self.assertEqual(ev["decisive_count"], 3)
        self.assertAlmostEqual(ev["decisive_sign_accuracy"], 2.0 / 3.0)
        with self.assertRaises(ValueError):
            evaluate_signal(s * float("nan"), n)
        with self.assertRaises(ValueError):
            down_swap_features(np.zeros((2, 3)), np.zeros((2, 4)), np.zeros((2, 3)), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
