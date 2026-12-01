import math
import unittest

import numpy as np

from harpq.mc1_likelihood_check import block_bound, check_losses, shifted_nll


class IndependentLikelihoodTest(unittest.TestCase):
    def test_target_is_the_next_id_including_the_last_label(self):
        # An odd vocabulary tests the unpaired log-mass in the reduction.
        x = np.array([[1001, 1000, 999], [-901, -900, -899]], dtype='f4')
        got = shifted_nll(x, np.array([0, 2, 1]))
        expected = [math.log(1 + math.e + math.exp(2)), math.log(1 + math.e + 1/math.e)]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)
        self.assertNotEqual(shifted_nll(x, np.array([0, 2, 2]))[-1], got[-1])
        for ids in ([0, 2], [0, -1, 1], [0, 2, 3], [0., 2., 1.]):
            with self.assertRaises(ValueError):
                shifted_nll(x, np.array(ids))
        with self.assertRaises(ValueError):
            shifted_nll(x * np.float32(np.inf), np.array([0, 2, 1]))

    def test_resample_eight_whole_blocks_not_individual_tokens(self):
        d = np.zeros((32, 48))
        d[:4] = 1
        r = block_bound(d)
        self.assertEqual(r['mean'], 1/8)
        self.assertEqual(r['upper'], 3/8)
        self.assertFalse(r['pass'])
        self.assertTrue(block_bound(np.full((32, 48), .009))['pass'])
        with self.assertRaises(ValueError):
            block_bound(d[:, 1:])

    def test_a_cancelling_position_swap_cannot_pass_the_span_mean(self):
        h = np.ones(64)
        q = np.zeros(64)
        h[16], h[-1] = 2, 0
        record = dict(position_deltas=h.tolist(), spans={
            k: dict(targets=n, nll_h=1., nll_q=0., delta=1.)
            for k, n in [('prefill', 16), ('decode', 48)]})
        self.assertEqual(check_losses(h, q, record), 0.)
        h[16], h[-1] = h[-1], h[16]
        with self.assertRaises(ValueError):
            check_losses(h, q, record)
