import hashlib
import io
import unittest

import numpy as np


class ConfirmationEndpointTest(unittest.TestCase):
    def test_order_is_selected_from_registration_before_running_model(self):
        from harpq.confirmation_endpoint import pair
        inputs = [[r, 'a' * 64, 'b' * 64] for r in range(48, 64)]
        self.assertEqual(pair(inputs, 0, 3), (54, 55))
        self.assertEqual(pair(inputs, 1, 3), (55, 54))
        for args in [(inputs[::-1], 0, 3), (inputs, 2, 3), (inputs, 0, -1)]:
            with self.assertRaises(ValueError):
                pair(*args)

    def test_scores_must_be_complete_finite_and_match_each_step(self):
        from harpq.confirmation_endpoint import score_evidence
        data = np.arange(32_000, dtype='<f4').tobytes()
        h = hashlib.sha256(data).hexdigest()
        self.assertEqual(score_evidence(io.BytesIO(data * 2), [h, h]), 2)
        nans = np.full(32_000, np.nan, dtype='<f4').tobytes()
        for raw, pins in [(data[:-1], [h]), (data + b'x', [h]), (data, ['0' * 64]),
                          (nans, [hashlib.sha256(nans).hexdigest()])]:
            with self.assertRaises(ValueError):
                score_evidence(io.BytesIO(raw), pins)
