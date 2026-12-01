import unittest

import numpy as np


class PromptRobustness(unittest.TestCase):
    def test_preserves_pairs_and_weights_by_actual_elapsed_time(self):
        from harpq.granite_ahead_robustness import summarize

        serial = np.broadcast_to(np.arange(1, 9)[:, None], (8, 16)).copy()
        ahead = serial.copy()
        ahead[-1] *= 2
        tight = summarize([serial, ahead, ahead * 3, serial * 3], "tight")
        wide = summarize([ahead, serial, serial * 3, ahead * 3], "wide")
        self.assertEqual(tight, wide)
        self.assertEqual(tight["prompt_mean_ratios"], [1.] * 7 + [2.])
        # Removing the doubled prompt erases the effect. Removing the largest
        # unchanged prompt (weight 7) maximizes it: (44 - 7) / (36 - 7).
        np.testing.assert_allclose(tight["leave_one_out"], [1., 37 / 29])
        self.assertGreater(tight["upper95"], 44 / 36)
        self.assertEqual(tight, summarize([serial, ahead, ahead * 3, serial * 3], "tight"))

    def test_rejects_missing_or_nonfinite_prompt_timings(self):
        from harpq.granite_ahead_robustness import summarize
        with self.assertRaises(ValueError):
            summarize(np.ones((4, 7, 16)), "tight")
        with self.assertRaises(ValueError):
            summarize(np.full((4, 8, 16), np.nan), "wide")
