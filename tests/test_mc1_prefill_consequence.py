import unittest

import numpy as np


class PrefillConsequenceTest(unittest.TestCase):
    def test_shift_targets_and_exclude_autonomous_tokens(self):
        from harpq.mc1_prefill_consequence import losses
        ids = np.arange(19) % 3
        x = np.full((19, 3), 1000., dtype='f4')
        x[np.arange(16), ids[1:17]] += 2
        x[16:] = np.nan  # autonomous rows must not contribute
        np.testing.assert_allclose(losses(x, ids), np.full(16, np.log1p(2*np.exp(-2))))
        with self.assertRaises(ValueError):
            losses(x, ids[:16])
        with self.assertRaises(ValueError):
            losses(x[:15], ids)
