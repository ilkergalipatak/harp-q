import unittest
import numpy as np
from harpq.marian_frozen_fallback import screen

class FrozenFallback(unittest.TestCase):
    def test_one_bad_band_selection_blocks_pooled_gain(self):
        rows=np.tile([10.,8.,1.],(6,8,1));stats=screen(rows)
        self.assertTrue(stats['advance']);self.assertAlmostEqual(stats['pooled_pct'],100*(57/71-1))
        rows[3,:,1]=10.;rows[3,0,1]=2.
        bad=screen(rows);self.assertFalse(bad['advance']);self.assertEqual(bad['improved'],47)
        with self.assertRaises(ValueError):screen(rows[:5])
