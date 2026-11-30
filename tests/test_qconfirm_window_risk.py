import math
import unittest

import numpy as np

from harpq.qconfirm import window_risk, tail_overlap


class WindowRiskTests(unittest.TestCase):
    def test_pairs_before_ranking_and_counts_improvements_separately(self):
        # Same margins, opposite pairing. Never sort the two arms independently.
        control=np.tile([2.,3.],256)
        result=window_risk(control[::-1],control)
        self.assertEqual(result['wins'],256)
        self.assertEqual(result['worse_gt5pct'],256)
        self.assertEqual(result['better_gt5pct'],256)
        self.assertAlmostEqual(result['panel_pct'],0)
        self.assertAlmostEqual(result['p95_pct'],100*math.expm1(1))
        self.assertNotEqual(result['panel_pct'],np.mean([100*math.expm1(x) for x in (-1,1)]))

    def test_empirical_p95_is_order_statistic_487_not_a_maximum_or_interpolation(self):
        control=np.zeros(512)
        candidate=np.r_[np.zeros(486),math.log(1.04),np.full(24,math.log(1.08)),math.log(1.5)]
        row=window_risk(candidate,control)
        self.assertEqual((row['ties'],row['worse_gt1pct'],row['worse_gt5pct']),(486,26,25))
        self.assertAlmostEqual(row['p95_pct'],4)
        self.assertAlmostEqual(row['max_pct'],50)
        self.assertEqual(row['min_pct'],0)

    def test_missing_misaligned_or_invalid_scores_are_not_a_panel(self):
        values=np.zeros(512)
        for bad in (values[:-1],values[:,None],np.full(512,np.nan),np.full(512,-.1)):
            with self.subTest(shape=bad.shape),self.assertRaises(ValueError):
                window_risk(values,bad)

    def test_tail_overlap_uses_the_same_external_loss_for_each_arm_and_same_window(self):
        ref=np.linspace(1.,5.,512); a=ref.copy(); fine=ref.copy()
        a[[0,1,2]]+=.1; fine[[2,3,4,5]]+=.2
        self.assertEqual(tail_overlap(a,fine,ref),dict(both=1,band_only=2,alternative_only=3,neither=506))
        with self.assertRaises(ValueError):tail_overlap(a[:-1],fine,ref)
