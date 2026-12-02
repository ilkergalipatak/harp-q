import unittest
import numpy as np
from harpq.lane_residency import classify, confirm, verify_residency


class ResidentTailTest(unittest.TestCase):
    def test_cold_dependencies_do_not_become_free_or_recurring(self):
        verify_residency([560<<20, 238<<20, 210<<20], [1120<<20, 476<<20, 0], 210<<20)
        for cold, warm, cache in [([0, 0, 210], [1120, 476, 0], 210),
                                  ([560, 238, 210], [1120, 476, 210], 210),
                                  ([560, 238, 210], [1120, 476, 0], 0)]:
            with self.assertRaises(ValueError):
                verify_residency([v<<20 for v in cold], [v<<20 for v in warm], cache<<20)

    def test_one_sided_gate_and_unfavorable_half_are_not_interchangeable(self):
        base = np.ones(64)
        controls = dict(q4=base, static=base+.03, middle=base+.005)
        self.assertTrue(classify(dict(resident=base+.001, **controls))["passed"])
        loss = base.copy()
        loss[:32] += .012
        self.assertFalse(classify(dict(resident=loss, **controls))["passed"])
        with self.assertRaises(ValueError):
            classify(dict(resident=base[:32], **controls))

    def test_confirmation_halves_use_original_row_order(self):
        ordered = np.ones(256)
        loss = ordered.copy()
        loss[:128] += .014
        loss[128:] -= .014
        folds = lambda a: [a[i::4] for i in range(4)]
        result = confirm(dict(resident=folds(loss), q4=folds(ordered), static=folds(ordered+.04)))
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["effects"]["q4"][2], 100*np.expm1(.014))
        with self.assertRaises(ValueError):
            confirm(dict(resident=folds(loss)[:3], q4=folds(ordered), static=folds(ordered)))
