import unittest

import numpy as np
from harpq.middle_parity import ParityFit, bins


class MiddleParityTest(unittest.TestCase):
    def test_bin_boundaries_use_only_the_high_digits(self):
        sums = [95, 96, 111, 112, 127, 128]
        z = np.zeros((6, 32), dtype=np.uint8)
        for row, total in zip(z, sums):
            row[:total//7] = 7
            row[total//7] = total % 7
        np.testing.assert_array_equal(bins(z), [0, 1, 1, 2, 2, 3])

    def test_fit_ignores_protected_weights_and_weights_by_step_squared(self):
        q = np.zeros((2, 1, 32), np.uint8)
        q[0] = 1
        q[1, 0, :2] = 1  # protected; must not affect the fitted center
        unknown = np.ones((1, 32), bool)
        unknown[:, :2] = False
        fit = ParityFit()
        fit.add(q, np.array([[1.], [2.]]), unknown)
        table, simple = fit.tables()
        self.assertEqual(table.dtype, np.dtype("<f2"))
        np.testing.assert_array_equal(table[0], np.full(4, .2, dtype="<f2"))
        np.testing.assert_array_equal(simple[1:], .5)
        with self.assertRaises(ValueError):
            fit.add(q, np.ones((3, 1)), unknown)
