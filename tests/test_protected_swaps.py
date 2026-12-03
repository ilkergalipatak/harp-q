import unittest

import numpy as np

from scripts.explain_protected_swaps import attribute


class ProtectedSwaps(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[[8., 6.], [7., 1.]]] * 2)
        self.f = np.array([[1, 0], [1, 0]], bool)
        self.m = np.array([[[0, 1], [1, 0]], [[1, 1], [0, 0]]], bool)

    def test_signed_swap_ledger_and_count_floor_are_distinct(self):
        a = attribute(self.x, self.f, self.m, 1)
        self.assertEqual((a["drop_n"], a["add_n"], a["lost"], a["saved"]), (2, 2, 15, 12))
        self.assertEqual([a[k] for k in ("fixed", "candidate", "floor_fixed", "floor_candidate")],
                         [14, 17, 14, 15])
        self.assertEqual(a["documents_delta"], [2, 1])
        self.assertEqual(a["cells"][1], [0, 1, 0, 2, 0., 12.])

    def test_shared_or_unbought_cells_do_not_contribute(self):
        a = attribute(self.x, self.f, np.broadcast_to(self.f, self.x.shape), 2)
        self.assertEqual((a["lost"], a["saved"], a["documents_delta"]), (0, 0, [0]))

    def test_rank_gap_is_charged_to_the_layer_with_the_wrong_group(self):
        a = attribute(self.x, self.f, self.m, 1)
        self.assertEqual(a["rank_gap_by_layer"], [2., 0.])
        self.assertEqual(a["token_signs_worse_better_equal"], [2, 0, 0])

    def test_rejects_borrowing_across_positions_even_at_equal_total_count(self):
        self.m[0, 0, 0] = True
        self.m[1, 0, 0] = False
        with self.assertRaises(ValueError):
            attribute(self.x, self.f, self.m, 2)
