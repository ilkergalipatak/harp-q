import unittest
import math

from harpq.k_requests import next_input, matched_history, check_history


class KRequestTests(unittest.TestCase):
    def test_bulk_oracle_scores_the_first_unseen_token_at_the_last_prompt_input(self):
        import numpy as np
        from harpq.k_requests import select_bulk_rows
        x = np.broadcast_to(np.arange(23,dtype="f4")[None,:,None],(4,23,32000))
        y = select_bulk_rows(x)
        self.assertEqual(y.shape, (4,8,32000))
        self.assertEqual(y[2,:,10].tolist(), list(range(15,23)))
        with self.assertRaises(ValueError):
            select_bulk_rows(x[:,:22])

    def test_pooled_ppl_counts_targets_not_the_number_of_requests(self):
        from harpq.k_requests import common_totals
        rows = [{"shared":1, "matched":0, "nll":[2.,1.]},
                {"shared":3, "matched":2, "nll":[0.,1.]}]
        t = common_totals(rows)
        self.assertEqual((t["requests"],t["targets"],t["same"]), (2,4,2))
        self.assertAlmostEqual(t["delta_nll"], -.5)
        self.assertAlmostEqual(t["relative_ppl"], math.expm1(-.5))
        with self.assertRaises(ValueError):
            common_totals([dict(rows[0], nll=None)])

    def test_own_follows_prediction_common_follows_reference(self):
        self.assertEqual(next_input("own", 3, 9), (3, None))
        self.assertEqual(next_input("common", 3, 9), (9, None))
        self.assertEqual(next_input("common", 2, 9), (9, None))

    def test_eos_is_retained_but_never_fed(self):
        self.assertEqual(next_input("own", 2, 9), (None, "eos"))
        self.assertEqual(next_input("common", 9, 2), (None, "reference_eos"))
        with self.assertRaises(ValueError):
            next_input("own", 32000, 9)

    def test_diverging_choice_still_has_identical_input_history(self):
        self.assertEqual(matched_history([4, 7, 8], [4, 9, 8]), (1, 2))
        self.assertEqual(matched_history([4, 7, 8], [4, 7, 8]), (3, 3))
        self.assertEqual(matched_history([2], [7, 8]), (0, 1))

    def test_truncated_or_teacher_forced_free_run_is_rejected(self):
        row = list(range(10, 75))
        check_history(row, "own", [25, 51], [51, 2], "eos")
        check_history(row, "common", [25, 26], [2, 2], "horizon", horizon=2)
        with self.assertRaises(ValueError):
            check_history(row, "own", [25, 26], [51, 2], "eos")
        with self.assertRaises(ValueError):
            check_history(row, "own", [25, 51], [51, 39], "horizon")
