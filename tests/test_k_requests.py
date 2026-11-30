import unittest

from harpq.k_requests import next_input, matched_history, check_history


class KRequestTests(unittest.TestCase):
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
