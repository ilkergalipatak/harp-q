import unittest
from harpq.granite_past import prefix_rows


class GranitePastTests(unittest.TestCase):
    def test_actual_predecessors_without_target_shift(self):
        source=list(range(100));row=source[10:75]
        self.assertEqual(prefix_rows(source,[10],[row]),[source[2:75]])

    def test_wrong_start_or_missing_history_never_resamples(self):
        source=list(range(100));row=source[10:75]
        for starts,rows in (([9],[row]),([2],[source[2:67]]),([10],[]),([10],[row[:-1]])):
            with self.assertRaises(ValueError):prefix_rows(source,starts,rows)
