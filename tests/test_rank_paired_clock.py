import unittest
from harpq.rank_paired_clock import paired


class PairedClock(unittest.TestCase):
    def test_equal_overall_means_can_hide_an_ordered_change(self):
        r=paired([100]*46,[50]*23+[150]*23)
        self.assertEqual(r['wins'],23)
        self.assertEqual(r['half_mean_pct'],[-50.,50.])
        self.assertEqual(r['mean_pct'],0)
        self.assertEqual(r['p95_pct'],50)
    def test_invalid_count_or_clock(self):
        for bad in [[1]*45,[1]*45+[0],[1.0]*46]:
            with self.assertRaises(ValueError):paired([1]*46,bad)
