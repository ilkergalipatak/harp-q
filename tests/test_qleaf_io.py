import unittest
import numpy as np
from harpq.qleaf_io import spans, analyze, optimal_gap_bound


class ExtentClock(unittest.TestCase):
    def test_minimum_extents_at_fixed_overread(self):
        # Four ranges, gaps cost 2, 1 and 4 pages. Bridge the two cheapest.
        self.assertEqual(optimal_gap_bound([1,2,5,7,8,13],3),(2,3))
        self.assertEqual(optimal_gap_bound([1,2,5,7,8,13],2),(3,1))

    def test_offsets_into_same_result_are_nonoverlapping(self):
        self.assertEqual(spans([2,3,9,13,14]),[(0,2,2),(2,3,9),(3,5,13)])
        for ids in ([4,4],[9,4],[0,3584],[]):
            with self.assertRaises(ValueError):spans(ids)

    def test_rejects_unbalanced_or_missing_runs(self):
        with self.assertRaises(ValueError):analyze([])
