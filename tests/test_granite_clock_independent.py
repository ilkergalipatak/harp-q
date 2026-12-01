import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class ClusterArithmetic(unittest.TestCase):
    def test_time_weighted_ratio_and_tail_are_not_average_prompt_ratios(self):
        from granite_clock_independent import price
        old=[[([1000] if i==7 else [100])*48 for i in range(8)] for _ in range(2)]
        new=[[([1100] if i==7 else [70])*48 for i in range(8)] for _ in range(2)]
        r=price(old,new)
        self.assertAlmostEqual(r['mean_ratio'],1590/1700)
        self.assertAlmostEqual(r['p95_ratio'],1.1)
        self.assertEqual(r['wins'],7);self.assertFalse(r['passes'])
        self.assertEqual(r['leave_one_out_mean_ratio'][0],.7)
        self.assertAlmostEqual(r['leave_one_out_mean_ratio'][1],.95)

    def test_dropped_or_nonpositive_time_is_not_a_sample(self):
        from granite_clock_independent import price
        raw=[[[100]*48 for _ in range(8)] for _ in range(2)]
        for bad in (raw[:1],[[[0]*48 for _ in range(8)]]*2,[[[1]*47 for _ in range(8)]]*2):
            with self.assertRaises(ValueError):price(raw,bad)
