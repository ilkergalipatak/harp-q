import unittest


class DecodeTailTest(unittest.TestCase):
    def test_linear_p95_reports_the_two_actual_positions_and_omits_whole_blocks(self):
        from harpq.decode_tail_context import compare
        rows={r:[(r-40)*8+j for j in range(1,9)] for r in range(40,48)}
        v=compare(rows,rows)
        self.assertEqual(v['candidate']['support'],[(60,47,4,60),(61,47,5,61)])
        self.assertAlmostEqual(v['candidate']['ms'],60.85)
        self.assertEqual(v['delta_ms'],0);self.assertEqual(v['omitted_ms'],[0]*4)
        for bad in (dict(rows,extra=[]),dict(rows)|{40:[1]*7},dict(rows)|{40:[float('nan')]*8}):
            with self.assertRaises(ValueError):compare(rows,bad)
