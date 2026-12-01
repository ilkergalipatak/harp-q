import unittest


class QuarterClock(unittest.TestCase):
    def test_only_valid_pairs_and_reverse_order_in_second_pass(self):
        from harpq.mc1_quarter_clock import schedule
        v=schedule([[2,'wiki',64],[4,'play',192]])
        self.assertEqual(len(v),8)
        self.assertEqual([t[1:] for t in v[:4]],[t[1:] for t in v[:3:-1]])
        self.assertEqual(v[0][1:4],v[1][1:4])
        self.assertNotEqual(v[0][-1],v[1][-1])
        self.assertEqual(len({t[0] for t in v}),8)
        self.assertEqual(schedule([]),[])
        for bad in ([[2,'wiki',64]]*2,[[4,'play',256]],None):
            with self.assertRaises(ValueError):schedule(bad)

    def test_reports_unqualified_source_rows_and_handles_eos_without_fake_interval(self):
        from harpq.mc1_quarter_clock import schedule,summarize
        v=schedule([[2,'wiki',64]])
        clocks={t:dict(ttft_ns=8 if arm=='fixed-retain' else 10,completion_ns=20,decode_ns=[],
                       tokens=[2]) for t,g,key,row,arm in v}
        s=summarize([[2,'wiki',64]],clocks)
        self.assertEqual(s['2-wiki']['ttft']['fixed_wins'],1)
        self.assertEqual(s['2-wiki']['ttft']['compared'],1)
        self.assertAlmostEqual(s['2-wiki']['ttft']['fixed_pct'],-20)
        self.assertIsNone(s['2-wiki']['decode'])
        self.assertEqual(s['4-play']['qualified'],[])
        self.assertEqual(s['2-wiki']['rows']['64']['fixed-retain']['emissions'],1)
        with self.assertRaises(ValueError):summarize([[2,'wiki',64]],{})
