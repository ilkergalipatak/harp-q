import unittest


class TicketSensitivityTest(unittest.TestCase):
    def test_never_resample_individual_decode_tokens_or_split_a_process_pair(self):
        from harpq.ticket_sensitivity import summarize
        base={r:10. for r in range(40,48)}
        early={r:base[r]*(.7 if r in (40,41) else 1.) for r in reversed(base)}
        v=summarize(early,base)
        self.assertEqual(v['draws'],256);self.assertEqual(v['omitted_pct'],[0.]*4)
        self.assertAlmostEqual(v['interval_pct'][0],-30);self.assertAlmostEqual(v['interval_pct'][1],0)
        for bad in ({**base,47:0},dict(list(base.items())[:-1]),{**base,48:3}):
            with self.assertRaises(ValueError):summarize(bad,base)
