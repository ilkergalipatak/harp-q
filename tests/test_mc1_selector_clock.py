import unittest


class SelectorClock(unittest.TestCase):
    def test_two_independent_order_balanced_pairs_per_source_and_cap(self):
        from harpq.mc1_selector_clock import schedule
        runs=schedule()
        self.assertEqual(len(runs),16)
        for cap in (2,4):
            for source in ('wiki','play'):
                arms=[a for _,g,k,a in runs if (g,k)==(cap,source)]
                self.assertEqual(set(arms[:2]),{'fixed-retain','dynamic-retain'})
                self.assertEqual(arms[:2],arms[2:][::-1])

    def test_clock_starts_at_observed_ready_not_process_launch(self):
        from harpq.mc1_selector_clock import times
        from harpq.anchor_wire import encode_request
        req=encode_request([4]*16,4,'own')
        e=[['READY 99',100],['TOKEN 0 4 7 149',150],['TOKEN 1 7 8 219',220],
           ['TOKEN 2 8 9 249',250],['TOKEN 3 9 6 289',290]]
        x=times(10,e,req)
        self.assertEqual((x['ttft_ns'],x['completion_ns'],x['decode_ns'],x['launch_to_ready_ns']),
                         (50,190,[70,30,40],90))

    def test_latency_direction_and_paired_order_not_clock_samples_per_token(self):
        from harpq.mc1_selector_clock import summarize,schedule
        out={}
        for tag,g,k,arm in schedule():
            d=10 if arm=='fixed-retain' else 20
            out[tag]=dict(ttft_ns=2*d,completion_ns=5*d,decode_ns=[d]*3,launch_to_ready_ns=3)
        h=summarize(out)['2']['completion']
        self.assertEqual((h['fixed_ms'],h['dynamic_ms'],h['fixed_pct'],h['matched_fixed_wins']),
                         (.000050,.000100,-50.,4))
        with self.assertRaises(ValueError):summarize({})
