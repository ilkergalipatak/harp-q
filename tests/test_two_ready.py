import unittest
from harpq.two_ready import decode_pair,encode_pair,Lanes,schedule,event_clock,require_qualification


class TwoReady(unittest.TestCase):
    def test_future_tokens_and_duplicate_prompts_rejected(self):
        a,b=list(range(16)),list(range(20,36))
        self.assertEqual(decode_pair(encode_pair([a,b])),[a,b])
        for x in ([a,a],[a,b+[5]],[a,b[:-1]],[[32000]*16,b]):
            with self.assertRaises(ValueError):encode_pair(x)

    def test_eos_does_not_feed_or_block_other_lane(self):
        a,b=list(range(16)),list(range(20,36))
        m=Lanes([a,b]);self.assertEqual(m.next('paired'),[(0,a),(1,b)])
        m.accept(0,2);m.accept(1,9)
        self.assertEqual(m.next('paired'),[(1,[9])])
        for _ in range(15):m.accept(1,9)
        self.assertEqual(m.next('paired'),[])
        with self.assertRaises(ValueError):m.accept(0,3)
        s=Lanes([a,b]);self.assertEqual(s.next('serial'),[(0,a)])
        s.accept(0,2);self.assertEqual(s.next('serial'),[(1,b)])

    def test_clock_repeats_both_lane_orders(self):
        self.assertEqual(len(schedule(False)),4)
        for g in (2,4):
            rows=[(a,rev) for cap,a,rev in schedule(True) if cap==g]
            self.assertEqual(len(set(rows)),4)
            self.assertEqual(rows[0][0],rows[-1][0]);self.assertEqual(rows[1][0],rows[2][0])
        with self.assertRaises(ValueError):require_qualification({'passed':True,'periods':{}})

    def test_receipts_include_queue_wait_and_reject_lane_relabel(self):
        req=encode_pair([list(range(16)),list(range(20,36))])
        frames=[['READY 100',103],['TOKEN 0 0 2 111',113],['TOKEN 1 0 9 123',126],['TOKEN 1 1 2 130',135]]
        r=event_clock(req,frames,'paired',90)
        self.assertEqual(r['ttft_ns'],[10,23]);self.assertEqual(r['completion_ns'],[10,32])
        self.assertEqual(r['makespan_ns'],32);self.assertEqual(r['itl_ns'],[[],[9]])
        with self.assertRaises(ValueError):event_clock(req,[frames[0],frames[2],frames[1],frames[3]],'paired',90)
