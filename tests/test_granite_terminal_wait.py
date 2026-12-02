import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from harpq.granite_extent import span


class TerminalWait(unittest.TestCase):
    def examples(self):
        calls=[(2,0,1),(7,0,0),(2,1,2),(7,1,0)]
        events=[]
        for j,(e,p,tier) in enumerate(calls):
            off,n,_,_=span(("input","output")[p],tier,4)
            a=100+j*20
            events.append([0,17,23,e,p,3 if tier else 0,off,n,int(j!=2),1,a,a+1,a+9,a+10])
        return calls,events

    def test_mixed_reads_and_busy_stream_are_not_pure_suffix_wait(self):
        from audit_granite_wait import position
        calls,events=self.examples()
        r=position(0,17,calls,events,100)
        self.assertEqual((r["file_ns"],r["pread_ns"],r["idle_pure_ns"],r["pure_calls"]),(40,32,10,2))

    def test_wrong_order_geometry_missing_or_impossible_clock_rejected(self):
        from audit_granite_wait import position
        calls,events=self.examples()
        for col,val in ((0,1),(3,7),(6,0),(9,0),(11,99),(12,111)):
            bad=[x.copy() for x in events];bad[0][col]=val
            with self.assertRaises(ValueError):position(0,17,calls,bad,100)
        with self.assertRaises(ValueError):position(0,17,calls,events[:-1],100)

    def test_only_misses_within_full_file_span_can_cross_deadline(self):
        from audit_granite_wait import possible_rescue
        self.assertEqual([possible_rescue(t,6,100) for t in (100,101,106,107)],[False,True,True,False])

    def test_pending_at_entry_is_not_measured_as_idle_until_exit(self):
        from audit_granite_wait import position
        calls,events=self.examples()
        events[0][8:10]=[0,0]
        r=position(0,17,calls,events,100)
        self.assertEqual((r["pending_both_calls"],r["became_ready_calls"],r["idle_at_entry"]),(1,1,2))
