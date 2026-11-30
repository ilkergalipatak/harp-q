import os
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from launch_k_wire import head_pairs, window_qualified, layout_qualified, HEAD_PRIMARY
from measure_anchor_wire import capture
from audit_k_wire import read_increments


class WindowQualification(unittest.TestCase):
    def test_keep_requires_speed_not_a_total_vram_or_memory_claim(self):
        from launch_k_wire import keep_qualified, KEEP_PARENT
        case=dict(parent=KEEP_PARENT,expand="k",cases={str(i):{} for i in range(12)},
                  summary={"base:keep":dict(passed=True,memory_pass=False)})
        self.assertTrue(keep_qualified(case,"k"))
        for bad in (case|{"parent":"other"},case|{"expand":"x"},case|{"cases":{}},
                    case|{"summary":{"base:keep":dict(passed=False,memory_pass=True)}}):
            self.assertFalse(keep_qualified(bad,"k"))

    def test_layout_cannot_run_external_on_score_or_latency_failure(self):
        r=dict(head=HEAD_PRIMARY,summary={"base-layout":{"passed":True}})
        self.assertTrue(layout_qualified(r))
        self.assertFalse(layout_qualified({**r,"head":"other"}))
        r["summary"]["base-layout"]["passed"]=False
        self.assertFalse(layout_qualified(r))

    def test_requires_sealed_matched_speed_and_memory_gate(self):
        rec=dict(primary=HEAD_PRIMARY,summary=dict(diagnostic_pass=True))
        self.assertTrue(window_qualified(rec))
        self.assertFalse(window_qualified({**rec,"primary":"wrong"}))
        self.assertFalse(window_qualified({**rec,"summary":{"diagnostic_pass":False}}))


class HeadWireTest(unittest.TestCase):
    def test_io_starts_at_first_token_and_checks_pid_and_monotonicity(self):
        self.assertEqual(read_increments([[11,1],[11,13],[11,33]],3,11),[20])
        for v in ([[11,1]],[[11,1],[12,2],[11,4]],[[11,1],[11,7],[11,4]]):
            with self.assertRaises(ValueError):read_increments(v,3,11)

    def test_two_motors_in_both_orders_for_each_request_and_budget(self):
        cases=list(head_pairs())
        self.assertEqual(len({c[0] for c in cases}),16)
        for g in (2,4):
            for row,h in ((1,"own"),(3,"common")):
                arms=[arm for _,rr,hh,arm,gg in cases if (rr,hh,gg)==(row,h,g)]
                self.assertEqual(set(arms[:2]),{"packet","q4"})
                self.assertEqual(arms[:2],arms[2:][::-1])

    @unittest.skipUnless(Path("/proc/self/io").is_file(),"requires Linux per-process I/O accounting")
    def test_account_for_actual_child_not_parent(self):
        records=[]
        with open(os.devnull,"wb") as err:
            _,events,rc=capture([sys.executable,"-c",'import os;print(os.getpid(),flush=True)'],"",err,io=records)
        self.assertEqual(rc,0)
        self.assertEqual(len(records),1)
        self.assertEqual(int(events[0][0]),records[0][0])
        self.assertGreaterEqual(records[0][1],0)
