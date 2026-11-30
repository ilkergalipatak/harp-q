import unittest
import numpy as np
from harpq.granite_pressure import compare_panel, envelope, inspect_log, admission_outcome, unit_oom


class GranitePressureTests(unittest.TestCase):
    def test_quality_equivalence_requires_two_directions(self):
        x = np.ones((64,64))
        self.assertTrue(compare_panel(x,x,x)["equivalent"])
        for y,z in ((x,x+.04),(x+.04,x)):
            r = compare_panel(x,y,z)
            self.assertFalse(r["equivalent"])
            self.assertNotEqual(r["q4_vs_harp"]["pass_1pct"],r["harp_vs_q4"]["pass_1pct"])

    def test_payload_not_padded_file_must_exceed_combined_limits(self):
        self.assertEqual(envelope(0,1),(6144,640))
        self.assertEqual(envelope(1,705<<20),(384,320))
        with self.assertRaises(ValueError):envelope(2,704<<20)
        with self.assertRaises(ValueError):envelope(-1,705<<20)

    def test_three_records_do_not_substitute_for_a_complete_clock(self):
        partial = "GXPROBE 335544320 209715200 2\nGXBUDGET 335544320 202000000 204000000 0 0 0\n"
        with self.assertRaisesRegex(ValueError,"clock"):
            inspect_log(partial,320)

    def test_admission_needs_an_independent_resource_failure(self):
        self.assertEqual(admission_outcome(-9,1,None),"host_oom")
        self.assertEqual(admission_outcome(0,0,"torch_cuda_oom"),"device_oom")
        with self.assertRaises(ValueError):admission_outcome(-9,0,None)
        with self.assertRaises(ValueError):admission_outcome(1,1,None)

    def test_failed_scope_without_oom_result_is_not_memory_evidence(self):
        c={"group":"run-test.scope","host":384}
        s=dict(Id=c["group"],Result="oom-kill",LoadState="loaded",ActiveState="failed",
               MemoryMax=str(384<<20),MemoryPeak=str(384<<20),MemorySwapMax="0",OOMPolicy="stop")
        self.assertTrue(unit_oom(c,s))
        self.assertFalse(unit_oom(c,{**s,"Result":"signal"}))
        self.assertFalse(unit_oom(c,{**s,"Id":"run-unrelated.scope"}))
