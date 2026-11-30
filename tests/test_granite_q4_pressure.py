import unittest
import numpy as np
from harpq.granite_pressure import compare_panel, envelope, inspect_log, admission_outcome, unit_oom, verify_q6_types


class Q6ComparisonTests(unittest.TestCase):
    def test_q8_requires_reciprocal_equivalence_in_every_context(self):
        from harpq.granite_pressure import q8_gate
        a=np.ones((64,64));panels={k:(a,a,a) for k in ("A0","A8","B0","B8")}
        self.assertTrue(q8_gate(panels)["equivalent"])
        panels["B8"]=(a,a,a-.0101)
        r=q8_gate(panels);self.assertFalse(r["equivalent"])
        self.assertGreater(r["cells"]["B8"]["harp_vs_q8"]["upper95_ratio"],1.01)
        del panels["A0"]
        with self.assertRaises(ValueError):q8_gate(panels)

    def test_suffix_uses_63_targets_per_window_for_the_registered_bootstrap(self):
        from harpq.granite_progressive import quality_delta
        a=np.ones((64,64));b=a.copy();b[:,0]+=2
        self.assertGreater(quality_delta(b,a,64)["upper95_ratio"],1.01)
        self.assertEqual(quality_delta(b[:,1:],a[:,1:],64,positions=63)["upper95_ratio"],1)
        with self.assertRaises(ValueError):quality_delta(b[:,1:],a[:,1:],64)

    def test_first_position_share_weights_targets_not_subgroup_ppls(self):
        from harpq.granite_pressure import position_excess
        a=np.ones((64,64));b=a.copy();b[:,0]+=1;b[:,1:]+=.25
        r=position_excess(b,a)
        self.assertEqual(r["first"]["targets"],64)
        self.assertEqual(r["rest"]["targets"],4032)
        self.assertEqual(r["total_nats"],1072)
        self.assertAlmostEqual(r["first_fraction"],64/1072)
        self.assertIsNone(position_excess(a,a)["first_fraction"])
        with self.assertRaises(ValueError):position_excess(a[:1],a)

    def test_q6_does_not_inherit_q4_labels_or_pass_one_sided(self):
        z=np.ones((64,64))
        got=compare_panel(z,z,z+.02,"q6")
        self.assertNotIn("q4",got["ppl"])
        self.assertFalse(got["q6_vs_harp"]["pass_1pct"])
        self.assertTrue(got["harp_vs_q6"]["pass_1pct"])
        self.assertFalse(got["equivalent"])
        self.assertTrue(compare_panel(z,z,z,"q6")["equivalent"])

    def test_standard_q6_inventory_is_not_a_mixed_recipe(self):
        verify_q6_types({"Q6_K":169,"F32":73})
        for bad in ({"Q4_K":144,"Q6_K":25,"F32":73},{"Q6_K":169,"F16":73},{"Q6_K":168,"F32":73}):
            with self.assertRaises(ValueError):verify_q6_types(bad)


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
