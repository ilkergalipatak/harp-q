from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_decode_codec import check_gate_bill, check_process, literal_trace, verdict


class DecodeCodecAuditTest(unittest.TestCase):
    def test_fixed_total_cannot_hide_an_increase_to_the_bought_residual_fee(self):
        trace=[[-1,-1,0,73728],[0,0,0,4096],[0,1,0,4096],[0,2,0,8192],
               [14,0,4096,4096],[14,1,4096,12288]]
        bill=dict(index=73728,mandatory=12288,marginal=20480,total=106496,stage_reads=[2,2,1])
        self.assertEqual(check_gate_bill(trace,bill),20480)
        for wrong in (dict(mandatory=16384,marginal=16384),dict(stage_reads=[2,1,2]),
                      dict(index=69632,mandatory=16384)):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                check_gate_bill(trace,bill|wrong)
    def test_no_reusing_a_finished_run_as_the_reverse_order_replicate(self):
        scopes=set()
        step={"io_ns":10,"forward_ns":100,"verified_step_ns":120}
        check_process("first.scope",scopes,[step])
        with self.assertRaises(ValueError):
            check_process("first.scope",scopes,[step])
        for changes in ({"io_ns":0},{"io_ns":101},{"forward_ns":121},{"forward_ns":float("nan")}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                check_process("second.scope",scopes,[step|changes])
        check_process("second.scope",scopes,[step])
    def test_tail_file_is_dense_only_across_even_layers(self):
        trace=[[-1,-1,0,73728],[0,0,0,1],[13,2,0,1],[28,2,0,1],[29,1,0,1]]
        out=literal_trace(trace)
        self.assertEqual(out[0],trace[0])
        self.assertEqual(out[2:4],[[13,2,13*987136,987136],[28,2,14*987136,987136]])
        self.assertEqual(out[4],[29,1,29*1118208,1118208])
        with self.assertRaises(ValueError):
            literal_trace([trace[0],[14,2,0,1]])
    def test_both_orders_and_both_byte_caps_gate_passage(self):
        self.assertTrue(verdict([100,80,75,100],105,100,108,100)["pass"])
        for times,warm,disk in [([100,80,81,100],105,108),([100,75,75,100],107,107),
                                ([100,75,75,100],105,109)]:
            self.assertFalse(verdict(times,warm,100,disk,100)["pass"])
