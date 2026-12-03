from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_decode_codec import check_process, literal_trace, verdict


class DecodeCodecAuditTest(unittest.TestCase):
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
