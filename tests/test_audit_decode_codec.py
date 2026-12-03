from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_decode_codec import check_gate_bill, check_process, check_priced_catalogs, hybrid_trace, literal_trace, verdict


class DecodeCodecAuditTest(unittest.TestCase):
    def test_verify_even_unpurchased_frame_identity_and_rebound_odd_parent(self):
        from harpq.literal_transport import hybrid_extent
        keys=[(k,s) for k in range(448) for s in range(2 if k//14%2 else 3)]
        t=[[-1,-1,0,73728]]+[[k,s,0,0] for k,s in keys]
        old={(k,s):(o,n,b"a"*32) for k,s,o,n in literal_trace(t)[1:]}
        new={(k,s):(*hybrid_extent(k,s),b"b"*32 if k//14%2 and s==1 else b"a"*32) for k,s in keys}
        self.assertEqual(check_priced_catalogs(old,new),(896,224))
        for key,edit in [((447,1),lambda a:(*a[:2],b"a"*32)),
                         ((446,0),lambda a:(*a[:2],b"b"*32)),
                         ((433,2),lambda a:(a[0]+4096,*a[1:]))]:
            broken=new.copy(); broken[key]=edit(broken[key])
            with self.assertRaises(ValueError): check_priced_catalogs(old,broken)
    def test_hybrid_trace_preserves_optional_frame_price_not_original_offset(self):
        t=[[-1,-1,0,73728],[14,1,0,1101824],[28,1,0,1101824],[28,2,0,987136]]
        self.assertEqual(hybrid_trace(t)[1:],[
            [14,1,14*1118208,1101824],[28,1,14*(1118208+1101824),1118208],
            [28,2,14*987136,987136]])
        for row in ([14,1,0,1118208],[28,2,0,991232],[14,2,0,987136]):
            with self.assertRaises(ValueError): hybrid_trace([t[0],row])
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
