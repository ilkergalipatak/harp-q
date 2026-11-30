import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class CopyTraceTests(unittest.TestCase):
    def test_tail_attribution_counts_only_selected_stage_two_and_requires_upload(self):
        from attribute_k_tail import attribute
        v=dict(reads=[["x",1,4096,2,4,5],["x",2,4096,8,13,18],["y",2,8192,40,60,65]],
               uploads=[["x",1,10,5,19,21,22,25],["x",2,12,6,27,31,33,38],["y",2,15,5,67,69,71,72]])
        self.assertEqual(attribute(v,{"x"}), dict(file=4096,body=12,ns=19))
        for bad in (dict(v,uploads=v["uploads"][:1]),dict(v,reads=v["reads"]+[v["reads"][1]])):
            with self.assertRaises(ValueError):attribute(bad,{"x"})

    def test_screen_requires_measurable_share_matched_controls_and_host_ceiling(self):
        from audit_k_slab import screening
        plain=[dict(first=8000,peak=123)]*4
        traced=[dict(first=8000,peak=124,phases=dict(host=500000000))]*4
        self.assertFalse(screening(plain,traced,124)["invest"])
        self.assertTrue(screening(plain,[dict(traced[0],phases=dict(host=900000000))]*4,124)["invest"])
        for bad in ([dict(traced[0],first=9600)]*4,[dict(traced[0],peak=125)]*4,[{"failure":"oom-kill"}]+traced[1:]):
            self.assertFalse(screening(plain,bad,124)["valid"])

    def test_both_texts_and_budgets_have_reversed_plain_and_trace_pairs(self):
        from launch_k_host import copy_design
        trials=list(copy_design())
        self.assertEqual(len(trials),16)
        for g in (2,4):
            for row,h in [(1,"own"),(3,"common")]:
                a,b=([tag.split("-")[-1] for tag,r,hist,_,budget,_ in trials
                      if (tag[1],r,hist,budget)==(rep,row,h,g)] for rep in ("0","1"))
                self.assertEqual(set(a),{"plain","trace"});self.assertEqual(b,a[::-1])

    def test_projection_trace_wraps_original_calls_and_detaches_before_warm(self):
        from harpq.k_copy_trace import ColdCopyTrace
        def load(name, depth, *, span=None):
            if span:span(name,0,4096,1,2,3)
            return [b"abcd"],4096
        e=SimpleNamespace(reader=SimpleNamespace(load=load),host_plane=bytearray,
                          device_plane=lambda t,w:(bytes(t),w))
        trace=ColdCopyTrace(e,clock=iter([5,7,9,12]).__next__)
        parts,b=e.reader.load("proj",1)
        self.assertEqual((e.device_plane(e.host_plane(parts[0]),2),b),((b"abcd",2),4096))
        self.assertEqual(trace.finish(),dict(reads=[["proj",0,4096,1,2,3]],
                         uploads=[["proj",0,4,2,5,7,9,12]]))
        self.assertIs(e.reader.load,load);self.assertIs(e.host_plane,bytearray)
        self.assertEqual(e.device_plane(e.host_plane(b"next"),1),(b"next",1))

    def test_ledger_binds_time_order_stage_sizes_widths_and_complete_chain(self):
        from harpq.k_copy_trace import account
        expect=[("p",[(4096,10,2),(8192,30,6)])]
        report=dict(reads=[["p",0,4096,10,20,30],["p",1,8192,32,40,50]],
                    uploads=[["p",0,10,2,55,70,72,90],["p",1,30,6,100,110,112,140]])
        self.assertEqual(account(report,expect,145),dict(frames=2,file=12288,body=40,
                         read=18,auth=20,host=25,device=46,other=36))
        from copy import deepcopy
        for field,i,j,value in (("reads",0,1,1),("reads",1,3,19),("uploads",0,2,15),
                                ("uploads",1,3,2),("uploads",0,4,48),("uploads",1,7,111)):
            bad=deepcopy(report);bad[field][i][j]=value
            with self.assertRaises(ValueError):account(bad,expect,145)
        with self.assertRaises(ValueError):account({**report,"uploads":report["uploads"][:1]},expect,145)
