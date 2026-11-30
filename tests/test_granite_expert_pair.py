import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_expert_pair import trace_bill
from harpq.granite_extent import span


class ExpertPairTests(unittest.TestCase):
    def trace(self):
        t=np.zeros((1,2,1,2,8,8),dtype=np.int64)
        for step in range(2):
            for p,part in enumerate(("input","output")):
                for e in range(8):
                    tier=e%3;depth=4 if e<2 else 3
                    _,f,h,_=span(part,tier,depth)
                    t[0,step,0,p,e]=[0,e,p,depth,depth,f,h,tier]
        return t

    def test_pair_only_reads_for_matching_nonempty_extents(self):
        t=self.trace();b=trace_bill(t)
        self.assertEqual(b["projected_reads"]*2,b["extent_reads"])
        self.assertEqual(b["file_h2d"],t[...,5:7].sum(axis=(0,1,2,3,4)).tolist())
        self.assertEqual(b["max_deferred_output"],int(t[0,0,0,1,:,5].sum()))

    def test_reject_different_identity_tier_bill_or_depth(self):
        for k,value in ((1,9),(7,1),(5,2),(3,3)):
            t=self.trace();t[0,0,0,1,0,k]=value
            with self.assertRaises(ValueError):trace_bill(t)
