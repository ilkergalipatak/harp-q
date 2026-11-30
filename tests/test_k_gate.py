import os
import unittest
import numpy as np
from harpq.k_anchor import WIDTH,split
from harpq.k_qkv import OrderedResults


class GateTests(unittest.TestCase):
    def test_only_gate_up_with_both_names_in_this_block_can_share(self):
        from harpq.k_gate import pair_keys
        keys=("blk.4.ffn_gate.weight","blk.4.ffn_up.weight")
        for k in keys:self.assertEqual(pair_keys(k,set(keys)),keys)
        for k in (keys[0],"blk.4.ffn_down.weight","blk.5.ffn_up.weight"):
            self.assertFalse(pair_keys(k,{keys[0],"blk.5.ffn_gate.weight"}))
        q=OrderedResults(2);x=object();q.begin(x,keys,(3,7))
        self.assertEqual(q.take(x,keys[0]),3)
        with self.assertRaises(ValueError):q.take(object(),keys[1])
        self.assertEqual(q.take(x,keys[1]),7)
        with self.assertRaises(ValueError):q.take(x,keys[1])

    @unittest.skipUnless(os.environ.get("HARPQ_K_PAIR_LIB"),"requires b6000 host pair and sealed single-dot libraries on Linux")
    def test_corrected_dot_exact_for_mixed_kinds_and_each_prefix(self):
        from harpq.k_host import HostDot
        from harpq.k_gate import PairDot
        rng=np.random.default_rng(23014);rows,cols=128,768
        old=HostDot(os.environ["HARPQ_K_HOST_LIB"]);pair=PairDot(os.environ["HARPQ_K_PAIR_LIB"])
        x=rng.normal(size=cols).astype("f");weights={}
        for kind,widths in WIDTH.items():
            raw=rng.integers(256,size=(rows*cols//256,sum(widths)),dtype="u1")
            sl=slice(0,4) if kind=="Q4_K" else slice(-2,None)
            raw[:,sl]=rng.uniform(-.02,.02,(len(raw),2 if kind=="Q4_K" else 1)).astype("<f2").view("u1")
            weights[kind]=split(kind,raw)
        for a in weights:
            for b in weights:
                for i in range(1,len(weights[a])+1):
                    for j in range(1,len(weights[b])+1):
                        specs=[(a,weights[a][:i]),(b,weights[b][:j])]
                        want=np.stack([old(k,w,rows,cols,x,"q8x2") for k,w in specs])
                        np.testing.assert_array_equal(pair(specs,rows,cols,x).view("u4"),want.view("u4"))
        with self.assertRaises(ValueError):pair([(a,[]),(b,weights[b])],rows,cols,x)
