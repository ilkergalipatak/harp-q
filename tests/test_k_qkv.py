import unittest
import numpy as np
from harpq.k_qkv import triplet, OrderedResults, rotary_rows


class QkvTests(unittest.TestCase):
    def test_only_complete_resident_triples_can_dispatch_together(self):
        keys=tuple(f"blk.4.attn_{r}.weight" for r in "qkv")
        self.assertEqual(triplet(keys[1],set(keys)),keys)
        self.assertFalse(triplet(keys[0],set(keys[:2])))
        self.assertFalse(triplet("blk.4.attn_output.weight",set(keys)))

    def test_stale_block_alias_reorder_and_incomplete_reset_fail_closed(self):
        x=np.zeros(4);keys=("q","k","v");q=OrderedResults()
        q.begin(x,keys,(1,2,3))
        for k,t in (("k",x),("q",x.view())):
            with self.assertRaises(ValueError):q.take(t,k)
        self.assertEqual(q.take(x,"q"),1)
        with self.assertRaises(ValueError):q.require_empty()
        with self.assertRaises(ValueError):q.begin(x,keys,(4,5,6))
        self.assertEqual((q.take(x,"k"),q.take(x,"v")),(2,3))
        q.require_empty()

    def test_query_key_rotary_lane_order_per_head_and_value_exemption(self):
        y=np.arange(256,dtype="f")
        expected=np.concatenate([y[s:s+128:2].tolist()+y[s+1:s+128:2].tolist() for s in (0,128)])
        for r in "qk":np.testing.assert_array_equal(rotary_rows(r,y),expected)
        self.assertIs(rotary_rows("v",y),y)
        with self.assertRaises(ValueError):rotary_rows("q",y[:127])
