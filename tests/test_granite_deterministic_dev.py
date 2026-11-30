import unittest
import numpy as np
from harpq.granite_dev_replay import check_repeat, both_margins


class ReplayTests(unittest.TestCase):
    def test_both_repeats_have_same_losses_ids_and_routes_not_just_ppl(self):
        v={"loss":np.zeros((64,64)),"pred":np.zeros((64,64),dtype="i4"),
           "routes":np.tile(np.arange(8,dtype="u1"),(64,64,24,1))}
        check_repeat(v,v)
        w=dict(v);w["routes"]=v["routes"].copy();w["routes"][0,0,1,7]=9
        with self.assertRaises(ValueError):check_repeat(v,w)

    def test_nonprogressive_reference_needs_both_panels_not_a_pooled_average(self):
        x=np.ones((64,64))
        result=both_margins({"A":(x-.1,x),"B":(x+.011,x)})
        self.assertFalse(result["promising_endpoint"])
        self.assertTrue(result["cells"]["A"]["vs_bf16"]["pass_1pct"])
