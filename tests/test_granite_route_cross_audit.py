import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class RouteTape(unittest.TestCase):
    def test_cross_arm_rejects_changed_order_or_single_coefficient_bit(self):
        from audit_granite_route_cross import verify_dispatch
        ids=np.arange(8,dtype=np.uint8).reshape(1,1,8)
        gates=np.full_like(ids,0x3e00,dtype="<u2")  # eight BF16 1/8
        verify_dispatch(ids,gates,ids,gates)
        bad=gates.copy();bad[...,0]+=1
        for r,g in [(ids,bad),(ids[...,::-1],gates)]:
            with self.assertRaises(ValueError):verify_dispatch(r,g,ids,gates)

    def test_invalid_natural_coefficients_are_rejected_even_if_self_equal(self):
        from audit_granite_route_cross import verify_dispatch
        ids=np.arange(8,dtype=np.uint8);g=np.zeros(8,dtype="<u2")
        for word in (0,0x7fc0,0xbf80):
            g[0]=word
            with self.assertRaises(ValueError):verify_dispatch(ids,g,ids,g)
