import unittest
import numpy as np
from harpq.anchor_packets import _encode_groups,decode_stripe
from harpq.mistral_gate_reach import measure


class GateReach(unittest.TestCase):
    def test_oracle_matches_exhaustive_signed_two_digit_search_with_fixed_w4(self):
        rng=np.random.default_rng(128)
        w=rng.uniform(-12,12,(128,128)).astype('f4');w[1,:]=0
        s=np.linspace(.5,1.5,128).astype('<f2');s[1]=0
        parts=_encode_groups(w,s);stats=measure(w,parts)
        anchor=decode_stripe(parts[:2],128).astype('f8')
        unit=np.copysign(s.astype('f8')[:,None],w)
        for i,digits in enumerate(([(a/4) for a in (-2,-1,0,1)],
                                   [(a/4+b/16) for a in (-2,-1,0,1) for b in (-2,-1,0,1)])):
            errs=np.stack([(w-(anchor+unit*z))**2 for z in digits])
            self.assertAlmostEqual(stats['oracle_sse'][i],float(errs.min(axis=0).sum()),places=9)
            self.assertLessEqual(stats['range_sse'][i],stats['oracle_sse'][i])
            self.assertLessEqual(stats['oracle_sse'][i],stats['actual_sse'][i]+1e-9)
            self.assertGreater(stats['max_anchor_beyond'][i],0)
        with self.assertRaises(ValueError):measure(w,parts[:3])
