import unittest
import numpy as np
from harpq.causal_gain import ARMS,choose,page,open_page


class Gain(unittest.TestCase):
    def test_fit_uses_both_halves_and_preserves_ties(self):
        x={k:np.ones(32) for k in ARMS};x['p0']-=.01;x['m1'][:16]-=.5;x['m2']-=.1;x['p2']-=.1
        self.assertEqual(choose(x)[0],[1,0,0,0])

    def test_wrong_or_missing_page_is_identity(self):
        import hashlib
        a=[-1,0,1,-1];b=page(a);h=hashlib.sha256(b).hexdigest()
        self.assertEqual(open_page(b,h),a);self.assertEqual(open_page(b[:-1],h),[0]*4)
        self.assertEqual(open_page(b,'0'*64),[0]*4);self.assertEqual(len(b),4096)
