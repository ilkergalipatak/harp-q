from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_anchor_allocation import compare,decide


class Verdict(unittest.TestCase):
    def test_small_favorable_noisy_or_incomplete_results_do_not_promote(self):
        y=np.ones(64);x=y-.004
        other=compare(x,y)
        self.assertLess(other['upper'],0)
        self.assertFalse(decide({'w6':other,'rotated':other,'q4':other})['w6'])
        large=compare(y-.01,y)
        r=decide({'w6':large,'rotated':large,'q4':compare(y+.02,y)})
        self.assertTrue(r['w6'] and r['location']);self.assertFalse(r['external'])
        with self.assertRaises(ValueError):compare(x[:-1],y)
        self.assertGreater(compare(y+np.repeat([-.2,.19],32),y)['upper'],0)
