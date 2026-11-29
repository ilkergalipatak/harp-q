from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_anchor_allocation import compare,decide
from audit_anchor_gguf_raw import window_losses


class Verdict(unittest.TestCase):
    def test_independent_scorer_uses_shifted_labels_and_handles_large_offsets(self):
        logits=np.array([[[1001,1000],[1002,1000]],[[999.5,1000],[1000,1000]]],dtype='f4')
        ids=np.array([[0,1,0],[1,0,1]])
        expected=[(np.logaddexp(0,1)+np.logaddexp(0,-2))/2,
                  (np.logaddexp(0,.5)+np.log(2))/2]
        np.testing.assert_allclose(window_losses(logits,ids),expected,rtol=1e-12)
        with self.assertRaises(ValueError):window_losses(logits,ids[:,:2])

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
