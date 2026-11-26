import unittest
import numpy as np
from harpq.decode_routes import opening_counts, active_decode
from harpq.checkpoint_block import expect_sessions


class DecodeRouteTests(unittest.TestCase):
    def test_exclude_first_eos_and_after_not_other_rows(self):
        ids=np.array([[7,2,4,5],[10,9,7,6],[2,3,3,3],[4,3,1,2]])
        np.testing.assert_array_equal(active_decode(ids),[[1,0,0,0],[1,1,1,1],[0,0,0,0],[1,1,1,0]])
        for bad in (np.array([[3.0]]),np.array([[-1]]),np.array([[32000]]),np.empty((1,0),int)):
            with self.assertRaises(ValueError):active_decode(bad)

    def test_keep_each_request_and_layer_independent(self):
        a=np.array([[[[6,5],[5,0],[0,5]],[[0,5],[6,5],[1,2]]],
                    [[[0,5],[6,5],[6,5]],[[2,1],[7,6],[0,6]]]])
        normal,guard=opening_counts(a)
        for r in range(2):
            for layer in range(2):
                for armed,actual in ((False,normal),(True,guard)):
                    lru=[];expected=[]
                    for q in a[r,layer]:
                        lru,opened=expect_sessions(lru,[q.tolist()],armed);expected.append(len(opened))
                    self.assertEqual(actual[r,layer].tolist(),expected)
        self.assertEqual(int((normal-guard).sum()),2)
        for v in (a.astype(float),a[...,0],np.full_like(a,8),np.zeros_like(a)):
            with self.assertRaises(ValueError):opening_counts(v)
