import unittest

import numpy as np


class BlindDenseTests(unittest.TestCase):
    def test_fixed_strata_guard_and_content_exclusion_precede_any_inference(self):
        from harpq.blind_dense import select
        corpus=np.arange(6000,dtype='<i8')
        # First center overlaps a known interval. Second center's prompt appears
        # in train; third appears elsewhere in test. Fourth appears in validation.
        starts=[(2*i+1)*500-24 for i in range(6)]
        corpus[5500:5516]=corpus[starts[2]:starts[2]+16]
        train=corpus[starts[1]:starts[1]+16].copy()
        valid=corpus[starts[3]:starts[3]+16].copy()
        picks,rows=select(corpus,train,valid,[(450,550)])
        self.assertEqual(picks,[450-64-48,starts[1]-1,starts[2]-1,starts[3]-1,starts[4],starts[5]])
        np.testing.assert_array_equal(rows,np.stack([corpus[s:s+48] for s in picks]))
        for blocked in ([(-1,25)],[(5000,6500)],[(0,1000)]):
            with self.assertRaises(ValueError):select(corpus,train,valid,blocked)

    def test_six_orders_balance_three_arms_and_reverse_budget_order(self):
        from harpq.blind_dense import schedule
        from itertools import permutations
        jobs=schedule()
        self.assertEqual(len(jobs),len(set(jobs)))
        self.assertEqual(len(jobs),36)
        for h in (2,4):
            p=[tuple(lane for row,g,lane in jobs if g==h and row==i) for i in range(6)]
            self.assertEqual(set(p),set(permutations(('serial','verify','q4'))))
        self.assertEqual([g for i,g,k in jobs if i==1],[4]*3+[2]*3)
