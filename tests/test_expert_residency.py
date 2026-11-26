import itertools
import unittest

import numpy as np
from harpq.expert_residency import features, fit, hits, seats


class ExpertResidencyTests(unittest.TestCase):
    def test_first_access_misses_every_request_even_for_static_experts(self):
        q=np.array([[[[0,2],[2,1],[2,1],[0,1]]],[[[2,0],[3,1],[1,2],[4,2]]]])
        ids=np.array([[5,5,5,2],[4,2,1,0]])
        pinned,recent=features(q,ids)
        self.assertEqual(pinned[:,0].tolist(),[[0,1,2,0,0,0,0,0],[0]*8])
        self.assertEqual(recent[:,0].tolist(),[3,0])
        self.assertEqual(hits(pinned,recent,[6]).tolist(),[[3],[0]])
        self.assertEqual(hits(pinned,recent,[-1]).tolist(),[[3],[0]])

    def test_matches_bruteforce_including_mixed_and_ties(self):
        s=np.array([[8,1,0,0,0,0,0,0],[1,1,1,1,1,0,0,0]])
        r=np.array([2,7])
        for mode in ('static','recent','mixed'):
            for b in (0,2,4):
                plan=fit(s,r,b,mode)
                codes=([-1,0] if mode=='recent' else list(range(256))+([-1] if mode=='mixed' else []))
                def value(l,c):
                    return r[l] if c==-1 else sum(s[l,e] for e in range(8) if c&(1<<e))
                best=max(value(0,i)+value(1,j) for i,j in itertools.product(codes,repeat=2)
                         if seats(i)+seats(j)==b)
                self.assertEqual(sum(map(seats,plan)),b)
                self.assertEqual(sum(hits(s[None],r[None],plan)[0]),best)
        self.assertEqual(fit(s,r,3,'mixed'),[1,-1])
        self.assertEqual(fit(np.zeros_like(s),np.zeros_like(r),2,'mixed').count(-1),0)

    def test_reject_invalid_budget_or_observation(self):
        s=np.ones((2,8),int);r=np.ones(2,int)
        for b,m in ((1,'recent'),(17,'static'),(True,'mixed'),(2,'wrong')):
            with self.assertRaises(ValueError):fit(s,r,b,m)
        with self.assertRaises(ValueError):hits(s[None],r[None],[256,0])
        with self.assertRaises(ValueError):features(np.ones((1,1,2,2),int),np.ones((1,2),int))
