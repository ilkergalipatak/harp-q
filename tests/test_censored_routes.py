import itertools
import unittest

import numpy as np
from harpq.censored_routes import PAIRS, allowed_pairs, path_bounds


class CensoredRouteTests(unittest.TestCase):
    def test_absent_watched_expert_is_not_an_unknown_expert(self):
        ok=allowed_pairs(np.array([[1,0,5]],dtype='u1'),5)
        choices=lambda j:{tuple(x) for x in PAIRS[ok[0,j]]}
        self.assertEqual(choices(2),{(0,2)})
        self.assertNotIn((0,2),choices(0));self.assertNotIn((1,2),choices(1))
        for seen in (2,7):
            with self.assertRaises(ValueError):allowed_pairs(np.array([[seen]],dtype='u1'),5)
        with self.assertRaises(ValueError):allowed_pairs(np.array([[7]],dtype='u1'),7)

    def test_bounds_are_attainable_with_one_consistent_sequence(self):
        seq=[[(3,5)],[(0,3),(2,7)],[(0,2)]]
        choices=np.array([[[tuple(p) in t for p in PAIRS] for t in seq]])
        lo,hi=path_bounds(choices)
        # Both transitions can occur separately, never simultaneously.
        self.assertEqual((lo.tolist(),hi.tolist()),([1],[1]))
        rng=np.random.default_rng(40);cs=rng.integers(0,28,(6,5,2))
        for cand in cs:
            valid=np.stack([np.isin(np.arange(28),t) for t in cand])[None]
            actual=[sum(PAIRS[a,0]==PAIRS[b,1] for a,b in zip(q,q[1:])) for q in itertools.product(*cand)]
            l,h=path_bounds(valid);self.assertEqual((int(l[0]),int(h[0])),(min(actual),max(actual)))
        choices[:,1]=False
        with self.assertRaises(ValueError):path_bounds(choices)
