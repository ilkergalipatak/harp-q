import itertools
import unittest

import numpy as np

from harpq.granite_residence_floor import max_saved, marginal_floor
from harpq.granite_rtn_placement import replay


def exhaustive(trace, slots):
    """Allow bypass, retain/free arbitrary available pairs after each batch."""
    states={frozenset(): 0}
    for row in trace:
        nxt={}
        for kept,hits in states.items():
            available=kept.union(row)
            score=hits+len(kept.intersection(row))
            for subset in itertools.combinations(available,min(slots,len(available))):
                key=frozenset(subset)
                nxt[key]=max(nxt.get(key,-1),score)
        states=nxt
    return max(states.values())


class ResidenceBounds(unittest.TestCase):
    def test_against_exhaustive_including_batched_reuse_and_endpoint_ties(self):
        rng=np.random.default_rng(57)
        for _ in range(50):
            groups=[tuple(rng.choice(5,size=rng.integers(1,4),replace=False)) for _ in range(7)]
            for c in range(6):
                self.assertEqual(max_saved(groups,c),exhaustive(groups,c))
        self.assertEqual(max_saved([[1,2],[1,2],[1,2]],1),2)

    def test_rejects_duplicates_and_invalid_capacity(self):
        for rows,c in [([[1,1]],2),([[0]],True),([[0]],-1),([],1),([[]],1),([[-1]],1)]:
            with self.assertRaises(ValueError):max_saved(rows,c)

    def test_per_layer_and_per_request_cold_no_w8_is_saved(self):
        trace=np.broadcast_to(np.arange(8),(2,3,2,8))
        order=np.tile(np.arange(32),(2,1))
        for c in (1,2):
            fixed=replay(trace,order,c,2*c)
            # All eight experts repeat at every step. A fixed map is optimal here.
            f=marginal_floor(trace,c,2*c)
            self.assertEqual(f["file"],fixed["file"])
            self.assertEqual(f["h2d"],fixed["h2d"])
            self.assertEqual(f["saved_h2d_requests"],2*2*(3-1)*c)
            self.assertEqual(f["saved_file_requests"],2*2*(3-1)*3*c)
            for key in ("file","h2d"):
                self.assertEqual(f[key],sum(row[key] for row in f["per_request"]))

    def test_rejects_malformed_top_eight_or_disjoint_tiers(self):
        for x,g,h in [(np.zeros((1,2,24,8),int),1,2),(np.arange(8).reshape(1,1,1,8),16,17)]:
            with self.assertRaises(ValueError):marginal_floor(x,g,h)
