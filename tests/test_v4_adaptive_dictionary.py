import itertools
import unittest
import numpy as np
from harpq.v4_adaptive_dictionary import oracle_hits,causal_hits


def exact(roles,warm,cap):
    def choices(items):
        return [frozenset(x) for x in itertools.combinations(sorted(items),min(cap,len(items)))]
    states={s:0 for s in choices(warm)}
    for group in map(set,roles):
        updated={}
        for s,h in states.items():
            for v in choices(s|group):
                updated[v]=max(updated.get(v,-1),h+len(s&group))
        states=updated
    return max(states.values())


class DictionaryTest(unittest.TestCase):
    def test_hindsight_matches_exhaustive_atomic_role_optimum(self):
        rng=np.random.default_rng(32002)
        for cap in (1,2,3):
            for _ in range(40):
                roles=[rng.choice(5,size=int(rng.integers(1,4)),replace=False) for _ in range(5)]
                warm={0,2,3}
                self.assertEqual(sum(oracle_hits(roles,warm,cap,5)),exact(roles,warm,cap))

    def test_causal_change_does_not_retroactively_populate_a_slot(self):
        # The first request for key 1 was not admitted. Even when it
        # becomes desired, only the third consecutive request may hit.
        demand=np.array([[1],[1],[1],[0]])
        h,e=causal_hits(demand,np.array([1,0]),16,1,True)
        self.assertEqual(h.tolist(),[0,0,1,0])
        np.testing.assert_array_equal(causal_hits(demand[:2],np.array([1,0]),16,1,True)[0],h[:2])
        self.assertEqual(sum(e),0)
        self.assertFalse(causal_hits(demand,np.array([2,0]),16,1,False)[0].any())

    def test_duplicate_within_batch_cannot_be_claimed_as_hit(self):
        with self.assertRaises(ValueError):oracle_hits([[1,1]],set(),1,3)
        with self.assertRaises(ValueError):causal_hits(np.array([[0,0]]),np.array([1,0]),2,1,True)
