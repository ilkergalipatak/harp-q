import unittest
import numpy as np
from harpq.odd_swap_probe import roster, summarize, prefix_and_self


class OddSwapTests(unittest.TestCase):
    def test_batched_queries_equal_isolated_causal_substitution_over_two_layers(self):
        def evolve(k,q):
            w=np.exp(k*q); return q+(w*k).sum()/w.sum()
        def full(x):
            return np.array([evolve(x[:p+1],v) for p,v in enumerate(x)])
        x=np.array([.1,-.2,.3,.2]); base=x.copy(); changed=x+.12
        allowed=prefix_and_self(len(x))
        for _ in range(2):
            both=np.r_[base,changed]
            changed=np.array([evolve(both[a],q) for a,q in zip(allowed,changed)])
            base=full(base)
        for p in range(len(x)):
            z=x.copy(); z[p]+=.12
            self.assertAlmostEqual(changed[p],full(full(z))[p])

    def test_exhausts_only_within_odd_layer_paid_for_unpaid(self):
        f = np.array([[1,0,0],[1,0,1],[0,1,0],[1,1,1]],bool)
        price = np.where(f, 27, 27)
        self.assertEqual(roster(f,price),[(1,0,1),(1,2,1)])
        price[1,0] += 1
        with self.assertRaises(ValueError):
            roster(f,price)

    def test_requires_coincident_signs_and_counts_ambiguous_separately(self):
        # dims case x position x history: a mean sign is not a co-occurrence count
        s = np.array([[[-2.,1.],[-1.,-2.]]])
        n = np.array([[[.1,.2],[-.2,.000001]]])
        r = summarize([(3,1,5)],s,n)[0]
        self.assertEqual((r["local_better"],r["opposite"],r["nll_tie_given_better"]),(3,1,1))
        self.assertTrue(r["opposite_mean"])
        self.assertEqual(r["nll_worse_histories"],1)
        with self.assertRaises(ValueError):
            summarize([(3,1,5)],s,n*float("nan"))
