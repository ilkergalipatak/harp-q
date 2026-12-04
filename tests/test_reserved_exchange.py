import unittest
import numpy as np
from harpq.reserved_exchange import ExchangeBuyer, calibrate, verify_ledger


class ReservedExchangeTest(unittest.TestCase):
    def test_only_old_observations_set_empirical_bounds(self):
        x = np.array([0., 1., 2., 8.])[:, None, None]
        e = np.array([4., 1., 4., 8.])[:, None, None]
        lo, hi = calibrate(x, e)
        self.assertEqual((lo.item(), hi.item()), (0., 8.))

    def test_future_same_family_strict_tie_and_no_double_spend(self):
        fixed = np.array([[0,0],[1,0],[1,1],[0,1]], bool)
        cost = np.array([[0,0],[0,0],[4,5],[0,0]], float)
        b = ExchangeBuyer(np.ones_like(cost), cost, fixed, 2)
        mask = np.stack([b.commit(i, v) for i, v in enumerate([
            [[6,6],[4,4]], [[0,0],[0,0]], [[99,99],[99,99]], [[0,0],[0,0]]])], axis=1)
        self.assertEqual(b.debits[0,0].tolist(), [4,5])
        self.assertFalse(mask[0,2].any())
        np.testing.assert_array_equal(mask[1], fixed)
        verify_ledger(fixed, mask, b.debits)
        broken = b.debits.copy()
        broken[0,0,1] = 4
        with self.assertRaises(ValueError):
            verify_ledger(fixed, mask, broken)

    def test_stepwise_bids_match_scalar_book_and_ignore_future_observations(self):
        rng = np.random.default_rng(32)
        fixed = rng.integers(0,2,(8,4)).astype(bool)
        lo, cost = rng.random((8,4)), rng.random((8,4))
        paid = rng.random((5,8,4))
        def run(inputs):
            b = ExchangeBuyer(lo, cost, fixed, len(inputs))
            m = np.stack([b.commit(i, inputs[:,i]) for i in range(8)], axis=1)
            verify_ledger(fixed, m, b.debits)
            return m, b.debits
        m, d = run(paid)
        for t in range(5):
            rights = set(zip(*np.nonzero(fixed)))
            for i in range(8):
                for g in sorted(np.flatnonzero(~fixed[i]), key=lambda j:(-paid[t,i,j]*lo[i,j],j)):
                    future = [(l,j) for l,j in rights if l>i and (l-i)%2==0]
                    if not future:
                        self.assertEqual(d[t,i,g], -1)
                        continue
                    l,j = min(future,key=lambda k:(cost[k], k))
                    if paid[t,i,g]*lo[i,g] > cost[l,j]:
                        self.assertEqual(d[t,i,g], 4*l+j)
                        rights.remove((l,j))
                    else:
                        self.assertEqual(d[t,i,g], -1)
        changed = paid.copy()
        changed[:,4:] *= 99
        m2, d2 = run(changed)
        np.testing.assert_array_equal(m[:,:4], m2[:,:4])
        np.testing.assert_array_equal(d[:,:4], d2[:,:4])
