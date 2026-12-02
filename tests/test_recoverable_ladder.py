import unittest
import numpy as np
from harpq.recoverable_pairs import PLAN_SHA
from hashlib import sha256


class BudgetLadder(unittest.TestCase):
    def test_equal_price_oracle_keeps_each_request_whole_and_breaks_ties_to_original(self):
        from harpq.recoverable_ladder import phases, oracle
        first,second = phases()
        self.assertEqual(((first & second).sum(),(first | second).sum()),(224,3584))
        np.testing.assert_array_equal(first.sum(1),second.sum(1))
        base = np.ones(64)
        a = base.copy()
        b = base.copy()
        a[10:17] += .2
        b[20:29] += .2
        r = oracle(a,b,base)
        self.assertEqual(r["selected_new"],7)
        self.assertAlmostEqual(r["oracle"]["point_pct"],0.)
        with self.assertRaises(ValueError):
            oracle(a,b[:1],base)

    def test_new_holdout_scores_use_their_own_frozen_window_draw(self):
        from harpq.recoverable_pairs import confirm
        base = np.ones((4,64))
        a = base + np.arange(256).reshape(4,64) * .0001
        d = (a-base).T.ravel()
        ix = np.random.default_rng(620737).integers(256,size=(10000,256))
        upper = 100*np.expm1(np.quantile(d[ix].mean(1),.95))
        self.assertAlmostEqual(confirm(a,base,seed=620737)["upper_pct"],upper)

    def test_short_direct_read_is_only_accepted_at_actual_file_end(self):
        from harpq.recoverable_ladder import eof_padding
        self.assertEqual(eof_padding(4096,4096,2240,6336),1856)
        self.assertEqual(eof_padding(0,4096,4096,6336),0)
        for got,size in [(2240,9000),(0,4096),(4097,6336)]:
            with self.assertRaises(ValueError):
                eof_padding(4096,4096,got,size)

    def test_ladder_starts_at_frozen_stride_and_only_adds_balanced_children(self):
        from harpq.recoverable_ladder import masks
        m = masks()
        self.assertEqual(list(m), [1904,2464,3024,3584])
        first = np.packbits(m[1904],bitorder="little").tobytes()
        self.assertEqual(sha256(first).hexdigest(), PLAN_SHA["stride"])
        for k, v in m.items():
            self.assertEqual((v.shape, v.dtype, v.sum()), ((32,112),np.bool_,k))
        for lo, hi in zip((1904,2464,3024),(2464,3024,3584)):
            self.assertFalse((m[lo] & ~m[hi]).any())
            self.assertLessEqual(np.ptp(m[hi].sum(1)), 2)
        self.assertTrue(m[3584].all())

    def test_positive_pooled_effect_can_hide_failing_half(self):
        from harpq.recoverable_ladder import compare
        base = np.full(64,3.)
        x = base.copy()
        x[:32] += np.log1p(.012)
        r = compare(x,base)
        self.assertLess(r["point_pct"],1.)
        self.assertAlmostEqual(r["halves"][0],1.2)
        self.assertFalse(r["within_margin"])
        self.assertTrue(compare(base,base)["within_margin"])
        with self.assertRaises(ValueError):
            compare(np.ones(32),base)
