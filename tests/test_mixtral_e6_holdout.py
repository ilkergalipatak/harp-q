import unittest
import numpy as np
from harpq.mixtral_e6_holdout import select_windows, transitions, summary, WINDOWS, PREFILL, LENGTH


class HoldoutTests(unittest.TestCase):
    def test_outcome_blind_windows_avoid_old_positions_and_text(self):
        corpus = np.random.default_rng(5).integers(0, 10000, 8000)
        old = [(100, 65), (4000, 65)]
        coords, ids = select_windows(corpus, old, count=4)
        np.testing.assert_array_equal(select_windows(corpus, old, count=4)[1], ids)
        self.assertEqual(ids.shape, (4, 38))
        for s in coords:
            self.assertTrue(all(s+38+64 <= t or t+n+64 <= s for t,n in old))
            old.append((s, 38))
        with self.assertRaises(ValueError):
            select_windows(np.ones(800, dtype='i8'), [(0, 65)], count=2)

    def test_set_vs_order_repair_harm_and_noop(self):
        gold=[[2,0]]*4; q=[[3,0],[0,2],[2,0],[3,0]]; m=[[0,2],[2,0],[3,0],[3,0]]
        self.assertEqual(transitions(gold,q,m), dict(n=4, wrong=2, fixed=1, broken=1, correct_after=2))
        self.assertEqual(transitions(gold,q,m,ordered=True),dict(n=4,wrong=3,fixed=1,broken=1,correct_after=1))

    def test_clustered_summary_keeps_inactive_and_rejects_an_impossible_repair(self):
        rows=[dict(window=i,pos=p,q0=[1,2],bf0=[6,0],q1=[2,0],bf1=[2,0],patched=[2,0])
              for i in range(WINDOWS) for p in range(PREFILL,LENGTH)]
        s=summary(rows)
        self.assertEqual(s['counts']['inactive']['set']['n'],768)
        self.assertEqual(s['net_ci'],[0.,0.])
        self.assertIsNone(s['repair_ci'])
        rows[0]['patched']=[3,0]
        with self.assertRaises(ValueError): summary(rows)
