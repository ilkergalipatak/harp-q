import unittest


class CopyFixtureTest(unittest.TestCase):
    def test_replay_only_the_observed_materializations_no_io_or_cuda(self):
        from harpq.wave_copy_probe import materializations
        b,m,t=2621440,1114112,983040
        for copy_tail in (False,True):
            seq=materializations(copy_tail)
            self.assertEqual(seq.count(b),448);self.assertEqual(seq.count(m),448)
            self.assertEqual(seq.count(t),224 if copy_tail else 0)
            self.assertEqual(sum(seq),1673527296+220200960*copy_tail)
            self.assertEqual(seq[:3],(b,m,t if copy_tail else b))
        with self.assertRaises(ValueError):materializations('true')

    def test_both_rows_in_both_orders_not_pooled_independent_prompts(self):
        from harpq.wave_copy_probe import control_delta
        rows=[[10,12],[12,14],[11,15],[10,13]]
        r=control_delta(rows);self.assertEqual(r['paired_s'],[[2,2],[1,2]])
        self.assertTrue(r['all_slower'])
        rows[2][0]=9
        self.assertFalse(control_delta(rows)['all_slower'])
        with self.assertRaises(ValueError):control_delta(rows[:3])
