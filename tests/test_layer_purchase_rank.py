import unittest

import numpy as np

from harpq.layer_purchase_rank import choose, singleton_gate, joint_gate, check_reads


class LayerValue(unittest.TestCase):
    def setUp(self):
        # base, full, then each of the 32 single purchases. Benefits increase by index.
        self.rows = np.vstack([np.full((2, 32), 4.), 4.-np.arange(32)[:, None]*np.ones((1, 32))/100])

    def test_ranking_and_held_sign_do_not_use_or_retrain_on_held(self):
        self.assertEqual(choose(self.rows)["top"], list(range(31, 23, -1)))
        self.assertEqual(choose(self.rows)["bottom"], list(range(8)))
        self.assertTrue(singleton_gate(self.rows, self.rows)["pass"])
        flip = self.rows.copy()
        flip[2:] = flip[2:][::-1]
        self.assertFalse(singleton_gate(self.rows, flip)["pass"])
        tied = np.full_like(self.rows, 5)
        self.assertEqual(choose(tied)["top"], list(range(8)))
        self.assertIsNone(singleton_gate(tied, self.rows)["rho"])
        self.assertFalse(singleton_gate(tied, self.rows)["pass"])

    def test_joint_uses_real_combination_not_sum_of_singletons(self):
        rows = {k: np.full(32, x) for k,x in dict(top=1.,base=3.,stride=2.,bottom=2.8,full=.8).items()}
        self.assertTrue(joint_gate(rows)["pass"])
        rows["stride"][:16] = .9
        self.assertFalse(joint_gate(rows)["pass"])

    def test_read_accounting_rejects_even_one_unfunded_read_or_missing_record(self):
        paid = list(range(0,32,4))
        counts = [99]*32
        rows = [[i, 37617664, 14680064 if i in paid else 0, 99 if i in paid else 0] for i in range(32)]
        self.assertEqual(check_reads(rows, paid, counts), 112*(1<<20))
        with self.assertRaises(ValueError): check_reads(rows[:-1], paid, counts)
        rows[1][2] = 4096
        with self.assertRaises(ValueError): check_reads(rows, paid, counts)
