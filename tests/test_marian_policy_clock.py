import unittest

from harpq.marian_cache_clock import policy_schedule, policy_cost


class PolicyClockTests(unittest.TestCase):
    def test_both_policies_visit_each_direction_and_occupy_each_slot(self):
        self.assertEqual([policy_schedule(p) for p in range(4)],
                         [("wide", False), ("folded", False), ("folded", True), ("wide", True)])
        for bad in (-1, 4, True):
            with self.assertRaises(ValueError):
                policy_schedule(bad)

    def test_free_cost_per_sentence_even_if_translations_have_different_lengths(self):
        folded=[[(20,8,[3]),(10,8,[]),(30,8,[2,3])]]*2
        wide=[[(40,9,[]),(20,9,[4]*3),(60,9,[5])]]*2
        r=policy_cost(folded,wide,["a","a","b"],teacher=False)
        self.assertEqual(r["mean_ratio"],2)
        self.assertEqual(r["ratio_ci95"],[2,2])
        self.assertEqual(r["round_ratios"],[2,2])
        self.assertAlmostEqual(r["mean_delta_ms"],20e-6)
        self.assertEqual(r["classification"],"slower")
        with self.assertRaises(ValueError):policy_cost(folded,wide,["a","a","b"],teacher=True)

    def test_teacher_weights_positions_not_short_sentences_and_requires_both_rounds(self):
        folded=[[(100,8,[10]),(100,8,[20]*4)]]*2
        wide=[[(100,8,[20]),(100,8,[30]*4)],folded[0]]
        r=policy_cost(folded,wide,["a","b"],teacher=True)
        self.assertAlmostEqual(r["mean_ratio"],230/180)
        self.assertEqual(r["folded"]["samples"],10)
        self.assertEqual(r["classification"],"inconclusive")
        with self.assertRaises(ValueError):policy_cost(folded[:1],wide,["a","b"],teacher=True)
