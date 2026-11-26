import unittest

from harpq.router_changes import classify, compare_window


class RouterChangeTests(unittest.TestCase):
    def test_top_two_separates_swaps_from_one_and_two_replacements(self):
        z = [8, 7, 6, 5, 4, 3, 2, 1]
        for pair, kind in [((0, 1), 'same'), ((1, 0), 'swap'),
                           ((2, 0), 'one'), ((2, 3), 'two')]:
            q = [0.] * 8
            q[pair[0]], q[pair[1]] = 9., 8.
            row = classify(z, [0, 1], q, pair)
            self.assertEqual(row['change'], kind)
            self.assertEqual(row['added'], sorted(set(pair) - {0, 1}))
            self.assertEqual(row['gap23'], 1)

    def test_rejects_wrong_order_nonfinite_or_duplicate_ids_but_keeps_observed_ties(self):
        z = [8, 7, 7, 5, 4, 3, 2, 1]
        row = classify(z, [0, 2], z, [0, 1])
        self.assertEqual((row['gap23'], row['change']), (0, 'one'))
        for scores, pair in [(z, [0, 0]), (z, [0, 3]), (z, [2, 0]),
                             (z, [0, -1]), ([float('nan')] + z[1:], [0, 1])]:
            with self.assertRaises(ValueError):
                classify(scores, pair, z, [0, 1])

    def test_prefill_replacement_can_be_masked_but_decode_replacement_cannot(self):
        old, new = [[0, 1], [1, 2], [3, 0]], [[0, 2], [2, 1], [3, 0]]
        self.assertEqual(compare_window(old, new, [0, 1, 2, 3]), ([], []))
        self.assertEqual(compare_window(old[:1], new[:1], [0, 2]), ([2], [1]))
        with self.assertRaises(ValueError):
            compare_window(old[:1], new[:1], [0, 1])
        with self.assertRaises(ValueError):
            compare_window(old, new[:1], [0, 2])
