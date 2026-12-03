import unittest

from harpq.protected_documents import excluded_articles, ranked_articles, window_hits


class ProtectedDocumentsTest(unittest.TestCase):
    def test_all_overlapping_exact_matches_not_just_endpoints(self):
        self.assertEqual(window_hits([1, 2, 1, 2, 1, 7, 1], [1, 2, 1]), [0, 2])
        self.assertEqual(window_hits([1, 1], [1, 2, 1]), [])
        with self.assertRaises(ValueError):
            window_hits([1, 1], [])

    def test_exclude_whole_article_and_both_sides_of_crossing_not_adjacent(self):
        cuts = [2, 76, 150, 240, 350]
        self.assertEqual(excluded_articles(cuts, [(75, 77), (150, 151)]), {0, 1, 2})
        self.assertEqual(excluded_articles(cuts, [(0, 2), (76, 150)]), {1})
        with self.assertRaises(ValueError):
            excluded_articles(cuts, [(348, 351)])

    def test_fixed_rank_duplicates_stop_without_substitution(self):
        from hashlib import sha256
        pin = "a" * 64
        candidates = {10:"b"*64, 20:"c"*64, 12:"d"*64}
        expected = sorted(candidates, key=lambda r: sha256(f"harpq-protected-rate-v1:{pin}:{r}".encode()).digest())[:2]
        self.assertEqual(ranked_articles(pin, candidates, 2), expected)
        candidates[expected[1]] = candidates[expected[0]]
        with self.assertRaises(ValueError):
            ranked_articles(pin, candidates, 2)
        with self.assertRaises(ValueError):
            ranked_articles(pin, candidates, 4)
