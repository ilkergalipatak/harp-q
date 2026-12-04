import unittest
from hashlib import sha256
from io import BytesIO
import json
import numpy as np

from harpq.protected_documents import excluded_articles, ranked_articles, window_hits, sealed_ids


class ProtectedDocumentsTest(unittest.TestCase):
    def test_next_cohort_replays_prior_draw_and_never_substitutes_a_duplicate(self):
        from harpq.protected_documents import following_articles
        source = "a"*64
        pins = {r: sha256(str(r).encode()).hexdigest() for r in range(8)}
        ordered = ranked_articles(source, pins, 8)
        prior, following = ordered[:2], ordered[2:4]
        self.assertEqual(following_articles(source, pins, prior, [pins[r] for r in prior]), following)
        with self.assertRaises(ValueError):
            following_articles(source, pins, prior[::-1], [pins[r] for r in prior])
        pins[following[0]] = pins[prior[0]]
        with self.assertRaises(ValueError):
            following_articles(source, pins, prior, [pins[r] for r in prior])

    def test_capture_rejects_partial_or_mixed_panel_before_using_model(self):
        ids = np.arange(1024, dtype="<i8").reshape(16, 64)
        raw = BytesIO()
        np.save(raw, ids)
        content = raw.getvalue()
        pins = [sha256(row.tobytes()).hexdigest() for row in ids]
        train = "a"*64
        rows = ranked_articles(train, dict(enumerate(pins)))
        expected = dict(train=train, comparison_inputs={"wiki_validation": "v"}, provenance={"early": "e"},
                        tokenizer={"tokenizer.model": "t"})
        rec = dict(**expected, admitted=True, scored=False, collisions=0, rows=rows,
                   doc_ends=[r+1 for r in rows], prefix_sha256=pins,
                   ids_sha256=sha256(content).hexdigest())
        def load(updates, expected_pin=None, body=content):
            seal = json.dumps(dict(rec, **updates)).encode()
            return sealed_ids(seal, expected_pin or sha256(seal).hexdigest(), body, expected)
        np.testing.assert_array_equal(load({}), ids)
        for changes in ({"admitted":False}, {"scored":True}, {"collisions":1},
                        {"comparison_inputs":{}}, {"provenance":{}}, {"tokenizer":{}},
                        {"prefix_sha256":pins[::-1]}, {"rows":rows[::-1]},
                        {"doc_ends":rows}, {"rows":[0]*16}, {"missing_check":"validation"}):
            with self.assertRaises(ValueError):
                load(changes)
        with self.assertRaises(ValueError):
            load({}, "b"*64)
        with self.assertRaises(ValueError):
            load({}, body=content[:-1])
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
