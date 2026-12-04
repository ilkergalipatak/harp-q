import unittest
from hashlib import sha256

import numpy as np
from harpq.hybrid_language import next_panel, select, compare
from harpq.protected_documents import ranked_articles
from harpq.protected_rate import LayerBuyer


class HybridLanguageTest(unittest.TestCase):
    def test_both_seals_must_replay_and_neither_can_reappear(self):
        s = "1"*64
        pins = {r: sha256(str(r).encode()).hexdigest() for r in range(8)}
        order = ranked_articles(s, pins, 8)
        prior = [(p, [pins[r] for r in p]) for p in [order[:2], order[2:4]]]
        self.assertEqual(next_panel(s, pins, prior), order[4:6])
        with self.assertRaises(ValueError):
            next_panel(s, pins, prior[::-1])
        pins[order[4]] = pins[order[0]]
        with self.assertRaises(ValueError):
            next_panel(s, pins, prior)

    def test_even_fixed_and_odd_independent_across_tokens(self):
        gain = np.ones((4, 2))
        fixed = np.array([[0,1],[1,0],[1,0],[0,1]], bool)
        buyer = LayerBuyer(gain, gain, (2,2), 2)
        energy = np.array([[0.1,0.1],[10.,10.]])
        masks = np.stack([select('hybrid', i, fixed, buyer, energy) for i in range(4)], axis=1)
        buyer.finish()
        np.testing.assert_array_equal(masks[:,::2], np.broadcast_to(fixed[::2], (2,2,2)))
        self.assertFalse(np.array_equal(masks[0,1], masks[1,1]))
        self.assertTrue((masks[:,1::2].sum((1,2)) == 2).all())

    def test_document_paired_not_independent_tokens(self):
        fixed = np.full((16,63), 3.)
        hybrid = fixed + np.repeat([-.1,.1],8)[:,None]
        r = compare(fixed, hybrid)
        self.assertAlmostEqual(r['delta_nll'], 0.)
        self.assertEqual(r['better_docs'], 8)
        self.assertLess(r['ci95'][0], -.025)
        self.assertFalse(r['confirmed'])
        self.assertTrue(compare(fixed, fixed-.1)['confirmed'])
        with self.assertRaises(ValueError):
            compare(fixed, hybrid.ravel())
