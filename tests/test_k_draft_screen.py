import unittest

from harpq.k_draft_screen import draft, screen


class DraftScreenTests(unittest.TestCase):
    def test_predict_only_from_latest_completed_occurrence_even_when_it_is_shorter(self):
        self.assertEqual(draft([4,5,8,9,4,5,7,4,5]),[7])
        self.assertEqual(draft([4,5,8,9,0,4,5]),[8,9])
        self.assertEqual(draft([7,8,9]),[])
        self.assertEqual(draft([3,3,3]),[])  # overlapping suffix is not an independent source

    def test_verified_bonus_or_first_mismatch_and_no_credit_at_horizon(self):
        prompt=[4,5,8,9,3,4]
        a=screen(prompt,[5,8,9,6,1])
        self.assertEqual((a["warm_tokens"],a["traversals"],a["saved"]),(4,2,2))
        b=screen(prompt,[5,7,6]);self.assertEqual(b["saved"],0)
        self.assertEqual(screen(prompt,[5,8])["saved"],0)
        self.assertEqual(screen(prompt,[5,8,9])["saved"],1)
        self.assertEqual(screen(prompt,[2])["traversals"],0)
        with self.assertRaises(ValueError):screen(prompt,[5,2,6])
