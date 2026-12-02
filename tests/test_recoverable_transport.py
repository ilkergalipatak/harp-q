import unittest

from harpq.recoverable_transport import aligned_choice, ideal_cache


class TransportPrice(unittest.TestCase):
    def test_raw_wins_equal_pages_and_payload_is_not_rounded_down(self):
        self.assertEqual(aligned_choice(8192, 4096), (4096, True))
        self.assertEqual(aligned_choice(8192, 4097), (8192, False))
        with self.assertRaises(ValueError):
            aligned_choice(8000, 3500)

    def test_cache_credit_is_symmetric_and_a_full_hit_cannot_go_negative(self):
        r = ideal_cache(6 * 4096, 8 * 4096, 4 * 4096)
        self.assertEqual((r["split"], r["static"], r["saving_pct"]), (8192, 16384, 50.))
        self.assertEqual(ideal_cache(4096, 8192, 16384)["saving_pct"], None)
        with self.assertRaises(ValueError):
            ideal_cache(8192, 4096, -4096)
