import itertools
import unittest
from harpq.up_envelope import price


class UpEnvelopeTest(unittest.TestCase):
    def test_optimistic_floor_holds_for_any_cache_split(self):
        # Required compact bodies, in units; two distinct suffix leaves. A miss
        # costs its body or more. No byte can pay for two distinct objects.
        sizes = (6, 7, 3, 2, 2)
        for cap in range(23):
            bounds = price(6, 7+3, 2*2, cap, 4)
            for mask in itertools.product((False,True), repeat=len(sizes)):
                cached = sum(b for b, keep in zip(sizes,mask) if keep)
                if cached <= cap:
                    self.assertLessEqual(bounds['min_guest'], sum(sizes)-cached)
            self.assertEqual(bounds['not_ruled_out_by_floor'], bounds['min_guest']<=4)
            self.assertEqual(bounds['extra_capacity_to_match'], max(0, sum(sizes)-cap-4))
            self.assertEqual(bounds['up_ceiling'], cap+4-10-4)

    def test_empty_capacity_and_reject_rates_or_negative_bytes(self):
        self.assertEqual(price(0,10,2,0,5)['up_ceiling'], -7)
        self.assertEqual(price(5,0,0,6,0)['min_guest'], 0)
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):price(4,7,bad,2,3)
