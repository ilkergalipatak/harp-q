import unittest

from scripts.audit_gate_cache_certificate import certify


class GateCacheCertificateTest(unittest.TestCase):
    def test_exact_density_bound_with_cold_fill_and_unequal_alternatives(self):
        # (resident bytes, wire bytes, originally retained). Both tied best
        # frames fit. Including even a fraction of a lower-density item loses.
        result = certify([(4, 5, True), (8, 10, True), (4, 4, False)], 12, 3)
        self.assertEqual(result["best_density"], [5, 4])
        self.assertEqual(result["saved_across_warm_hits"], 45)

    def test_does_not_certify_slack_or_a_better_alternative(self):
        for items in ([(4, 5, True)], [(8, 8, True), (4, 5, False)]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                certify(items, 8, 3)
