import unittest

import numpy as np

from harpq.mistral_kv import ARMS, assemble, placement, contrasts


class HistoryTests(unittest.TestCase):
    def test_actual_donor_rows_are_selected_per_layer_and_component(self):
        a = np.array([[10], [11], [20], [21]])
        v = a + 100
        for layer in (0, 1, 2, 31):
            k, val = assemble(a, v, layer, ARMS, np.concatenate)
            use = [False, True, False, True, layer < 2, layer >= 2, False]
            use_v = [False, False, True, True, layer < 2, layer >= 2, False]
            np.testing.assert_equal(k, np.concatenate([a[2*i:2*i+2] for i in use]))
            np.testing.assert_equal(val, np.concatenate([v[2*i:2*i+2] for i in use_v]))
            k[:] = 0
            self.assertEqual(a[0, 0], 10)
        for bad in ((a[:3], v[:3], 0, ARMS), (a, v[:2], 0, ARMS),
                    (a, v, 32, ARMS), (a, v, 1, ['other'])):
            with self.assertRaises(ValueError):
                assemble(*bad, np.concatenate)

    def test_equal_packet_multiset_but_different_times(self):
        early = [placement('both', i) for i in range(128)]
        delayed = [placement('delayed', i) for i in range(128)]
        self.assertEqual(early[:8], ['attn']*8)
        self.assertEqual(delayed[8:16], ['attn']*8)
        self.assertEqual(early.count('attn'), delayed.count('attn'))
        self.assertEqual(delayed[16:], ['w4']*112)
        for args in [('keys', 0), ('both', -1)]:
            with self.assertRaises(ValueError):
                placement(*args)

    def test_factorial_differences_keep_interaction_signed(self):
        n = {k: np.full((32, 120), x) for k, x in zip(ARMS, [1, 2, 3, 7, 4, 5, 1])}
        m = contrasts(n)
        self.assertEqual(m['kv_interaction'], 3.)
        self.assertEqual(m['layer_interaction'], -1.)
        self.assertEqual(m['delayed_minus_early'], -6.)
        n['base'] = np.zeros((32, 119))
        with self.assertRaises(ValueError):
            contrasts(n)

    def test_plan_accounts_for_h2d_from_ram_and_extra_stage_misses(self):
        from harpq.mistral_kv import expected_counts
        cost = {'w4': (23552, 3708235776, 3795845120), 'attn': (24000, 3720000000, 3810000000)}
        cold = expected_counts(cost, 'attn', False)
        warm = expected_counts(cost, 'attn', True)
        self.assertEqual(cold['ssd_physical'] - warm['ssd_physical'], 503316480)
        self.assertEqual(cold['weight_h2d'] - warm['weight_h2d'], 267407360)
        self.assertEqual(warm['requests'], 24000)
        self.assertEqual(warm['status_d2h'], 4*(224+24000))
        for key in cold:
            both = sum(expected_counts(cost, placement('both', i), i>0)[key] for i in range(16))
            late = sum(expected_counts(cost, placement('delayed', i), i>0)[key] for i in range(16))
            self.assertEqual(both, late)
