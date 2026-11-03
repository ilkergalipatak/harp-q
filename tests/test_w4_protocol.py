import unittest

import numpy as np

from harpq.w4_protocol import SEEDS, conditions, select_tokens, token_hash, diagnostic_rows


class W4ProtocolTests(unittest.TestCase):
    def data(self):
        return dict(train=np.arange(300*512+13), validation=np.arange(80*513),
                    test=np.arange(90*513))

    def test_frozen_selection_and_replay(self):
        arrays, info = select_tokens(self.data())
        again, replay = select_tokens(self.data())
        self.assertEqual(info, replay)
        for seed in SEEDS:
            expected = np.sort(np.random.Generator(np.random.PCG64(seed)).choice(
                np.arange(4, 300), 128, replace=False))
            self.assertEqual(info['calibration_blocks'][str(seed)], expected.tolist())
            actual = arrays[f'calibration_{seed}']
            np.testing.assert_array_equal(actual[:, 0], expected*512)
            np.testing.assert_array_equal(actual, again[f'calibration_{seed}'])
            self.assertEqual(actual.shape, (128, 512))
            self.assertEqual(len(set(expected)), 128)
            self.assertGreaterEqual(int(expected.min()), 4)

    def test_eval_excludes_seen_positions_and_has_exact_targets(self):
        arrays, info = select_tokens(self.data())
        for split, first, end in [('validation', 8, 72), ('test', 16, 80)]:
            actual = arrays[split]
            np.testing.assert_array_equal(actual.ravel(), np.arange(first*513, end*513))
            self.assertEqual(actual.shape, (64, 513))
            self.assertEqual(actual.shape[0]*(actual.shape[1]-1), 32768)
            self.assertEqual(info['token_sha256'][split], token_hash(actual))

    def test_overlap_is_recorded_not_assumed_disjoint(self):
        _, info = select_tokens(self.data())
        a, b = map(str, SEEDS[:2])
        expected = sorted(set(info['calibration_blocks'][a]) & set(info['calibration_blocks'][b]))
        self.assertEqual(info['overlapping_blocks'][f'{a}:{b}'], expected)
        self.assertTrue(expected)

    def test_short_or_invalid_data_rejected(self):
        for split, length in [('train', 131*512), ('validation', 72*513-1), ('test', 80*513-1)]:
            data = self.data()
            data[split] = np.arange(length)
            with self.assertRaises(ValueError):
                select_tokens(data)
        for bad in [np.array([-1]), np.array([1.5]), np.ones((2, 3)), np.array([True])]:
            data = self.data()
            data['train'] = bad
            with self.assertRaises(ValueError):
                select_tokens(data)

    def test_canonical_hash_not_host_dtype_dependent(self):
        self.assertEqual(token_hash(np.array([1, 2], dtype='>i4')),
                         token_hash(np.array([1, 2], dtype='<i8')))
        self.assertNotEqual(token_hash(np.array([1, 2])), token_hash(np.array([2, 1])))

    def test_diagnostics_bounded_over_whole_sequence(self):
        rows = diagnostic_rows(65536)
        self.assertEqual(len(rows), 256)
        self.assertEqual(len(set(rows)), 256)
        self.assertEqual((rows[0], rows[-1]), (0, 65535))
        np.testing.assert_array_equal(diagnostic_rows(4), np.arange(4))
        with self.assertRaises(ValueError):
            diagnostic_rows(0)
        with self.assertRaises(ValueError):
            diagnostic_rows(True)

    def test_twenty_conditions_no_missing_bad_prefix(self):
        names = conditions()
        self.assertEqual(len(names), 20)
        self.assertEqual(len(set(names)), 20)
        for seed in SEEDS:
            self.assertIn(f'gptq4_{seed}', names)
            for prefix in range(1, 5):
                self.assertIn(f'harpq{prefix}_{seed}', names)


if __name__ == '__main__':
    unittest.main()
