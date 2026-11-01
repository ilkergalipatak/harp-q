from pathlib import Path
import tempfile
import unittest

import numpy as np

from harpq.chunk_container import write_chunked_container
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.model_pilot import (
    next_token_nll, quality_summary, token_windows, load_prefix, rtn4, storage_bytes,
)


class ModelPilotTests(unittest.TestCase):
    def test_disjoint_windows_and_insufficient_input(self):
        np.testing.assert_array_equal(token_windows(np.arange(12), 3, 2),
                                      [[0, 1, 2, 3], [4, 5, 6, 7]])
        for args in [(np.arange(7), 3, 2), (np.arange(12), 0, 2),
                     (np.arange(12), 3, True), (np.arange(12.0), 3, 2)]:
            with self.assertRaises((ValueError, TypeError)):
                token_windows(*args)

    def test_next_token_shift_and_last_logit_excluded(self):
        logits = np.array([[0., 2., 0.], [0., 0., 2.], [100., -100., -100.]])
        total, count = next_token_nll(logits, [0, 1, 2])
        self.assertEqual(count, 2)
        self.assertAlmostEqual(total, 2 * np.log1p(2 * np.exp(-2)))

    def test_weighted_summary_not_average_window_perplexity(self):
        result = quality_summary([(2., 1), (3., 3)])
        self.assertEqual(result['target_tokens'], 4)
        self.assertEqual(result['mean_nll'], 1.25)
        self.assertAlmostEqual(result['perplexity'], np.exp(1.25))
        for windows in [[], [(float('nan'), 1)], [(1., 0)], [(-1., 2)]]:
            with self.assertRaises(ValueError):
                quality_summary(windows)

    def test_nonfinite_and_bad_labels_fail_closed(self):
        for logits, ids in [(np.zeros((3, 2)), [0, 2, 1]),
                            (np.full((3, 2), np.inf), [0, 1, 0]),
                            (np.zeros((3, 2)), [0., 1., 0.])]:
            with self.assertRaises((ValueError, TypeError)):
                next_token_nll(logits, ids)

    def test_real_serialized_prefixes_and_storage(self):
        matrix = quantize_progressive(np.random.default_rng(12).normal(size=(129, 257)))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'weights'
            write_chunked_container(path, {'layer': matrix})
            metadata = (path / 'index.bin').stat().st_size + (path / 'manifest.json').stat().st_size
            full = sum(p.stat().st_size for p in path.iterdir())
            for prefix in range(1, 5):
                np.testing.assert_array_equal(load_prefix(path, 'layer', prefix),
                                              dequantize_prefix(matrix, prefix=prefix))
                sizes = storage_bytes(path, prefix)
                self.assertEqual(sizes['metadata_bytes'], metadata)
                self.assertEqual(sizes['full_artifact_bytes'], full)
                self.assertEqual(sizes['selected_pack_bytes'] % 4096, 0)
                self.assertEqual(sizes['selected_total_bytes'], metadata + sizes['selected_pack_bytes'])
            self.assertEqual(storage_bytes(path, 4)['selected_total_bytes'], full)
            for prefix in [0, 5, True]:
                with self.assertRaises(ValueError):
                    storage_bytes(path, prefix)
            (path / 'refine-3.pack').unlink()
            with self.assertRaises(ValueError):
                storage_bytes(path, 4)

    def test_rtn_zero_padding_finite_and_grid(self):
        weights = np.array([[0., 0., 0.], [-7., 0., 7.]], dtype=np.float32)
        decoded, payload = rtn4(weights)
        np.testing.assert_array_equal(decoded, weights)
        self.assertEqual(payload, 2 * (64 + 2))
        with self.assertRaises(ValueError):
            rtn4(np.array([[np.nan]]))
