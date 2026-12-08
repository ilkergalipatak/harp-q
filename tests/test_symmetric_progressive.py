"""Unit tests for opt-in symmetric mid-riser progressive 2+2+2+2 quantization."""
from __future__ import annotations

import unittest

import numpy as np

from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.symmetric_progressive import (
    pack_u2,
    quantize_symmetric_progressive,
    unpack_u2,
)


class SymmetricProgressiveTests(unittest.TestCase):
    def test_pack_unpack_u2_round_trip(self) -> None:
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 4, size=1024, dtype=np.uint8)
        packed = pack_u2(codes)
        self.assertEqual(len(packed), 256)
        np.testing.assert_array_equal(unpack_u2(packed, 1024), codes)

    def test_nested_p2_attains_exact_16_uniform_symmetric_levels(self) -> None:
        # 16 exact mid-riser levels {-15, -13, ..., +15} * delta should reconstruct with ~zero error at p2!
        delta = np.float32(0.0625)  # exact binary float so FP16 s1 = 4*delta = 0.25 is exact
        levels = (np.arange(16, dtype=np.float32) * 2.0 - 15.0) * delta
        w = np.tile(levels, (128, 8))  # 128 x 128
        q = quantize_symmetric_progressive(w, mode="nested", rotated=False)
        w2 = q.dequantize(2)
        np.testing.assert_allclose(w2, w, atol=1e-6, rtol=0.0)
        # Nested p2 has ONLY 1 FP16 scale per 128-element group (same 4.125 bpw as RTN4!)
        self.assertEqual(q.prefix_payload_bytes(2), 128 * 128 // 2 + 128 * 2)
        self.assertEqual(q.prefix_payload_bytes(4), 128 * 128 + 128 * 2)

    def test_progressive_monotonicity_and_zero_extra_bytes_vs_legacy(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.normal(0.0, 0.05, size=(256, 256)).astype(np.float32)
        legacy = quantize_progressive(w)
        for mode in ("nested", "clipped_nested", "adaptive"):
            for rotated in (False, True):
                q = quantize_symmetric_progressive(w, mode=mode, rotated=rotated)
                # Strictly <= legacy payload bytes at every prefix!
                self.assertLessEqual(q.payload_bytes, legacy.payload_bytes)
                mses = [float(np.mean((q.dequantize(p) - w) ** 2)) for p in (1, 2, 3, 4)]
                self.assertGreater(mses[0], mses[1])
                self.assertGreater(mses[1], mses[2])
                self.assertGreater(mses[2], mses[3])
                self.assertLess(mses[3], 1e-6)

    def test_clipped_nested_with_rht_beats_legacy_and_rtn4_on_outlier_weights(self) -> None:
        rng = np.random.default_rng(2026)
        w = rng.normal(0.0, 0.04, size=(256, 512)).astype(np.float32)
        # Heavy channel outliers mimicking real transformer MLP matrices
        w[:, ::32] *= 5.0
        x = rng.normal(0.0, 1.0, size=(256, 512)).astype(np.float32)
        x[:, ::32] *= 2.5

        def rel_mse(w_hat: np.ndarray) -> float:
            ref = x @ w.T
            diff = x @ (w_hat - w).T
            return float(np.mean(diff**2) / np.mean(ref**2))

        # Static RTN4 control
        g = w.reshape(256, 4, 128)
        s = (np.max(np.abs(g), axis=-1, keepdims=True) / 7.0).astype(np.float16).astype(np.float32)
        w_rtn4 = (np.clip(np.rint(g / np.where(s > 0, s, 1.0)), -7, 7) * s).reshape(256, 512)

        q_leg = quantize_progressive(w)
        q_sym_rht = quantize_symmetric_progressive(w, mode="clipped_nested", rotated=True)

        # Same 4.125 bpw as RTN4 at p2, strictly fewer bytes than legacy p2!
        self.assertEqual(q_sym_rht.prefix_payload_bytes(2), 256 * 512 // 2 + 256 * 4 * 2)
        self.assertLess(rel_mse(q_sym_rht.dequantize(1)), 0.7 * rel_mse(dequantize_prefix(q_leg, 1)))
        self.assertLess(rel_mse(q_sym_rht.dequantize(2)), 0.4 * rel_mse(dequantize_prefix(q_leg, 2)))
        self.assertLess(rel_mse(q_sym_rht.dequantize(2)), rel_mse(w_rtn4))

    def test_non_multiple_of_128_edge_padding_and_zero_rows(self) -> None:
        rng = np.random.default_rng(9)
        w = rng.normal(0.0, 0.1, size=(130, 150)).astype(np.float32)
        w[0, :] = 0.0
        for rotated in (False, True):
            q_nest = quantize_symmetric_progressive(w, mode="nested", rotated=rotated)
            w4_nest = q_nest.dequantize(4)
            np.testing.assert_allclose(w4_nest, w, atol=5e-3)
            self.assertLess(float(np.sqrt(np.mean((w4_nest - w) ** 2))), 1e-3)
            q = quantize_symmetric_progressive(w, mode="clipped_nested", rotated=rotated)
            w4 = q.dequantize(4)
            self.assertEqual(w4.shape, (130, 150))
            self.assertLess(float(np.sqrt(np.mean((w4 - w) ** 2))), 3.5e-3)
            x = rng.normal(0.0, 1.0, size=(8, 150)).astype(np.float32)
            np.testing.assert_allclose(q.matmul(x, 2), x @ q.dequantize(2).T, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
