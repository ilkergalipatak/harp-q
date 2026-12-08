import unittest
import numpy as np

from harpq.calibration import projection_errors, quantize_calibrated
from harpq.hadamard_rotation import (
    fwht128,
    quantize_rotated_progressive,
    rht128_forward,
    rht128_inverse,
)
from harpq.quantization import dequantize_prefix, quantize_progressive


class HadamardRotationTests(unittest.TestCase):
    def test_fwht128_is_exact_orthonormal_involution(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((5, 256))
        y = fwht128(x)
        # Orthonormality: preserves L2 norm and inner products
        np.testing.assert_allclose(np.sum(y**2, axis=-1), np.sum(x**2, axis=-1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y @ y.T, x @ x.T, rtol=1e-12, atol=1e-12)
        # Involution: fwht128(fwht128(x)) == x
        np.testing.assert_allclose(fwht128(y), x, rtol=1e-12, atol=1e-12)

    def test_rht128_roundtrip_and_inner_product_invariance_with_edge_padding(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((13, 200))
        w = rng.standard_normal((19, 200))
        xr = rht128_forward(x, seed=42)
        wr = rht128_forward(w, seed=42)
        self.assertEqual(xr.shape, (13, 256))
        self.assertEqual(wr.shape, (19, 256))
        np.testing.assert_allclose(xr @ wr.T, x @ w.T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rht128_inverse(wr, 200, seed=42), w, rtol=1e-12, atol=1e-12)

    def test_rotated_matmul_matches_dequantized_matrix_at_every_prefix_with_zero_extra_bytes(self):
        rng = np.random.default_rng(19)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.05
        x = rng.standard_normal((16, 256)).astype(np.float32)
        bias = rng.standard_normal(128).astype(np.float32) * 0.01

        plain = quantize_progressive(w)
        rot = quantize_rotated_progressive(w, seed=99)
        self.assertEqual(rot.payload_bytes, plain.payload_bytes)
        for prefix in (1, 2, 3, 4):
            y_stream = rot.matmul(x, prefix=prefix, bias=bias)
            y_dense = (x @ rot.dequantize(prefix=prefix).T) + bias
            np.testing.assert_allclose(y_stream, y_dense, rtol=1e-5, atol=1e-5)

    def test_rht128_dramatically_reduces_outlier_quantization_error_at_equal_bytes(self):
        rng = np.random.default_rng(2026)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.03
        # Inject realistic heavy-tailed channel outliers (like LLM attention/MLP spikes)
        w[:, 7] *= 25.0
        w[:, 141] *= 30.0
        x = rng.standard_normal((64, 256)).astype(np.float32)
        x[:, 7] *= 4.0

        plain = quantize_calibrated(w, input_second_moment=np.mean(x**2, axis=0))
        x_rot = rht128_forward(x, seed=20261207).astype(np.float32)
        rot = quantize_rotated_progressive(
            w, seed=20261207, calibrated=True, rotated_input_second_moment=np.mean(x_rot**2, axis=0)
        )
        self.assertEqual(rot.payload_bytes, plain.payload_bytes)
        for prefix in (1, 2, 3, 4):
            e_plain = projection_errors(w, dequantize_prefix(plain, prefix), x)["output_relative_mse"]
            e_rot = projection_errors(w, rot.dequantize(prefix), x)["output_relative_mse"]
            self.assertLess(e_rot, 0.75 * e_plain)
            if prefix == 2:
                self.assertLess(e_rot, 0.55 * e_plain)


if __name__ == "__main__":
    unittest.main()
