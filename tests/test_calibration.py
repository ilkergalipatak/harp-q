import tempfile
from pathlib import Path
import unittest
import numpy as np

from harpq.calibration import quantize_calibrated, assign_pair, projection_errors
from harpq.quantization import dequantize_prefix, quantize_progressive, progressive_matmul
from harpq.chunk_container import write_chunked_container
from harpq.model_pilot import load_prefix


class CalibrationTests(unittest.TestCase):
    def test_projection_metrics_distinguish_covariance_and_diagonal_proxy(self):
        m = projection_errors(np.array([[1.,2.]]), np.array([[1.,1.]]), np.eye(2))
        self.assertAlmostEqual(m['output_relative_mse'], .2)
        self.assertAlmostEqual(m['weight_mse'], .5)
        self.assertAlmostEqual(m['signed_weight_bias'], -.5)
        c = projection_errors(np.array([[1.,1.]]), np.array([[.5,1.5]]), np.ones((2,2)))
        self.assertEqual(c['output_relative_mse'], 0)
        self.assertGreater(c['diagonal_error_energy'], 0)

    def test_assignment_matches_independent_exhaustive_search(self):
        w = np.array([[-1.4, -.25, 0., .2, 1.3]], dtype=np.float64)
        q1, q2 = assign_pair(w, np.array([.6]), np.array([.15]), .05)
        actual = .05*(w-.6*q1)**2 + (w-.6*q1-.15*q2)**2
        all_errors = np.stack([.05*(w-.6*a)**2 + (w-.6*a-.15*b)**2
                               for a in range(-2, 2) for b in range(-2, 2)])
        np.testing.assert_allclose(actual, all_errors.min(axis=0), rtol=0, atol=1e-15)

    def test_joint_fit_improves_four_bit_objective_without_extra_bytes(self):
        w = np.random.default_rng(34).normal(0, .1, (128, 128)).astype(np.float32)
        old = quantize_progressive(w)
        new = quantize_calibrated(w)
        errors = lambda q: [np.sum((w-dequantize_prefix(q, prefix=p)).astype(np.float64)**2)
                             for p in (1, 2)]
        before, after = errors(old), errors(new)
        self.assertLess(after[1], .95 * before[1])
        self.assertLessEqual(.05*after[0]+after[1], .05*before[0]+before[1]+1e-8)
        self.assertEqual([s.payload_bytes for s in old.stages], [s.payload_bytes for s in new.stages])

    def test_weighted_guard_determinism_and_format_roundtrip(self):
        rng = np.random.default_rng(8)
        w = rng.normal(0, .2, (3, 129)).astype(np.float32)
        moment = np.exp(np.linspace(-3, 3, 129))
        old = quantize_progressive(w)
        new = quantize_calibrated(w, input_second_moment=moment)
        again = quantize_calibrated(w, input_second_moment=moment * 16)
        normalized = moment / moment.mean() + .01
        error = lambda q,p: np.sum((w-dequantize_prefix(q,p)).astype(np.float64)**2*normalized)
        self.assertLessEqual(error(new,2), error(old,2)+1e-7)
        self.assertLessEqual(.05*error(new,1)+error(new,2), .05*error(old,1)+error(old,2)+1e-7)
        for a,b in zip(new.stages, again.stages):
            np.testing.assert_array_equal(a.packed_codes, b.packed_codes)
            np.testing.assert_array_equal(a.scales, b.scales)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'candidate'
            write_chunked_container(path, {'w':new})
            x = rng.normal(size=(2,129)).astype(np.float32)
            for p in range(1,5):
                decoded = dequantize_prefix(new,p)
                self.assertTrue(np.isfinite(decoded).all())
                np.testing.assert_array_equal(decoded, load_prefix(path,'w',p))
                np.testing.assert_allclose(progressive_matmul(x,new,prefix=p),x@decoded.T,
                                           atol=2e-5,rtol=2e-5)

    def test_zero_and_invalid_inputs(self):
        zero = quantize_calibrated(np.zeros((2,3)), input_second_moment=np.zeros(3))
        np.testing.assert_array_equal(dequantize_prefix(zero), np.zeros((2,3)))
        for stats in [np.ones(2), [-1,1,1], [1,np.nan,1], [1,np.inf,1]]:
            with self.assertRaises(ValueError):
                quantize_calibrated(np.zeros((2,3)), input_second_moment=stats)
        with self.assertRaises(ValueError):
            quantize_calibrated([[np.inf]])
