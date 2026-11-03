import unittest
import numpy as np

from harpq.representation_diagnostic import assign_pair, fit_scales, objective


class RepresentationMathTests(unittest.TestCase):
    def test_assignment_matches_all_sixteen_pairs_for_both_grids_and_lambdas(self):
        rng = np.random.default_rng(18)
        w = rng.normal(size=(4, 31))
        s1, s2 = np.array([.6, 0, .12, 0]), np.array([.13, .2, 0, 0])
        for grid in ('A', 'S'):
            levels = np.arange(4) - (2 if grid == 'A' else 1.5)
            for lam in (.05, 1.):
                q1, q2 = assign_pair(w, s1, s2, grid, lam)
                actual = lam*(w-s1[:, None]*q1)**2 + (w-s1[:, None]*q1-s2[:, None]*q2)**2
                costs = [lam*(w-s1[:, None]*a)**2 + (w-s1[:, None]*a-s2[:, None]*b)**2
                         for a in levels for b in levels]
                np.testing.assert_allclose(actual, np.min(costs, axis=0), rtol=0, atol=2e-15)
                self.assertTrue(np.isin(q1, levels).all() and np.isin(q2, levels).all())

    def test_assignment_preserves_asymmetric_ties_and_symmetric_even_index_ties(self):
        from harpq.calibration import assign_pair as original
        w = np.array([[-2., -1.5, -.5, 0., .5, 1.5]])
        z, one = np.zeros(1), np.ones(1)
        expected = original(w, z, one, .05)
        actual = assign_pair(w, z, one, 'A', .05)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        _, second = assign_pair(np.array([[-1., 0., 1.]]), z, one, 'S', 1.)
        np.testing.assert_array_equal(second, [[-1.5, .5, .5]])

    def test_scale_solver_uses_lambda_in_the_normal_equations(self):
        q1 = np.array([[-1.5, -.5, .5, 1.5]])
        q2 = np.array([[.5, -1.5, 1.5, -.5]])
        w, d = .6*q1 + .2*q2, np.array([[1., 2., 3., 5.]])
        self.assertNotEqual(np.sum(d*q1*q2), 0)  # Orthogonal codes cannot detect lambda here.
        outputs = []
        for lam in (.05, 1.):
            # Independent augmented weighted least-squares construction.
            design = np.vstack([np.column_stack([q1[0], np.zeros(4)]),
                                np.column_stack([q1[0], q2[0]])])
            importance = np.sqrt(np.r_[lam*d[0], d[0]])
            expected = np.linalg.lstsq(design*importance[:, None],
                                      np.tile(w[0], 2)*importance, rcond=None)[0]
            self.assertTrue(np.all(expected > 0))
            s1, s2 = fit_scales(w, d, q1, q2, lam)
            np.testing.assert_array_equal(np.r_[s1, s2], expected.astype(np.float16).astype(float))
            loss, e2 = objective(w, d, q1, q2, s1, s2, lam)
            np.testing.assert_array_equal(e2, np.sum(d*(w-q1*s1[:, None]-q2*s2[:, None])**2, axis=1))
            np.testing.assert_array_equal(loss, lam*np.sum(d*(w-q1*s1[:, None])**2, axis=1)+e2)
            outputs.append(np.r_[s1, s2])
        self.assertFalse(np.array_equal(*outputs))

    def test_rank_deficiency_nonnegative_boundary_and_fp16_overflow(self):
        w, d, q = np.ones((2, 4)), np.ones((2, 4)), np.ones((2, 4))
        for lam in (.05, 1.):
            s1, s2 = fit_scales(w, d, -q, -q, lam)
            np.testing.assert_array_equal(s1+s2, [0, 0])
            s1, s2 = fit_scales(w, d, q*0, q, lam)
            np.testing.assert_array_equal(s1, [0, 0])
            np.testing.assert_array_equal(s2, [1, 1])
        with self.assertRaises(OverflowError):
            fit_scales(w*100000, d, q, q*0, .05)


class RepresentationPairTests(unittest.TestCase):
    def test_a05_is_bit_identical_to_original_on_padding_and_multiple_fit_chunks(self):
        from harpq.representation_diagnostic import fit_pair
        from harpq.calibration import quantize_calibrated
        from harpq.quantization import dequantize_prefix, unpack_2bit, _matrix_to_group_blocks
        rng = np.random.default_rng(9)
        for shape in ((3, 129), (129, 257)):
            w = rng.normal(0, .15, shape).astype(np.float32)
            for moment in (None, np.zeros(shape[1]), np.exp(np.linspace(-4, 4, shape[1]))):
                original = quantize_calibrated(w, input_second_moment=moment)
                pair = fit_pair(w, 'A05', input_second_moment=moment)
                for i in range(2):
                    codes = unpack_2bit(original.stages[i].packed_codes, np.prod(original.padded_shape))
                    grouped = _matrix_to_group_blocks(codes.reshape(original.padded_shape), (128,128), 128)
                    np.testing.assert_array_equal(pair.indices[i], grouped.reshape(-1,128)+2)
                    np.testing.assert_array_equal(pair.scales[i], original.stages[i].scales.reshape(-1))
                    self.assertEqual(pair.decode(i+1).tobytes(), dequantize_prefix(original,i+1).tobytes())

    def test_all_conditions_have_finite_replay_and_protected_fit_traces(self):
        from harpq.representation_diagnostic import fit_pair
        rng = np.random.default_rng(53)
        for condition in ('A05', 'A10', 'S05', 'S10'):
            for w in (rng.normal(0,.2,(2,129)), np.full((2,129), .15), np.full((2,129), -.15),
                      np.zeros((2,129))):
                m2 = np.exp(np.linspace(-2, 2, 129))
                pair = fit_pair(w, condition, input_second_moment=m2)
                again = fit_pair(w, condition, input_second_moment=m2*16)
                self.assertEqual(pair.indices.tobytes(), again.indices.tobytes())
                self.assertEqual(pair.scales.tobytes(), again.scales.tobytes())
                self.assertEqual(pair.fit_trace.shape, (17,2))
                self.assertTrue(np.isfinite(pair.fit_trace).all())
                self.assertTrue(np.all(np.diff(pair.fit_trace, axis=0) <= 0))
                for prefix in (1, 2):
                    self.assertTrue(np.isfinite(pair.decode(prefix)).all())
                    self.assertEqual(pair.decode(prefix).shape, w.shape)
                    if not np.any(w):
                        np.testing.assert_array_equal(pair.decode(prefix), w)
                self.assertFalse(pair.indices.flags.writeable)
                self.assertFalse(pair.scales.flags.writeable)

    def test_trace_final_objective_matches_stored_scales_and_selected_lambda(self):
        from harpq.representation_diagnostic import fit_pair
        from harpq.quantization import _group_blocks_to_matrix
        w = np.random.default_rng(10).normal(0,.1,(128,128)).astype(np.float32)
        d = np.linspace(.1, 3, 128); normalized = d/d.mean()+.01
        for condition in ('A05', 'A10', 'S05', 'S10'):
            pair = fit_pair(w, condition, input_second_moment=d)
            values = pair.indices.astype(np.float64)-(2 if condition[0]=='A' else 1.5)
            decoded = [_group_blocks_to_matrix((values[i]*pair.scales[i,:,None].astype(float)).reshape(
                        1,1,128,1,128),(128,128),(128,128)) for i in range(2)]
            d1 = np.sum(normalized*(w-decoded[0])**2)
            d2 = np.sum(normalized*(w-decoded[0]-decoded[1])**2)
            lam = .05 if condition.endswith('05') else 1.
            np.testing.assert_allclose(pair.fit_trace[-1], [lam*d1+d2,d2], rtol=2e-15)

    def test_invalid_boundaries_do_not_enter_production_decoder(self):
        from harpq.representation_diagnostic import fit_pair
        from harpq.quantization import dequantize_prefix
        for weights in ([], [[np.nan]], [[np.inf]], [[1j]], np.empty((0,2))):
            with self.assertRaises((ValueError, TypeError)):
                fit_pair(weights, 'A05')
        for moment in ([1], [1,-1], [1,np.inf], [1,1j]):
            with self.assertRaises(ValueError):
                fit_pair(np.ones((1,2)), 'A05', input_second_moment=moment)
        with self.assertRaises(ValueError):
            fit_pair(np.ones((1,2)), 'S99')
        pair = fit_pair(np.zeros((1,2)), 'S05')
        with self.assertRaises(TypeError):
            dequantize_prefix(pair, 1)
        for prefix in (0,3,True,1.5):
            with self.assertRaises((TypeError,ValueError)):
                pair.decode(prefix)


if __name__ == '__main__':
    unittest.main()
