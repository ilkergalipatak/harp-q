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


if __name__ == '__main__':
    unittest.main()
