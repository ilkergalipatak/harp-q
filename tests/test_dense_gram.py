import unittest
import numpy as np

from harpq.dense_gram import (gram_sweep, gram_pair, screen_gate, check_original_replay,
                              cpu_window_mse, screen_decision)
from harpq.quantization import quantize_progressive
from harpq.group_balance import balanced_w4


class DenseGramTests(unittest.TestCase):
    def test_even_two_extra_index_bytes_fail_the_original_gate(self):
        rows={}
        for tag in ('q_proj','k_proj','v_proj'):
            rows[tag]={m:{'sizes':{'index.bin':9,'base.pack':4096,'refine-1.pack':4096}}
                       for m in ('control','candidate')}
        gates=[{'passed':True},{'passed':True}]
        self.assertTrue(screen_decision(rows,gates)['passed'])
        rows['q_proj']['candidate']['sizes']['index.bin']+=2
        r=screen_decision(rows,gates)
        self.assertTrue(r['quality']);self.assertFalse(r['passed'])
        self.assertEqual(r['size_deltas']['q_proj'],{'index.bin':2})

    def test_cpu_error_projection_reproduces_output_difference_by_window(self):
        rng=np.random.default_rng(491)
        x=rng.normal(size=(8,3,12)).astype('f4')
        w=rng.normal(size=(7,12)).astype('f4'); q=w.round()
        expect=((x@w.T-x@q.T).astype('f8')**2).mean((1,2))
        np.testing.assert_allclose(cpu_window_mse(x,w-q),expect,rtol=2e-6)

    def test_original_replay_cannot_cancel_window_errors(self):
        old = np.ones(64)
        new = old.copy(); new[:2] += [.01,-.01]
        with self.assertRaises(ValueError):
            check_original_replay(old,new)
        self.assertLess(check_original_replay(old,old+1e-6),2e-6)

    def test_screen_gates_individual_matrices_not_just_the_mean(self):
        x = np.ones((3,24))
        self.assertTrue(screen_gate(x, .8*x)['passed'])
        self.assertFalse(screen_gate(x,x*np.array([[1.01],[.5],[.5]]))['passed'])
        with self.assertRaises(ValueError):
            screen_gate(x,x*float('nan'))

    def test_sweep_matches_exhaustive_coordinate_loss(self):
        rng = np.random.default_rng(96)
        act = rng.normal(size=(2, 10, 5))
        gram = act.transpose(0, 2, 1) @ act
        error = rng.normal(size=(2, 4, 5))
        old = rng.integers(-2, 2, size=error.shape, dtype=np.int8)
        scale = rng.uniform(.2, 1.2, size=(2, 4))
        actual = gram_sweep(error, old, scale, gram)
        truth = old.copy()
        for g,r in np.ndindex(scale.shape):
            for c in range(5):
                vals = [int(truth[g,r,c]), -2, -1, 0, 1]
                def loss(v):
                    q = truth[g,r].copy()
                    q[c] = v
                    e = error[g,r] - (q - old[g,r]) * scale[g,r]
                    return e @ gram[g] @ e
                truth[g,r,c] = min(vals, key=loss)
        np.testing.assert_array_equal(actual, truth)

    def test_zero_scale_and_equal_loss_keep_old(self):
        old = np.zeros((1,2,1), dtype=np.int8)
        np.testing.assert_array_equal(gram_sweep(np.array([[[.5],[8.]]]),old,
                                      np.array([[1.,0.]]),np.ones((1,1,1))),old)

    def test_packed_axis_order_and_base_preservation(self):
        rng = np.random.default_rng(71)
        w = rng.normal(size=(128,256)).astype('f4')
        ctrl,_ = balanced_w4(w, quantize_progressive(w, stage_count=2))
        gs = np.stack([np.eye(128), np.eye(128)*2])
        cand = gram_pair(w,ctrl,gs)
        self.assertIs(cand.stages[0],ctrl.stages[0])
        np.testing.assert_array_equal(cand.stages[1].scales,ctrl.stages[1].scales)
        self.assertEqual(cand.payload_bytes,ctrl.payload_bytes)
        self.assertTrue(np.all(abs(w-cand.dequantize(2)) <= abs(w-ctrl.dequantize(2))+1e-6))
