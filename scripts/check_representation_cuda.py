#!/usr/bin/env python3
"""Mandatory NVIDIA proof for selected C2 teacher hooks; never a throughput test."""
import unittest

from w4_inputs import runtime
import numpy as np
import torch

from collect_representation_probe import collect_selected
from harpq.w4_protocol import diagnostic_rows


class Teacher(torch.nn.Module):
    def __init__(self, mode='normal'):
        super().__init__()
        self.a = torch.nn.Linear(2, 2, bias=False)
        self.b = torch.nn.Linear(2, 2, bias=False)
        self.unselected = torch.nn.Linear(2, 2, bias=False)
        self.mode = mode

    def forward(self, ids, use_cache):
        assert use_cache is False
        x = torch.stack((ids, ids+1), dim=-1).half()
        if self.mode == 'nonfinite':
            x[0, 0, 0] = float('nan')
        self.a(x)
        if self.mode == 'failure':
            raise RuntimeError('injected teacher failure')
        if self.mode == 'duplicate':
            self.a(x)
        if self.mode != 'missing':
            self.b(x)
        return self.unselected(x)


class CollectorTests(unittest.TestCase):
    def test_selected_rows_determinism_and_unchanged_weights(self):
        model = Teacher().half().cuda().eval()
        original = [p.detach().clone() for p in model.parameters()]
        ids = np.arange(320, dtype=np.int64).reshape(20, 16)
        expected = np.stack((ids.ravel(), ids.ravel()+1), axis=1)[diagnostic_rows(320)]
        calls = []
        handle = model.unselected.register_forward_pre_hook(lambda *args: calls.append(1))
        try:
            first = collect_selected(model, ids, {'a':model.a, 'b':model.b})
            second = collect_selected(model, ids, {'a':model.a, 'b':model.b})
            self.assertEqual(list(first), ['a','b'])
            for name in first:
                np.testing.assert_array_equal(first[name], expected.astype(np.float32))
                np.testing.assert_array_equal(first[name], second[name])
            self.assertEqual(len(calls), 40)
            self.assertEqual(len(model.unselected._forward_pre_hooks), 1)
            self.assertFalse(model.a._forward_pre_hooks)
            for before, after in zip(original, model.parameters()):
                self.assertTrue(torch.equal(before, after))
        finally:
            handle.remove()

    def test_failure_coverage_nonfinite_and_cleanup(self):
        for mode in ('failure','missing','duplicate','nonfinite'):
            with self.subTest(mode=mode):
                model = Teacher(mode).half().cuda().eval()
                with self.assertRaises((ValueError, RuntimeError)):
                    collect_selected(model, np.arange(16).reshape(2,8), {'a':model.a,'b':model.b})
                self.assertFalse(model.a._forward_pre_hooks)
                self.assertFalse(model.b._forward_pre_hooks)

    def test_invalid_inputs_fail_before_collection(self):
        model = Teacher().half().cuda().eval()
        for ids in (np.zeros((2,8)), np.array([[-1]]), np.array([1,2]), np.empty((0,8),int)):
            with self.assertRaises(ValueError):
                collect_selected(model, ids, {'a':model.a})
        with self.assertRaises(ValueError):
            collect_selected(model.train(), np.ones((1,8),int), {'a':model.a})


if __name__ == '__main__':
    runtime()  # Missing CUDA is an error, never a silently skipped test.
    unittest.main(verbosity=2)
