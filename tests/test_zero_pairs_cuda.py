"""Run on NVIDIA with the study dependencies; never use CPU timing as a proxy."""
import importlib.util
import io
from pathlib import Path
import sys
import unittest

import numpy as np


class PackedCudaParity(unittest.TestCase):
    def test_repeat_loaded_graph_on_same_and_different_realistic_blocks(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("requires PyTorch on the NVIDIA study host")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
        if importlib.util.find_spec("gguf") is None:
            self.skipTest("requires the study's independent gguf decoder")
        from gguf.quants import Q2_K, Q4_K
        from harpq.pair_stripe import planes
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        self.addCleanup(sys.path.pop, 0)
        from zero_pairs_cuda_decode import guarded_execution, q2, split

        rng = np.random.default_rng(579)
        def stripe():
            low = rng.integers(256, size=(2048, 84), dtype="u1")
            high = rng.integers(256, size=(2048, 144), dtype="u1")
            # Finite, signed FP16 metadata; avoid accidental NaNs in random bit patterns.
            scales = rng.uniform(-.03, .03, size=(2048, 2)).astype("<f2").view("u1")
            low[:, -4:] = scales
            high[:, :4] = scales
            p, c = planes(high)
            coarse = high.copy()
            coarse[:, 16:] = (coarse[:, 16:] & 204) | 17
            def arg(b):
                return torch.frombuffer(bytearray(b), dtype=torch.uint8).cuda()
            return [(q2, (arg(low.tobytes()),), Q2_K.dequantize_blocks(low)),
                    (split, (arg(p),), Q4_K.dequantize_blocks(coarse)),
                    (split, (arg(p), arg(c)), Q4_K.dequantize_blocks(high))]

        first, second = stripe(), stripe()
        with torch.inference_mode():
            for j, (fn, args, _) in enumerate(first):
                stream = io.BytesIO()
                torch.jit.save(torch.jit.trace(fn, args), stream)
                stream.seek(0)
                loaded = torch.jit.load(stream)
                for panel in (first, first, second, first):
                    _, inp, oracle = panel[j]
                    with guarded_execution():
                        actual = loaded(*inp).cpu().numpy()
                    np.testing.assert_array_equal(actual, oracle.reshape(-1, 4096))
