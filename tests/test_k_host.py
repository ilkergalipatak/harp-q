"""Direct compressed RAM GEMV: independent original-block oracle, including missing planes."""
import os
import unittest

import numpy as np

from harpq.k_anchor import WIDTH, split
from harpq.k_host import eligible, HostDot
from test_k_fused_device import reference_weights


class HostTest(unittest.TestCase):
    def test_only_actual_ffn_ram_hits_on_single_token(self):
        for role in ("gate", "up", "down"):
            key = f"blk.31.ffn_{role}.weight"
            self.assertTrue(eligible(key, {key: []}, 1))
            self.assertFalse(eligible(key, {}, 1))
            self.assertFalse(eligible(key, {key: []}, 16))
        for key in ("blk.0.attn_q.weight", "output.weight", "blk.0.ffn_up.bias"):
            self.assertFalse(eligible(key, {key: []}, 1))

    @unittest.skipUnless(os.environ.get("HARPQ_K_HOST_LIB"), "requires native b6000 K host-dot study library")
    def test_every_available_depth_against_original_ggml_weights(self):
        rng = np.random.default_rng(7285)
        op = HostDot(os.environ["HARPQ_K_HOST_LIB"])
        rows, cols = 128, 768
        x = rng.normal(size=cols).astype("f")
        for kind, widths in WIDTH.items():
            raw = rng.integers(256, size=(rows*cols//256, sum(widths)), dtype="u1")
            scale = slice(0, 4) if kind == "Q4_K" else slice(-2, None)
            raw[:, scale] = np.full((len(raw), 2 if kind == "Q4_K" else 1), .007, "<f2").view("u1")
            parts = split(kind, raw)
            for depth in range(1, len(parts)+1):
                ref = reference_weights(kind, raw, depth).reshape(rows, cols).astype("d") @ x
                for mode in ("fp32", "q8", "q8x2"):
                    got = op(kind, parts[:depth], rows, cols, x, mode)
                    if mode == "fp32":
                        np.testing.assert_allclose(got, ref, rtol=2e-5, atol=.002)
                    elif mode=="q8":
                        self.assertLess(np.linalg.norm(got-ref)/np.linalg.norm(ref), .02)
                    else:
                        self.assertLess(np.linalg.norm(got-ref)/np.linalg.norm(ref), .00015)
                    np.testing.assert_array_equal(op(kind, parts[:depth], rows, cols, x*0, mode), 0)
            for bad in ([], parts+[b""], [parts[0][1:]]):
                with self.assertRaises(ValueError):
                    op(kind, bad, rows, cols, x, "fp32")
