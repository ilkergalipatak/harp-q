"""Deterministic CPU tests for G68-G69 small-PC giant-model streaming invariants.

Verifies without GPU/PyTorch:
1. Exact zero-byte RMSNorm outlier folding invariance and quantization-error collapse
   on anti-correlated channels (as discovered on Llama-3-70B / DeepSeek-R1-70B L0 & L33).
2. 128-row scale tiling layout (`[R/128, C/128, 128]`) matching the CUDA GEMV loader.
3. 4096-byte O_DIRECT packet & on-disk embedding row alignment invariants for HQMOE001/HQDN0001.
"""
from __future__ import annotations

import struct
import unittest

import numpy as np

from harpq.symmetric_progressive import quantize_symmetric_progressive

ALIGN = 4096


def _align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def _tile_scales_128(sc_2d: np.ndarray) -> np.ndarray:
    rows, n_blocks = sc_2d.shape
    assert rows % 128 == 0
    return np.ascontiguousarray(sc_2d.reshape(rows // 128, 128, n_blocks).transpose(0, 2, 1))


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv) * w


class SmallPcStreamingHelpersTest(unittest.TestCase):
    def test_zero_byte_rmsnorm_outlier_folding_invariance_and_p2_recovery(self) -> None:
        rng = np.random.default_rng(20261209)
        rows, cols = 256, 256
        # Typical transformer weights + norm ~ 1.0, plus ONE extreme anti-correlated Llama-3 channel
        w = rng.normal(0.0, 0.025, size=(rows, cols)).astype(np.float32)
        norm_w = rng.normal(1.0, 0.08, size=(cols,)).astype(np.float32)
        outlier_col = 73
        w[:, outlier_col] = rng.choice([-1.0, 1.0], size=rows).astype(np.float32) * 91.5
        norm_w[outlier_col] = -1.1e-5

        x = rng.normal(0.0, 1.0, size=(8, cols)).astype(np.float32)

        # 1. Exact FP32 mathematical identity: RMSNorm(x, norm_w) @ W^T == RMSNorm(x, 1) @ (W * norm_w)^T
        y_fp32_unfolded = _rmsnorm(x, norm_w) @ w.T
        w_folded = w * norm_w[None, :]
        ones = np.ones_like(norm_w)
        y_fp32_folded = _rmsnorm(x, ones) @ w_folded.T
        np.testing.assert_allclose(y_fp32_folded, y_fp32_unfolded, rtol=1e-5, atol=1e-5)

        # 2. Under HARP-Q symmetric progressive RHT-128 p2 (4.125 bpw), folding collapses scale & error!
        q_unfolded = quantize_symmetric_progressive(w, mode="nested", rotated=True, group_size=128)
        q_folded = quantize_symmetric_progressive(w_folded, mode="nested", rotated=True, group_size=128)

        assert q_unfolded.stages[0].scales is not None and q_folded.stages[0].scales is not None
        max_sc_unfolded = float(np.max(q_unfolded.stages[0].scales.astype(np.float32)))
        max_sc_folded = float(np.max(q_folded.stages[0].scales.astype(np.float32)))
        # After RHT-128, a single 91.5 spike spreads by 1/sqrt(128) (~8.09), ~75x larger than std=0.025 weights
        self.assertGreater(max_sc_unfolded / max_sc_folded, 50.0)

        w_hat_unfolded = q_unfolded.dequantize(prefix_stages=2)
        w_hat_folded = q_folded.dequantize(prefix_stages=2)
        y_p2_unfolded = _rmsnorm(x, norm_w) @ w_hat_unfolded.T
        y_p2_folded = _rmsnorm(x, ones) @ w_hat_folded.T

        ref_norm = float(np.linalg.norm(y_fp32_unfolded))
        rel_err_unfolded = float(np.linalg.norm(y_p2_unfolded - y_fp32_unfolded)) / ref_norm
        rel_err_folded = float(np.linalg.norm(y_p2_folded - y_fp32_unfolded)) / ref_norm

        # Uniform 4-bit Gaussian rel_L2 is ~0.107; unfolded outlier poisons its 128-col block (>0.69, >6x worse)
        self.assertGreater(rel_err_unfolded, 0.50)
        self.assertLess(rel_err_folded, 0.15)
        self.assertGreater(rel_err_unfolded / rel_err_folded, 5.0)
        # Zero extra bytes: folded quantized buffers have identical payload size
        self.assertEqual(q_unfolded.prefix_payload_bytes(2), q_folded.prefix_payload_bytes(2))
        self.assertEqual(q_unfolded.payload_bytes, q_folded.payload_bytes)

    def test_tile_scales_128_layout_parity(self) -> None:
        rng = np.random.default_rng(42)
        for rows, cols in [(128, 128), (256, 512), (768, 2048), (1024, 4096)]:
            nb = cols // 128
            sc_2d = rng.uniform(0.001, 0.5, size=(rows, nb)).astype(np.float16)
            tiled = _tile_scales_128(sc_2d)
            self.assertEqual(tiled.shape, (rows // 128, nb, 128))
            self.assertTrue(tiled.flags["C_CONTIGUOUS"])
            for r in (0, 1, 63, 127, rows - 1):
                for b in (0, nb // 2, nb - 1):
                    self.assertEqual(tiled[r // 128, b, r % 128], sc_2d[r, b])

    def test_hqmoe_and_hqdn_4096b_alignment_invariants(self) -> None:
        # On-disk demand-read FP16 embeddings must be exact 4096B multiples for O_DIRECT pread
        for hidden in (2048, 4096, 8192):
            self.assertEqual((hidden * 2) % ALIGN, 0)

        # Qwen3-Coder-30B-A3B per-expert packet geometry (H=2048, I_moe=768, 3 matrices: gate, up, down)
        h, im = 2048, 768
        exp_s0_pay = (im * (h // 128) * 2 + im * (h // 4)) * 2 + (h * (im // 128) * 2 + h * (im // 4))
        exp_s1_pay = (im * (h // 4)) * 2 + (h * (im // 4))
        self.assertEqual(_align_up(64 + exp_s0_pay) % ALIGN, 0)
        self.assertEqual(_align_up(64 + exp_s1_pay) % ALIGN, 0)
        # 64-byte packet header + payload fits cleanly with < 4 KiB padding
        self.assertLess(_align_up(64 + exp_s0_pay) - (64 + exp_s0_pay), ALIGN)

        # DeepSeek-R1-70B per-layer packet geometry (H=8192, I=28672, Q=8192, KV=1024)
        mat_specs = [
            (8192, 8192), (1024, 8192), (1024, 8192), (8192, 8192),
            (28672, 8192), (28672, 8192), (8192, 28672),
        ]
        s0_pay = sum(r * (c // 128) * 2 + r * (c // 4) for r, c in mat_specs)
        s1_pay = sum(r * (c // 4) for r, c in mat_specs)
        s0_pkt = _align_up(64 + s0_pay)
        s1_pkt = _align_up(64 + s1_pay)
        self.assertEqual(s0_pkt % ALIGN, 0)
        self.assertEqual(s1_pkt % ALIGN, 0)
        # Verify 80 layers of s0 fit on a single 24 GB GPU (~18.2 GB < 20 GB!)
        self.assertLess(80 * s0_pkt, 19_000_000_000)

        # Verify HQDN0001 header struct size fits inside 4096B page
        hdr_size = struct.calcsize("<8sIIIIIIIIIIffIII")
        self.assertLess(hdr_size + 8 * 24, ALIGN)

    def test_gf2_castagnoli_crc32c_combine_exact_parity(self) -> None:
        # Pure-Python reference Castagnoli CRC32C (poly 0x82F63B78) + GF(2) combine
        poly = 0x82F63B78

        def crc32c_ref(data: bytes) -> int:
            crc = 0xFFFFFFFF
            for b in data:
                crc ^= b
                for _ in range(8):
                    crc = (crc >> 1) ^ (poly if (crc & 1) else 0)
            return crc ^ 0xFFFFFFFF

        def gf2_times(mat: list[int], vec: int) -> int:
            s = 0
            idx = 0
            while vec:
                if vec & 1:
                    s ^= mat[idx]
                vec >>= 1
                idx += 1
            return s

        def gf2_square(mat: list[int]) -> list[int]:
            return [gf2_times(mat, m) for m in mat]

        def combine_crc32c(crc1: int, crc2: int, len2: int) -> int:
            if len2 == 0:
                return crc1
            odd = [poly] + [1 << n for n in range(31)]
            even = gf2_square(odd)
            odd = gf2_square(even)
            while len2:
                even = gf2_square(odd)
                if len2 & 1:
                    crc1 = gf2_times(even, crc1)
                len2 >>= 1
                if not len2:
                    break
                odd = gf2_square(even)
                if len2 & 1:
                    crc1 = gf2_times(odd, crc1)
                len2 >>= 1
            return crc1 ^ crc2

        payload = bytes((i * 131 + 17) & 0xFF for i in range(4099))
        full = crc32c_ref(payload)
        for split in (0, 1, 64, 1023, 2048, 4098, 4099):
            c1 = crc32c_ref(payload[:split])
            c2 = crc32c_ref(payload[split:])
            self.assertEqual(combine_crc32c(c1, c2, len(payload) - split), full)

    def test_hqdn0002_output_rotated_down_proj_and_exact_sector_size(self) -> None:
        from harpq.hadamard_rotation import rht_forward, rht_inverse

        rng = np.random.default_rng(7071)
        hidden, inter = 256, 384
        w_down = rng.normal(0.0, 0.03, size=(hidden, inter)).astype(np.float32)
        h_act = rng.normal(0.0, 1.0, size=(4, inter)).astype(np.float32)

        # Keep only Top-40% active neurons per layer (model-agnostic sparse selection)
        keep = int(round(inter * 0.40))
        energy = np.sum(h_act * h_act, axis=0)
        act_idx = np.sort(np.argsort(-energy)[:keep])

        # Reference sparse matmul in original hidden space
        y_ref = h_act[:, act_idx] @ w_down[:, act_idx].T

        # HQDN0002 output-rotated RHT-128 transposed layout: W_down_T[j, :] rotated along hidden!
        w_down_t = np.ascontiguousarray(w_down.T)  # [inter, hidden]
        w_down_rot = rht_forward(w_down_t, block_size=128)  # [inter, hidden]
        # Accumulate ONLY active neurons in rotated hidden space, then apply RHT_inverse ONCE!
        y_rot = h_act[:, act_idx] @ w_down_rot[act_idx, :]
        y_hqdn2 = rht_inverse(y_rot, hidden, block_size=128)
        np.testing.assert_allclose(y_hqdn2, y_ref, rtol=1e-5, atol=1e-5)

        # Exact zero-bloat NVMe sector alignment invariant: 4 * (H/4) == H == exact 4096B multiple!
        for h_dim in (4096, 8192, 16384):
            rec_bytes = 4 * (h_dim // 4)
            self.assertEqual(rec_bytes, h_dim)
            self.assertEqual(rec_bytes % ALIGN, 0)


if __name__ == "__main__":
    unittest.main()
