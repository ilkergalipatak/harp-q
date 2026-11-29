"""Physical-device differential test for the HQKA0001 projection, including missing tails."""
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def reference_weights(kind, raw, depth):
    """Read the original interleaved GGML bytes, not the GPU's split planes."""
    n = len(raw)
    q = (raw[:, 16:] if kind == "Q4_K" else raw[:, :128]).copy()
    missing = (2 if kind == "Q4_K" else 3) - depth
    if missing:
        q = ((q & 0xcc) | 0x22) if missing == 1 else np.full_like(q, 0x88)
    if kind == "Q4_K":
        dm = raw[:, :4].copy().view("<f2").astype("f")
        sc = raw[:, 4:16]
        scales = np.concatenate((sc[:, :4] & 63, (sc[:, 8:] & 15) | ((sc[:, :4] >> 6) << 4)), axis=1)
        mins = np.concatenate((sc[:, 4:8] & 63, (sc[:, 8:] >> 4) | ((sc[:, 4:8] >> 6) << 4)), axis=1)
        nib = q.reshape(n, 4, 32)
        code = np.stack((nib & 15, nib >> 4), axis=2).reshape(n, 8, 32)
        return (dm[:, :1] * scales)[:, :, None] * code - (dm[:, 1:] * mins)[:, :, None]
    hi = raw[:, 128:192].reshape(n, 2, 32)
    nib = q.reshape(n, 2, 64)
    codes = []
    for i in range(4):
        lo = (nib[:, :, 32*(i%2):32*(i%2)+32] >> (4*(i//2))) & 15
        codes.append(lo | (((hi >> (2*i)) & 3) << 4))
    center = np.stack(codes, axis=2).reshape(n, 16, 16).astype("i2") - 32
    scale = raw[:, -2:].copy().view("<f2").astype("f") * raw[:, 192:208].view("i1")
    return scale[:, :, None] * center


@unittest.skipUnless(os.environ.get("HARPQ_K_FUSED_LIB"), "requires a built HQKA CUDA library and physical GPU 0")
class FusedKTest(unittest.TestCase):
    def test_direct_file_missing_tail_then_resident_q_uses_actual_depth(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import torch
        from harpq.k_anchor import put, split
        from harpq.integrity import crc32c
        from k_fused_device import FusedResident
        from run_k_aux_memory import GPU, wsl
        name, key = "model.layers.0.self_attn.q_proj", "blk.0.attn_q.weight"
        with wsl.gpu_lock(GPU), TemporaryDirectory() as temp:
            wsl.verify_cuda_mask(GPU)
            root = Path(temp)
            rng = np.random.default_rng(44712)
            raw = rng.integers(0, 256, (128, 144), dtype="u1")
            raw[:, :4] = np.array([.007, .006], "<f2").view("u1")
            idx = {key: put(root, key, "Q4_K", 128, 256, split("Q4_K", raw))}
            engine = FusedResident(root, idx, {name:key}, crc32c, ram=0, gpu=128*144, extra=0,
                                   library=os.environ["HARPQ_K_FUSED_LIB"])
            x = rng.normal(size=256).astype("f")
            gpu_x = torch.tensor(x, device="cuda").view(1,1,-1)
            tail = root/(key+".1")
            tail.rename(root/"unavailable")
            for depth, source in ((1,"disk"),(2,"disk"),(2,"gpu")):
                if depth == 2 and source == "disk":
                    (root/"unavailable").rename(tail)
                if source == "gpu":
                    (root/(key+".0")).unlink()
                    tail.unlink()
                engine.reset()
                got = engine.linear(name,gpu_x,"full").cpu().numpy().ravel()
                want = reference_weights("Q4_K",raw,depth).reshape(128,256) @ x
                np.testing.assert_allclose(got,want.reshape(64,2).T.ravel(),atol=2e-4,rtol=1e-4)
                self.assertEqual(engine.traffic[0][1],depth)
                self.assertEqual([engine.sources,engine.dense_keys,engine.fused_keys],[[source],[],[key]])
                self.assertEqual(key in engine.device,depth==2)

    def test_clock_worker_loads_and_identifies_actual_library(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import hashlib
        from run_k_fused import sha256_file
        p = Path(os.environ["HARPQ_K_FUSED_LIB"])
        self.assertEqual(sha256_file(p), hashlib.sha256(p.read_bytes()).hexdigest())

    def test_every_prefix_and_nondefault_stream(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import torch
        from harpq.k_anchor import split, WIDTH
        from k_anchor_device import expand
        from k_fused_device import PackedProject
        from run_k_aux_memory import GPU, wsl

        rng = np.random.default_rng(41987)
        rows, cols = 128, 768
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU)
            op = PackedProject(os.environ["HARPQ_K_FUSED_LIB"])
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                x = torch.tensor(rng.standard_normal(cols).astype("f"), device="cuda").view(1, 1, cols)
                for kind, widths in WIDTH.items():
                    n = rows * cols // 256
                    raw = rng.integers(0, 256, (n, sum(widths)), dtype="u1")
                    scale = slice(0, 4) if kind == "Q4_K" else slice(-2, None)
                    raw[:, scale] = rng.uniform(-.03, .03, (n, 2 if kind == "Q4_K" else 1)).astype("<f2").view("u1")
                    planes = [torch.tensor(np.frombuffer(b, "u1").copy(), device="cuda").view(n, w)
                              for b, w in zip(split(kind, raw), widths)]
                    for depth in range(1, len(widths) + 1):
                        parts = planes[:depth]
                        cpu = reference_weights(kind, raw, depth).reshape(rows, cols)
                        np.testing.assert_array_equal(cpu, expand(kind, [p.cpu() for p in parts]).reshape(rows, cols))
                        want = (cpu.astype("d") @ x.cpu().numpy().reshape(-1).astype("d"))
                        got = op(kind, parts, rows, cols, x).cpu().numpy().reshape(-1)
                        np.testing.assert_allclose(got, want, atol=.002, rtol=1e-4)
                    with self.assertRaises(ValueError):
                        op(kind, [planes[0][:-1]], rows, cols, x)
                    with self.assertRaises(ValueError):
                        op(kind, planes, rows, cols, x.expand(2, 1, cols))
