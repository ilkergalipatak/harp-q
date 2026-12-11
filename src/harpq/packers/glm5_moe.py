"""Fast GPU-accelerated multi-shard GGUF -> 4096B-aligned progressive HQGLM001 packer for GLM-5.3 (744B, glm-dsa).

Handles multi-shard GGUF models (e.g. unsloth/GLM-5.3-GGUF UD-IQ4_XS, 9 shards, 365.3 GB) across ALL
GGML quantization formats (F32, F16, BF16, Q8_0, Q5_K, Q6_K, Q4_K, IQ3_S, IQ4_XS, etc.) via multi-threaded
authoritative libggml-base.so dequantization + GPU RHT-128 HQSP0001 progressive 2+2(+2) quantization.

Outputs inside --out-dir (on ext4 for true Linux O_DIRECT):
  - trunk_glm5.bin     : 4096B-aligned HQGLM001 header + FP32 norms/exp_probs_b + FP16 routers +
                         HQSP0001 (g=128, RHT-128) MLA projections (q_a, q_b, kv_a_mqa, k_b, v_b, o_proj),
                         leading dense FFNs (layers 0..2), MoE shared experts (layers 3..77), and lm_head
  - token_embd_f16.bin : 4096B-aligned-per-row FP16 token embeddings (12,288 B/row for H=6144 = exact 3x4096B;
                         demand-read 3 sectors/token -> ZERO VRAM & ZERO Host RAM!)
  - experts_s0.bin     : (L_moe * E) contiguous 4096B-aligned per-expert base packets (p1: 2.125 bpw, CRC32C)
  - experts_s1.bin     : (L_moe * E) contiguous 4096B-aligned per-expert refine-1 packets (+2.0 bpw -> p2, CRC32C)
  - rht_signs.bin      : exact deterministic RHT-128 sign vector of length max_rht_cols (DEFAULT_RHT_SEED=20261207)
  - tokenizer.hqtok.json: pure-Python portable BPE tokenizer extracted from GGUF shard 1
  - manifest.json      : exact dimensions, MLA/MoE/RoPE hyperparameters, packet sizes, and SHA/CRC metadata.

MTP NextN layers (blk.78.*) and DSA lightning indexer tensors (*.indexer.*) are skipped cleanly
(exact matrix-absorbed full causal MLA matches DSA identically for all seq_len <= index_topk = 2048).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ALIGN = 4096
GROUP_SIZE = 128


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def load_crc32c_fn(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    fn = lib.harpq_crc32c
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    fn.restype = ctypes.c_uint32

    def crc32c(buf: bytes | bytearray | memoryview) -> int:
        arr = np.frombuffer(buf, dtype=np.uint8)
        return int(fn(arr.ctypes.data, arr.nbytes, 0))

    return crc32c


# GGML type traits C ABI for authoritative bit-exact dequantization of ANY GGML quant type.
class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)),
        ("from_float_ref", ctypes.c_void_p),
    ]


class GgmlDequantizer:
    """Multi-threaded GGML dequantizer backed by libggml-base.so (with F32/F16/BF16 pure-PyTorch fallback)."""

    def __init__(self, libggml_path: Optional[Path], threads: int = 16) -> None:
        self._lib = None
        self._traits: Dict[int, Tuple[int, int, object, str]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, threads))
        self._threads = max(1, threads)
        if libggml_path is not None and libggml_path.exists():
            self._lib = ctypes.CDLL(str(libggml_path))
            self._lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
            self._lib.ggml_get_type_traits.restype = ctypes.POINTER(_GgmlTypeTraits)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _get_trait(self, ttype: int) -> Tuple[int, int, object, str]:
        if ttype not in self._traits:
            if ttype == 0:
                self._traits[ttype] = (1, 4, None, "f32")
            elif ttype == 1:
                self._traits[ttype] = (1, 2, None, "f16")
            elif ttype == 30:
                self._traits[ttype] = (1, 2, None, "bf16")
            else:
                if self._lib is None:
                    raise RuntimeError(f"GGML type {ttype} requires --libggml (libggml-base.so)")
                ptr = self._lib.ggml_get_type_traits(int(ttype))
                tr = ptr.contents
                name = tr.type_name.decode("utf-8", errors="replace") if tr.type_name else f"type_{ttype}"
                if not tr.to_float:
                    raise RuntimeError(f"libggml-base.so has no to_float for type {ttype} ({name})")
                self._traits[ttype] = (int(tr.blck_size), int(tr.type_size), tr.to_float, name)
        return self._traits[ttype]

    def row_nbytes(self, cols: int, ttype: int) -> int:
        blck_size, type_size, _, _ = self._get_trait(ttype)
        assert cols % blck_size == 0, f"cols={cols} not divisible by blck_size={blck_size} for ttype={ttype}"
        return (cols // blck_size) * type_size

    def nbytes(self, numel: int, ttype: int) -> int:
        blck_size, type_size, _, _ = self._get_trait(ttype)
        assert numel % blck_size == 0, f"numel={numel} not divisible by blck_size={blck_size} for ttype={ttype}"
        return (numel // blck_size) * type_size

    def dequant_2d_to_gpu(self, raw_bytes: bytes | bytearray | memoryview, rows: int, cols: int, ttype: int) -> torch.Tensor:
        """Dequantize [rows, cols] GGML buffer -> float32 tensor on CUDA."""
        if ttype == 0:
            arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(rows, cols).copy()
            return torch.from_numpy(arr).cuda()
        if ttype == 1:
            arr = np.frombuffer(raw_bytes, dtype=np.float16).reshape(rows, cols).copy()
            return torch.from_numpy(arr).cuda().to(torch.float32)
        if ttype == 30:
            arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(rows, cols).copy()
            return torch.from_numpy(arr).cuda().view(torch.bfloat16).to(torch.float32)

        blck_size, type_size, to_float, _ = self._get_trait(ttype)
        assert cols % blck_size == 0
        row_b = (cols // blck_size) * type_size
        src = np.frombuffer(raw_bytes, dtype=np.uint8)
        assert src.nbytes == rows * row_b, f"Expected {rows * row_b} bytes, got {src.nbytes}"
        out = np.empty((rows, cols), dtype=np.float32)

        src_base = src.ctypes.data
        dst_base = out.ctypes.data
        if rows * cols <= 262144 or self._threads <= 1:
            to_float(src_base, dst_base, rows * cols)
        else:
            n_chunks = min(self._threads, rows)
            chunk_rows = (rows + n_chunks - 1) // n_chunks

            def _worker(r0: int, r1: int) -> None:
                n_el = (r1 - r0) * cols
                to_float(src_base + r0 * row_b, dst_base + r0 * cols * 4, n_el)

            futs = [
                self._pool.submit(_worker, r0, min(rows, r0 + chunk_rows))
                for r0 in range(0, rows, chunk_rows)
            ]
            for fu in futs:
                fu.result()

        return torch.from_numpy(out).cuda()


def parse_gguf_header(path: Path) -> Tuple[dict, Dict[str, Tuple[Tuple[int, ...], int, int]], int]:
    """Return (kv_meta, {name: (dims_gguf, ttype, abs_offset)}, data_offset)."""
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF", f"Not a GGUF file: {path}"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")

        sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmt_map = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def rval(t: int):
            if t in fmt_map:
                return struct.unpack(fmt_map[t], f.read(sz_map[t]))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if cnt > 128:
                    if et in sz_map:
                        f.seek(sz_map[et] * cnt, 1)
                    elif et == 8:
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    else:
                        for _ in range(cnt):
                            rval(et)
                    return None
                return [rval(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF kv type {t}")

        kv: dict = {}
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = rval(t)
            if v is not None and (not isinstance(v, str) or len(v) < 512):
                kv[k] = v

        alignment = int(kv.get("general.alignment", 32))
        raw_tensors = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            raw_tensors.append((name, dims, ttype, rel_off))

        data_off = align_up(f.tell(), alignment)
        tensors = {name: (dims, ttype, data_off + rel_off) for name, dims, ttype, rel_off in raw_tensors}
        return kv, tensors, data_off


class MultiShardGgufIndex:
    """Unified tensor reader across single-file or multi-shard GGUF sets."""

    def __init__(self, gguf_path: Path) -> None:
        if gguf_path.is_dir():
            shards = sorted(gguf_path.glob("*.gguf"))
            if not shards:
                raise FileNotFoundError(f"No .gguf files in directory {gguf_path}")
        else:
            # Check if this is part of a split set (*-00001-of-00009.gguf)
            stem = gguf_path.name
            if "-of-" in stem and stem.endswith(".gguf"):
                prefix = stem.rsplit("-", 3)[0]
                shards = sorted(gguf_path.parent.glob(f"{prefix}-*-of-*.gguf"))
            else:
                shards = [gguf_path]

        self.shards: List[Path] = shards
        self.meta_shard: Path = shards[0]
        self.kv: dict = {}
        self.tensors: Dict[str, Tuple[Path, Tuple[int, ...], int, int]] = {}
        self._handles: Dict[Path, object] = {}

        for sp in shards:
            kv_s, t_s, _ = parse_gguf_header(sp)
            if not self.kv:
                self.kv = kv_s
            else:
                for k, v in kv_s.items():
                    if k not in self.kv:
                        self.kv[k] = v
            for name, (dims, ttype, abs_off) in t_s.items():
                self.tensors[name] = (sp, dims, ttype, abs_off)

    def _fh(self, p: Path):
        if p not in self._handles:
            self._handles[p] = p.open("rb")
        return self._handles[p]

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def read_f32_1d(self, name: str) -> np.ndarray:
        sp, dims, ttype, off = self.tensors[name]
        assert len(dims) == 1, f"{name}: expected 1D, got {dims}"
        fh = self._fh(sp)
        fh.seek(off)
        n = int(dims[0])
        if ttype == 0:
            return np.frombuffer(fh.read(n * 4), dtype=np.float32).copy()
        if ttype == 1:
            return np.frombuffer(fh.read(n * 2), dtype=np.float16).astype(np.float32)
        if ttype == 30:
            u16 = np.frombuffer(fh.read(n * 2), dtype=np.uint16).astype(np.uint32)
            return (u16 << 16).view(np.float32)
        raise ValueError(f"Unsupported 1D tensor type {ttype} for {name}")

    def read_2d_gpu(self, name: str, deq: GgmlDequantizer) -> torch.Tensor:
        """Read 2D GGUF tensor (dims=(C, R)) -> float32 [R, C] on CUDA."""
        sp, dims, ttype, off = self.tensors[name]
        assert len(dims) == 2, f"{name}: expected 2D, got {dims}"
        C, R = int(dims[0]), int(dims[1])
        nb = deq.nbytes(R * C, ttype)
        fh = self._fh(sp)
        fh.seek(off)
        raw = fh.read(nb)
        assert len(raw) == nb, f"Short read on {name}: {len(raw)} != {nb}"
        return deq.dequant_2d_to_gpu(raw, R, C, ttype)

    def read_2d_rows_gpu(self, name: str, r0: int, r1: int, deq: GgmlDequantizer) -> torch.Tensor:
        """Read row slice [r0:r1, C] of a 2D GGUF tensor directly from disk -> float32 on CUDA."""
        sp, dims, ttype, off = self.tensors[name]
        assert len(dims) == 2
        C, R = int(dims[0]), int(dims[1])
        assert 0 <= r0 < r1 <= R
        row_b = deq.row_nbytes(C, ttype)
        fh = self._fh(sp)
        fh.seek(off + r0 * row_b)
        raw = fh.read((r1 - r0) * row_b)
        return deq.dequant_2d_to_gpu(raw, r1 - r0, C, ttype)

    def read_3d_slice_gpu(self, name: str, idx: int, deq: GgmlDequantizer) -> torch.Tensor:
        """Read slice idx of 3D GGUF tensor (dims=(D0, D1, D2)) -> float32 [D1, D0] on CUDA."""
        sp, dims, ttype, off = self.tensors[name]
        assert len(dims) == 3, f"{name}: expected 3D, got {dims}"
        D0, D1, D2 = int(dims[0]), int(dims[1]), int(dims[2])
        assert 0 <= idx < D2
        slice_b = deq.nbytes(D1 * D0, ttype)
        fh = self._fh(sp)
        fh.seek(off + idx * slice_b)
        raw = fh.read(slice_b)
        assert len(raw) == slice_b, f"Short read on {name}[{idx}]"
        return deq.dequant_2d_to_gpu(raw, D1, D0, ttype)

    def read_3d_range_gpu(self, name: str, i0: int, i1: int, deq: GgmlDequantizer) -> torch.Tensor:
        """Read slices [i0:i1] of 3D GGUF tensor (dims=(D0, D1, D2)) -> float32 [i1-i0, D1, D0] on CUDA."""
        sp, dims, ttype, off = self.tensors[name]
        assert len(dims) == 3
        D0, D1, D2 = int(dims[0]), int(dims[1]), int(dims[2])
        assert 0 <= i0 < i1 <= D2
        cnt = i1 - i0
        slice_b = deq.nbytes(D1 * D0, ttype)
        fh = self._fh(sp)
        fh.seek(off + i0 * slice_b)
        raw = fh.read(cnt * slice_b)
        assert len(raw) == cnt * slice_b
        return deq.dequant_2d_to_gpu(raw, cnt * D1, D0, ttype).view(cnt, D1, D0)


def make_fwht128_matrix_gpu() -> torch.Tensor:
    """Exact orthonormal 128x128 Walsh-Hadamard matrix H_128 / sqrt(128)."""
    from harpq.hadamard_rotation import fwht128

    h = fwht128(np.eye(128, dtype=np.float64)).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(h)).cuda()


_SIGN_CACHE: Dict[int, torch.Tensor] = {}


def get_rht128_signs_gpu(cols: int) -> torch.Tensor:
    if cols not in _SIGN_CACHE:
        from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs

        pad_len = align_up(cols, 128)
        s = rht128_signs(pad_len, DEFAULT_RHT_SEED)[:cols].astype(np.float32)
        _SIGN_CACHE[cols] = torch.from_numpy(np.ascontiguousarray(s)).cuda()
    return _SIGN_CACHE[cols]


@torch.no_grad()
def quantize_pack_hqsp0001_gpu(
    w_f32: torch.Tensor,
    h128: torch.Tensor,
    *,
    num_stages: int = 2,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Quantize [R, C] float32 matrix on GPU into exact HQSP0001 (g=128, RHT-128, nested 2+2+2+2).

    Returns (scales_u16 [R, C//128], [s0_u8, ..., s_{num_stages-1}_u8] each [R, C//4]).
    """
    R, C = w_f32.shape
    assert C % GROUP_SIZE == 0, f"cols {C} must be divisible by 128"
    assert 1 <= num_stages <= 4
    nb = C // GROUP_SIZE
    signs = get_rht128_signs_gpu(C)
    w_rot = torch.matmul((w_f32 * signs).view(R * nb, GROUP_SIZE), h128).view(R, nb, GROUP_SIZE)

    maxabs = w_rot.abs().amax(dim=2)  # [R, nb]
    scale_f16 = (maxabs / 3.75).to(torch.float16)
    s1 = scale_f16.to(torch.float32)

    def quant_stage(res: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale)).unsqueeze(2)
        norm = res / safe
        q = torch.floor((norm + 4.0) * 0.5).clamp(0.0, 3.0).to(torch.uint8)
        q = torch.where((scale > 0.0).unsqueeze(2), q, torch.zeros_like(q))
        recon = (2.0 * q.to(torch.float32) - 3.0) * scale.unsqueeze(2)
        return q, res - recon

    def pack2(q: torch.Tensor) -> np.ndarray:
        qf = q.view(R, C // 4, 4)
        packed = qf[:, :, 0] | (qf[:, :, 1] << 2) | (qf[:, :, 2] << 4) | (qf[:, :, 3] << 6)
        return packed.contiguous().cpu().numpy()

    stages_packed: List[np.ndarray] = []
    res = w_rot
    mult = 1.0
    for _ in range(num_stages):
        q, res = quant_stage(res, s1 * mult)
        stages_packed.append(pack2(q))
        mult *= 0.25

    scales_u16 = scale_f16.view(torch.uint16).contiguous().cpu().numpy()
    return scales_u16, stages_packed


def tile_scales_128(sc_2d: np.ndarray) -> np.ndarray:
    """Convert [R, nb] uint16 scales to HQSP0001 tiled [R//128, nb, 128] order."""
    R, nb = sc_2d.shape
    assert R % 128 == 0, f"Expected R%128==0 for tiled scales, got {R}"
    return np.ascontiguousarray(sc_2d.reshape(R // 128, 128, nb).transpose(0, 2, 1))


def pad_2d_gpu(w: torch.Tensor, target_r: int, target_c: int) -> torch.Tensor:
    R, C = w.shape
    if R == target_r and C == target_c:
        return w
    out = torch.zeros((target_r, target_c), dtype=w.dtype, device=w.device)
    out[:R, :C] = w
    return out


def verify_quant_self_test(h128: torch.Tensor) -> None:
    from harpq.symmetric_progressive import quantize_symmetric_progressive

    rng = np.random.default_rng(777)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.15
    ref = quantize_symmetric_progressive(w, mode="nested", rotated=True, group_size=128)
    s_u16, st = quantize_pack_hqsp0001_gpu(torch.from_numpy(w).cuda(), h128, num_stages=4)
    ref_sc = np.transpose(ref.stages[0].scales, (0, 2, 1, 3)).reshape(128, 2).view(np.uint16)
    sc_diff = int(np.sum(s_u16 != ref_sc))
    diffs = [
        int(np.sum(st[k] != np.frombuffer(ref.stages[k].packed_codes, dtype=np.uint8).reshape(128, 64)))
        for k in range(4)
    ]
    print(f"  [self-test HQSP0001 g=128 vs Python ref] scale_diffs={sc_diff}/256, stage_byte_diffs={diffs}", flush=True)
    assert sc_diff == 0 and diffs[0] <= 4 and diffs[1] <= 16, f"HQSP0001 mismatch: sc={sc_diff}, diffs={diffs}"


def pack_hqsp_blob_tiled(
    w_f32: torch.Tensor,
    h128: torch.Tensor,
    num_stages: int,
    *,
    chunk_rows: int = 32768,
) -> bytes:
    """Pack [R, C] (R%128==0, C%128==0) as contiguous [tiled_scales | s0 | s1 | ... | s_{k-1}]."""
    R, C = w_f32.shape
    assert R % 128 == 0 and C % 128 == 0
    if R <= chunk_rows:
        sc, sts = quantize_pack_hqsp0001_gpu(w_f32, h128, num_stages=num_stages)
        return b"".join([tile_scales_128(sc).tobytes()] + [s.tobytes() for s in sts])

    sc_parts: List[np.ndarray] = []
    st_parts: List[List[np.ndarray]] = [[] for _ in range(num_stages)]
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        sc, sts = quantize_pack_hqsp0001_gpu(w_f32[r0:r1], h128, num_stages=num_stages)
        sc_parts.append(tile_scales_128(sc))
        for k in range(num_stages):
            st_parts[k].append(sts[k])
    return b"".join(
        [np.concatenate(sc_parts, axis=0).tobytes()]
        + [np.concatenate(st_parts[k], axis=0).tobytes() for k in range(num_stages)]
    )


def pack_hqsp_blob_rowmajor(w_f32: torch.Tensor, h128: torch.Tensor, num_stages: int) -> bytes:
    """Pack [R, C] (C%128==0) as contiguous [rowmajor_scales | s0 | s1 | ... | s_{k-1}] for batched head GEMV."""
    sc, sts = quantize_pack_hqsp0001_gpu(w_f32, h128, num_stages=num_stages)
    return b"".join([sc.tobytes()] + [s.tobytes() for s in sts])


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack GLM-5.3 (glm-dsa) multi-shard GGUF to HQGLM001")
    ap.add_argument("--gguf", type=Path, required=True, help="GGUF directory or first shard path")
    ap.add_argument("--libggml", type=Path, default=None, help="Path to libggml-base.so for quantized GGUF types")
    ap.add_argument("--so-path", type=Path, required=True, help="Path to libharpq_crc32c.so")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory on ext4")
    ap.add_argument("--threads", type=int, default=16, help="CPU dequantization threads")
    ap.add_argument("--expert-batch", type=int, default=8, help="Experts quantized per GPU batch")
    ap.add_argument("--all-p4", action="store_true", help="Pack trunk matrices at p4 (synthetic parity mode)")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed trunk/embd/expert layers")
    ap.add_argument("--skip-tokenizer", action="store_true", help="Skip tokenizer.hqtok.json export")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(args.so_path)
    deq = GgmlDequantizer(args.libggml, threads=args.threads)
    idx = MultiShardGgufIndex(args.gguf)

    try:
        kv = idx.kv
        arch = str(kv.get("general.architecture", "")).lower()
        assert arch in ("glm-dsa", "deepseek2"), f"Expected glm-dsa/deepseek2 GGUF, got {arch!r}"

        block_count = int(kv[f"{arch}.block_count"])
        n_nextn = int(kv.get(f"{arch}.nextn_predict_layers", 0))
        n_layers = block_count - n_nextn
        n_dense = int(kv.get(f"{arch}.leading_dense_block_count", 0))
        n_moe = n_layers - n_dense
        hidden = int(kv[f"{arch}.embedding_length"])
        dense_inter = int(kv[f"{arch}.feed_forward_length"])
        exp_inter = int(kv[f"{arch}.expert_feed_forward_length"])
        n_shared = int(kv.get(f"{arch}.expert_shared_count", 1))
        shared_inter = exp_inter * max(1, n_shared)
        n_heads = int(kv[f"{arch}.attention.head_count"])
        q_lora_rank = int(kv[f"{arch}.attention.q_lora_rank"])
        kv_lora_rank = int(kv[f"{arch}.attention.kv_lora_rank"])
        qk_head_dim = int(kv[f"{arch}.attention.key_length_mla"])
        v_head_dim = int(kv[f"{arch}.attention.value_length_mla"])
        qk_rope_dim = int(kv[f"{arch}.rope.dimension_count"])
        qk_nope_dim = qk_head_dim - qk_rope_dim
        qk_nope_pad = align_up(qk_nope_dim, 128)
        kv_a_dim = kv_lora_rank + qk_rope_dim
        kv_a_pad = align_up(kv_a_dim, 128)
        n_experts = int(kv[f"{arch}.expert_count"])
        top_k = int(kv[f"{arch}.expert_used_count"])
        rms_eps = float(kv[f"{arch}.attention.layer_norm_rms_epsilon"])
        rope_theta = float(kv[f"{arch}.rope.freq_base"])
        routed_scale = float(kv.get(f"{arch}.expert_weights_scale", 2.5))
        attn_scale = 1.0 / math.sqrt(float(qk_head_dim))
        rope_interleave = 1  # LLAMA_ROPE_TYPE_NORM (interleaved consecutive pairs)
        vocab = int(idx.tensors["token_embd.weight"][1][1])
        emb_row_align = align_up(hidden * 2, ALIGN)

        assert hidden % 128 == 0, f"hidden={hidden} must be divisible by 128"
        assert dense_inter % 128 == 0, f"dense_inter={dense_inter} must be divisible by 128"
        assert exp_inter % 128 == 0, f"exp_inter={exp_inter} must be divisible by 128"
        assert q_lora_rank % 128 == 0, f"q_lora_rank={q_lora_rank} must be divisible by 128"
        assert kv_lora_rank % 128 == 0, f"kv_lora_rank={kv_lora_rank} must be divisible by 128"
        assert (n_heads * qk_head_dim) % 128 == 0
        assert (n_heads * v_head_dim) % 128 == 0
        assert vocab % 128 == 0, f"vocab={vocab} must be divisible by 128"

        max_rht_cols = align_up(
            max(hidden, n_heads * v_head_dim, dense_inter, exp_inter, shared_inter, q_lora_rank, kv_lora_rank, qk_nope_pad),
            128,
        )

        if args.all_p4:
            st_qa = st_qb = st_kva = st_kb = st_vb = st_o = st_ffn = st_lm = 4
        else:
            # Precision-calibrated trunk stages for 16 GB & 24 GB VRAM fit (~10.2 GB trunk for 744B!):
            # Small/sensitive MLA latent & head projections + lm_head at p3 (6.125 bpw),
            # large q_b / o_proj / dense FFN / shared experts at p2 (4.125 bpw).
            st_qa, st_qb, st_kva, st_kb, st_vb, st_o, st_ffn, st_lm = 3, 2, 3, 3, 3, 2, 2, 3

        # Per-expert packet layout (4096B aligned, 64B header = 28B ExpertPktHeader + 36B pad):
        #   s0 payload: gate_sc [I, H/128] u16 + gate_s0 [I, H/4] u8
        #             + up_sc   [I, H/128] u16 + up_s0   [I, H/4] u8
        #             + down_sc [H, I/128] u16 + down_s0 [H, I/4] u8
        #   s1 payload: gate_s1 [I, H/4] + up_s1 [I, H/4] + down_s1 [H, I/4]
        g_sc_bytes = exp_inter * (hidden // 128) * 2
        g_st_bytes = exp_inter * (hidden // 4)
        d_sc_bytes = hidden * (exp_inter // 128) * 2
        d_st_bytes = hidden * (exp_inter // 4)
        exp_s0_payload = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
        exp_s1_payload = 2 * g_st_bytes + d_st_bytes
        exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
        exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)
        total_experts = n_moe * n_experts

        print(
            f"GLM-5.3 HQGLM001 Pack | shards={len(idx.shards)} | arch={arch} | "
            f"L={n_layers} (dense={n_dense}, moe={n_moe}, skipped_mtp={n_nextn}) | "
            f"H={hidden} D_inter={dense_inter} E={n_experts} topK={top_k} I_exp={exp_inter} V={vocab}\n"
            f"  MLA: heads={n_heads} q_lora={q_lora_rank} kv_lora={kv_lora_rank} "
            f"qk_nope={qk_nope_dim}(pad={qk_nope_pad}) qk_rope={qk_rope_dim} v_head={v_head_dim} "
            f"attn_scale={attn_scale:.6f} routed_scale={routed_scale}\n"
            f"  Experts ({total_experts}): s0_pkt={exp_s0_pkt/1e6:.3f} MB ({total_experts*exp_s0_pkt/1e9:.2f} GB), "
            f"s1_pkt={exp_s1_pkt/1e6:.3f} MB ({total_experts*exp_s1_pkt/1e9:.2f} GB)",
            flush=True,
        )

        h128 = make_fwht128_matrix_gpu()
        verify_quant_self_test(h128)

        # 0. Write deterministic RHT-128 sign vector
        from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs

        signs_path = args.out_dir / "rht_signs.bin"
        signs_i8 = rht128_signs(max_rht_cols, DEFAULT_RHT_SEED).astype(np.int8)
        signs_path.write_bytes(signs_i8.tobytes())

        # 1. Export portable tokenizer.hqtok.json from Shard 1
        tok_path = args.out_dir / "tokenizer.hqtok.json"
        if not args.skip_tokenizer and not (args.resume and tok_path.exists()):
            from harpq.gguf_tokenizer import GgufTokenizer

            t_tok = time.perf_counter()
            GgufTokenizer.from_gguf(idx.meta_shard).save(tok_path)
            print(f"  [1/4] Exported {tok_path.name} in {time.perf_counter()-t_tok:.2f}s", flush=True)

        # 2. Export token_embd_f16.bin (row-stride = emb_row_align, ZERO VRAM / ZERO Host RAM at runtime!)
        emb_path = args.out_dir / "token_embd_f16.bin"
        expected_emb_bytes = vocab * emb_row_align
        if not (args.resume and emb_path.exists() and emb_path.stat().st_size == expected_emb_bytes):
            t_emb = time.perf_counter()
            pad_tail = emb_row_align - hidden * 2
            with emb_path.open("wb") as fe:
                row_chunk = 8192
                for r0 in range(0, vocab, row_chunk):
                    r1 = min(vocab, r0 + row_chunk)
                    w_sub = idx.read_2d_rows_gpu("token_embd.weight", r0, r1, deq).to(torch.float16).cpu().numpy()
                    if pad_tail == 0:
                        fe.write(w_sub.tobytes())
                    else:
                        buf = np.zeros((r1 - r0, emb_row_align), dtype=np.uint8)
                        buf[:, : hidden * 2] = w_sub.view(np.uint8).reshape(r1 - r0, hidden * 2)
                        fe.write(buf.tobytes())
            print(
                f"  [2/4] Wrote {emb_path.name} ({emb_path.stat().st_size/1e9:.3f} GB, row_align={emb_row_align}B) "
                f"in {time.perf_counter()-t_emb:.2f}s",
                flush=True,
            )
        else:
            print(f"  [2/4] Reusing existing {emb_path.name}", flush=True)

        # 3. Stream-write trunk_glm5.bin (NEVER hold all 10 GB of trunk sections in Python RAM at once!)
        trunk_path = args.out_dir / "trunk_glm5.bin"
        n_sections = 2 + n_dense * 13 + n_moe * 15
        # Reserve header space: Header (156B) + SectionEntry[n_sections] (24B each) aligned up to 4096B
        hdr_size = 156
        header_bytes = align_up(hdr_size + n_sections * 24, ALIGN)

        if not (args.resume and trunk_path.exists() and trunk_path.stat().st_size > header_bytes):
            t_tr = time.perf_counter()
            sec_meta: List[Tuple[str, int, int, int]] = []
            with trunk_path.open("wb") as ft:
                ft.write(b"\x00" * header_bytes)
                cur_off = header_bytes

                def write_section(sec_name: str, blob: bytes) -> None:
                    nonlocal cur_off
                    c = crc32c(blob)
                    ft.write(blob)
                    pad = align_up(len(blob), ALIGN) - len(blob)
                    if pad:
                        ft.write(b"\x00" * pad)
                    sec_meta.append((sec_name, cur_off, len(blob), c))
                    cur_off += len(blob) + pad

                # Section 0: output_norm (FP32)
                write_section("output_norm", idx.read_f32_1d("output_norm.weight").tobytes())

                # Section 1: lm_head (HQSP0001 tiled, chunked so peak GPU RAM stays tiny!)
                lm_name = "output.weight" if "output.weight" in idx.tensors else "token_embd.weight"
                lm_sc_parts: List[np.ndarray] = []
                lm_st_parts: List[List[np.ndarray]] = [[] for _ in range(st_lm)]
                lm_chunk = 16384
                for r0 in range(0, vocab, lm_chunk):
                    r1 = min(vocab, r0 + lm_chunk)
                    w_sub = idx.read_2d_rows_gpu(lm_name, r0, r1, deq)
                    sc, sts = quantize_pack_hqsp0001_gpu(w_sub, h128, num_stages=st_lm)
                    lm_sc_parts.append(tile_scales_128(sc))
                    for k in range(st_lm):
                        lm_st_parts[k].append(sts[k])
                    del w_sub
                lm_blob = b"".join(
                    [np.concatenate(lm_sc_parts, axis=0).tobytes()]
                    + [np.concatenate(lm_st_parts[k], axis=0).tobytes() for k in range(st_lm)]
                )
                write_section("lm_head", lm_blob)
                del lm_blob, lm_sc_parts, lm_st_parts

                # Per-layer trunk sections (0 .. n_layers - 1)
                for l in range(n_layers):
                    write_section(f"l{l}.attn_norm", idx.read_f32_1d(f"blk.{l}.attn_norm.weight").tobytes())
                    write_section(f"l{l}.q_a_norm", idx.read_f32_1d(f"blk.{l}.attn_q_a_norm.weight").tobytes())
                    write_section(f"l{l}.kv_a_norm", idx.read_f32_1d(f"blk.{l}.attn_kv_a_norm.weight").tobytes())
                    write_section(f"l{l}.ffn_norm", idx.read_f32_1d(f"blk.{l}.ffn_norm.weight").tobytes())

                    # MLA projections
                    w_qa = idx.read_2d_gpu(f"blk.{l}.attn_q_a.weight", deq)
                    write_section(f"l{l}.q_a", pack_hqsp_blob_tiled(w_qa, h128, st_qa))
                    del w_qa

                    w_qb = idx.read_2d_gpu(f"blk.{l}.attn_q_b.weight", deq)
                    write_section(f"l{l}.q_b", pack_hqsp_blob_tiled(w_qb, h128, st_qb))
                    del w_qb

                    w_kva = pad_2d_gpu(idx.read_2d_gpu(f"blk.{l}.attn_kv_a_mqa.weight", deq), kv_a_pad, hidden)
                    write_section(f"l{l}.kv_a_mqa", pack_hqsp_blob_tiled(w_kva, h128, st_kva))
                    del w_kva

                    # k_b: GGUF dims = (qk_nope_dim, kv_lora_rank, n_heads) -> [n_heads, kv_lora_rank, qk_nope_dim]
                    # Pad cols qk_nope_dim -> qk_nope_pad (256) and pack row-major [n_heads * kv_lora_rank, qk_nope_pad]
                    w_kb_3d = idx.read_3d_range_gpu(f"blk.{l}.attn_k_b.weight", 0, n_heads, deq)
                    w_kb_2d = pad_2d_gpu(w_kb_3d.reshape(n_heads * kv_lora_rank, qk_nope_dim), n_heads * kv_lora_rank, qk_nope_pad)
                    write_section(f"l{l}.k_b", pack_hqsp_blob_rowmajor(w_kb_2d, h128, st_kb))
                    del w_kb_3d, w_kb_2d

                    # v_b: GGUF dims = (kv_lora_rank, v_head_dim, n_heads) -> [n_heads * v_head_dim, kv_lora_rank]
                    w_vb_3d = idx.read_3d_range_gpu(f"blk.{l}.attn_v_b.weight", 0, n_heads, deq)
                    w_vb_2d = w_vb_3d.reshape(n_heads * v_head_dim, kv_lora_rank)
                    write_section(f"l{l}.v_b", pack_hqsp_blob_rowmajor(w_vb_2d, h128, st_vb))
                    del w_vb_3d, w_vb_2d

                    w_o = idx.read_2d_gpu(f"blk.{l}.attn_output.weight", deq)
                    write_section(f"l{l}.o_proj", pack_hqsp_blob_tiled(w_o, h128, st_o))
                    del w_o

                    if l < n_dense:
                        for role, sfx in [("ffn_gate", "ffn_gate"), ("ffn_up", "ffn_up"), ("ffn_down", "ffn_down")]:
                            w = idx.read_2d_gpu(f"blk.{l}.{sfx}.weight", deq)
                            write_section(f"l{l}.{role}", pack_hqsp_blob_tiled(w, h128, st_ffn))
                            del w
                    else:
                        w_r = idx.read_2d_gpu(f"blk.{l}.ffn_gate_inp.weight", deq).to(torch.float16).cpu().numpy()
                        write_section(f"l{l}.router_w", w_r.tobytes())
                        del w_r

                        b_key = f"blk.{l}.exp_probs_b.bias"
                        if b_key in idx.tensors:
                            ep_b = idx.read_f32_1d(b_key)
                        else:
                            ep_b = np.zeros((n_experts,), dtype=np.float32)
                        write_section(f"l{l}.exp_probs_b", ep_b.tobytes())

                        for role, sfx in [
                            ("shexp_gate", "ffn_gate_shexp"),
                            ("shexp_up", "ffn_up_shexp"),
                            ("shexp_down", "ffn_down_shexp"),
                        ]:
                            w = idx.read_2d_gpu(f"blk.{l}.{sfx}.weight", deq)
                            write_section(f"l{l}.{role}", pack_hqsp_blob_tiled(w, h128, st_ffn))
                            del w

                    if (l + 1) % 6 == 0 or l == n_layers - 1:
                        print(
                            f"    trunk layer {l+1}/{n_layers} ({cur_off/1e9:.2f} GB, {time.perf_counter()-t_tr:.1f}s)",
                            flush=True,
                        )

                assert len(sec_meta) == n_sections, f"Section count mismatch: {len(sec_meta)} != {n_sections}"

                # Write header + section table at offset 0
                hdr = bytearray(header_bytes)
                hdr_fmt = "<8sIIIIIIIIIIIIIIIIIIIIIIffffIIIIIIIIIII"
                assert struct.calcsize(hdr_fmt) == hdr_size, f"Header size {struct.calcsize(hdr_fmt)} != {hdr_size}"
                struct.pack_into(
                    hdr_fmt,
                    hdr,
                    0,
                    b"HQGLM001",
                    1,
                    n_layers,
                    n_dense,
                    n_moe,
                    hidden,
                    dense_inter,
                    exp_inter,
                    shared_inter,
                    n_heads,
                    q_lora_rank,
                    kv_lora_rank,
                    qk_nope_dim,
                    qk_nope_pad,
                    qk_rope_dim,
                    v_head_dim,
                    kv_a_pad,
                    n_experts,
                    top_k,
                    vocab,
                    emb_row_align,
                    max_rht_cols,
                    rope_interleave,
                    rms_eps,
                    rope_theta,
                    routed_scale,
                    attn_scale,
                    exp_s0_pkt,
                    exp_s1_pkt,
                    st_qa,
                    st_qb,
                    st_kva,
                    st_kb,
                    st_vb,
                    st_o,
                    st_ffn,
                    st_lm,
                    n_sections,
                )
                for si, (_sname, soff, snb, scrc) in enumerate(sec_meta):
                    struct.pack_into("<QQII", hdr, hdr_size + si * 24, soff, snb, scrc, 0)
                ft.seek(0)
                ft.write(hdr)

            print(
                f"  [3/4] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e9:.3f} GB, "
                f"{n_sections} sections) in {time.perf_counter()-t_tr:.2f}s",
                flush=True,
            )
        else:
            print(f"  [3/4] Reusing existing {trunk_path.name}", flush=True)

        # 4. Pack all (n_moe * n_experts) routed experts into 4096B-aligned experts_s0.bin & experts_s1.bin
        t_ex = time.perf_counter()
        s0_path = args.out_dir / "experts_s0.bin"
        s1_path = args.out_dir / "experts_s1.bin"
        ckpt_path = args.out_dir / ".pack_progress.json"

        start_moe_idx = 0
        if args.resume and ckpt_path.exists() and s0_path.exists() and s1_path.exists():
            ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
            done_m = int(ck.get("completed_moe_layers", 0))
            if (
                0 < done_m <= n_moe
                and s0_path.stat().st_size >= done_m * n_experts * exp_s0_pkt
                and s1_path.stat().st_size >= done_m * n_experts * exp_s1_pkt
            ):
                start_moe_idx = done_m
                print(f"  [4/4] Resuming expert packing from moe_layer {start_moe_idx}/{n_moe}", flush=True)

        mode = "r+b" if start_moe_idx > 0 else "wb"
        ebatch = max(1, min(args.expert_batch, n_experts))

        with s0_path.open(mode) as fs0, s1_path.open(mode) as fs1:
            if start_moe_idx > 0:
                fs0.seek(start_moe_idx * n_experts * exp_s0_pkt)
                fs1.seek(start_moe_idx * n_experts * exp_s1_pkt)
            s0_pad_zero = b"\x00" * (exp_s0_pkt - 64 - exp_s0_payload)
            s1_pad_zero = b"\x00" * (exp_s1_pkt - 64 - exp_s1_payload)
            hdr_pad = b"\x00" * 36

            for m_idx in range(start_moe_idx, n_moe):
                l = n_dense + m_idx
                t_l = time.perf_counter()
                g_name = f"blk.{l}.ffn_gate_exps.weight"
                u_name = f"blk.{l}.ffn_up_exps.weight"
                d_name = f"blk.{l}.ffn_down_exps.weight"

                for e0 in range(0, n_experts, ebatch):
                    e1 = min(n_experts, e0 + ebatch)
                    cnt = e1 - e0
                    wg_b = idx.read_3d_range_gpu(g_name, e0, e1, deq)  # [cnt, I, H]
                    wu_b = idx.read_3d_range_gpu(u_name, e0, e1, deq)  # [cnt, I, H]
                    wd_b = idx.read_3d_range_gpu(d_name, e0, e1, deq)  # [cnt, H, I]

                    g_sc_all, g_st_all = quantize_pack_hqsp0001_gpu(wg_b.reshape(cnt * exp_inter, hidden), h128, num_stages=2)
                    u_sc_all, u_st_all = quantize_pack_hqsp0001_gpu(wu_b.reshape(cnt * exp_inter, hidden), h128, num_stages=2)
                    d_sc_all, d_st_all = quantize_pack_hqsp0001_gpu(wd_b.reshape(cnt * hidden, exp_inter), h128, num_stages=2)
                    del wg_b, wu_b, wd_b

                    g_sc_all = g_sc_all.reshape(cnt, exp_inter, hidden // 128)
                    u_sc_all = u_sc_all.reshape(cnt, exp_inter, hidden // 128)
                    d_sc_all = d_sc_all.reshape(cnt, hidden, exp_inter // 128)
                    g_s0_all = g_st_all[0].reshape(cnt, exp_inter, hidden // 4)
                    g_s1_all = g_st_all[1].reshape(cnt, exp_inter, hidden // 4)
                    u_s0_all = u_st_all[0].reshape(cnt, exp_inter, hidden // 4)
                    u_s1_all = u_st_all[1].reshape(cnt, exp_inter, hidden // 4)
                    d_s0_all = d_st_all[0].reshape(cnt, hidden, exp_inter // 4)
                    d_s1_all = d_st_all[1].reshape(cnt, hidden, exp_inter // 4)

                    for j in range(cnt):
                        e = e0 + j
                        gid = m_idx * n_experts + e
                        p0 = (
                            g_sc_all[j].tobytes() + g_s0_all[j].tobytes()
                            + u_sc_all[j].tobytes() + u_s0_all[j].tobytes()
                            + d_sc_all[j].tobytes() + d_s0_all[j].tobytes()
                        )
                        p1 = g_s1_all[j].tobytes() + u_s1_all[j].tobytes() + d_s1_all[j].tobytes()
                        assert len(p0) == exp_s0_payload and len(p1) == exp_s1_payload
                        c0 = crc32c(p0)
                        c1 = crc32c(p1)
                        h0 = struct.pack("<4sIIIIII", b"HQE0", gid, l, e, 0, exp_s0_payload, c0) + hdr_pad
                        h1 = struct.pack("<4sIIIIII", b"HQE1", gid, l, e, 1, exp_s1_payload, c1) + hdr_pad
                        fs0.write(h0)
                        fs0.write(p0)
                        if s0_pad_zero:
                            fs0.write(s0_pad_zero)
                        fs1.write(h1)
                        fs1.write(p1)
                        if s1_pad_zero:
                            fs1.write(s1_pad_zero)

                fs0.flush()
                fs1.flush()
                ckpt_path.write_text(json.dumps({"completed_moe_layers": m_idx + 1}), encoding="utf-8")
                dt_l = time.perf_counter() - t_l
                rem_l = n_moe - (m_idx + 1)
                print(
                    f"    MoE layer {m_idx+1}/{n_moe} (blk.{l}): {n_experts} experts packed in {dt_l:.1f}s "
                    f"(ETA {rem_l * dt_l / 60.0:.1f} min)",
                    flush=True,
                )

        if ckpt_path.exists():
            ckpt_path.unlink()

        manifest = {
            "format": "HQGLM001",
            "version": 1,
            "architecture": arch,
            "model_name": str(kv.get("general.name", "GLM-5.3")),
            "source_shards": [p.name for p in idx.shards],
            "group_size": GROUP_SIZE,
            "rht_block_size": 128,
            "rht_seed": 20261207,
            "max_rht_cols": max_rht_cols,
            "n_layers": n_layers,
            "n_dense_layers": n_dense,
            "n_moe_layers": n_moe,
            "skipped_mtp_layers": n_nextn,
            "hidden": hidden,
            "dense_inter": dense_inter,
            "exp_inter": exp_inter,
            "shared_inter": shared_inter,
            "n_heads": n_heads,
            "q_lora_rank": q_lora_rank,
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_dim": qk_nope_dim,
            "qk_nope_pad": qk_nope_pad,
            "qk_rope_dim": qk_rope_dim,
            "v_head_dim": v_head_dim,
            "kv_a_pad": kv_a_pad,
            "n_experts": n_experts,
            "top_k": top_k,
            "vocab": vocab,
            "emb_row_align": emb_row_align,
            "rms_eps": rms_eps,
            "rope_theta": rope_theta,
            "rope_interleave": bool(rope_interleave),
            "routed_scale": routed_scale,
            "attn_scale": attn_scale,
            "trunk_stages": {
                "q_a": st_qa,
                "q_b": st_qb,
                "kv_a_mqa": st_kva,
                "k_b": st_kb,
                "v_b": st_vb,
                "o_proj": st_o,
                "ffn": st_ffn,
                "lm_head": st_lm,
            },
            "exp_s0_pkt_bytes": exp_s0_pkt,
            "exp_s1_pkt_bytes": exp_s1_pkt,
            "files": {
                "trunk": {"path": trunk_path.name, "bytes": trunk_path.stat().st_size},
                "token_embd": {"path": emb_path.name, "bytes": emb_path.stat().st_size},
                "experts_s0": {"path": s0_path.name, "bytes": s0_path.stat().st_size},
                "experts_s1": {"path": s1_path.name, "bytes": s1_path.stat().st_size},
                "rht_signs": {"path": signs_path.name, "bytes": signs_path.stat().st_size},
                "tokenizer": {"path": tok_path.name, "present": tok_path.exists()},
            },
            "pack_seconds": round(time.perf_counter() - t0, 2),
        }
        (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tot_gb = sum(
            p.stat().st_size for p in [trunk_path, emb_path, s0_path, s1_path, signs_path]
        ) / 1e9
        print(f"DONE HQGLM001 pack in {time.perf_counter()-t0:.1f}s | total={tot_gb:.2f} GB -> {args.out_dir}", flush=True)
    finally:
        idx.close()
        deq.close()


if __name__ == "__main__":
    main()
