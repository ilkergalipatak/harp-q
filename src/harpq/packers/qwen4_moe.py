"""Fast GPU-accelerated multi-shard GGUF -> 4096B-aligned progressive HQQW4001 packer for Qwen4-35B-A3B (qwen4_moe / qwen4exp).

Handles ALL Qwen4-35B-A3B architectural components:
  - 40 hybrid layers: 30 Gated DeltaNet linear-attention layers + 10 Qwen Sparse Attention (QSA) layers
  - Hyper-Connections (hc_count=4, hc_lowrank=256) stored at exact Q8_128 + F32 norms
  - 20B Per-Layer N-gram Embedding (PLE, blk.1) with zero-copy O_DIRECT reference (or copy) to Q8_0/BF16 table
  - 256 routed experts (top-8) + 1 sigmoid-gated shared expert per layer
  - Native blk.40 Multi-Token Prediction (MTP) QSA + MoE layer packed into standalone mtp_qwen4.bin
  - Multi-threaded authoritative libggml-base.so dequantization covering ALL GGML/GSQ-RCO quant types
    (F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S)

Outputs inside --out-dir (on ext4 / NVMe for true O_DIRECT):
  - trunk_qwen4.bin      : 4096B-aligned HQQW4001 header + CRC32C section table + F32 norms/SSM params +
                           FP16 K/V/indexer/routers/PLE projections + Q8_128 HC & shared experts +
                           HQSP0001 (g=128, RHT-128, s0+s1+s2) DeltaNet qkv_gate/ssm_out, QSA q/o, and lm_head
  - token_embd_f16.bin   : 4096B-aligned-per-row FP16 token embeddings (exact 1 sector/token; ZERO VRAM & ZERO Host RAM!)
  - experts_s0.bin       : (n_layers * n_experts) contiguous 4096B-aligned base packets (p1: 2.125 bpw, CRC32C)
  - experts_s1.bin       : (n_layers * n_experts) contiguous 4096B-aligned refine-1 packets (+2.0 bpw -> p2, CRC32C)
  - experts_s2.bin       : optional refine-2 packets (--stages 3; +2.0 bpw -> p3, CRC32C)
  - mtp_qwen4.bin        : optional standalone 4096B-aligned CRC32C blk.40 MTP head (QSA + 256 p2 experts, ~470 MB)
  - rht_signs.bin        : deterministic RHT-128 int8 sign vector (DEFAULT_RHT_SEED=20261207)
  - tokenizer.hqtok.json : pure-Python portable BPE tokenizer extracted from GGUF shard 1
  - manifest.json        : exact dimensions, PLE hash config, packet sizes, CRC32C table, and file sizes.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
from harpq.hadamard_rotation import DEFAULT_RHT_SEED, fwht128, rht128_signs
from harpq.integrity import crc32c as python_crc32c
from harpq.safetensors_io import SafetensorsIndex

ALIGN = 4096
GROUP_SIZE = 128
HQQW4_MAGIC = b"HQQW4001"
HQMTP4_MAGIC = b"HQMTP401"
HEADER_SECTION_OFFSET = 640
MAX_SECTIONS = 128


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
    """Multi-threaded GGML dequantizer backed by libggml-base.so (zero hard torch dep)."""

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
        builtin = _ple_row_nbytes_builtin(cols, ttype)
        if builtin is not None:
            return builtin
        blck_size, type_size, _, _ = self._get_trait(ttype)
        assert cols % blck_size == 0
        return (cols // blck_size) * type_size

    def nbytes(self, numel: int, ttype: int) -> int:
        blck_size, type_size, _, _ = self._get_trait(ttype)
        assert numel % blck_size == 0
        return (numel // blck_size) * type_size

    def dequant_2d_to_gpu(self, raw_bytes: bytes | bytearray | memoryview, rows: int, cols: int, ttype: int):
        import torch  # type: ignore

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
                to_float(src_base + r0 * row_b, dst_base + r0 * cols * 4, (r1 - r0) * cols)

            futs = [self._pool.submit(_worker, r0, min(rows, r0 + chunk_rows)) for r0 in range(0, rows, chunk_rows)]
            for fu in futs:
                fu.result()
        return torch.from_numpy(out).cuda()


def parse_gguf_header(path: Path) -> Tuple[dict, Dict[str, Tuple[Tuple[int, ...], int, int]], int]:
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

        data_off = ((f.tell() + alignment - 1) & ~(alignment - 1))
        tensors = {name: (dims, ttype, data_off + rel_off) for name, dims, ttype, rel_off in raw_tensors}
        return kv, tensors, data_off


class MultiShardGgufIndex:
    def __init__(self, gguf_path: Path) -> None:
        if gguf_path.is_dir():
            shards = sorted(gguf_path.glob("*.gguf"))
            if not shards:
                raise FileNotFoundError(f"No .gguf files in directory {gguf_path}")
        else:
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
        for h in self._handles.values():
            h.close()
        self._handles.clear()

# Fixed little-endian binary header (520 bytes <= HEADER_SECTION_OFFSET=640)
# Layout:
#   8s   magic
#   35I  scalar uint32/int32 fields (ple_layer_id signed int32 at index 26)
#   2Q   ple_n_rows, ple_data_offset
#   4f   ple_scale, rms_eps, rope_theta, expert_weights_scale
#   5I   exp_s0_pkt, exp_s1_pkt, exp_s2_pkt, has_mtp, n_sections
#   8Q   ple_multipliers[8]
#   32I  ple_head_offsets[32]
#   32I  ple_head_vocab_sizes[32]
TRUNK_HEADER_FMT = "<8s25Ii9I2Q4f5I8Q32I32I"
assert struct.calcsize(TRUNK_HEADER_FMT) == 520, struct.calcsize(TRUNK_HEADER_FMT)

MTP_HEADER_FMT = "<8s16I2f2I"
assert struct.calcsize(MTP_HEADER_FMT) <= 128


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def load_crc32c_fn(so_path: Optional[Path]):
    if so_path is not None and so_path.exists():
        lib = ctypes.CDLL(str(so_path))
        fn = lib.harpq_crc32c
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        fn.restype = ctypes.c_uint32

        def crc32c(buf: bytes | bytearray | memoryview) -> int:
            arr = np.frombuffer(buf, dtype=np.uint8)
            return int(fn(arr.ctypes.data, arr.nbytes, 0))

        return crc32c

    def crc32c_fallback(buf: bytes | bytearray | memoryview) -> int:
        return int(python_crc32c(bytes(buf)))

    return crc32c_fallback


def tile_scales_128(sc_2d: np.ndarray) -> np.ndarray:
    """Convert [R, nb] uint16 scales to HQSP0001 tiled [R//128, nb, 128] layout."""
    R, nb = sc_2d.shape
    assert R % 128 == 0, f"HQSP0001 tiled scales require R % 128 == 0, got {R}"
    return np.ascontiguousarray(sc_2d.reshape(R // 128, 128, nb).transpose(0, 2, 1))


def quantize_q8_128_np(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row-major per-128-group symmetric INT8 quantization (exact, no row alignment restriction).
    Returns (scales_u16 [R, C//128], q_i8 [R, C]).
    """
    R, C = w_f32.shape
    assert C % GROUP_SIZE == 0, f"Q8_128 requires C % 128 == 0, got {C}"
    nb = C // GROUP_SIZE
    w3 = w_f32.astype(np.float32, copy=False).reshape(R, nb, GROUP_SIZE)
    maxabs = np.max(np.abs(w3), axis=2)  # [R, nb]
    sc_f16 = (maxabs / 127.0).astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    safe = np.where(sc_f32 > 0.0, sc_f32, 1.0)[:, :, None]
    q = np.clip(np.rint(w3 / safe), -127.0, 127.0).astype(np.int8)
    q = np.where((sc_f32 > 0.0)[:, :, None], q, np.int8(0))
    return np.ascontiguousarray(sc_f16.view(np.uint16)), np.ascontiguousarray(q.reshape(R, C))


VALID_SCALE_MODES = ("mse", "absmax")
# Deterministic per-128-group clipping grids (always include 1.0 so MSE <= absmax per group).
MSE_CLIP_GRID_P2 = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52, 0.46)
MSE_CLIP_GRID_P3 = (1.04, 1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.74, 0.68)


def _select_mse_scale_np(
    w_rot: np.ndarray,
    maxabs: np.ndarray,
    stages: int,
    *,
    ls_steps: int = 2,
) -> np.ndarray:
    """Select per-128-group FP16 scale s1 minimizing progressive nested MSE (grid + exact LS)."""
    grid = MSE_CLIP_GRID_P3 if stages >= 3 else MSE_CLIP_GRID_P2
    best_sc = (maxabs / np.float32(3.75)).astype(np.float16)
    best_sse = np.full(maxabs.shape, np.inf, dtype=np.float32)

    def eval_sse(sc_f16: np.ndarray) -> np.ndarray:
        s1 = sc_f16.astype(np.float32)
        res = w_rot
        for k in range(stages):
            sc = s1 * np.float32(0.25**k)
            safe = np.where(sc > 0.0, sc, np.float32(1.0))[:, :, None]
            q = np.clip(np.floor((res / safe + np.float32(4.0)) * np.float32(0.5)), 0.0, 3.0)
            q = np.where((sc > 0.0)[:, :, None], q, np.float32(0.0))
            res = res - (np.float32(2.0) * q - np.float32(3.0)) * sc[:, :, None]
        return np.sum(res * res, axis=2, dtype=np.float32)

    for alpha in grid:
        cand = (maxabs * np.float32(alpha) / np.float32(3.75)).astype(np.float16)
        sse = eval_sse(cand)
        better = sse < best_sse
        best_sse = np.where(better, sse, best_sse)
        best_sc = np.where(better, cand, best_sc)

    # Exact closed-form alternating least-squares refinement on the discrete nested grid.
    for _ in range(ls_steps):
        s1 = best_sc.astype(np.float32)
        res = w_rot
        c_tot = np.zeros_like(w_rot, dtype=np.float32)
        for k in range(stages):
            sc = s1 * np.float32(0.25**k)
            safe = np.where(sc > 0.0, sc, np.float32(1.0))[:, :, None]
            q = np.clip(np.floor((res / safe + np.float32(4.0)) * np.float32(0.5)), 0.0, 3.0)
            q = np.where((sc > 0.0)[:, :, None], q, np.float32(0.0))
            lvl = np.float32(2.0) * q - np.float32(3.0)
            c_tot = c_tot + lvl * np.float32(0.25**k)
            res = res - lvl * sc[:, :, None]
        num = np.sum(w_rot * c_tot, axis=2, dtype=np.float32)
        den = np.sum(c_tot * c_tot, axis=2, dtype=np.float32)
        cand_f32 = np.where((maxabs > 0.0) & (den > 0.0) & (num > 0.0), num / np.maximum(den, np.float32(1e-30)), np.float32(0.0))
        cand = cand_f32.astype(np.float16)
        sse = eval_sse(cand)
        better = sse < best_sse
        best_sse = np.where(better, sse, best_sse)
        best_sc = np.where(better, cand, best_sc)

    return np.where(maxabs > 0.0, best_sc, np.float16(0.0))


def quantize_pack_hqsp0001_np(
    w_f32: np.ndarray,
    stages: int = 3,
    *,
    scale_mode: str = "absmax",
    ls_steps: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """CPU NumPy reference HQSP0001 (g=128, RHT-128, nested symmetric 2+2+2+2) packer for tests & CPU fallback."""
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_SCALE_MODES}")
    R, C = w_f32.shape
    assert C % 128 == 0
    nb = C // 128
    signs = rht128_signs(C, DEFAULT_RHT_SEED).astype(np.float32)
    w_rot = fwht128((w_f32.astype(np.float32) * signs).reshape(R * nb, 128)).reshape(R, nb, 128)
    maxabs = np.max(np.abs(w_rot), axis=2)
    if scale_mode == "mse":
        sc_f16 = _select_mse_scale_np(w_rot, maxabs, stages=stages, ls_steps=ls_steps)
    else:
        sc_f16 = (maxabs / np.float32(3.75)).astype(np.float16)
    s1 = sc_f16.astype(np.float32)

    def qstage(res: np.ndarray, sc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        safe = np.where(sc > 0.0, sc, 1.0)[:, :, None]
        q = np.clip(np.floor((res / safe + 4.0) * 0.5), 0.0, 3.0).astype(np.uint8)
        q = np.where((sc > 0.0)[:, :, None], q, np.uint8(0))
        recon = (2.0 * q.astype(np.float32) - 3.0) * sc[:, :, None]
        return q, res - recon

    def pack2(q: np.ndarray) -> np.ndarray:
        qf = q.reshape(R, C // 4, 4)
        return np.ascontiguousarray(qf[:, :, 0] | (qf[:, :, 1] << 2) | (qf[:, :, 2] << 4) | (qf[:, :, 3] << 6))

    q0, r0 = qstage(w_rot, s1)
    q1, r1 = qstage(r0, s1 * 0.25)
    p2 = None
    if stages >= 3:
        q2, _ = qstage(r1, s1 * 0.0625)
        p2 = pack2(q2)
    return np.ascontiguousarray(sc_f16.view(np.uint16)), pack2(q0), pack2(q1), p2


class GpuQuantizer:
    """Vectorized CUDA (or CPU NumPy fallback) HQSP0001 + Q8_128 quantizer."""

    def __init__(self, use_cuda: bool = True, scale_mode: str = "mse", ls_steps: int = 2) -> None:
        if scale_mode not in VALID_SCALE_MODES:
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_SCALE_MODES}")
        self.scale_mode = scale_mode
        self.ls_steps = int(ls_steps)
        self._use_cuda = False
        self._torch = None
        self._h128 = None
        self._sign_cache: Dict[int, object] = {}
        if use_cuda:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    self._torch = torch
                    h = fwht128(np.eye(128, dtype=np.float64)).astype(np.float32)
                    self._h128 = torch.from_numpy(np.ascontiguousarray(h)).cuda()
                    self._use_cuda = True
            except ImportError:
                pass

    def _signs_gpu(self, cols: int):
        if cols not in self._sign_cache:
            s = rht128_signs(cols, DEFAULT_RHT_SEED).astype(np.float32)
            self._sign_cache[cols] = self._torch.from_numpy(np.ascontiguousarray(s)).cuda()
        return self._sign_cache[cols]

    def quantize_q8_128(self, w_t) -> Tuple[np.ndarray, np.ndarray]:
        if not self._use_cuda:
            arr = w_t if isinstance(w_t, np.ndarray) else w_t.detach().cpu().numpy()
            return quantize_q8_128_np(arr)
        torch = self._torch
        with torch.no_grad():
            if isinstance(w_t, np.ndarray):
                w_t = torch.from_numpy(np.ascontiguousarray(w_t.astype(np.float32, copy=False))).cuda()
            R, C = w_t.shape
            assert C % GROUP_SIZE == 0
            nb = C // GROUP_SIZE
            w3 = w_t.view(R, nb, GROUP_SIZE)
            maxabs = w3.abs().amax(dim=2)
            sc_f16 = (maxabs / 127.0).to(torch.float16)
            sc_f32 = sc_f16.to(torch.float32)
            safe = torch.where(sc_f32 > 0.0, sc_f32, torch.ones_like(sc_f32)).unsqueeze(2)
            q = torch.round(w3 / safe).clamp(-127.0, 127.0).to(torch.int8)
            q = torch.where((sc_f32 > 0.0).unsqueeze(2), q, torch.zeros_like(q))
            return (
                sc_f16.view(torch.uint16).contiguous().cpu().numpy(),
                q.view(R, C).contiguous().cpu().numpy(),
            )

    def _select_mse_scale_gpu(self, w_rot, maxabs, stages: int):
        torch = self._torch
        grid = MSE_CLIP_GRID_P3 if stages >= 3 else MSE_CLIP_GRID_P2
        best_sc = (maxabs / 3.75).to(torch.float16)
        best_sse = torch.full_like(maxabs, float("inf"), dtype=torch.float32)
        ones = torch.ones_like(maxabs, dtype=torch.float32)
        zeros_f16 = torch.zeros_like(best_sc)

        def eval_sse(sc_f16):
            s1 = sc_f16.to(torch.float32)
            res = w_rot
            for k in range(stages):
                sc = s1 * (0.25**k)
                pos = sc > 0.0
                safe = torch.where(pos, sc, ones).unsqueeze(2)
                q = torch.floor((res / safe + 4.0) * 0.5).clamp(0.0, 3.0)
                q.mul_(pos.unsqueeze(2))
                res = res - (2.0 * q - 3.0) * sc.unsqueeze(2)
                del q, safe
            out = (res * res).sum(dim=2)
            del res
            return out

        for alpha in grid:
            cand = (maxabs * (alpha / 3.75)).to(torch.float16)
            sse = eval_sse(cand)
            better = sse < best_sse
            best_sse = torch.where(better, sse, best_sse)
            best_sc = torch.where(better, cand, best_sc)
            del sse, better, cand

        for _ in range(self.ls_steps):
            s1 = best_sc.to(torch.float32)
            res = w_rot
            c_tot = torch.zeros_like(w_rot)
            for k in range(stages):
                sc = s1 * (0.25**k)
                pos = sc > 0.0
                safe = torch.where(pos, sc, ones).unsqueeze(2)
                q = torch.floor((res / safe + 4.0) * 0.5).clamp(0.0, 3.0)
                q.mul_(pos.unsqueeze(2))
                lvl = 2.0 * q - 3.0
                c_tot.add_(lvl, alpha=(0.25**k))
                res = res - lvl * sc.unsqueeze(2)
                del q, lvl, safe
            num = (w_rot * c_tot).sum(dim=2)
            den = (c_tot * c_tot).sum(dim=2)
            del res, c_tot
            valid = (maxabs > 0.0) & (den > 0.0) & (num > 0.0)
            cand = torch.where(valid, num / den.clamp_min(1e-30), torch.zeros_like(num)).to(torch.float16)
            sse = eval_sse(cand)
            better = sse < best_sse
            best_sse = torch.where(better, sse, best_sse)
            best_sc = torch.where(better, cand, best_sc)
            del num, den, valid, cand, sse, better

        return torch.where(maxabs > 0.0, best_sc, zeros_f16)

    def quantize_hqsp0001(
        self, w_t, stages: int = 3, scale_mode: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        eff_mode = self.scale_mode if scale_mode is None else scale_mode
        if eff_mode not in VALID_SCALE_MODES:
            raise ValueError(f"Unsupported scale_mode={eff_mode!r}; expected one of {VALID_SCALE_MODES}")
        if not self._use_cuda:
            arr = w_t if isinstance(w_t, np.ndarray) else w_t.detach().cpu().numpy()
            return quantize_pack_hqsp0001_np(arr, stages=stages, scale_mode=eff_mode, ls_steps=self.ls_steps)
        torch = self._torch
        with torch.no_grad():
            R, C = int(w_t.shape[0]), int(w_t.shape[1])
            assert C % 128 == 0
            # Bound peak GPU scratch VRAM (<1.4 GB even for 19968x6656 MSE matrices) with zero speed/accuracy loss
            if R > 4096:
                sc_parts, s0_parts, s1_parts, s2_parts = [], [], [], []
                for r0 in range(0, R, 4096):
                    sub = w_t[r0 : min(R, r0 + 4096)]
                    sc_i, s0_i, s1_i, s2_i = self.quantize_hqsp0001(sub, stages=stages, scale_mode=eff_mode)
                    sc_parts.append(sc_i)
                    s0_parts.append(s0_i)
                    s1_parts.append(s1_i)
                    if s2_i is not None:
                        s2_parts.append(s2_i)
                return (
                    np.concatenate(sc_parts, axis=0),
                    np.concatenate(s0_parts, axis=0),
                    np.concatenate(s1_parts, axis=0),
                    np.concatenate(s2_parts, axis=0) if s2_parts else None,
                )
            if isinstance(w_t, np.ndarray):
                w_t = torch.from_numpy(np.ascontiguousarray(w_t.astype(np.float32, copy=False))).cuda()
            nb = C // 128
            signs = self._signs_gpu(C)
            w_rot = torch.matmul((w_t * signs).view(R * nb, 128), self._h128).view(R, nb, 128)
            maxabs = w_rot.abs().amax(dim=2)
            if eff_mode == "mse":
                sc_f16 = self._select_mse_scale_gpu(w_rot, maxabs, stages=stages)
            else:
                sc_f16 = (maxabs / 3.75).to(torch.float16)
            s1 = sc_f16.to(torch.float32)

            def qstage(res, sc):
                safe = torch.where(sc > 0.0, sc, torch.ones_like(sc)).unsqueeze(2)
                q = torch.floor((res / safe + 4.0) * 0.5).clamp(0.0, 3.0).to(torch.uint8)
                q = torch.where((sc > 0.0).unsqueeze(2), q, torch.zeros_like(q))
                recon = (2.0 * q.to(torch.float32) - 3.0) * sc.unsqueeze(2)
                return q, res - recon

            def pack2(q) -> np.ndarray:
                qf = q.view(R, C // 4, 4)
                p = qf[:, :, 0] | (qf[:, :, 1] << 2) | (qf[:, :, 2] << 4) | (qf[:, :, 3] << 6)
                return p.contiguous().cpu().numpy()

            q0, r0 = qstage(w_rot, s1)
            q1, r1 = qstage(r0, s1 * 0.25)
            p2 = None
            if stages >= 3:
                q2, _ = qstage(r1, s1 * 0.0625)
                p2 = pack2(q2)
            return sc_f16.view(torch.uint16).contiguous().cpu().numpy(), pack2(q0), pack2(q1), p2

    def self_verify(self) -> None:
        from harpq.symmetric_progressive import quantize_symmetric_progressive

        rng = np.random.default_rng(202604)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.15
        ref = quantize_symmetric_progressive(w, mode="nested", rotated=True, group_size=128)
        sc, s0, s1, s2 = self.quantize_hqsp0001(w, stages=3, scale_mode="absmax")
        ref_sc = np.transpose(ref.stages[0].scales, (0, 2, 1, 3)).reshape(128, 2).view(np.uint16)
        sc_diff = int(np.sum(sc != ref_sc))
        ref_s0 = np.frombuffer(ref.stages[0].packed_codes, dtype=np.uint8).reshape(128, 64)
        ref_s1 = np.frombuffer(ref.stages[1].packed_codes, dtype=np.uint8).reshape(128, 64)
        ref_s2 = np.frombuffer(ref.stages[2].packed_codes, dtype=np.uint8).reshape(128, 64)
        d0 = int(np.sum(s0 != ref_s0))
        d1 = int(np.sum(s1 != ref_s1))
        d2 = int(np.sum(s2 != ref_s2))
        print(
            f"  [quant self-test vs Python ref] cuda={self._use_cuda} scale_mode={self.scale_mode} "
            f"scale_diffs={sc_diff}/256 byte_diffs=(s0:{d0}, s1:{d1}, s2:{d2})/8192",
            flush=True,
        )
        assert sc_diff == 0 and d0 <= 4 and d1 <= 16 and d2 <= 32, (sc_diff, d0, d1, d2)
        if self.scale_mode == "mse":
            sc_m2, m2_s0, m2_s1, _ = self.quantize_hqsp0001(w, stages=2, scale_mode="mse")
            ref_m2_sc, _, _, _ = quantize_pack_hqsp0001_np(w, stages=2, scale_mode="mse", ls_steps=self.ls_steps)
            mse_sc_diff = int(np.sum(sc_m2 != ref_m2_sc))
            assert mse_sc_diff <= 4, f"CUDA vs CPU MSE scale mismatch: {mse_sc_diff}/256"
            print(f"  [quant MSE self-test] p2 CUDA-vs-CPU scale_diffs={mse_sc_diff}/256", flush=True)


def _read_tensor_f32_gpu(
    idx: MultiShardGgufIndex, deq: GgmlDequantizer, name: str, use_cuda: bool = True
):
    """Read any 1D/2D/3D tensor from MultiShardGgufIndex and dequantize to float32 (CUDA tensor or np.ndarray)."""
    sp, dims, ttype, abs_off = idx.tensors[name]
    numel = 1
    for d in dims:
        numel *= int(d)
    nb = deq.nbytes(numel, ttype)
    fh = idx._fh(sp)
    fh.seek(abs_off)
    raw = fh.read(nb)
    assert len(raw) == nb, f"Short read on {name}: {len(raw)} vs {nb}"

    # GGUF dims are reversed relative to row-major (C, R) -> [R, C] or (C, R, E) -> [E, R, C]
    shape = tuple(reversed(dims))
    cols = int(dims[0])
    rows = numel // cols

    if use_cuda:
        t = deq.dequant_2d_to_gpu(raw, rows, cols, ttype)
        return t.view(*shape)

    # Pure CPU dequant path
    if ttype == 0:
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
    if ttype == 1:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if ttype == 30:
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).copy().reshape(shape)
    blck_size, type_size, to_float, _ = deq._get_trait(ttype)
    assert cols % blck_size == 0
    src = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty(numel, dtype=np.float32)
    to_float(src.ctypes.data, out.ctypes.data, numel)
    return out.reshape(shape)


def _read_tensor_np_f32(idx: MultiShardGgufIndex, deq: GgmlDequantizer, name: str) -> np.ndarray:
    t = _read_tensor_f32_gpu(idx, deq, name, use_cuda=False)
    return np.ascontiguousarray(t, dtype=np.float32)


def _read_merged_2d_gpu(
    idx: MultiShardGgufIndex,
    deq: GgmlDequantizer,
    merged_name: str,
    a_name: str,
    b_name: str,
    use_cuda: bool,
):
    if merged_name in idx.tensors:
        return _read_tensor_f32_gpu(idx, deq, merged_name, use_cuda=use_cuda)
    a = _read_tensor_f32_gpu(idx, deq, a_name, use_cuda=use_cuda)
    b = _read_tensor_f32_gpu(idx, deq, b_name, use_cuda=use_cuda)
    if use_cuda:
        import torch  # type: ignore

        return torch.cat([a, b], dim=0).contiguous()
    return np.concatenate([a, b], axis=0)


def _read_exps_layer_gpu(
    idx: MultiShardGgufIndex,
    deq: GgmlDequantizer,
    layer: int,
    n_experts: int,
    exp_inter: int,
    hidden: int,
    use_cuda: bool,
):
    """Return (w_gate [E, I, H], w_up [E, I, H], w_down [E, H, I]) on GPU or CPU."""
    gu_name = f"blk.{layer}.ffn_gate_up_exps.weight"
    if gu_name in idx.tensors:
        gu = _read_tensor_f32_gpu(idx, deq, gu_name, use_cuda=use_cuda)
        assert tuple(gu.shape) == (n_experts, 2 * exp_inter, hidden), f"{gu_name} shape {gu.shape}"
        w_gate = gu[:, :exp_inter, :].contiguous() if use_cuda else np.ascontiguousarray(gu[:, :exp_inter, :])
        w_up = gu[:, exp_inter:, :].contiguous() if use_cuda else np.ascontiguousarray(gu[:, exp_inter:, :])
        del gu
    else:
        w_gate = _read_tensor_f32_gpu(idx, deq, f"blk.{layer}.ffn_gate_exps.weight", use_cuda=use_cuda)
        w_up = _read_tensor_f32_gpu(idx, deq, f"blk.{layer}.ffn_up_exps.weight", use_cuda=use_cuda)
    w_down = _read_tensor_f32_gpu(idx, deq, f"blk.{layer}.ffn_down_exps.weight", use_cuda=use_cuda)
    assert tuple(w_gate.shape) == (n_experts, exp_inter, hidden), f"gate shape {w_gate.shape}"
    assert tuple(w_up.shape) == (n_experts, exp_inter, hidden), f"up shape {w_up.shape}"
    assert tuple(w_down.shape) == (n_experts, hidden, exp_inter), f"down shape {w_down.shape}"
    return w_gate, w_up, w_down


def _write_aligned_container(
    out_path: Path,
    hdr_bytes: bytes,
    parts: List[Tuple[str, bytes]],
    crc32c_fn,
    sec_table_offset: int,
) -> List[dict]:
    assert len(parts) <= MAX_SECTIONS, f"Too many sections: {len(parts)} > {MAX_SECTIONS}"
    assert len(hdr_bytes) <= sec_table_offset, f"Header {len(hdr_bytes)} > {sec_table_offset}"
    assert sec_table_offset + len(parts) * 24 <= ALIGN

    hdr = bytearray(ALIGN)
    hdr[0 : len(hdr_bytes)] = hdr_bytes
    cur_off = ALIGN
    sec_meta: List[dict] = []
    for i, (name, blob) in enumerate(parts):
        c = crc32c_fn(blob)
        struct.pack_into("<QQII", hdr, sec_table_offset + i * 24, cur_off, len(blob), c, 0)
        sec_meta.append({"name": name, "offset": cur_off, "bytes": len(blob), "crc32c": c})
        cur_off += align_up(len(blob), ALIGN)

    with out_path.open("wb") as f:
        f.write(hdr)
        for _name, blob in parts:
            f.write(blob)
            pad = align_up(len(blob), ALIGN) - len(blob)
            if pad:
                f.write(b"\x00" * pad)
    return sec_meta


def _kv_get(kv: dict, arch: str, suffix: str, default=None):
    for prefix in (arch, "qwen4exp", "qwen4_moe", "qwen4"):
        key = f"{prefix}.{suffix}"
        if key in kv:
            return kv[key]
    return default


def _kv_int(kv: dict, arch: str, suffix: str, default: Optional[int] = None) -> int:
    v = _kv_get(kv, arch, suffix, default)
    if v is None:
        raise KeyError(f"Missing required GGUF metadata key: {arch}.{suffix}")
    if isinstance(v, list):
        return int(v[0])
    return int(v)


def _kv_float(kv: dict, arch: str, suffix: str, default: Optional[float] = None) -> float:
    v = _kv_get(kv, arch, suffix, default)
    if v is None:
        raise KeyError(f"Missing required GGUF metadata key: {arch}.{suffix}")
    return float(v)


def _pack_mtp_block(
    out_path: Path,
    idx: MultiShardGgufIndex,
    deq: GgmlDequantizer,
    q: GpuQuantizer,
    crc32c_fn,
    mtp_layer: int,
    hidden: int,
    hc_count: int,
    hc_lowrank: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rope_dims: int,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_top_k: int,
    idx_kpool: int,
    n_experts: int,
    top_k: int,
    exp_inter: int,
    shared_inter: int,
    rms_eps: float,
    rope_theta: float,
) -> List[dict]:
    """Pack standalone blk.40 MTP head (QSA + HC + shared expert + 256 routed experts at p2) into mtp_qwen4.bin."""
    use_cuda = q._use_cuda
    parts: List[Tuple[str, bytes]] = []

    def add(name: str, data: bytes) -> None:
        parts.append((name, data))

    def add_q8(name: str, w_t) -> None:
        sc, qi8 = q.quantize_q8_128(w_t)
        add(f"{name}_sc", sc.tobytes())
        add(f"{name}_q8", qi8.tobytes())

    def add_hqsp(name: str, w_t, stages: int = 2) -> None:
        sc, s0, s1, s2 = q.quantize_hqsp0001(w_t, stages=stages)
        add(f"{name}_sc", tile_scales_128(sc).tobytes())
        add(f"{name}_s0", s0.tobytes())
        add(f"{name}_s1", s1.tobytes())
        if stages >= 3 and s2 is not None:
            add(f"{name}_s2", s2.tobytes())

    p = f"blk.{mtp_layer}"
    # 0..8: F32 norms
    add("nextn_enorm", _read_tensor_np_f32(idx, deq, f"{p}.nextn.enorm.weight").tobytes())
    add("nextn_hnorm", _read_tensor_np_f32(idx, deq, f"{p}.nextn.hnorm.weight").tobytes())
    add("nextn_hc_head_norm", _read_tensor_np_f32(idx, deq, f"{p}.nextn.hc_head_norm.weight").tobytes())
    add("hc_attn_norm", _read_tensor_np_f32(idx, deq, f"{p}.hc_attn_norm.weight").tobytes())
    add("hc_ffn_norm", _read_tensor_np_f32(idx, deq, f"{p}.hc_ffn_norm.weight").tobytes())
    add("attn_q_norm", _read_tensor_np_f32(idx, deq, f"{p}.attn_q_norm.weight").tobytes())
    add("attn_k_norm", _read_tensor_np_f32(idx, deq, f"{p}.attn_k_norm.weight").tobytes())
    add("idx_q_norm", _read_tensor_np_f32(idx, deq, f"{p}.indexer.q_norm.weight").tobytes())
    add("idx_k_norm", _read_tensor_np_f32(idx, deq, f"{p}.indexer.k_norm.weight").tobytes())

    # 9..14: FP16 small projections (K, V, indexer Q/K, routers)
    add("attn_k", _read_tensor_np_f32(idx, deq, f"{p}.attn_k.weight").astype(np.float16).tobytes())
    add("attn_v", _read_tensor_np_f32(idx, deq, f"{p}.attn_v.weight").astype(np.float16).tobytes())
    add("idx_q_proj", _read_tensor_np_f32(idx, deq, f"{p}.indexer.q_proj.weight").astype(np.float16).tobytes())
    add("idx_k_proj", _read_tensor_np_f32(idx, deq, f"{p}.indexer.k_proj.weight").astype(np.float16).tobytes())
    add("router", _read_tensor_np_f32(idx, deq, f"{p}.ffn_gate_inp.weight").astype(np.float16).tobytes())
    add("shexp_gate_inp", _read_tensor_np_f32(idx, deq, f"{p}.ffn_gate_inp_shexp.weight").astype(np.float16).tobytes())

    # 15..36: Q8_128 HC + nextn + shared expert projections
    add_q8("nextn_eh_proj", _read_tensor_f32_gpu(idx, deq, f"{p}.nextn.eh_proj.weight", use_cuda))
    add_q8("nextn_hc_head_down", _read_tensor_f32_gpu(idx, deq, f"{p}.nextn.hc_head_down.weight", use_cuda))
    add_q8("nextn_hc_head_up", _read_tensor_f32_gpu(idx, deq, f"{p}.nextn.hc_head_up.weight", use_cuda))
    add_q8(
        "hc_attn_down_inject",
        _read_merged_2d_gpu(idx, deq, f"{p}.hc_attn_down_inject.weight", f"{p}.hc_attn_down.weight", f"{p}.hc_attn_inject.weight", use_cuda),
    )
    add_q8("hc_attn_up", _read_tensor_f32_gpu(idx, deq, f"{p}.hc_attn_up.weight", use_cuda))
    add_q8(
        "hc_ffn_down_inject",
        _read_merged_2d_gpu(idx, deq, f"{p}.hc_ffn_down_inject.weight", f"{p}.hc_ffn_down.weight", f"{p}.hc_ffn_inject.weight", use_cuda),
    )
    add_q8("hc_ffn_up", _read_tensor_f32_gpu(idx, deq, f"{p}.hc_ffn_up.weight", use_cuda))
    add_q8("shexp_gate", _read_tensor_f32_gpu(idx, deq, f"{p}.ffn_gate_shexp.weight", use_cuda))
    add_q8("shexp_up", _read_tensor_f32_gpu(idx, deq, f"{p}.ffn_up_shexp.weight", use_cuda))
    add_q8("shexp_down", _read_tensor_f32_gpu(idx, deq, f"{p}.ffn_down_shexp.weight", use_cuda))

    # 37..42: HQSP0001 p2 (4.125 bpw) QSA Q & O projections
    add_hqsp("attn_q", _read_tensor_f32_gpu(idx, deq, f"{p}.attn_q.weight", use_cuda), stages=2)
    add_hqsp("attn_o", _read_tensor_f32_gpu(idx, deq, f"{p}.attn_output.weight", use_cuda), stages=2)

    # 43..48: 256 routed experts of blk.40 packed as contiguous HQSP0001 p2 (exact same per-expert payload layout)
    w_gate, w_up, w_down = _read_exps_layer_gpu(idx, deq, mtp_layer, n_experts, exp_inter, hidden, use_cuda)
    g_sc, g_s0, g_s1, _ = q.quantize_hqsp0001(w_gate.reshape(n_experts * exp_inter, hidden), stages=2)
    u_sc, u_s0, u_s1, _ = q.quantize_hqsp0001(w_up.reshape(n_experts * exp_inter, hidden), stages=2)
    d_sc, d_s0, d_s1, _ = q.quantize_hqsp0001(w_down.reshape(n_experts * hidden, exp_inter), stages=2)
    del w_gate, w_up, w_down

    g_sc = g_sc.reshape(n_experts, exp_inter, hidden // 128)
    g_s0 = g_s0.reshape(n_experts, exp_inter, hidden // 4)
    g_s1 = g_s1.reshape(n_experts, exp_inter, hidden // 4)
    u_sc = u_sc.reshape(n_experts, exp_inter, hidden // 128)
    u_s0 = u_s0.reshape(n_experts, exp_inter, hidden // 4)
    u_s1 = u_s1.reshape(n_experts, exp_inter, hidden // 4)
    d_sc = d_sc.reshape(n_experts, hidden, exp_inter // 128)
    d_s0 = d_s0.reshape(n_experts, hidden, exp_inter // 4)
    d_s1 = d_s1.reshape(n_experts, hidden, exp_inter // 4)

    exp_s0_blob = bytearray()
    exp_s1_blob = bytearray()
    for e in range(n_experts):
        exp_s0_blob += (
            g_sc[e].tobytes() + g_s0[e].tobytes() +
            u_sc[e].tobytes() + u_s0[e].tobytes() +
            d_sc[e].tobytes() + d_s0[e].tobytes()
        )
        exp_s1_blob += g_s1[e].tobytes() + u_s1[e].tobytes() + d_s1[e].tobytes()

    add("mtp_exp_s0", bytes(exp_s0_blob))
    add("mtp_exp_s1", bytes(exp_s1_blob))

    hdr_bytes = struct.pack(
        MTP_HEADER_FMT,
        HQMTP4_MAGIC,
        1,
        mtp_layer,
        hidden,
        hc_count,
        hc_lowrank,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        idx_n_heads,
        idx_head_dim,
        idx_top_k,
        idx_kpool,
        n_experts,
        top_k,
        exp_inter,
        rms_eps,
        rope_theta,
        shared_inter,
        len(parts),
    )
    return _write_aligned_container(out_path, hdr_bytes, parts, crc32c_fn, sec_table_offset=128)


def pack_qwen4_gguf(
    gguf_path: Path,
    out_dir: Path,
    libggml_path: Optional[Path] = None,
    so_path: Optional[Path] = None,
    ple_gguf: Optional[Path] = None,
    ple_mode: str = "reference",
    stages: int = 2,
    threads: int = 16,
    use_cuda: bool = True,
    scale_mode: str = "mse",
) -> dict:
    """Pack a Qwen4-35B-A3B (qwen4exp) GGUF checkpoint into a 4096B-aligned HQQW4001 directory."""
    t0 = time.perf_counter()
    assert stages in (2, 3), f"stages must be 2 or 3, got {stages}"
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_SCALE_MODES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    crc32c_fn = load_crc32c_fn(so_path)

    print(f"[HQQW4001] Indexing GGUF shards from: {gguf_path}", flush=True)
    idx = MultiShardGgufIndex(gguf_path)
    if ple_gguf is not None and "per_layer_token_embd.weight" not in idx.tensors:
        ple_idx = MultiShardGgufIndex(ple_gguf)
        for k, v in ple_idx.tensors.items():
            if k not in idx.tensors:
                idx.tensors[k] = v
        for k, v in ple_idx.kv.items():
            if k not in idx.kv:
                idx.kv[k] = v
        idx.shards.extend(ple_idx.shards)

    kv = idx.kv
    arch = str(kv.get("general.architecture", "qwen4exp"))
    n_layers_all = _kv_int(kv, arch, "block_count")
    n_nextn = _kv_int(kv, arch, "nextn_predict_layers", 0)
    # In llama.cpp qwen4exp GGUFs, block_count includes nextn_predict_layers (e.g. 41 = 40 trunk + 1 MTP blk.40)
    if n_nextn > 0 and f"blk.{n_layers_all - n_nextn}.nextn.eh_proj.weight" in idx.tensors:
        n_layers = n_layers_all - n_nextn
    else:
        n_layers = n_layers_all
    hidden = _kv_int(kv, arch, "embedding_length")
    hc_count = _kv_int(kv, arch, "hyper_connection.count", 4)
    hc_lowrank = _kv_int(kv, arch, "hyper_connection.low_rank", 256)
    n_heads = _kv_int(kv, arch, "attention.head_count")
    n_kv_heads = _kv_int(kv, arch, "attention.head_count_kv")
    head_dim = _kv_int(kv, arch, "attention.key_length", 256)
    rope_dims = _kv_int(kv, arch, "rope.dimension_count", head_dim // 4)
    idx_n_heads = _kv_int(kv, arch, "attention.indexer.head_count", 4)
    idx_head_dim = _kv_int(kv, arch, "attention.indexer.key_length", 128)
    idx_top_k = _kv_int(kv, arch, "attention.indexer.top_k", 2048)
    comp_ratios = _kv_get(kv, arch, "attention.compress_ratios", None)
    idx_kpool = 4
    if isinstance(comp_ratios, list):
        for r in comp_ratios:
            if int(r) > 0:
                idx_kpool = int(r)
                break
    elif comp_ratios is not None and int(comp_ratios) > 0:
        idx_kpool = int(comp_ratios)

    ssm_conv_kernel = _kv_int(kv, arch, "ssm.conv_kernel", 4)
    ssm_head_dim = _kv_int(kv, arch, "ssm.state_size", 128)
    ssm_n_k_heads = _kv_int(kv, arch, "ssm.group_count", 16)
    ssm_n_v_heads = _kv_int(kv, arch, "ssm.time_step_rank", 32)
    full_attn_interval = _kv_int(kv, arch, "full_attention_interval", 4)

    n_experts = _kv_int(kv, arch, "expert_count", 256)
    top_k = _kv_int(kv, arch, "expert_used_count", 8)
    exp_inter = _kv_int(kv, arch, "expert_feed_forward_length", 512)
    shared_inter = _kv_int(kv, arch, "expert_shared_feed_forward_length", 512)
    rms_eps = _kv_float(kv, arch, "attention.layer_norm_rms_epsilon", 1e-6)
    rope_theta = _kv_float(kv, arch, "rope.freq_base", 10000000.0)
    expert_weights_scale = _kv_float(kv, arch, "expert_weights_scale", 0.0)

    emb_dims = idx.tensors["token_embd.weight"][1]
    vocab = int(emb_dims[1])
    assert int(emb_dims[0]) == hidden, f"token_embd dims {emb_dims} != hidden={hidden}"

    # Determine linear vs full attention layer indices
    linear_layers: List[int] = []
    full_layers: List[int] = []
    for il in range(n_layers):
        if f"blk.{il}.ssm_out.weight" in idx.tensors:
            linear_layers.append(il)
        else:
            full_layers.append(il)
    n_linear = len(linear_layers)
    n_full = len(full_layers)
    assert n_linear + n_full == n_layers

    # PLE metadata
    ple_layers = _kv_get(kv, arch, "ple.layers", None)
    ple_layer_id = -1
    if isinstance(ple_layers, list) and len(ple_layers) > 0:
        ple_layer_id = int(ple_layers[0])
    else:
        for il in range(n_layers):
            if f"blk.{il}.ple_key.weight" in idx.tensors:
                ple_layer_id = il
                break

    ple_ngram_size = 0
    ple_heads_per_ngram = 0
    ple_n_heads = 0
    ple_head_dim = 0
    ple_conv_kernel = 0
    ple_eos_token_id = 0
    ple_image_token_id = 0
    ple_mults = [0] * 8
    ple_offsets = [0] * 32
    ple_vocabs = [0] * 32
    ple_ttype = 0
    ple_row_bytes = 0
    ple_n_rows = 0
    ple_data_offset = 0
    ple_scale = 1.0
    ple_table_rel = ""

    deq = GgmlDequantizer(libggml_path, threads=threads)
    quant = GpuQuantizer(use_cuda=use_cuda, scale_mode=scale_mode)
    quant.self_verify()

    if ple_layer_id >= 0:
        ple_ngram_size = _kv_int(kv, arch, "ple.ngram_size", 3)
        ple_heads_per_ngram = _kv_int(kv, arch, "ple.heads_per_ngram", 8)
        ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram
        ple_head_dim = _kv_int(
            kv,
            arch,
            "embedding_length_per_layer_input",
            _kv_int(kv, arch, "embedding_length_per_layer", 128),
        )
        ple_conv_kernel = _kv_int(kv, arch, "ple.conv_kernel", 4)
        ple_eos_token_id = _kv_int(kv, arch, "ple.eos_token_id", int(kv.get("tokenizer.ggml.eos_token_id", 248044)))
        ple_image_token_id = _kv_int(kv, arch, "ple.image_token_id", 0)
        raw_mults = _kv_get(kv, arch, "ple.layer_multipliers", []) or []
        raw_offs = _kv_get(kv, arch, "ple.head_offsets", []) or []
        raw_vocs = _kv_get(kv, arch, "ple.head_vocab_sizes", []) or []
        for i, v in enumerate(raw_mults[:8]):
            ple_mults[i] = int(v)
        for i, v in enumerate(raw_offs[:32]):
            ple_offsets[i] = int(v)
        for i, v in enumerate(raw_vocs[:32]):
            ple_vocabs[i] = int(v)

        if "per_layer_token_embd.weight" in idx.tensors:
            ple_sp, ple_dims, ple_ttype, ple_abs_off = idx.tensors["per_layer_token_embd.weight"]
            assert int(ple_dims[0]) == ple_head_dim, f"PLE dims {ple_dims} vs head_dim={ple_head_dim}"
            ple_n_rows = int(ple_dims[1])
            ple_row_bytes = deq.row_nbytes(ple_head_dim, ple_ttype)
            if "per_layer_token_embd.scale" in idx.tensors:
                ple_scale = float(_read_tensor_np_f32(idx, deq, "per_layer_token_embd.scale").reshape(-1)[0])
            if ple_mode == "copy":
                ple_out = out_dir / "ple_table.bin"
                tot_bytes = ple_n_rows * ple_row_bytes
                fh = idx._fh(ple_sp)
                fh.seek(ple_abs_off)
                with ple_out.open("wb") as fp:
                    rem = tot_bytes
                    while rem > 0:
                        chunk = fh.read(min(rem, 64 * 1024 * 1024))
                        assert chunk
                        fp.write(chunk)
                        rem -= len(chunk)
                ple_table_rel = ple_out.name
                ple_data_offset = 0
            else:
                ple_table_rel = str(ple_sp.resolve())
                ple_data_offset = int(ple_abs_off)
        else:
            raise FileNotFoundError(
                "Model declares PLE layer but per_layer_token_embd.weight was not found in shards. "
                "Place shard 2 (*-00002-of-00002.gguf) alongside shard 1 or pass --ple-gguf."
            )

    has_mtp = 1 if f"blk.{n_layers}.nextn.eh_proj.weight" in idx.tensors else 0

    print(
        f"[HQQW4001] Model={kv.get('general.name')} arch={arch} | L={n_layers} (GDN={n_linear}, QSA={n_full}) "
        f"H={hidden} HC={hc_count}x{hc_lowrank} V={vocab} E={n_experts} topK={top_k} I={exp_inter} "
        f"PLE=blk.{ple_layer_id} ({ple_n_rows}x{ple_head_dim} t={ple_ttype}) MTP={has_mtp}",
        flush=True,
    )

    # Expert packet byte math (all 4096B aligned with 64B header + CRC32C)
    g_sc_bytes = exp_inter * (hidden // 128) * 2
    g_st_bytes = exp_inter * (hidden // 4)
    d_sc_bytes = hidden * (exp_inter // 128) * 2
    d_st_bytes = hidden * (exp_inter // 4)
    exp_s0_payload = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
    exp_s1_payload = 2 * g_st_bytes + d_st_bytes
    exp_s2_payload = exp_s1_payload if stages >= 3 else 0
    exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
    exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)
    exp_s2_pkt = align_up(64 + exp_s2_payload, ALIGN) if stages >= 3 else 0

    print(
        f"  Expert packets: s0={exp_s0_pkt/1e6:.3f} MB ({n_layers*n_experts*exp_s0_pkt/1e9:.2f} GB), "
        f"s1={exp_s1_pkt/1e6:.3f} MB ({n_layers*n_experts*exp_s1_pkt/1e9:.2f} GB)"
        + (f", s2={exp_s2_pkt/1e6:.3f} MB" if stages >= 3 else ""),
        flush=True,
    )

    # 1. Extract standalone tokenizer
    tok_path = out_dir / TOKENIZER_FILENAME
    GgufTokenizer.from_gguf(idx.meta_shard).save(tok_path)
    print(f"  [1/5] Extracted {tok_path.name}", flush=True)

    # 2. Export token_embd_f16.bin (4096B-aligned per row -> exact 1 sector/token for H=2048!)
    t_emb = time.perf_counter()
    emb_path = out_dir / "token_embd_f16.bin"
    emb_row_bytes = align_up(hidden * 2, ALIGN)
    emb_sp, _edims, emb_ttype, emb_off = idx.tensors["token_embd.weight"]
    emb_src_row = deq.row_nbytes(hidden, emb_ttype)
    fh_emb = idx._fh(emb_sp)
    fh_emb.seek(emb_off)
    chunk_rows = 8192
    pad_tail = emb_row_bytes - hidden * 2
    with emb_path.open("wb") as fe:
        for r0 in range(0, vocab, chunk_rows):
            nr = min(chunk_rows, vocab - r0)
            raw = fh_emb.read(nr * emb_src_row)
            if quant._use_cuda:
                arr_f16 = deq.dequant_2d_to_gpu(raw, nr, hidden, emb_ttype).to(quant._torch.float16).contiguous().cpu().numpy()
            else:
                if emb_ttype == 30:
                    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                    arr_f16 = u16.view(np.float32).reshape(nr, hidden).astype(np.float16)
                elif emb_ttype == 1:
                    arr_f16 = np.frombuffer(raw, dtype=np.float16).reshape(nr, hidden)
                elif emb_ttype == 0:
                    arr_f16 = np.frombuffer(raw, dtype=np.float32).reshape(nr, hidden).astype(np.float16)
                else:
                    blck_size, _ts, to_float, _ = deq._get_trait(emb_ttype)
                    src = np.frombuffer(raw, dtype=np.uint8)
                    tmp = np.empty(nr * hidden, dtype=np.float32)
                    to_float(src.ctypes.data, tmp.ctypes.data, nr * hidden)
                    arr_f16 = tmp.reshape(nr, hidden).astype(np.float16)
            if pad_tail == 0:
                fe.write(np.ascontiguousarray(arr_f16).tobytes())
            else:
                out_blk = np.zeros((nr, emb_row_bytes), dtype=np.uint8)
                out_blk[:, : hidden * 2] = np.ascontiguousarray(arr_f16).view(np.uint8).reshape(nr, hidden * 2)
                fe.write(out_blk.tobytes())
    print(f"  [2/5] Wrote {emb_path.name} ({emb_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_emb:.2f}s", flush=True)

    # 3. Export trunk_qwen4.bin
    t_tr = time.perf_counter()
    parts: List[Tuple[str, bytes]] = []

    def add(name: str, b: bytes) -> None:
        parts.append((name, b))

    # Layer maps
    add("linear_layer_map", np.array(linear_layers, dtype=np.int32).tobytes())
    add("full_layer_map", np.array(full_layers, dtype=np.int32).tobytes())

    # F32 norms & SSM scalars
    hc_attn_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.hc_attn_norm.weight") for l in range(n_layers)])
    hc_ffn_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.hc_ffn_norm.weight") for l in range(n_layers)])
    out_hc_norm = _read_tensor_np_f32(idx, deq, "output_hc_norm.weight")
    add("hc_attn_norms", np.ascontiguousarray(hc_attn_norms).tobytes())
    add("hc_ffn_norms", np.ascontiguousarray(hc_ffn_norms).tobytes())
    add("output_hc_norm", np.ascontiguousarray(out_hc_norm).tobytes())

    # DeltaNet F32/FP16 params (indexed by lin_idx 0..n_linear-1)
    ssm_conv1d = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ssm_conv1d.weight") for l in linear_layers])
    ssm_dt = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ssm_dt.bias") for l in linear_layers])
    ssm_a = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ssm_a") for l in linear_layers])
    ssm_norm = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ssm_norm.weight") for l in linear_layers])
    ssm_ba = np.stack([
        _read_merged_2d_gpu(idx, deq, f"blk.{l}.ssm_beta_alpha.weight", f"blk.{l}.ssm_beta.weight", f"blk.{l}.ssm_alpha.weight", use_cuda=False).astype(np.float16)
        for l in linear_layers
    ])
    add("ssm_conv1d", np.ascontiguousarray(ssm_conv1d).tobytes())
    add("ssm_dt", np.ascontiguousarray(ssm_dt).tobytes())
    add("ssm_a", np.ascontiguousarray(ssm_a).tobytes())
    add("ssm_norm", np.ascontiguousarray(ssm_norm).tobytes())
    add("ssm_beta_alpha", np.ascontiguousarray(ssm_ba).tobytes())

    # QSA F32 norms + FP16 K/V/Indexer (indexed by full_idx 0..n_full-1)
    q_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.attn_q_norm.weight") for l in full_layers])
    k_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.attn_k_norm.weight") for l in full_layers])
    idx_q_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.indexer.q_norm.weight") for l in full_layers])
    idx_k_norms = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.indexer.k_norm.weight") for l in full_layers])
    attn_k_w = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.attn_k.weight").astype(np.float16) for l in full_layers])
    attn_v_w = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.attn_v.weight").astype(np.float16) for l in full_layers])
    idx_q_w = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.indexer.q_proj.weight").astype(np.float16) for l in full_layers])
    idx_k_w = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.indexer.k_proj.weight").astype(np.float16) for l in full_layers])
    add("qsa_q_norms", np.ascontiguousarray(q_norms).tobytes())
    add("qsa_k_norms", np.ascontiguousarray(k_norms).tobytes())
    add("qsa_idx_q_norms", np.ascontiguousarray(idx_q_norms).tobytes())
    add("qsa_idx_k_norms", np.ascontiguousarray(idx_k_norms).tobytes())
    add("qsa_attn_k", np.ascontiguousarray(attn_k_w).tobytes())
    add("qsa_attn_v", np.ascontiguousarray(attn_v_w).tobytes())
    add("qsa_idx_q_proj", np.ascontiguousarray(idx_q_w).tobytes())
    add("qsa_idx_k_proj", np.ascontiguousarray(idx_k_w).tobytes())

    # Routers (FP16)
    routers = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ffn_gate_inp.weight").astype(np.float16) for l in range(n_layers)])
    shexp_gates = np.stack([_read_tensor_np_f32(idx, deq, f"blk.{l}.ffn_gate_inp_shexp.weight").astype(np.float16) for l in range(n_layers)])
    add("routers", np.ascontiguousarray(routers).tobytes())
    add("shexp_gate_inps", np.ascontiguousarray(shexp_gates).tobytes())

    # PLE block tensors (always emit sections, empty if no PLE)
    if ple_layer_id >= 0:
        pl = ple_layer_id
        add("ple_key", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_key.weight").astype(np.float16).tobytes())
        add("ple_value", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_value.weight").astype(np.float16).tobytes())
        add("ple_norm_key", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_norm_key.weight").tobytes())
        add("ple_norm_query", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_norm_query.weight").tobytes())
        add("ple_norm_conv", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_norm_conv.weight").tobytes())
        add("ple_conv1d", _read_tensor_np_f32(idx, deq, f"blk.{pl}.ple_conv1d.weight").tobytes())
    else:
        for nm in ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"):
            add(nm, b"")

    # Hyper-Connections Q8_128 (40 layers + output_hc)
    for role, merged, a_suf, b_suf in [
        ("hc_attn_di", "hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
        ("hc_ffn_di", "hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
    ]:
        sc_l, q8_l = [], []
        for l in range(n_layers):
            w = _read_merged_2d_gpu(idx, deq, f"blk.{l}.{merged}.weight", f"blk.{l}.{a_suf}.weight", f"blk.{l}.{b_suf}.weight", quant._use_cuda)
            sc, q8 = quant.quantize_q8_128(w)
            sc_l.append(sc); q8_l.append(q8)
        add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
        add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

    for role, suf in [("hc_attn_up", "hc_attn_up"), ("hc_ffn_up", "hc_ffn_up")]:
        sc_l, q8_l = [], []
        for l in range(n_layers):
            w = _read_tensor_f32_gpu(idx, deq, f"blk.{l}.{suf}.weight", quant._use_cuda)
            sc, q8 = quant.quantize_q8_128(w)
            sc_l.append(sc); q8_l.append(q8)
        add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
        add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

    for role, tname in [("output_hc_down", "output_hc_down.weight"), ("output_hc_up", "output_hc_up.weight")]:
        w = _read_tensor_f32_gpu(idx, deq, tname, quant._use_cuda)
        sc, q8 = quant.quantize_q8_128(w)
        add(f"{role}_sc", sc.tobytes())
        add(f"{role}_q8", q8.tobytes())

    # Shared experts Q8_128 (40 layers)
    for role, suf in [("shexp_gate", "ffn_gate_shexp"), ("shexp_up", "ffn_up_shexp"), ("shexp_down", "ffn_down_shexp")]:
        sc_l, q8_l = [], []
        for l in range(n_layers):
            w = _read_tensor_f32_gpu(idx, deq, f"blk.{l}.{suf}.weight", quant._use_cuda)
            sc, q8 = quant.quantize_q8_128(w)
            sc_l.append(sc); q8_l.append(q8)
        add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
        add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

    # HQSP0001 (g=128, RHT-128, s0+s1+s2) DeltaNet qkv_gate & ssm_out
    for role, layers_list, reader in [
        (
            "gdn_qkvz",
            linear_layers,
            lambda l: _read_merged_2d_gpu(idx, deq, f"blk.{l}.attn_qkv_gate.weight", f"blk.{l}.attn_qkv.weight", f"blk.{l}.attn_gate.weight", quant._use_cuda),
        ),
        ("gdn_out", linear_layers, lambda l: _read_tensor_f32_gpu(idx, deq, f"blk.{l}.ssm_out.weight", quant._use_cuda)),
        ("qsa_q", full_layers, lambda l: _read_tensor_f32_gpu(idx, deq, f"blk.{l}.attn_q.weight", quant._use_cuda)),
        ("qsa_o", full_layers, lambda l: _read_tensor_f32_gpu(idx, deq, f"blk.{l}.attn_output.weight", quant._use_cuda)),
    ]:
        sc_l, s0_l, s1_l, s2_l = [], [], [], []
        for l in layers_list:
            w = reader(l)
            sc, s0, s1, s2 = quant.quantize_hqsp0001(w, stages=3)
            sc_l.append(tile_scales_128(sc)); s0_l.append(s0); s1_l.append(s1); s2_l.append(s2)
        add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
        add(f"{role}_s0", np.ascontiguousarray(np.stack(s0_l)).tobytes())
        add(f"{role}_s1", np.ascontiguousarray(np.stack(s1_l)).tobytes())
        add(f"{role}_s2", np.ascontiguousarray(np.stack(s2_l)).tobytes())

    # lm_head (output.weight) in HQSP0001 s0+s1+s2 (chunked by 32768 rows to bound peak VRAM)
    lm_name = "output.weight" if "output.weight" in idx.tensors else "token_embd.weight"
    lm_sp, lm_dims, lm_ttype, lm_off = idx.tensors[lm_name]
    assert tuple(lm_dims) == (hidden, vocab), f"lm_head dims {lm_dims}"
    lm_src_row = deq.row_nbytes(hidden, lm_ttype)
    fh_lm = idx._fh(lm_sp)
    fh_lm.seek(lm_off)
    lm_sc_p, lm_s0_p, lm_s1_p, lm_s2_p = [], [], [], []
    lm_chunk = 32768
    for r0 in range(0, vocab, lm_chunk):
        nr = min(lm_chunk, vocab - r0)
        raw = fh_lm.read(nr * lm_src_row)
        if quant._use_cuda:
            w_sub = deq.dequant_2d_to_gpu(raw, nr, hidden, lm_ttype)
        else:
            blck_size, _ts, to_float, _ = deq._get_trait(lm_ttype)
            if lm_ttype == 0:
                w_sub = np.frombuffer(raw, dtype=np.float32).copy().reshape(nr, hidden)
            elif lm_ttype == 1:
                w_sub = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(nr, hidden)
            elif lm_ttype == 30:
                w_sub = ((np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).copy().reshape(nr, hidden)
            else:
                src = np.frombuffer(raw, dtype=np.uint8)
                tmp = np.empty(nr * hidden, dtype=np.float32)
                to_float(src.ctypes.data, tmp.ctypes.data, nr * hidden)
                w_sub = tmp.reshape(nr, hidden)
        # Pad final chunk if vocab not multiple of 128
        if nr % 128 != 0:
            pad_r = align_up(nr, 128) - nr
            if quant._use_cuda:
                w_sub = quant._torch.nn.functional.pad(w_sub, (0, 0, 0, pad_r))
            else:
                w_sub = np.pad(w_sub, ((0, pad_r), (0, 0)))
        sc, s0, s1, s2 = quant.quantize_hqsp0001(w_sub, stages=3)
        lm_sc_p.append(tile_scales_128(sc)); lm_s0_p.append(s0); lm_s1_p.append(s1); lm_s2_p.append(s2)
    add("lm_sc", np.concatenate(lm_sc_p, axis=0).tobytes())
    add("lm_s0", np.concatenate(lm_s0_p, axis=0).tobytes())
    add("lm_s1", np.concatenate(lm_s1_p, axis=0).tobytes())
    add("lm_s2", np.concatenate(lm_s2_p, axis=0).tobytes())

    trunk_path = out_dir / "trunk_qwen4.bin"
    hdr_bytes = struct.pack(
        TRUNK_HEADER_FMT,
        HQQW4_MAGIC,
        1,
        n_layers,
        n_linear,
        n_full,
        full_attn_interval,
        hidden,
        hc_count,
        hc_lowrank,
        vocab,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        idx_n_heads,
        idx_head_dim,
        idx_top_k,
        idx_kpool,
        ssm_n_k_heads,
        ssm_n_v_heads,
        ssm_head_dim,
        ssm_conv_kernel,
        n_experts,
        top_k,
        exp_inter,
        shared_inter,
        ple_layer_id,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_n_heads,
        ple_head_dim,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_image_token_id,
        ple_ttype,
        ple_row_bytes,
        ple_n_rows,
        ple_data_offset,
        ple_scale,
        rms_eps,
        rope_theta,
        expert_weights_scale,
        exp_s0_pkt,
        exp_s1_pkt,
        exp_s2_pkt,
        has_mtp,
        len(parts),
        *ple_mults,
        *ple_offsets,
        *ple_vocabs,
    )
    sec_meta = _write_aligned_container(trunk_path, hdr_bytes, parts, crc32c_fn, sec_table_offset=HEADER_SECTION_OFFSET)
    print(
        f"  [3/5] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB, {len(sec_meta)} CRC32C sections) in {time.perf_counter()-t_tr:.2f}s",
        flush=True,
    )

    # 4. Pack all (n_layers * n_experts) routed experts into experts_s0.bin, experts_s1.bin [, experts_s2.bin]
    t_ex = time.perf_counter()
    p_s0 = out_dir / "experts_s0.bin"
    p_s1 = out_dir / "experts_s1.bin"
    p_s2 = out_dir / "experts_s2.bin" if stages >= 3 else None

    buf_s0 = bytearray(exp_s0_pkt)
    buf_s1 = bytearray(exp_s1_pkt)
    buf_s2 = bytearray(exp_s2_pkt) if stages >= 3 else None

    fs2 = p_s2.open("wb") if p_s2 is not None else None
    try:
        with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1:
            for l in range(n_layers):
                t_l = time.perf_counter()
                w_gate, w_up, w_down = _read_exps_layer_gpu(idx, deq, l, n_experts, exp_inter, hidden, quant._use_cuda)
                g_sc, g_s0, g_s1, g_s2 = quant.quantize_hqsp0001(w_gate.reshape(n_experts * exp_inter, hidden), stages=stages)
                u_sc, u_s0, u_s1, u_s2 = quant.quantize_hqsp0001(w_up.reshape(n_experts * exp_inter, hidden), stages=stages)
                d_sc, d_s0, d_s1, d_s2 = quant.quantize_hqsp0001(w_down.reshape(n_experts * hidden, exp_inter), stages=stages)
                del w_gate, w_up, w_down

                g_sc = g_sc.reshape(n_experts, exp_inter, hidden // 128)
                g_s0 = g_s0.reshape(n_experts, exp_inter, hidden // 4)
                g_s1 = g_s1.reshape(n_experts, exp_inter, hidden // 4)
                u_sc = u_sc.reshape(n_experts, exp_inter, hidden // 128)
                u_s0 = u_s0.reshape(n_experts, exp_inter, hidden // 4)
                u_s1 = u_s1.reshape(n_experts, exp_inter, hidden // 4)
                d_sc = d_sc.reshape(n_experts, hidden, exp_inter // 128)
                d_s0 = d_s0.reshape(n_experts, hidden, exp_inter // 4)
                d_s1 = d_s1.reshape(n_experts, hidden, exp_inter // 4)
                if stages >= 3:
                    g_s2 = g_s2.reshape(n_experts, exp_inter, hidden // 4)
                    u_s2 = u_s2.reshape(n_experts, exp_inter, hidden // 4)
                    d_s2 = d_s2.reshape(n_experts, hidden, exp_inter // 4)

                for e in range(n_experts):
                    gid = l * n_experts + e
                    pay0 = (
                        g_sc[e].tobytes() + g_s0[e].tobytes() +
                        u_sc[e].tobytes() + u_s0[e].tobytes() +
                        d_sc[e].tobytes() + d_s0[e].tobytes()
                    )
                    assert len(pay0) == exp_s0_payload
                    c0 = crc32c_fn(pay0)
                    struct.pack_into("<4sIIIIII", buf_s0, 0, b"HQE0", gid, l, e, 0, len(pay0), c0)
                    buf_s0[64 : 64 + len(pay0)] = pay0
                    fs0.write(buf_s0)

                    pay1 = g_s1[e].tobytes() + u_s1[e].tobytes() + d_s1[e].tobytes()
                    assert len(pay1) == exp_s1_payload
                    c1 = crc32c_fn(pay1)
                    struct.pack_into("<4sIIIIII", buf_s1, 0, b"HQE1", gid, l, e, 1, len(pay1), c1)
                    buf_s1[64 : 64 + len(pay1)] = pay1
                    fs1.write(buf_s1)

                    if fs2 is not None and buf_s2 is not None:
                        pay2 = g_s2[e].tobytes() + u_s2[e].tobytes() + d_s2[e].tobytes()
                        assert len(pay2) == exp_s2_payload
                        c2 = crc32c_fn(pay2)
                        struct.pack_into("<4sIIIIII", buf_s2, 0, b"HQE2", gid, l, e, 2, len(pay2), c2)
                        buf_s2[64 : 64 + len(pay2)] = pay2
                        fs2.write(buf_s2)

                if (l + 1) % 8 == 0 or l == 0 or l == n_layers - 1:
                    print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-t_l:.2f}s)", flush=True)
    finally:
        if fs2 is not None:
            fs2.close()
    print(f"  [4/5] Wrote {n_layers*n_experts} experts ({stages} stages) in {time.perf_counter()-t_ex:.2f}s", flush=True)

    # 5. Optional blk.40 MTP head -> mtp_qwen4.bin
    mtp_sec_meta: List[dict] = []
    mtp_path = out_dir / "mtp_qwen4.bin"
    if has_mtp:
        t_mtp = time.perf_counter()
        mtp_sec_meta = _pack_mtp_block(
            mtp_path, idx, deq, quant, crc32c_fn, n_layers,
            hidden, hc_count, hc_lowrank,
            n_heads, n_kv_heads, head_dim, rope_dims,
            idx_n_heads, idx_head_dim, idx_top_k, idx_kpool,
            n_experts, top_k, exp_inter, shared_inter,
            rms_eps, rope_theta,
        )
        print(f"  [5/5] Wrote {mtp_path.name} ({mtp_path.stat().st_size/1e6:.1f} MB, {len(mtp_sec_meta)} sections) in {time.perf_counter()-t_mtp:.2f}s", flush=True)
    else:
        print("  [5/5] No blk.40 MTP tensors present; skipped mtp_qwen4.bin", flush=True)

    # Write deterministic RHT-128 sign vector (16384 bytes)
    signs_path = out_dir / "rht_signs.bin"
    signs_path.write_bytes(rht128_signs(16384, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

    files_map: Dict[str, int] = {
        "trunk_qwen4.bin": trunk_path.stat().st_size,
        "token_embd_f16.bin": emb_path.stat().st_size,
        "experts_s0.bin": p_s0.stat().st_size,
        "experts_s1.bin": p_s1.stat().st_size,
        "rht_signs.bin": signs_path.stat().st_size,
        TOKENIZER_FILENAME: tok_path.stat().st_size,
    }
    if p_s2 is not None:
        files_map["experts_s2.bin"] = p_s2.stat().st_size
    if has_mtp:
        files_map["mtp_qwen4.bin"] = mtp_path.stat().st_size
    if ple_mode == "copy" and ple_table_rel:
        files_map[ple_table_rel] = (out_dir / ple_table_rel).stat().st_size

    manifest = {
        "format": "HQQW4001",
        "source_gguf": str(gguf_path),
        "model_name": str(kv.get("general.name", "Qwen4-35B-A3B")),
        "architecture": arch,
        "parameter_count": int(kv.get("general.parameter_count", 0)),
        "n_layers": n_layers,
        "n_linear_layers": n_linear,
        "n_full_layers": n_full,
        "full_attn_interval": full_attn_interval,
        "linear_layers": linear_layers,
        "full_layers": full_layers,
        "hidden": hidden,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "vocab": vocab,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rope_dims": rope_dims,
        "idx_n_heads": idx_n_heads,
        "idx_head_dim": idx_head_dim,
        "idx_top_k": idx_top_k,
        "idx_kpool": idx_kpool,
        "ssm_n_k_heads": ssm_n_k_heads,
        "ssm_n_v_heads": ssm_n_v_heads,
        "ssm_head_dim": ssm_head_dim,
        "ssm_conv_kernel": ssm_conv_kernel,
        "n_experts": n_experts,
        "top_k": top_k,
        "exp_inter": exp_inter,
        "shared_inter": shared_inter,
        "rms_eps": rms_eps,
        "rope_theta": rope_theta,
        "expert_weights_scale": expert_weights_scale,
        "group_size": GROUP_SIZE,
        "scale_mode": scale_mode,
        "stages": stages,
        "exp_s0_pkt_bytes": exp_s0_pkt,
        "exp_s1_pkt_bytes": exp_s1_pkt,
        "exp_s2_pkt_bytes": exp_s2_pkt,
        "has_mtp": bool(has_mtp),
        "ple": {
            "layer_id": ple_layer_id,
            "ngram_size": ple_ngram_size,
            "heads_per_ngram": ple_heads_per_ngram,
            "n_heads": ple_n_heads,
            "head_dim": ple_head_dim,
            "conv_kernel": ple_conv_kernel,
            "eos_token_id": ple_eos_token_id,
            "image_token_id": ple_image_token_id,
            "ttype": ple_ttype,
            "row_bytes": ple_row_bytes,
            "n_rows": ple_n_rows,
            "data_offset": ple_data_offset,
            "scale": ple_scale,
            "table_path": ple_table_rel,
            "mode": ple_mode,
        },
        "sections": sec_meta,
        "mtp_sections": mtp_sec_meta,
        "files": files_map,
        "pack_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    deq.close()
    idx.close()
    print(f"[HQQW4001] PACK COMPLETE in {manifest['pack_wall_s']}s -> {out_dir}", flush=True)
    return manifest


def _st_regroup_v_1d(arr: np.ndarray, n_k: int, ratio: int) -> np.ndarray:
    """Regroup HF DeltaNet V-head 1D tensor from (n_k, ratio) -> (ratio, n_k)."""
    if ratio <= 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(n_k, ratio).T.reshape(n_k * ratio), dtype=np.float32)


def _st_regroup_v_rows(arr, n_k: int, ratio: int, head_dim: int):
    """Regroup rows of [n_k * ratio * head_dim, cols] from (n_k, ratio, head_dim, cols) -> (ratio, n_k, head_dim, cols)."""
    if ratio <= 1:
        return arr
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    assert rows == n_k * ratio * head_dim, f"Unexpected V-row dim {rows} != {n_k}*{ratio}*{head_dim}"
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(
            arr.reshape(n_k, ratio, head_dim, cols).transpose(1, 0, 2, 3).reshape(rows, cols)
        )
    return arr.view(n_k, ratio, head_dim, cols).permute(1, 0, 2, 3).contiguous().view(rows, cols)


def _st_regroup_v_cols(arr, n_k: int, ratio: int, head_dim: int):
    """Regroup cols of [rows, n_k * ratio * head_dim] from (rows, n_k, ratio, head_dim) -> (rows, ratio, n_k, head_dim)."""
    if ratio <= 1:
        return arr
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    assert cols == n_k * ratio * head_dim, f"Unexpected V-col dim {cols} != {n_k}*{ratio}*{head_dim}"
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(
            arr.reshape(rows, n_k, ratio, head_dim).transpose(0, 2, 1, 3).reshape(rows, cols)
        )
    return arr.view(rows, n_k, ratio, head_dim).permute(0, 2, 1, 3).contiguous().view(rows, cols)


def _st_cat(a, b, axis: int = 0):
    if isinstance(a, np.ndarray):
        return np.ascontiguousarray(np.concatenate([a, b], axis=axis))
    import torch  # type: ignore

    return torch.cat([a, b], dim=axis).contiguous()


def _ple_row_nbytes_builtin(head_dim: int, ttype: int) -> Optional[int]:
    if ttype == 0:
        return head_dim * 4
    if ttype in (1, 30):
        return head_dim * 2
    if ttype == 8:  # Q8_0: 34 bytes per 32 elements
        assert head_dim % 32 == 0
        return (head_dim // 32) * 34
    return None


def _pack_mtp_block_safetensors(
    out_path: Path,
    st: SafetensorsIndex,
    q: GpuQuantizer,
    crc32c_fn,
    mtp_layer: int,
    hidden: int,
    hc_count: int,
    hc_lowrank: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rope_dims: int,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_top_k: int,
    idx_kpool: int,
    n_experts: int,
    top_k: int,
    exp_inter: int,
    shared_inter: int,
    rms_eps: float,
    rope_theta: float,
) -> List[dict]:
    """Pack HF BF16 mtp.layers.0 QSA+MoE block directly into standalone mtp_qwen4.bin."""
    use_cuda = q._use_cuda
    parts: List[Tuple[str, bytes]] = []

    def add(name: str, data: bytes) -> None:
        parts.append((name, data))

    def add_q8(name: str, w_t) -> None:
        sc, qi8 = q.quantize_q8_128(w_t)
        add(f"{name}_sc", sc.tobytes())
        add(f"{name}_q8", qi8.tobytes())

    def add_hqsp(name: str, w_t, stages: int = 2) -> None:
        sc, s0, s1, s2 = q.quantize_hqsp0001(w_t, stages=stages)
        add(f"{name}_sc", tile_scales_128(sc).tobytes())
        add(f"{name}_s0", s0.tobytes())
        add(f"{name}_s1", s1.tobytes())
        if stages >= 3 and s2 is not None:
            add(f"{name}_s2", s2.tobytes())

    def norm_zc(name: str) -> np.ndarray:
        return np.ascontiguousarray(st.read_f32(name) + 1.0, dtype=np.float32)

    p = "mtp.layers.0"
    # 0..8: F32 zero-centered RMSNorms (+1.0)
    add("nextn_enorm", norm_zc("mtp.pre_fc_norm_embedding.weight").tobytes())
    add("nextn_hnorm", norm_zc("mtp.pre_fc_norm_hidden.weight").tobytes())
    add("nextn_hc_head_norm", norm_zc("mtp.hyper_connection_mixer.hc_norm.weight").tobytes())
    add("hc_attn_norm", norm_zc(f"{p}.attn_hyper_connection.hc_norm.weight").tobytes())
    add("hc_ffn_norm", norm_zc(f"{p}.mlp_hyper_connection.hc_norm.weight").tobytes())
    add("attn_q_norm", norm_zc(f"{p}.self_attn.q_norm.weight").tobytes())
    add("attn_k_norm", norm_zc(f"{p}.self_attn.k_norm.weight").tobytes())
    add("idx_q_norm", norm_zc(f"{p}.self_attn.indexer.q_layernorm.weight").tobytes())
    add("idx_k_norm", norm_zc(f"{p}.self_attn.indexer.k_layernorm.weight").tobytes())

    # 9..14: FP16 small projections (K, V, indexer Q/K split from index_qk_proj, routers)
    add("attn_k", st.read_f32(f"{p}.self_attn.k_proj.weight").astype(np.float16).tobytes())
    add("attn_v", st.read_f32(f"{p}.self_attn.v_proj.weight").astype(np.float16).tobytes())
    idx_q_rows = idx_n_heads * idx_head_dim
    idx_qk = st.read_f32(f"{p}.self_attn.indexer.index_qk_proj.weight").astype(np.float16)
    assert idx_qk.shape == (idx_q_rows + idx_head_dim, hidden), f"MTP index_qk_proj shape {idx_qk.shape}"
    add("idx_q_proj", np.ascontiguousarray(idx_qk[:idx_q_rows, :]).tobytes())
    add("idx_k_proj", np.ascontiguousarray(idx_qk[idx_q_rows:, :]).tobytes())
    add("router", st.read_f32(f"{p}.mlp.gate.weight").astype(np.float16).tobytes())
    add("shexp_gate_inp", st.read_f32(f"{p}.mlp.shared_expert_gate.weight").reshape(hidden).astype(np.float16).tobytes())

    # 15..34: Q8_128 HC + nextn + shared expert projections
    fc_emb = st.read_f32_gpu_or_np("mtp.fc_embedding.weight", use_cuda=use_cuda)
    fc_hid = st.read_f32_gpu_or_np("mtp.fc_hidden.weight", use_cuda=use_cuda)
    add_q8("nextn_eh_proj", _st_cat(fc_emb, fc_hid, axis=1))
    del fc_emb, fc_hid

    add_q8("nextn_hc_head_down", st.read_f32_gpu_or_np("mtp.hyper_connection_mixer.input_mix_weight_down.weight", use_cuda=use_cuda))
    add_q8("nextn_hc_head_up", st.read_f32_gpu_or_np("mtp.hyper_connection_mixer.input_mix_weight_up.weight", use_cuda=use_cuda))
    add_q8(
        "hc_attn_down_inject",
        _st_cat(
            st.read_f32_gpu_or_np(f"{p}.attn_hyper_connection.input_mix_weight_down.weight", use_cuda=use_cuda),
            st.read_f32_gpu_or_np(f"{p}.attn_hyper_connection.block_inject_weight.weight", use_cuda=use_cuda),
            axis=0,
        ),
    )
    add_q8("hc_attn_up", st.read_f32_gpu_or_np(f"{p}.attn_hyper_connection.input_mix_weight_up.weight", use_cuda=use_cuda))
    add_q8(
        "hc_ffn_down_inject",
        _st_cat(
            st.read_f32_gpu_or_np(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight", use_cuda=use_cuda),
            st.read_f32_gpu_or_np(f"{p}.mlp_hyper_connection.block_inject_weight.weight", use_cuda=use_cuda),
            axis=0,
        ),
    )
    add_q8("hc_ffn_up", st.read_f32_gpu_or_np(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight", use_cuda=use_cuda))
    add_q8("shexp_gate", st.read_f32_gpu_or_np(f"{p}.mlp.shared_expert.gate_proj.weight", use_cuda=use_cuda))
    add_q8("shexp_up", st.read_f32_gpu_or_np(f"{p}.mlp.shared_expert.up_proj.weight", use_cuda=use_cuda))
    add_q8("shexp_down", st.read_f32_gpu_or_np(f"{p}.mlp.shared_expert.down_proj.weight", use_cuda=use_cuda))

    # 35..40: HQSP0001 p2 (4.125 bpw) QSA Q & O projections
    add_hqsp("attn_q", st.read_f32_gpu_or_np(f"{p}.self_attn.q_proj.weight", use_cuda=use_cuda), stages=2)
    add_hqsp("attn_o", st.read_f32_gpu_or_np(f"{p}.self_attn.o_proj.weight", use_cuda=use_cuda), stages=2)

    # 41..42: 256 routed experts of mtp.layers.0 (chunked by 64 experts -> <1 GB peak VRAM!)
    gu_np = st.read_f32(f"{p}.mlp.experts.gate_up_proj")
    assert tuple(gu_np.shape) == (n_experts, 2 * exp_inter, hidden), f"MTP gate_up_proj shape {gu_np.shape}"
    down_np = st.read_f32(f"{p}.mlp.experts.down_proj")
    assert tuple(down_np.shape) == (n_experts, hidden, exp_inter), f"MTP down_proj shape {down_np.shape}"

    exp_s0_blob = bytearray()
    exp_s1_blob = bytearray()
    chunk_e = 32
    for e0 in range(0, n_experts, chunk_e):
        e1 = min(n_experts, e0 + chunk_e)
        ec = e1 - e0
        w_gate = np.ascontiguousarray(gu_np[e0:e1, :exp_inter, :])
        w_up = np.ascontiguousarray(gu_np[e0:e1, exp_inter:, :])
        w_down = np.ascontiguousarray(down_np[e0:e1])

        g_sc, g_s0, g_s1, _ = q.quantize_hqsp0001(w_gate.reshape(ec * exp_inter, hidden), stages=2)
        u_sc, u_s0, u_s1, _ = q.quantize_hqsp0001(w_up.reshape(ec * exp_inter, hidden), stages=2)
        d_sc, d_s0, d_s1, _ = q.quantize_hqsp0001(w_down.reshape(ec * hidden, exp_inter), stages=2)
        del w_gate, w_up, w_down

        g_sc = g_sc.reshape(ec, exp_inter, hidden // 128)
        g_s0 = g_s0.reshape(ec, exp_inter, hidden // 4)
        g_s1 = g_s1.reshape(ec, exp_inter, hidden // 4)
        u_sc = u_sc.reshape(ec, exp_inter, hidden // 128)
        u_s0 = u_s0.reshape(ec, exp_inter, hidden // 4)
        u_s1 = u_s1.reshape(ec, exp_inter, hidden // 4)
        d_sc = d_sc.reshape(ec, hidden, exp_inter // 128)
        d_s0 = d_s0.reshape(ec, hidden, exp_inter // 4)
        d_s1 = d_s1.reshape(ec, hidden, exp_inter // 4)

        for k in range(ec):
            exp_s0_blob += (
                g_sc[k].tobytes() + g_s0[k].tobytes() +
                u_sc[k].tobytes() + u_s0[k].tobytes() +
                d_sc[k].tobytes() + d_s0[k].tobytes()
            )
            exp_s1_blob += g_s1[k].tobytes() + u_s1[k].tobytes() + d_s1[k].tobytes()
    del gu_np, down_np

    add("mtp_exp_s0", bytes(exp_s0_blob))
    add("mtp_exp_s1", bytes(exp_s1_blob))

    hdr_bytes = struct.pack(
        MTP_HEADER_FMT,
        HQMTP4_MAGIC,
        1,
        mtp_layer,
        hidden,
        hc_count,
        hc_lowrank,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        idx_n_heads,
        idx_head_dim,
        idx_top_k,
        idx_kpool,
        n_experts,
        top_k,
        exp_inter,
        rms_eps,
        rope_theta,
        shared_inter,
        len(parts),
    )
    return _write_aligned_container(out_path, hdr_bytes, parts, crc32c_fn, sec_table_offset=128)


def pack_qwen4_safetensors(
    model_dir: Path,
    out_dir: Path,
    so_path: Optional[Path] = None,
    ple_gguf: Optional[Path] = None,
    ple_mode: str = "reference",
    stages: int = 2,
    use_cuda: bool = True,
    scale_mode: str = "mse",
) -> dict:
    """Direct single-pass BF16/FP16/F32 HF .safetensors -> 4096B-aligned HQQW4001 packer (zero double-quantization)."""
    t0 = time.perf_counter()
    assert stages in (2, 3), f"stages must be 2 or 3, got {stages}"
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_SCALE_MODES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    crc32c_fn = load_crc32c_fn(so_path)

    print(f"[HQQW4001-BF16] Indexing safetensors checkpoint: {model_dir}", flush=True)
    st = SafetensorsIndex(model_dir)
    try:
        cfg = st.config
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}

        if st.has("model.language_model.embed_tokens.weight"):
            lm_prefix = "model.language_model."
        elif st.has("model.embed_tokens.weight"):
            lm_prefix = "model."
        else:
            raise KeyError(
                f"Cannot find Qwen4 embed_tokens.weight in {st.model_dir} "
                "(expected model.language_model.embed_tokens.weight or model.embed_tokens.weight)"
            )

        n_layers = int(tc["num_hidden_layers"])
        hidden = int(tc["hidden_size"])
        hc_count = int(tc.get("hc_count", 4))
        hc_lowrank = int(tc.get("hc_lowrank", 256))
        n_heads = int(tc["num_attention_heads"])
        n_kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc.get("head_dim", hidden // n_heads))
        partial_rotary = float(
            tc.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 0.25))
        )
        rope_dims = int(round(head_dim * partial_rotary))
        idx_n_heads = int(tc.get("indexer_n_heads", 4))
        idx_head_dim = int(tc.get("indexer_head_dim", 128))
        idx_top_k = int(tc.get("indexer_budget", 2048))
        idx_kpool = int(tc.get("indexer_compress_ratio", 4))

        ssm_conv_kernel = int(tc.get("linear_conv_kernel_dim", 4))
        ssm_head_dim = int(tc.get("linear_key_head_dim", tc.get("linear_value_head_dim", 128)))
        ssm_n_k_heads = int(tc.get("linear_num_key_heads", 16))
        ssm_n_v_heads = int(tc.get("linear_num_value_heads", 32))
        assert ssm_n_v_heads % ssm_n_k_heads == 0, (ssm_n_k_heads, ssm_n_v_heads)
        ssm_v_ratio = ssm_n_v_heads // ssm_n_k_heads
        full_attn_interval = int(tc.get("full_attention_interval", 4))

        n_experts = int(tc.get("num_experts", 256))
        top_k = int(tc.get("num_experts_per_tok", 8))
        exp_inter = int(tc.get("moe_intermediate_size", 512))
        shared_inter = int(tc.get("shared_expert_intermediate_size", 512))
        rms_eps = float(tc.get("rms_norm_eps", 1e-6))
        rope_theta = float(tc.get("rope_theta", rope_params.get("rope_theta", 10000000.0)))
        expert_weights_scale = float(tc.get("expert_weights_scale", 0.0))

        emb_name = f"{lm_prefix}embed_tokens.weight"
        emb_shape = st.shape(emb_name)
        vocab = int(emb_shape[0])
        assert int(emb_shape[1]) == hidden, f"embed_tokens shape {emb_shape} != hidden={hidden}"

        linear_layers: List[int] = []
        full_layers: List[int] = []
        for il in range(n_layers):
            if st.has(f"{lm_prefix}layers.{il}.linear_attn.out_proj.weight"):
                linear_layers.append(il)
            else:
                full_layers.append(il)
        n_linear = len(linear_layers)
        n_full = len(full_layers)
        assert n_linear + n_full == n_layers

        ple_layer_id = -1
        for il in range(n_layers):
            if st.has(f"{lm_prefix}layers.{il}.ple.key_proj.weight"):
                ple_layer_id = il
                break

        ple_ngram_size = 0
        ple_heads_per_ngram = 0
        ple_n_heads = 0
        ple_head_dim = 0
        ple_conv_kernel = 0
        ple_eos_token_id = 0
        ple_image_token_id = 0
        ple_mults = [0] * 8
        ple_offsets = [0] * 32
        ple_vocabs = [0] * 32
        ple_ttype = 0
        ple_row_bytes = 0
        ple_n_rows = 0
        ple_data_offset = 0
        ple_scale = 1.0
        ple_table_rel = ""
        eff_ple_mode = ple_mode

        quant = GpuQuantizer(use_cuda=use_cuda, scale_mode=scale_mode)
        quant.self_verify()

        if ple_layer_id >= 0:
            ple_pref = f"{lm_prefix}layers.{ple_layer_id}.ple"
            ple_ngram_size = int(tc.get("ngram_size", 3))
            ple_heads_per_ngram = int(tc.get("heads_per_ngram", 8))
            ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram
            ple_embed_dim = int(tc.get("ple_embed_dim", 2048))
            ple_head_dim = ple_embed_dim // ple_n_heads if ple_n_heads > 0 else 128
            ple_conv_kernel = int(tc.get("ple_conv_kernel_size", 4))
            eos_val = tc.get("eos_token_id", 248044)
            ple_eos_token_id = int(eos_val[0] if isinstance(eos_val, list) else eos_val)
            ple_image_token_id = int(cfg.get("image_token_id", tc.get("image_token_id", 0)) or 0)

            mult_t = f"{ple_pref}.ple_embedding.layer_multipliers"
            offs_t = f"{ple_pref}.ple_embedding.ngram_heads_offsets"
            vocs_t = f"{ple_pref}.ple_embedding.ngram_heads_vocab_sizes"
            if st.has(mult_t):
                for i, v in enumerate(st.read_i64(mult_t).reshape(-1)[:8]):
                    ple_mults[i] = int(v)
            if st.has(offs_t):
                for i, v in enumerate(st.read_i64(offs_t).reshape(-1)[:32]):
                    ple_offsets[i] = int(v)
            if st.has(vocs_t):
                for i, v in enumerate(st.read_i64(vocs_t).reshape(-1)[:32]):
                    ple_vocabs[i] = int(v)

            if ple_gguf is not None:
                ple_idx = MultiShardGgufIndex(Path(ple_gguf))
                try:
                    if "per_layer_token_embd.weight" not in ple_idx.tensors:
                        raise FileNotFoundError(f"per_layer_token_embd.weight not found in --ple-gguf {ple_gguf}")
                    ple_sp, ple_dims, ple_ttype, ple_abs_off = ple_idx.tensors["per_layer_token_embd.weight"]
                    assert int(ple_dims[0]) == ple_head_dim, f"PLE dims {ple_dims} vs head_dim={ple_head_dim}"
                    ple_n_rows = int(ple_dims[1])
                    rb = _ple_row_nbytes_builtin(ple_head_dim, ple_ttype)
                    if rb is None:
                        raise RuntimeError(f"Unsupported PLE GGUF tensor type {ple_ttype} in {ple_gguf}")
                    ple_row_bytes = rb
                    if "per_layer_token_embd.scale" in ple_idx.tensors:
                        sc_sp, _sc_d, sc_tt, sc_off = ple_idx.tensors["per_layer_token_embd.scale"]
                        fh_sc = ple_idx._fh(sc_sp)
                        fh_sc.seek(sc_off)
                        if sc_tt == 0:
                            ple_scale = float(struct.unpack("<f", fh_sc.read(4))[0])
                        elif sc_tt == 1:
                            ple_scale = float(np.frombuffer(fh_sc.read(2), dtype=np.float16)[0])
                    if not any(ple_mults):
                        for i, v in enumerate((_kv_get(ple_idx.kv, "qwen4exp", "ple.layer_multipliers", []) or [])[:8]):
                            ple_mults[i] = int(v)
                    if not any(ple_vocabs):
                        for i, v in enumerate((_kv_get(ple_idx.kv, "qwen4exp", "ple.head_offsets", []) or [])[:32]):
                            ple_offsets[i] = int(v)
                        for i, v in enumerate((_kv_get(ple_idx.kv, "qwen4exp", "ple.head_vocab_sizes", []) or [])[:32]):
                            ple_vocabs[i] = int(v)
                    if ple_mode == "copy":
                        ple_out = out_dir / "ple_table.bin"
                        tot_bytes = ple_n_rows * ple_row_bytes
                        fh = ple_idx._fh(ple_sp)
                        fh.seek(ple_abs_off)
                        with ple_out.open("wb") as fp:
                            rem = tot_bytes
                            while rem > 0:
                                chunk = fh.read(min(rem, 64 * 1024 * 1024))
                                assert chunk
                                fp.write(chunk)
                                rem -= len(chunk)
                        ple_table_rel = ple_out.name
                        ple_data_offset = 0
                        eff_ple_mode = "copy"
                    else:
                        ple_table_rel = str(ple_sp.resolve())
                        ple_data_offset = int(ple_abs_off)
                        eff_ple_mode = "reference"
                finally:
                    ple_idx.close()
            else:
                # Concatenate HF BF16 PLE shards directly into ple_table.bin (ttype=30 BF16, zero libggml!)
                shard_prefix = f"{ple_pref}.ple_embedding.ngram_embedding.shard_"
                ple_shard_names: List[Tuple[int, str]] = []
                for tname in st.tensors:
                    if tname.startswith(shard_prefix) and tname.endswith(".weight"):
                        idx_s = tname[len(shard_prefix) : -len(".weight")]
                        if idx_s.isdigit():
                            ple_shard_names.append((int(idx_s), tname))
                ple_shard_names.sort(key=lambda x: x[0])
                if not ple_shard_names:
                    raise FileNotFoundError(
                        "Model declares PLE layer but neither --ple-gguf nor "
                        f"{shard_prefix}*.weight shards were found in {st.model_dir}."
                    )
                ple_out = out_dir / "ple_table.bin"
                first_dt = st.dtype(ple_shard_names[0][1])
                if first_dt == "BF16":
                    ple_ttype = 30
                    ple_row_bytes = ple_head_dim * 2
                elif first_dt == "F16":
                    ple_ttype = 1
                    ple_row_bytes = ple_head_dim * 2
                else:
                    raise ValueError(f"Unsupported PLE safetensors dtype {first_dt}; expected BF16 or F16")
                total_rows = 0
                total_written = 0
                with ple_out.open("wb") as fp:
                    for _, sname in ple_shard_names:
                        sp_p, s_shp, s_dt, s_off, s_nb = st.tensors[sname]
                        assert s_dt == first_dt and len(s_shp) == 2 and s_shp[1] == ple_head_dim, (sname, s_shp, s_dt)
                        fh_s = st._fh(sp_p)
                        fh_s.seek(s_off)
                        rem = s_nb
                        while rem > 0:
                            buf = fh_s.read(min(rem, 64 * 1024 * 1024))
                            assert buf
                            fp.write(buf)
                            rem -= len(buf)
                        total_rows += int(s_shp[0])
                        total_written += s_nb
                    tail_pad = align_up(total_written, ALIGN) - total_written
                    if tail_pad:
                        fp.write(b"\x00" * tail_pad)
                ple_n_rows = total_rows
                ple_table_rel = ple_out.name
                ple_data_offset = 0
                eff_ple_mode = "copy"

        has_mtp = 1 if (st.has("mtp.fc_embedding.weight") and st.has("mtp.layers.0.self_attn.q_proj.weight")) else 0
        model_name = str(cfg.get("_name_or_path") or st.model_dir.name)
        if "/" in model_name:
            model_name = model_name.rsplit("/", 1)[-1]
        if not model_name or model_name.startswith("."):
            model_name = "Qwen4-35B-A3B"

        print(
            f"[HQQW4001-BF16] Model={model_name} | L={n_layers} (GDN={n_linear}, QSA={n_full}) "
            f"H={hidden} HC={hc_count}x{hc_lowrank} V={vocab} E={n_experts} topK={top_k} I={exp_inter} "
            f"PLE=blk.{ple_layer_id} ({ple_n_rows}x{ple_head_dim} t={ple_ttype}) MTP={has_mtp}",
            flush=True,
        )

        g_sc_bytes = exp_inter * (hidden // 128) * 2
        g_st_bytes = exp_inter * (hidden // 4)
        d_sc_bytes = hidden * (exp_inter // 128) * 2
        d_st_bytes = hidden * (exp_inter // 4)
        exp_s0_payload = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
        exp_s1_payload = 2 * g_st_bytes + d_st_bytes
        exp_s2_payload = exp_s1_payload if stages >= 3 else 0
        exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
        exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)
        exp_s2_pkt = align_up(64 + exp_s2_payload, ALIGN) if stages >= 3 else 0

        # 1. Extract portable tokenizer from HF tokenizer.json / tokenizer-compat/tokenizer.json
        tok_path = out_dir / TOKENIZER_FILENAME
        GgufTokenizer.from_hf_dir(st.model_dir).save(tok_path)
        print(f"  [1/5] Extracted {tok_path.name} (HF tokenizer)", flush=True)

        # 2. Export token_embd_f16.bin (4096B-aligned per row)
        t_emb = time.perf_counter()
        emb_path = out_dir / "token_embd_f16.bin"
        emb_row_bytes = align_up(hidden * 2, ALIGN)
        pad_tail = emb_row_bytes - hidden * 2
        with emb_path.open("wb") as fe:
            for _r0, chunk_f32 in st.iter_rows_f32(emb_name, chunk_rows=8192):
                arr_f16 = chunk_f32.astype(np.float16)
                if pad_tail == 0:
                    fe.write(np.ascontiguousarray(arr_f16).tobytes())
                else:
                    nr = arr_f16.shape[0]
                    out_blk = np.zeros((nr, emb_row_bytes), dtype=np.uint8)
                    out_blk[:, : hidden * 2] = np.ascontiguousarray(arr_f16).view(np.uint8).reshape(nr, hidden * 2)
                    fe.write(out_blk.tobytes())
        print(f"  [2/5] Wrote {emb_path.name} ({emb_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_emb:.2f}s", flush=True)

        # 3. Export trunk_qwen4.bin
        t_tr = time.perf_counter()
        parts: List[Tuple[str, bytes]] = []

        def add(name: str, b: bytes) -> None:
            parts.append((name, b))

        def norm_zc(name: str) -> np.ndarray:
            return np.ascontiguousarray(st.read_f32(name) + 1.0, dtype=np.float32)

        add("linear_layer_map", np.array(linear_layers, dtype=np.int32).tobytes())
        add("full_layer_map", np.array(full_layers, dtype=np.int32).tobytes())

        hc_attn_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.attn_hyper_connection.hc_norm.weight") for l in range(n_layers)])
        hc_ffn_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.mlp_hyper_connection.hc_norm.weight") for l in range(n_layers)])
        out_hc_norm = norm_zc(f"{lm_prefix}hyper_connection_mixer.hc_norm.weight")
        add("hc_attn_norms", np.ascontiguousarray(hc_attn_norms).tobytes())
        add("hc_ffn_norms", np.ascontiguousarray(hc_ffn_norms).tobytes())
        add("output_hc_norm", np.ascontiguousarray(out_hc_norm).tobytes())

        # DeltaNet F32/FP16 params (with verified V-head regrouping!)
        qk_dim = ssm_n_k_heads * ssm_head_dim
        v_tot_dim = ssm_n_v_heads * ssm_head_dim
        conv_list = []
        dt_list = []
        a_list = []
        norm_list = []
        ba_list = []
        for l in linear_layers:
            lp = f"{lm_prefix}layers.{l}.linear_attn"
            conv = st.read_f32(f"{lp}.conv1d.weight").reshape(2 * qk_dim + v_tot_dim, ssm_conv_kernel)
            conv_v = _st_regroup_v_rows(conv[2 * qk_dim :, :], ssm_n_k_heads, ssm_v_ratio, ssm_head_dim)
            conv_list.append(np.ascontiguousarray(np.concatenate([conv[: 2 * qk_dim, :], conv_v], axis=0), dtype=np.float32))

            dt_list.append(_st_regroup_v_1d(st.read_f32(f"{lp}.dt_bias"), ssm_n_k_heads, ssm_v_ratio))
            a_log = _st_regroup_v_1d(st.read_f32(f"{lp}.A_log"), ssm_n_k_heads, ssm_v_ratio)
            a_list.append(np.ascontiguousarray(-np.exp(a_log), dtype=np.float32))
            # linear_attn.norm.weight is STANDARD RMSNorm (NO +1.0!)
            norm_list.append(np.ascontiguousarray(st.read_f32(f"{lp}.norm.weight"), dtype=np.float32))

            in_b = _st_regroup_v_rows(st.read_f32(f"{lp}.in_proj_b.weight"), ssm_n_k_heads, ssm_v_ratio, 1)
            in_a = _st_regroup_v_rows(st.read_f32(f"{lp}.in_proj_a.weight"), ssm_n_k_heads, ssm_v_ratio, 1)
            ba_list.append(np.ascontiguousarray(np.concatenate([in_b, in_a], axis=0).astype(np.float16)))

        add("ssm_conv1d", np.ascontiguousarray(np.stack(conv_list)).tobytes())
        add("ssm_dt", np.ascontiguousarray(np.stack(dt_list)).tobytes())
        add("ssm_a", np.ascontiguousarray(np.stack(a_list)).tobytes())
        add("ssm_norm", np.ascontiguousarray(np.stack(norm_list)).tobytes())
        add("ssm_beta_alpha", np.ascontiguousarray(np.stack(ba_list)).tobytes())

        # QSA F32 zero-centered norms (+1.0) + FP16 K/V/Indexer (split index_qk_proj)
        idx_q_rows = idx_n_heads * idx_head_dim
        q_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.self_attn.q_norm.weight") for l in full_layers])
        k_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.self_attn.k_norm.weight") for l in full_layers])
        idx_q_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.self_attn.indexer.q_layernorm.weight") for l in full_layers])
        idx_k_norms = np.stack([norm_zc(f"{lm_prefix}layers.{l}.self_attn.indexer.k_layernorm.weight") for l in full_layers])
        attn_k_w = np.stack([st.read_f32(f"{lm_prefix}layers.{l}.self_attn.k_proj.weight").astype(np.float16) for l in full_layers])
        attn_v_w = np.stack([st.read_f32(f"{lm_prefix}layers.{l}.self_attn.v_proj.weight").astype(np.float16) for l in full_layers])
        idx_q_l, idx_k_l = [], []
        for l in full_layers:
            qk = st.read_f32(f"{lm_prefix}layers.{l}.self_attn.indexer.index_qk_proj.weight").astype(np.float16)
            assert qk.shape == (idx_q_rows + idx_head_dim, hidden), f"Layer {l} index_qk_proj shape {qk.shape}"
            idx_q_l.append(np.ascontiguousarray(qk[:idx_q_rows, :]))
            idx_k_l.append(np.ascontiguousarray(qk[idx_q_rows:, :]))
        add("qsa_q_norms", np.ascontiguousarray(q_norms).tobytes())
        add("qsa_k_norms", np.ascontiguousarray(k_norms).tobytes())
        add("qsa_idx_q_norms", np.ascontiguousarray(idx_q_norms).tobytes())
        add("qsa_idx_k_norms", np.ascontiguousarray(idx_k_norms).tobytes())
        add("qsa_attn_k", np.ascontiguousarray(attn_k_w).tobytes())
        add("qsa_attn_v", np.ascontiguousarray(attn_v_w).tobytes())
        add("qsa_idx_q_proj", np.ascontiguousarray(np.stack(idx_q_l)).tobytes())
        add("qsa_idx_k_proj", np.ascontiguousarray(np.stack(idx_k_l)).tobytes())

        # Routers (FP16)
        routers = np.stack([st.read_f32(f"{lm_prefix}layers.{l}.mlp.gate.weight").astype(np.float16) for l in range(n_layers)])
        shexp_gates = np.stack([
            st.read_f32(f"{lm_prefix}layers.{l}.mlp.shared_expert_gate.weight").reshape(hidden).astype(np.float16)
            for l in range(n_layers)
        ])
        add("routers", np.ascontiguousarray(routers).tobytes())
        add("shexp_gate_inps", np.ascontiguousarray(shexp_gates).tobytes())

        # PLE block tensors
        if ple_layer_id >= 0:
            pp = f"{lm_prefix}layers.{ple_layer_id}.ple"
            add("ple_key", st.read_f32(f"{pp}.key_proj.weight").astype(np.float16).tobytes())
            add("ple_value", st.read_f32(f"{pp}.value_proj.weight").astype(np.float16).tobytes())
            add("ple_norm_key", norm_zc(f"{pp}.norm_key.weight").tobytes())
            add("ple_norm_query", norm_zc(f"{pp}.norm_query.weight").tobytes())
            add("ple_norm_conv", norm_zc(f"{pp}.norm_conv.weight").tobytes())
            ple_c1d = st.read_f32(f"{pp}.conv1d.weight")
            if ple_c1d.ndim == 3 and ple_c1d.shape[1] == 1:
                ple_c1d = ple_c1d.reshape(ple_c1d.shape[0], ple_c1d.shape[2])
            add("ple_conv1d", np.ascontiguousarray(ple_c1d, dtype=np.float32).tobytes())
        else:
            for nm in ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"):
                add(nm, b"")

        # Hyper-Connections Q8_128
        for role, hc_mod in [("hc_attn_di", "attn_hyper_connection"), ("hc_ffn_di", "mlp_hyper_connection")]:
            sc_l, q8_l = [], []
            for l in range(n_layers):
                w_d = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.{hc_mod}.input_mix_weight_down.weight", use_cuda=quant._use_cuda)
                w_i = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.{hc_mod}.block_inject_weight.weight", use_cuda=quant._use_cuda)
                sc, q8 = quant.quantize_q8_128(_st_cat(w_d, w_i, axis=0))
                del w_d, w_i
                sc_l.append(sc); q8_l.append(q8)
            add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
            add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

        for role, hc_mod in [("hc_attn_up", "attn_hyper_connection"), ("hc_ffn_up", "mlp_hyper_connection")]:
            sc_l, q8_l = [], []
            for l in range(n_layers):
                w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.{hc_mod}.input_mix_weight_up.weight", use_cuda=quant._use_cuda)
                sc, q8 = quant.quantize_q8_128(w)
                del w
                sc_l.append(sc); q8_l.append(q8)
            add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
            add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

        for role, suf in [("output_hc_down", "input_mix_weight_down.weight"), ("output_hc_up", "input_mix_weight_up.weight")]:
            w = st.read_f32_gpu_or_np(f"{lm_prefix}hyper_connection_mixer.{suf}", use_cuda=quant._use_cuda)
            sc, q8 = quant.quantize_q8_128(w)
            del w
            add(f"{role}_sc", sc.tobytes())
            add(f"{role}_q8", q8.tobytes())

        # Shared experts Q8_128
        for role, suf in [("shexp_gate", "gate_proj"), ("shexp_up", "up_proj"), ("shexp_down", "down_proj")]:
            sc_l, q8_l = [], []
            for l in range(n_layers):
                w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.mlp.shared_expert.{suf}.weight", use_cuda=quant._use_cuda)
                sc, q8 = quant.quantize_q8_128(w)
                del w
                sc_l.append(sc); q8_l.append(q8)
            add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
            add(f"{role}_q8", np.ascontiguousarray(np.stack(q8_l)).tobytes())

        # HQSP0001 (g=128, RHT-128, s0+s1+s2) DeltaNet qkvz/out & QSA q/o
        def _read_gdn_qkvz(l: int):
            lp = f"{lm_prefix}layers.{l}.linear_attn"
            qkv = st.read_f32_gpu_or_np(f"{lp}.in_proj_qkv.weight", use_cuda=quant._use_cuda)
            z = st.read_f32_gpu_or_np(f"{lp}.in_proj_z.weight", use_cuda=quant._use_cuda)
            v_reg = _st_regroup_v_rows(qkv[2 * qk_dim :, :], ssm_n_k_heads, ssm_v_ratio, ssm_head_dim)
            qkv_reg = _st_cat(qkv[: 2 * qk_dim, :], v_reg, axis=0)
            z_reg = _st_regroup_v_rows(z, ssm_n_k_heads, ssm_v_ratio, ssm_head_dim)
            return _st_cat(qkv_reg, z_reg, axis=0)

        def _read_gdn_out(l: int):
            w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.linear_attn.out_proj.weight", use_cuda=quant._use_cuda)
            return _st_regroup_v_cols(w, ssm_n_k_heads, ssm_v_ratio, ssm_head_dim)

        for role, layers_list, reader in [
            ("gdn_qkvz", linear_layers, _read_gdn_qkvz),
            ("gdn_out", linear_layers, _read_gdn_out),
            ("qsa_q", full_layers, lambda l: st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.self_attn.q_proj.weight", use_cuda=quant._use_cuda)),
            ("qsa_o", full_layers, lambda l: st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.self_attn.o_proj.weight", use_cuda=quant._use_cuda)),
        ]:
            sc_l, s0_l, s1_l, s2_l = [], [], [], []
            for l in layers_list:
                w = reader(l)
                sc, s0, s1, s2 = quant.quantize_hqsp0001(w, stages=3)
                del w
                sc_l.append(tile_scales_128(sc)); s0_l.append(s0); s1_l.append(s1); s2_l.append(s2)
            add(f"{role}_sc", np.ascontiguousarray(np.stack(sc_l)).tobytes())
            add(f"{role}_s0", np.ascontiguousarray(np.stack(s0_l)).tobytes())
            add(f"{role}_s1", np.ascontiguousarray(np.stack(s1_l)).tobytes())
            add(f"{role}_s2", np.ascontiguousarray(np.stack(s2_l)).tobytes())

        # lm_head in HQSP0001 s0+s1+s2 (chunked by 8192 rows -> <800 MB peak VRAM even with MSE clipping)
        lm_name = "lm_head.weight" if st.has("lm_head.weight") else emb_name
        assert st.shape(lm_name) == (vocab, hidden), f"lm_head shape {st.shape(lm_name)}"
        lm_sc_p, lm_s0_p, lm_s1_p, lm_s2_p = [], [], [], []
        for _r0, w_sub in st.iter_rows_f32(lm_name, chunk_rows=8192):
            nr = w_sub.shape[0]
            if nr % 128 != 0:
                pad_r = align_up(nr, 128) - nr
                w_sub = np.pad(w_sub, ((0, pad_r), (0, 0)))
            sc, s0, s1, s2 = quant.quantize_hqsp0001(w_sub, stages=3)
            lm_sc_p.append(tile_scales_128(sc)); lm_s0_p.append(s0); lm_s1_p.append(s1); lm_s2_p.append(s2)
        add("lm_sc", np.concatenate(lm_sc_p, axis=0).tobytes())
        add("lm_s0", np.concatenate(lm_s0_p, axis=0).tobytes())
        add("lm_s1", np.concatenate(lm_s1_p, axis=0).tobytes())
        add("lm_s2", np.concatenate(lm_s2_p, axis=0).tobytes())

        trunk_path = out_dir / "trunk_qwen4.bin"
        hdr_bytes = struct.pack(
            TRUNK_HEADER_FMT,
            HQQW4_MAGIC,
            1,
            n_layers,
            n_linear,
            n_full,
            full_attn_interval,
            hidden,
            hc_count,
            hc_lowrank,
            vocab,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dims,
            idx_n_heads,
            idx_head_dim,
            idx_top_k,
            idx_kpool,
            ssm_n_k_heads,
            ssm_n_v_heads,
            ssm_head_dim,
            ssm_conv_kernel,
            n_experts,
            top_k,
            exp_inter,
            shared_inter,
            ple_layer_id,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_ttype,
            ple_row_bytes,
            ple_n_rows,
            ple_data_offset,
            ple_scale,
            rms_eps,
            rope_theta,
            expert_weights_scale,
            exp_s0_pkt,
            exp_s1_pkt,
            exp_s2_pkt,
            has_mtp,
            len(parts),
            *ple_mults,
            *ple_offsets,
            *ple_vocabs,
        )
        sec_meta = _write_aligned_container(trunk_path, hdr_bytes, parts, crc32c_fn, sec_table_offset=HEADER_SECTION_OFFSET)
        print(
            f"  [3/5] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB, {len(sec_meta)} CRC32C sections) in {time.perf_counter()-t_tr:.2f}s",
            flush=True,
        )

        # 4. Pack all routed experts into experts_s0.bin, experts_s1.bin [, experts_s2.bin]
        t_ex = time.perf_counter()
        p_s0 = out_dir / "experts_s0.bin"
        p_s1 = out_dir / "experts_s1.bin"
        p_s2 = out_dir / "experts_s2.bin" if stages >= 3 else None

        buf_s0 = bytearray(exp_s0_pkt)
        buf_s1 = bytearray(exp_s1_pkt)
        buf_s2 = bytearray(exp_s2_pkt) if stages >= 3 else None

        fs2 = p_s2.open("wb") if p_s2 is not None else None
        chunk_e = 32
        try:
            with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1:
                for l in range(n_layers):
                    t_l = time.perf_counter()
                    ep = f"{lm_prefix}layers.{l}.mlp.experts"
                    gu_np = st.read_f32(f"{ep}.gate_up_proj")
                    assert tuple(gu_np.shape) == (n_experts, 2 * exp_inter, hidden), f"L{l} gate_up_proj shape {gu_np.shape}"
                    down_np = st.read_f32(f"{ep}.down_proj")
                    assert tuple(down_np.shape) == (n_experts, hidden, exp_inter), f"L{l} down_proj shape {down_np.shape}"

                    for e0 in range(0, n_experts, chunk_e):
                        e1 = min(n_experts, e0 + chunk_e)
                        ec = e1 - e0
                        w_gate = np.ascontiguousarray(gu_np[e0:e1, :exp_inter, :])
                        w_up = np.ascontiguousarray(gu_np[e0:e1, exp_inter:, :])
                        w_down = np.ascontiguousarray(down_np[e0:e1])

                        g_sc, g_s0, g_s1, g_s2 = quant.quantize_hqsp0001(w_gate.reshape(ec * exp_inter, hidden), stages=stages)
                        u_sc, u_s0, u_s1, u_s2 = quant.quantize_hqsp0001(w_up.reshape(ec * exp_inter, hidden), stages=stages)
                        d_sc, d_s0, d_s1, d_s2 = quant.quantize_hqsp0001(w_down.reshape(ec * hidden, exp_inter), stages=stages)
                        del w_gate, w_up, w_down

                        g_sc = g_sc.reshape(ec, exp_inter, hidden // 128)
                        g_s0 = g_s0.reshape(ec, exp_inter, hidden // 4)
                        g_s1 = g_s1.reshape(ec, exp_inter, hidden // 4)
                        u_sc = u_sc.reshape(ec, exp_inter, hidden // 128)
                        u_s0 = u_s0.reshape(ec, exp_inter, hidden // 4)
                        u_s1 = u_s1.reshape(ec, exp_inter, hidden // 4)
                        d_sc = d_sc.reshape(ec, hidden, exp_inter // 128)
                        d_s0 = d_s0.reshape(ec, hidden, exp_inter // 4)
                        d_s1 = d_s1.reshape(ec, hidden, exp_inter // 4)
                        if stages >= 3:
                            g_s2 = g_s2.reshape(ec, exp_inter, hidden // 4)
                            u_s2 = u_s2.reshape(ec, exp_inter, hidden // 4)
                            d_s2 = d_s2.reshape(ec, hidden, exp_inter // 4)

                        for k in range(ec):
                            e = e0 + k
                            gid = l * n_experts + e
                            pay0 = (
                                g_sc[k].tobytes() + g_s0[k].tobytes() +
                                u_sc[k].tobytes() + u_s0[k].tobytes() +
                                d_sc[k].tobytes() + d_s0[k].tobytes()
                            )
                            assert len(pay0) == exp_s0_payload
                            c0 = crc32c_fn(pay0)
                            struct.pack_into("<4sIIIIII", buf_s0, 0, b"HQE0", gid, l, e, 0, len(pay0), c0)
                            buf_s0[64 : 64 + len(pay0)] = pay0
                            fs0.write(buf_s0)

                            pay1 = g_s1[k].tobytes() + u_s1[k].tobytes() + d_s1[k].tobytes()
                            assert len(pay1) == exp_s1_payload
                            c1 = crc32c_fn(pay1)
                            struct.pack_into("<4sIIIIII", buf_s1, 0, b"HQE1", gid, l, e, 1, len(pay1), c1)
                            buf_s1[64 : 64 + len(pay1)] = pay1
                            fs1.write(buf_s1)

                            if fs2 is not None and buf_s2 is not None:
                                pay2 = g_s2[k].tobytes() + u_s2[k].tobytes() + d_s2[k].tobytes()
                                assert len(pay2) == exp_s2_payload
                                c2 = crc32c_fn(pay2)
                                struct.pack_into("<4sIIIIII", buf_s2, 0, b"HQE2", gid, l, e, 2, len(pay2), c2)
                                buf_s2[64 : 64 + len(pay2)] = pay2
                                fs2.write(buf_s2)
                    del gu_np, down_np
                    if quant._use_cuda and quant._torch is not None:
                        quant._torch.cuda.empty_cache()

                    if (l + 1) % 8 == 0 or l == 0 or l == n_layers - 1:
                        print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-t_l:.2f}s)", flush=True)
        finally:
            if fs2 is not None:
                fs2.close()
        print(f"  [4/5] Wrote {n_layers*n_experts} experts ({stages} stages) in {time.perf_counter()-t_ex:.2f}s", flush=True)

        # 5. Optional native MTP head -> mtp_qwen4.bin
        mtp_sec_meta: List[dict] = []
        mtp_path = out_dir / "mtp_qwen4.bin"
        if has_mtp:
            t_mtp = time.perf_counter()
            mtp_sec_meta = _pack_mtp_block_safetensors(
                mtp_path, st, quant, crc32c_fn, n_layers,
                hidden, hc_count, hc_lowrank,
                n_heads, n_kv_heads, head_dim, rope_dims,
                idx_n_heads, idx_head_dim, idx_top_k, idx_kpool,
                n_experts, top_k, exp_inter, shared_inter,
                rms_eps, rope_theta,
            )
            print(f"  [5/5] Wrote {mtp_path.name} ({mtp_path.stat().st_size/1e6:.1f} MB, {len(mtp_sec_meta)} sections) in {time.perf_counter()-t_mtp:.2f}s", flush=True)
        else:
            print("  [5/5] No mtp.layers.0 tensors present; skipped mtp_qwen4.bin", flush=True)

        signs_path = out_dir / "rht_signs.bin"
        signs_path.write_bytes(rht128_signs(16384, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

        files_map: Dict[str, int] = {
            "trunk_qwen4.bin": trunk_path.stat().st_size,
            "token_embd_f16.bin": emb_path.stat().st_size,
            "experts_s0.bin": p_s0.stat().st_size,
            "experts_s1.bin": p_s1.stat().st_size,
            "rht_signs.bin": signs_path.stat().st_size,
            TOKENIZER_FILENAME: tok_path.stat().st_size,
        }
        if p_s2 is not None:
            files_map["experts_s2.bin"] = p_s2.stat().st_size
        if has_mtp:
            files_map["mtp_qwen4.bin"] = mtp_path.stat().st_size
        if eff_ple_mode == "copy" and ple_table_rel:
            files_map[ple_table_rel] = (out_dir / ple_table_rel).stat().st_size

        manifest = {
            "format": "HQQW4001",
            "source_gguf": None,
            "source_safetensors": str(st.model_dir),
            "source_precision": "bf16_safetensors",
            "model_name": model_name,
            "architecture": "qwen4exp",
            "parameter_count": 0,
            "n_layers": n_layers,
            "n_linear_layers": n_linear,
            "n_full_layers": n_full,
            "full_attn_interval": full_attn_interval,
            "linear_layers": linear_layers,
            "full_layers": full_layers,
            "hidden": hidden,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "vocab": vocab,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rope_dims": rope_dims,
            "idx_n_heads": idx_n_heads,
            "idx_head_dim": idx_head_dim,
            "idx_top_k": idx_top_k,
            "idx_kpool": idx_kpool,
            "ssm_n_k_heads": ssm_n_k_heads,
            "ssm_n_v_heads": ssm_n_v_heads,
            "ssm_head_dim": ssm_head_dim,
            "ssm_conv_kernel": ssm_conv_kernel,
            "n_experts": n_experts,
            "top_k": top_k,
            "exp_inter": exp_inter,
            "shared_inter": shared_inter,
            "rms_eps": rms_eps,
            "rope_theta": rope_theta,
            "expert_weights_scale": expert_weights_scale,
            "group_size": GROUP_SIZE,
            "scale_mode": scale_mode,
            "stages": stages,
            "exp_s0_pkt_bytes": exp_s0_pkt,
            "exp_s1_pkt_bytes": exp_s1_pkt,
            "exp_s2_pkt_bytes": exp_s2_pkt,
            "has_mtp": bool(has_mtp),
            "ple": {
                "layer_id": ple_layer_id,
                "ngram_size": ple_ngram_size,
                "heads_per_ngram": ple_heads_per_ngram,
                "n_heads": ple_n_heads,
                "head_dim": ple_head_dim,
                "conv_kernel": ple_conv_kernel,
                "eos_token_id": ple_eos_token_id,
                "image_token_id": ple_image_token_id,
                "ttype": ple_ttype,
                "row_bytes": ple_row_bytes,
                "n_rows": ple_n_rows,
                "data_offset": ple_data_offset,
                "scale": ple_scale,
                "table_path": ple_table_rel,
                "mode": eff_ple_mode,
            },
            "sections": sec_meta,
            "mtp_sections": mtp_sec_meta,
            "files": files_map,
            "pack_wall_s": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[HQQW4001-BF16] PACK COMPLETE in {manifest['pack_wall_s']}s -> {out_dir}", flush=True)
        return manifest
    finally:
        st.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack Qwen4-35B-A3B (GGUF or BF16 .safetensors) into 4096B-aligned HQQW4001"
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--gguf", type=Path, default=None, help="Path to shard 1 GGUF or directory")
    src_grp.add_argument("--safetensors", type=Path, default=None, help="Path to HF BF16 safetensors model directory")
    ap.add_argument("--ple-gguf", type=Path, default=None, help="Optional explicit path to PLE ngram GGUF shard")
    ap.add_argument("--ple-mode", choices=("reference", "copy"), default="reference", help="Zero-copy reference vs copy PLE table")
    ap.add_argument("--libggml", type=Path, default=None, help="Path to libggml-base.so for quantized GGUF dequant")
    ap.add_argument("--so-path", type=Path, default=None, help="Path to libharpq_crc32c.so (falls back to pure Python)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for HQQW4001 pack")
    ap.add_argument("--stages", type=int, choices=(2, 3), default=2, help="Number of routed expert 2-bit stages (2=p2, 3=p3)")
    ap.add_argument("--scale-mode", choices=VALID_SCALE_MODES, default="mse", help="Per-group scale selection: mse (MSE-optimal clipping + LS) or absmax")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for libggml dequantization")
    ap.add_argument("--cpu", action="store_true", help="Force CPU packing without CUDA")
    args = ap.parse_args()
    if args.safetensors is not None:
        pack_qwen4_safetensors(
            model_dir=args.safetensors,
            out_dir=args.out_dir,
            so_path=args.so_path,
            ple_gguf=args.ple_gguf,
            ple_mode=args.ple_mode,
            stages=args.stages,
            use_cuda=not args.cpu,
            scale_mode=args.scale_mode,
        )
    else:
        pack_qwen4_gguf(
            gguf_path=args.gguf,
            out_dir=args.out_dir,
            libggml_path=args.libggml,
            so_path=args.so_path,
            ple_gguf=args.ple_gguf,
            ple_mode=args.ple_mode,
            stages=args.stages,
            threads=args.threads,
            use_cuda=not args.cpu,
            scale_mode=args.scale_mode,
        )


if __name__ == "__main__":
    main()
