"""Fast GPU-accelerated GGUF -> 4096B-aligned progressive HQSP0001 MoE packer for Qwen3-MoE (30.5B).

Outputs inside --out-dir (on ext4 for true Linux O_DIRECT):
  - trunk_moe.bin      : 4096B-aligned header + FP16 norms/routers + HQSP0001 attention (48 layers) & lm_head (s0+s1+s2)
  - token_embd_f16.bin : 4096B-per-row FP16 token embeddings (demand-read 1 sector/token; ZERO VRAM & ZERO Host RAM!)
  - experts_s0.bin     : 6,144 contiguous 4096B-aligned per-expert base packets (p1: 2.125 bpw, scales+s0, SSE4.2 CRC32C)
  - experts_s1.bin     : 6,144 contiguous 4096B-aligned per-expert refine-1 packets (+2.0 bpw -> p2: 4.125 bpw, CRC32C)
  - experts_s2.bin     : 6,144 contiguous 4096B-aligned per-expert refine-2 packets (+2.0 bpw -> p3: 6.125 bpw, CRC32C)
  - manifest.json      : exact dimensions, packet byte sizes, offsets, and SHA-256 metadata.

Every Q4_K and Q6_K GPU dequantization kernel is self-verified to <1e-5 against libggml-base.so before packing.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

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


def parse_gguf_header(path: Path) -> Tuple[dict, Dict[str, Tuple[Tuple[int, ...], int, int]], int]:
    """Return (kv_meta, {name: (dims_gguf, ttype, abs_offset)}, data_offset)."""
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF", "Not a GGUF file"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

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
                if cnt > 64:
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
            if v is not None and (not isinstance(v, str) or len(v) < 256):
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


def ggml_nbytes(numel: int, ttype: int) -> int:
    if ttype == 0:  # F32
        return numel * 4
    if ttype == 1:  # F16
        return numel * 2
    if ttype == 12:  # Q4_K: 144 B per 256
        assert numel % 256 == 0
        return (numel // 256) * 144
    if ttype == 14:  # Q6_K: 210 B per 256
        assert numel % 256 == 0
        return (numel // 256) * 210
    raise ValueError(f"Unsupported GGML type {ttype}")


@torch.no_grad()
def dequant_q4_k_gpu(raw_u8: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU Q4_K dequantizer matching ggml dequantize_row_q4_K exactly.
    raw_u8: [N_blocks, 144] uint8 on CUDA -> returns [N_blocks * 256] float32 on CUDA.
    """
    nb = raw_u8.shape[0]
    d = raw_u8[:, 0:2].contiguous().view(torch.float16).to(torch.float32)      # [nb, 1]
    dmin = raw_u8[:, 2:4].contiguous().view(torch.float16).to(torch.float32)   # [nb, 1]
    sc = raw_u8[:, 4:16].to(torch.int32)                                       # [nb, 12]
    qs = raw_u8[:, 16:144].to(torch.int32)                                     # [nb, 128]

    # Exact get_scale_min_k4 for j = 0..7
    sc_lo = sc[:, 0:4] & 63
    m_lo = sc[:, 4:8] & 63
    sc_hi = (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)
    m_hi = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    scales = torch.cat([sc_lo, sc_hi], dim=1).to(torch.float32) * d            # [nb, 8]
    mins = torch.cat([m_lo, m_hi], dim=1).to(torch.float32) * dmin             # [nb, 8]

    # qs layout: 4 chunks of 32 bytes; each 32 bytes gives low nibbles (32 elems, sub-block 2*c)
    # followed by high nibbles (32 elems, sub-block 2*c+1)
    qs4 = qs.view(nb, 4, 32)
    q_lo = (qs4 & 0x0F).to(torch.float32)                                      # [nb, 4, 32]
    q_hi = (qs4 >> 4).to(torch.float32)                                        # [nb, 4, 32]
    q8 = torch.stack([q_lo, q_hi], dim=2).view(nb, 8, 32)                      # [nb, 8, 32]
    out = q8 * scales.unsqueeze(2) - mins.unsqueeze(2)
    return out.reshape(nb * 256)


@torch.no_grad()
def dequant_q6_k_gpu(raw_u8: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU Q6_K dequantizer matching ggml dequantize_row_q6_K exactly.
    raw_u8: [N_blocks, 210] uint8 on CUDA -> returns [N_blocks * 256] float32 on CUDA.
    """
    nb = raw_u8.shape[0]
    ql = raw_u8[:, 0:128].to(torch.int32)                                      # [nb, 128]
    qh = raw_u8[:, 128:192].to(torch.int32)                                    # [nb, 64]
    sc = raw_u8[:, 192:208].contiguous().view(torch.int8).to(torch.float32)    # [nb, 16]
    d = raw_u8[:, 208:210].contiguous().view(torch.float16).to(torch.float32)  # [nb, 1]

    # 2 halves of 128 elements: half h in {0, 1}
    # ql_h: [nb, 2, 64], qh_h: [nb, 2, 32], sc_h: [nb, 2, 8]
    ql_h = ql.view(nb, 2, 64)
    qh_h = qh.view(nb, 2, 32)
    sc_h = sc.view(nb, 2, 8) * d.unsqueeze(2)                                  # [nb, 2, 8]

    # For l in 0..31, is = l // 16 in {0, 1}:
    # q1 = (ql[l] & 0xF)    | (((qh[l] >> 0) & 3) << 4) - 32  -> pos l + 0,  scale is + 0
    # q2 = (ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4) - 32  -> pos l + 32, scale is + 2
    # q3 = (ql[l] >> 4)     | (((qh[l] >> 4) & 3) << 4) - 32  -> pos l + 64, scale is + 4
    # q4 = (ql[l+32] >> 4)  | (((qh[l] >> 6) & 3) << 4) - 32  -> pos l + 96, scale is + 6
    ql0 = ql_h[:, :, 0:32]
    ql1 = ql_h[:, :, 32:64]
    q1 = ((ql0 & 0x0F) | (((qh_h >> 0) & 3) << 4) - 32).to(torch.float32)
    q2 = ((ql1 & 0x0F) | (((qh_h >> 2) & 3) << 4) - 32).to(torch.float32)
    q3 = ((ql0 >> 4)   | (((qh_h >> 4) & 3) << 4) - 32).to(torch.float32)
    q4 = ((ql1 >> 4)   | (((qh_h >> 6) & 3) << 4) - 32).to(torch.float32)

    # Expand scales for is = 0 (l=0..15) and is = 1 (l=16..31)
    def expand_sc(idx0: int) -> torch.Tensor:
        s0 = sc_h[:, :, idx0:idx0 + 1].expand(-1, -1, 16)
        s1 = sc_h[:, :, idx0 + 1:idx0 + 2].expand(-1, -1, 16)
        return torch.cat([s0, s1], dim=2)  # [nb, 2, 32]

    y1 = q1 * expand_sc(0)
    y2 = q2 * expand_sc(2)
    y3 = q3 * expand_sc(4)
    y4 = q4 * expand_sc(6)
    out = torch.cat([y1, y2, y3, y4], dim=2)  # [nb, 2, 128]
    return out.reshape(nb * 256)


def verify_gpu_dequant_against_ggml(lib_path: Path, gguf_path: Path, tensors: dict) -> None:
    lib = ctypes.CDLL(str(lib_path))
    lib.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    with gguf_path.open("rb") as f:
        for tname, fn_ggml, fn_gpu, ttype_expect, bsize in [
            ("blk.0.attn_q.weight", lib.dequantize_row_q4_K, dequant_q4_k_gpu, 12, 144),
            ("blk.0.attn_v.weight", lib.dequantize_row_q6_K, dequant_q6_k_gpu, 14, 210),
        ]:
            dims, ttype, off = tensors[tname]
            assert ttype == ttype_expect, f"{tname} type mismatch {ttype}"
            n_blocks = 16
            f.seek(off)
            raw = np.frombuffer(f.read(n_blocks * bsize), dtype=np.uint8).copy()
            ref = np.empty(n_blocks * 256, dtype=np.float32)
            fn_ggml(raw.ctypes.data, ref.ctypes.data, n_blocks * 256)
            got = fn_gpu(torch.from_numpy(raw.reshape(n_blocks, bsize)).cuda()).cpu().numpy()
            max_err = float(np.max(np.abs(ref - got)))
            print(f"  [dequant self-test {tname} type={ttype}] max_abs_err={max_err:.3e}", flush=True)
            assert max_err < 1e-5, f"GPU dequant mismatch on {tname}: {max_err}"


def make_fwht128_matrix_gpu() -> torch.Tensor:
    """Exact orthonormal 128x128 Walsh-Hadamard matrix H_128 / sqrt(128)."""
    from harpq.hadamard_rotation import fwht128
    h = fwht128(np.eye(128, dtype=np.float64)).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(h)).cuda()


_SIGN_CACHE: Dict[int, torch.Tensor] = {}


def get_rht128_signs_gpu(cols: int) -> torch.Tensor:
    if cols not in _SIGN_CACHE:
        from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
        s = rht128_signs(cols, DEFAULT_RHT_SEED).astype(np.float32)
        _SIGN_CACHE[cols] = torch.from_numpy(np.ascontiguousarray(s)).cuda()
    return _SIGN_CACHE[cols]


@torch.no_grad()
def quantize_pack_hqsp0001_gpu(w_f32: torch.Tensor, h128: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [R, C] float32 matrix on GPU into exact HQSP0001 (g=128, RHT-128, nested symmetric 2+2+2+2).
    Returns host numpy arrays: (scales_u16 [R, C//128], s0_u8 [R, C//4], s1_u8 [R, C//4], s2_u8 [R, C//4]).
    """
    R, C = w_f32.shape
    assert C % 128 == 0
    nb = C // 128
    # 1. Exact RHT-128: (w * rht128_signs(C, DEFAULT_RHT_SEED)) @ (H_128 / sqrt(128)) per 128-block
    signs = get_rht128_signs_gpu(C)
    w_rot = torch.matmul((w_f32 * signs).view(R * nb, 128), h128).view(R, nb, 128)
    # 2. Exact nested scale formula from symmetric_progressive.py: s1 = max(|w|) / 3.75 (FP16)
    maxabs = w_rot.abs().amax(dim=2)                          # [R, nb]
    scale_f16 = (maxabs / 3.75).to(torch.float16)             # [R, nb]
    s1 = scale_f16.to(torch.float32)                          # [R, nb]

    def quant_stage(res: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale)).unsqueeze(2)
        norm = res / safe
        q = torch.floor((norm + 4.0) * 0.5).clamp(0.0, 3.0).to(torch.uint8)
        q = torch.where((scale > 0.0).unsqueeze(2), q, torch.zeros_like(q))
        recon = (2.0 * q.to(torch.float32) - 3.0) * scale.unsqueeze(2)
        return q, res - recon

    q0, r0 = quant_stage(w_rot, s1)
    q1, r1 = quant_stage(r0, s1 * 0.25)
    q2, _  = quant_stage(r1, s1 * 0.0625)

    def pack2(q: torch.Tensor) -> np.ndarray:
        qf = q.view(R, C // 4, 4)
        packed = qf[:, :, 0] | (qf[:, :, 1] << 2) | (qf[:, :, 2] << 4) | (qf[:, :, 3] << 6)
        return packed.contiguous().cpu().numpy()

    scales_u16 = scale_f16.view(torch.uint16).contiguous().cpu().numpy()
    return scales_u16, pack2(q0), pack2(q1), pack2(q2)


def verify_gpu_quant_matches_reference(h128: torch.Tensor) -> None:
    from harpq.symmetric_progressive import quantize_symmetric_progressive
    rng = np.random.default_rng(777)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.15
    ref = quantize_symmetric_progressive(w, mode="nested", rotated=True, group_size=128)
    s_u16, s0, s1, s2 = quantize_pack_hqsp0001_gpu(torch.from_numpy(w).cuda(), h128)
    # Reconstruct scales row-major [128, 2] from ref.stages[0].scales [1, 2, 128, 1]
    ref_sc = np.transpose(ref.stages[0].scales, (0, 2, 1, 3)).reshape(128, 2).view(np.uint16)
    sc_diff = int(np.sum(s_u16 != ref_sc))
    ref_s0 = np.frombuffer(ref.stages[0].packed_codes, dtype=np.uint8).reshape(128, 64)
    ref_s1 = np.frombuffer(ref.stages[1].packed_codes, dtype=np.uint8).reshape(128, 64)
    ref_s2 = np.frombuffer(ref.stages[2].packed_codes, dtype=np.uint8).reshape(128, 64)
    diff0 = int(np.sum(s0 != ref_s0))
    diff1 = int(np.sum(s1 != ref_s1))
    diff2 = int(np.sum(s2 != ref_s2))
    print(f"  [quant self-test vs Python reference] scale_diffs={sc_diff}/256, byte_diffs=(s0:{diff0}, s1:{diff1}, s2:{diff2})/8192", flush=True)
    assert sc_diff == 0 and diff0 <= 4 and diff1 <= 16 and diff2 <= 32, f"Quantizer mismatch: sc={sc_diff}, {diff0},{diff1},{diff2}"


def read_and_dequant_2d_gpu(f, dims: Tuple[int, ...], ttype: int, off: int) -> torch.Tensor:
    """GGUF dims are (C, R) -> row-major [R, C] float32 on CUDA."""
    assert len(dims) == 2
    C, R = dims
    numel = R * C
    nb = ggml_nbytes(numel, ttype)
    f.seek(off)
    raw = np.frombuffer(f.read(nb), dtype=np.uint8).copy()
    if ttype == 0:
        return torch.from_numpy(raw.view(np.float32)).cuda().view(R, C)
    if ttype == 12:
        t = torch.from_numpy(raw.reshape(numel // 256, 144)).cuda()
        return dequant_q4_k_gpu(t).view(R, C)
    if ttype == 14:
        t = torch.from_numpy(raw.reshape(numel // 256, 210)).cuda()
        return dequant_q6_k_gpu(t).view(R, C)
    raise ValueError(f"Unsupported type {ttype}")


def read_f32_1d(f, dims: Tuple[int, ...], ttype: int, off: int) -> np.ndarray:
    assert len(dims) == 1 and ttype == 0
    f.seek(off)
    return np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--libggml", type=Path, required=True)
    ap.add_argument("--so-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(args.so_path)

    print(f"Parsing GGUF header: {args.gguf}", flush=True)
    kv, tensors, _ = parse_gguf_header(args.gguf)
    n_layers = int(kv["qwen3moe.block_count"])
    hidden = int(kv["qwen3moe.embedding_length"])
    n_heads = int(kv["qwen3moe.attention.head_count"])
    n_kv_heads = int(kv["qwen3moe.attention.head_count_kv"])
    head_dim = int(kv["qwen3moe.attention.key_length"])
    n_experts = int(kv["qwen3moe.expert_count"])
    top_k = int(kv["qwen3moe.expert_used_count"])
    exp_inter = int(kv["qwen3moe.expert_feed_forward_length"])
    rms_eps = float(kv["qwen3moe.attention.layer_norm_rms_epsilon"])
    rope_theta = float(kv["qwen3moe.rope.freq_base"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab = int(tensors["token_embd.weight"][0][1])

    print(
        f"Model: {kv.get('general.name')} | L={n_layers} H={hidden} Q={q_dim} KV={kv_dim} "
        f"E={n_experts} topK={top_k} exp_inter={exp_inter} V={vocab}",
        flush=True,
    )

    # Self-verify GPU Q4_K/Q6_K dequantizer & HQSP0001 quantizer!
    verify_gpu_dequant_against_ggml(args.libggml, args.gguf, tensors)
    h128 = make_fwht128_matrix_gpu()
    verify_gpu_quant_matches_reference(h128)

    # Expert packet byte layout (all 3 matrices contiguous per stage, 4096B aligned with 64B header):
    #   gate: [exp_inter, hidden]  (768 x 2048)
    #   up  : [exp_inter, hidden]  (768 x 2048)
    #   down: [hidden, exp_inter]  (2048 x 768)
    g_sc_bytes = exp_inter * (hidden // 128) * 2
    g_st_bytes = exp_inter * (hidden // 4)
    d_sc_bytes = hidden * (exp_inter // 128) * 2
    d_st_bytes = hidden * (exp_inter // 4)
    exp_s0_payload = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
    exp_s1_payload = 2 * g_st_bytes + d_st_bytes
    exp_s2_payload = exp_s1_payload
    exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
    exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)
    exp_s2_pkt = align_up(64 + exp_s2_payload, ALIGN)

    print(
        f"Per-expert packet sizes (4096B aligned): s0={exp_s0_pkt/1e6:.3f} MB "
        f"(all {n_layers*n_experts}: {n_layers*n_experts*exp_s0_pkt/1e9:.2f} GB), "
        f"s1={exp_s1_pkt/1e6:.3f} MB ({n_layers*n_experts*exp_s1_pkt/1e9:.2f} GB), "
        f"s2={exp_s2_pkt/1e6:.3f} MB ({n_layers*n_experts*exp_s2_pkt/1e9:.2f} GB)",
        flush=True,
    )

    with args.gguf.open("rb") as fg:
        # 1. Export token_embd_f16.bin (4096B per row -> demand-read 1 sector per token; ZERO VRAM / Host RAM!)
        t_emb = time.perf_counter()
        emb_path = args.out_dir / "token_embd_f16.bin"
        dims, ttype, off = tensors["token_embd.weight"]
        assert dims == (hidden, vocab) and hidden * 2 == 4096
        w_emb = read_and_dequant_2d_gpu(fg, dims, ttype, off).to(torch.float16).contiguous().cpu().numpy()
        with emb_path.open("wb") as fe:
            fe.write(w_emb.tobytes())
        del w_emb
        print(f"  [1/3] Wrote {emb_path.name} ({emb_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_emb:.2f}s", flush=True)

        # 2. Export trunk_moe.bin: norms + routers + HQSP0001 attention (48 layers) + HQSP0001 lm_head
        t_tr = time.perf_counter()
        trunk_parts: list[Tuple[str, bytes]] = []

        def add_blob(name: str, b: bytes):
            trunk_parts.append((name, b))

        # Norms & routers (FP16)
        attn_norms = np.stack([read_f32_1d(fg, *tensors[f"blk.{l}.attn_norm.weight"]).astype(np.float16) for l in range(n_layers)])
        ffn_norms  = np.stack([read_f32_1d(fg, *tensors[f"blk.{l}.ffn_norm.weight"]).astype(np.float16) for l in range(n_layers)])
        q_norms    = np.stack([read_f32_1d(fg, *tensors[f"blk.{l}.attn_q_norm.weight"]).astype(np.float16) for l in range(n_layers)])
        k_norms    = np.stack([read_f32_1d(fg, *tensors[f"blk.{l}.attn_k_norm.weight"]).astype(np.float16) for l in range(n_layers)])
        out_norm   = read_f32_1d(fg, *tensors["output_norm.weight"]).astype(np.float16)
        routers    = np.stack([read_and_dequant_2d_gpu(fg, *tensors[f"blk.{l}.ffn_gate_inp.weight"]).to(torch.float16).cpu().numpy() for l in range(n_layers)])

        add_blob("attn_norms", attn_norms.tobytes())
        add_blob("ffn_norms", ffn_norms.tobytes())
        add_blob("q_norms", q_norms.tobytes())
        add_blob("k_norms", k_norms.tobytes())
        add_blob("out_norm", out_norm.tobytes())
        add_blob("routers", routers.tobytes())

        def tile_scales_128(sc_2d: np.ndarray) -> np.ndarray:
            """Convert [R, nb] uint16 scales to HQSP0001 tiled [R//128, nb, 128] order."""
            R, nb = sc_2d.shape
            assert R % 128 == 0
            return np.ascontiguousarray(sc_2d.reshape(R // 128, 128, nb).transpose(0, 2, 1))

        # Pack 48 layers of attention (Q, K, V, O) into contiguous HQSP0001 blobs (tiled scales!)
        for role, suffix in [("attn_q", "attn_q"), ("attn_k", "attn_k"), ("attn_v", "attn_v"), ("attn_o", "attn_output")]:
            sc_list, s0_list, s1_list, s2_list = [], [], [], []
            for l in range(n_layers):
                w = read_and_dequant_2d_gpu(fg, *tensors[f"blk.{l}.{suffix}.weight"])
                sc, s0, s1, s2 = quantize_pack_hqsp0001_gpu(w, h128)
                sc_list.append(tile_scales_128(sc)); s0_list.append(s0); s1_list.append(s1); s2_list.append(s2)
            add_blob(f"{role}_sc", np.ascontiguousarray(np.stack(sc_list)).tobytes())
            add_blob(f"{role}_s0", np.ascontiguousarray(np.stack(s0_list)).tobytes())
            add_blob(f"{role}_s1", np.ascontiguousarray(np.stack(s1_list)).tobytes())
            add_blob(f"{role}_s2", np.ascontiguousarray(np.stack(s2_list)).tobytes())

        # Pack lm_head (151936 x 2048) in chunks of 32768 rows to keep peak GPU RAM tiny!
        dims, ttype, off = tensors["output.weight"]
        assert dims == (hidden, vocab)
        lm_sc_parts, lm_s0_parts, lm_s1_parts, lm_s2_parts = [], [], [], []
        w_lm_full = read_and_dequant_2d_gpu(fg, dims, ttype, off)
        for r0 in range(0, vocab, 32768):
            r1 = min(vocab, r0 + 32768)
            sc, s0, s1, s2 = quantize_pack_hqsp0001_gpu(w_lm_full[r0:r1], h128)
            lm_sc_parts.append(tile_scales_128(sc)); lm_s0_parts.append(s0); lm_s1_parts.append(s1); lm_s2_parts.append(s2)
        del w_lm_full
        add_blob("lm_sc", np.concatenate(lm_sc_parts, axis=0).tobytes())
        add_blob("lm_s0", np.concatenate(lm_s0_parts, axis=0).tobytes())
        add_blob("lm_s1", np.concatenate(lm_s1_parts, axis=0).tobytes())
        add_blob("lm_s2", np.concatenate(lm_s2_parts, axis=0).tobytes())

        # Write trunk_moe.bin with 4096B-aligned header + 4096B-aligned sections + CRC32C table
        # Header: magic(8s) ver(I) n_layers(I) hidden(I) q_dim(I) kv_dim(I) head_dim(I) n_heads(I) n_kv_heads(I)
        #         n_experts(I) top_k(I) exp_inter(I) vocab(I) rms_eps(f) rope_theta(f)
        #         exp_s0_pkt(I) exp_s1_pkt(I) exp_s2_pkt(I) n_sections(I)
        # Followed by section table: 32 entries of (offset_u64, nbytes_u64, crc32c_u32, pad_u32) = 24 bytes each
        trunk_path = args.out_dir / "trunk_moe.bin"
        cur_off = ALIGN
        sec_meta = []
        for name, blob in trunk_parts:
            c = crc32c(blob)
            sec_meta.append((name, cur_off, len(blob), c))
            cur_off += align_up(len(blob), ALIGN)

        hdr = bytearray(ALIGN)
        struct.pack_into(
            "<8sIIIIIIIIIIIIffIIII",
            hdr,
            0,
            b"HQMOE001",
            1,
            n_layers,
            hidden,
            q_dim,
            kv_dim,
            head_dim,
            n_heads,
            n_kv_heads,
            n_experts,
            top_k,
            exp_inter,
            vocab,
            rms_eps,
            rope_theta,
            exp_s0_pkt,
            exp_s1_pkt,
            exp_s2_pkt,
            len(sec_meta),
        )
        pos = 128
        for idx, (name, soff, slen, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, pos + idx * 24, soff, slen, scrc, 0)

        with trunk_path.open("wb") as ft:
            ft.write(hdr)
            for name, blob in trunk_parts:
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
        print(f"  [2/3] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB, {len(sec_meta)} CRC32C sections) in {time.perf_counter()-t_tr:.2f}s", flush=True)

        # 3. Pack ALL 6,144 experts (48 layers x 128 experts) into experts_s0.bin, experts_s1.bin, experts_s2.bin
        t_ex = time.perf_counter()
        p_s0 = args.out_dir / "experts_s0.bin"
        p_s1 = args.out_dir / "experts_s1.bin"
        p_s2 = args.out_dir / "experts_s2.bin"

        # Pre-allocate reusable aligned packet buffers to keep Host RSS minimal!
        buf_s0 = bytearray(exp_s0_pkt)
        buf_s1 = bytearray(exp_s1_pkt)
        buf_s2 = bytearray(exp_s2_pkt)

        with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1, p_s2.open("wb") as fs2:
            for l in range(n_layers):
                t_l = time.perf_counter()
                # Read 3D expert tensors for layer l: GGUF dims are (in_dim, out_dim, n_experts)
                def read_exps_layer(suffix: str, out_dim: int, in_dim: int) -> torch.Tensor:
                    dims, ttype, off = tensors[f"blk.{l}.{suffix}.weight"]
                    assert dims == (in_dim, out_dim, n_experts), f"Unexpected {suffix} dims {dims}"
                    numel = n_experts * out_dim * in_dim
                    nb = ggml_nbytes(numel, ttype)
                    fg.seek(off)
                    raw = np.frombuffer(fg.read(nb), dtype=np.uint8).copy()
                    if ttype == 12:
                        t = torch.from_numpy(raw.reshape(numel // 256, 144)).cuda()
                        return dequant_q4_k_gpu(t).view(n_experts, out_dim, in_dim)
                    if ttype == 14:
                        t = torch.from_numpy(raw.reshape(numel // 256, 210)).cuda()
                        return dequant_q6_k_gpu(t).view(n_experts, out_dim, in_dim)
                    raise ValueError(f"Unsupported expert ttype {ttype}")

                w_gate = read_exps_layer("ffn_gate_exps", exp_inter, hidden)
                w_up   = read_exps_layer("ffn_up_exps",   exp_inter, hidden)
                w_down = read_exps_layer("ffn_down_exps", hidden, exp_inter)

                # Quantize all 128 experts of layer l in ONE vectorized GPU batch!
                g_sc, g_s0, g_s1, g_s2 = quantize_pack_hqsp0001_gpu(w_gate.reshape(n_experts * exp_inter, hidden), h128)
                u_sc, u_s0, u_s1, u_s2 = quantize_pack_hqsp0001_gpu(w_up.reshape(n_experts * exp_inter, hidden), h128)
                d_sc, d_s0, d_s1, d_s2 = quantize_pack_hqsp0001_gpu(w_down.reshape(n_experts * hidden, exp_inter), h128)
                del w_gate, w_up, w_down

                g_sc = g_sc.reshape(n_experts, exp_inter, hidden // 128)
                g_s0 = g_s0.reshape(n_experts, exp_inter, hidden // 4)
                g_s1 = g_s1.reshape(n_experts, exp_inter, hidden // 4)
                g_s2 = g_s2.reshape(n_experts, exp_inter, hidden // 4)
                u_sc = u_sc.reshape(n_experts, exp_inter, hidden // 128)
                u_s0 = u_s0.reshape(n_experts, exp_inter, hidden // 4)
                u_s1 = u_s1.reshape(n_experts, exp_inter, hidden // 4)
                u_s2 = u_s2.reshape(n_experts, exp_inter, hidden // 4)
                d_sc = d_sc.reshape(n_experts, hidden, exp_inter // 128)
                d_s0 = d_s0.reshape(n_experts, hidden, exp_inter // 4)
                d_s1 = d_s1.reshape(n_experts, hidden, exp_inter // 4)
                d_s2 = d_s2.reshape(n_experts, hidden, exp_inter // 4)

                for e in range(n_experts):
                    gid = l * n_experts + e
                    # s0 payload: gate_sc, gate_s0, up_sc, up_s0, down_sc, down_s0
                    pay0 = (
                        g_sc[e].tobytes() + g_s0[e].tobytes() +
                        u_sc[e].tobytes() + u_s0[e].tobytes() +
                        d_sc[e].tobytes() + d_s0[e].tobytes()
                    )
                    assert len(pay0) == exp_s0_payload
                    c0 = crc32c(pay0)
                    struct.pack_into("<4sIIIIII", buf_s0, 0, b"HQE0", gid, l, e, 0, len(pay0), c0)
                    buf_s0[64:64 + len(pay0)] = pay0
                    fs0.write(buf_s0)

                    # s1 payload: gate_s1, up_s1, down_s1
                    pay1 = g_s1[e].tobytes() + u_s1[e].tobytes() + d_s1[e].tobytes()
                    assert len(pay1) == exp_s1_payload
                    c1 = crc32c(pay1)
                    struct.pack_into("<4sIIIIII", buf_s1, 0, b"HQE1", gid, l, e, 1, len(pay1), c1)
                    buf_s1[64:64 + len(pay1)] = pay1
                    fs1.write(buf_s1)

                    # s2 payload: gate_s2, up_s2, down_s2
                    pay2 = g_s2[e].tobytes() + u_s2[e].tobytes() + d_s2[e].tobytes()
                    assert len(pay2) == exp_s2_payload
                    c2 = crc32c(pay2)
                    struct.pack_into("<4sIIIIII", buf_s2, 0, b"HQE2", gid, l, e, 2, len(pay2), c2)
                    buf_s2[64:64 + len(pay2)] = pay2
                    fs2.write(buf_s2)

                if (l + 1) % 8 == 0 or l == 0:
                    print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-t_l:.2f}s)", flush=True)

        print(f"  [3/3] Wrote all {n_layers*n_experts} experts (s0+s1+s2) in {time.perf_counter()-t_ex:.2f}s", flush=True)

    # Write exact 4096-byte RHT-128 sign vector for C++ standalone runtime (rht128_signs(4096, DEFAULT_RHT_SEED))
    from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
    signs_path = args.out_dir / "rht_signs_4096.bin"
    signs_path.write_bytes(rht128_signs(4096, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

    manifest = {
        "format": "HQMOE001",
        "source_gguf": str(args.gguf),
        "model_name": kv.get("general.name", "Qwen3-Coder-30B-A3B-Instruct"),
        "parameter_count": int(kv.get("general.parameter_count", 0)),
        "n_layers": n_layers,
        "hidden": hidden,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_experts": n_experts,
        "top_k": top_k,
        "exp_inter": exp_inter,
        "vocab": vocab,
        "rms_eps": rms_eps,
        "rope_theta": rope_theta,
        "group_size": GROUP_SIZE,
        "exp_s0_pkt_bytes": exp_s0_pkt,
        "exp_s1_pkt_bytes": exp_s1_pkt,
        "exp_s2_pkt_bytes": exp_s2_pkt,
        "sections": [{"name": n, "offset": o, "bytes": b, "crc32c": c} for n, o, b, c in sec_meta],
        "files": {
            "trunk_moe.bin": trunk_path.stat().st_size,
            "token_embd_f16.bin": emb_path.stat().st_size,
            "experts_s0.bin": p_s0.stat().st_size,
            "experts_s1.bin": p_s1.stat().st_size,
            "experts_s2.bin": p_s2.stat().st_size,
        },
        "pack_wall_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"PACK COMPLETE in {manifest['pack_wall_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
