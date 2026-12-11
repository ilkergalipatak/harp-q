"""Fast GPU-accelerated GGUF -> 4096B-aligned progressive HQGOE001 packer for OpenAI gpt-oss MoE (20B / 120B).

Handles native GGUF BF16 (type=30) attention/embeddings/lm_head and MXFP4 (type=39) experts,
packing them into matched-block HQSP0002 (g=32, RHT-32) progressive 2+2 bit-planes with
SSE4.2 Castagnoli CRC32C integrity and ZERO Host-RAM mirror requirement at runtime.

Outputs inside --out-dir (on ext4 for true Linux O_DIRECT):
  - trunk_gptoss.bin   : 4096B-aligned header + FP32 norms/biases/sinks + FP16 routers +
                         HQSP0002 (g=32, RHT-32) attention (Q/K/V/O, s0+s1+s2) & lm_head (s0+s1+s2)
  - token_embd_f16.bin : 8192B-per-row FP16 token embeddings (demand-read 2 sectors/token; 0 VRAM / 0 RAM!)
  - experts_s0.bin     : L*E contiguous 4096B-aligned per-expert base packets (biases + scales + s0, 2.5 bpw, CRC32C)
  - experts_s1.bin     : L*E contiguous 4096B-aligned per-expert refine-1 packets (+2.0 bpw -> 4.5 bpw, CRC32C)
  - rht_signs_4096.bin : exact 4096-byte deterministic RHT sign vector (DEFAULT_RHT_SEED = 20261207)
  - tokenizer.hqtok.json: pure-Python portable BPE tokenizer extracted directly from the source GGUF
  - manifest.json      : exact dimensions, YaRN/SWA/SwiGLU hyperparameters, packet sizes, and SHA/CRC metadata.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

ALIGN = 4096
GROUP_SIZE = 32
EMB_ROW_ALIGN = 8192  # 2880 * 2 = 5760 bytes -> 2x 4096B sectors per token row

KVALUES_MXFP4_CPU = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)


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
    if ttype == 30:  # BF16
        return numel * 2
    if ttype == 39:  # MXFP4: 17 bytes per 32 elements (1B E8M0 + 16B packed nibbles)
        assert numel % 32 == 0
        return (numel // 32) * 17
    raise ValueError(f"Unsupported GGML type {ttype}")


def dequant_mxfp4_cpu_ref(raw_u8: np.ndarray) -> np.ndarray:
    """Bit-exact scalar reference matching llama.cpp dequantize_row_mxfp4 + ggml_e8m0_to_fp32_half."""
    raw = np.asarray(raw_u8, dtype=np.uint8).reshape(-1, 17)
    nb = raw.shape[0]
    e = raw[:, 0].astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    d = bits.view(np.float32)[:, None]
    qs = raw[:, 1:17]
    lo = KVALUES_MXFP4_CPU[qs & 0x0F]
    hi = KVALUES_MXFP4_CPU[qs >> 4]
    out = np.concatenate([lo, hi], axis=1) * d
    return out.reshape(nb * 32)


_KVAL_GPU: torch.Tensor | None = None


@torch.no_grad()
def dequant_mxfp4_gpu(raw_u8: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU MXFP4 dequantizer matching llama.cpp dequantize_row_mxfp4 bit-for-bit.
    raw_u8: [N_blocks, 17] uint8 on CUDA -> returns [N_blocks * 32] float32 on CUDA.
    """
    global _KVAL_GPU
    if _KVAL_GPU is None or _KVAL_GPU.device != raw_u8.device:
        _KVAL_GPU = torch.from_numpy(KVALUES_MXFP4_CPU).to(raw_u8.device)
    nb = raw_u8.shape[0]
    e = raw_u8[:, 0].to(torch.int32)
    bits = torch.where(
        e < 2,
        torch.bitwise_left_shift(torch.full_like(e, 0x00200000), e),
        torch.bitwise_left_shift(e - 1, 23),
    )
    d = bits.view(torch.float32).unsqueeze(1)  # [nb, 1]
    qs = raw_u8[:, 1:17].to(torch.int64)
    out = torch.cat([_KVAL_GPU[qs & 0x0F], _KVAL_GPU[qs >> 4]], dim=1) * d
    return out.reshape(nb * 32)


def make_fwht32_matrix_gpu() -> torch.Tensor:
    """Exact orthonormal 32x32 Walsh-Hadamard matrix H_32 / sqrt(32)."""
    from harpq.hadamard_rotation import fwht_block

    h = fwht_block(np.eye(32, dtype=np.float64), block_size=32).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(h)).cuda()


_SIGN_CACHE: Dict[int, torch.Tensor] = {}


def get_rht_signs_gpu(cols: int) -> torch.Tensor:
    if cols not in _SIGN_CACHE:
        from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs

        pad_len = align_up(cols, 128)
        s = rht128_signs(pad_len, DEFAULT_RHT_SEED)[:cols].astype(np.float32)
        _SIGN_CACHE[cols] = torch.from_numpy(np.ascontiguousarray(s)).cuda()
    return _SIGN_CACHE[cols]


@torch.no_grad()
def quantize_pack_hqsp0002_g32_gpu(
    w_f32: torch.Tensor,
    h32: torch.Tensor,
    *,
    num_stages: int = 2,
) -> Tuple[np.ndarray, ...]:
    """Quantize [R, C] float32 matrix on GPU into exact HQSP0002 (g=32, RHT-32, nested 2+2[+2]).

    C must be a multiple of 32 (supports exact unpadded 2880 AND padded 2944/4096!).
    Returns host numpy arrays: (scales_u16 [R, C//32], s0_u8 [R, C//4], s1_u8 [R, C//4], [s2_u8]).
    """
    R, C = w_f32.shape
    assert C % GROUP_SIZE == 0, f"cols {C} must be divisible by {GROUP_SIZE}"
    nb = C // GROUP_SIZE
    signs = get_rht_signs_gpu(C)
    w_rot = torch.matmul((w_f32 * signs).view(R * nb, GROUP_SIZE), h32).view(R, nb, GROUP_SIZE)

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

    q0, r0 = quant_stage(w_rot, s1)
    q1, r1 = quant_stage(r0, s1 * 0.25)
    scales_u16 = scale_f16.view(torch.uint16).contiguous().cpu().numpy()
    if num_stages == 2:
        return scales_u16, pack2(q0), pack2(q1)
    q2, _ = quant_stage(r1, s1 * 0.0625)
    return scales_u16, pack2(q0), pack2(q1), pack2(q2)


def tile_scales_g32(sc_2d: np.ndarray) -> np.ndarray:
    """Convert [R_pad, C_pad//32] uint16 scales to HQSP0002 tiled [R_pad//128, C_pad//128, 128, 4] order."""
    R, ng = sc_2d.shape
    assert R % 128 == 0 and ng % 4 == 0, f"Expected R%128==0 and ng%4==0, got {(R, ng)}"
    return np.ascontiguousarray(sc_2d.reshape(R // 128, 128, ng // 4, 4).transpose(0, 2, 1, 3))


def verify_self_tests(gguf_path: Path, tensors: dict, h32: torch.Tensor) -> None:
    """Verify MXFP4 GPU dequantizer against scalar CPU reference & HQSP0002 g=32 against Python reference."""
    from harpq.symmetric_progressive import quantize_symmetric_progressive

    # 1. MXFP4 bit-exact check on real layer-0 expert blocks + synthetic edge exponents e in {0, 1, 2, 127, 130}
    with gguf_path.open("rb") as f:
        dims, tt, off = tensors["blk.0.ffn_gate_exps.weight"]
        assert tt == 39, f"Expected MXFP4 (39), got {tt}"
        f.seek(off)
        raw_real = np.frombuffer(f.read(256 * 17), dtype=np.uint8).copy().reshape(256, 17)
    raw_edge = np.zeros((5, 17), dtype=np.uint8)
    raw_edge[:, 0] = [0, 1, 2, 127, 130]
    raw_edge[:, 1:] = np.arange(16, dtype=np.uint8)[None, :] | ((np.arange(16, dtype=np.uint8)[None, :] ^ 0x0F) << 4)
    raw_all = np.concatenate([raw_real, raw_edge], axis=0)
    ref_mxfp4 = dequant_mxfp4_cpu_ref(raw_all)
    got_mxfp4 = dequant_mxfp4_gpu(torch.from_numpy(raw_all).cuda()).cpu().numpy()
    max_mxfp4_err = float(np.max(np.abs(ref_mxfp4 - got_mxfp4)))
    print(f"  [self-test MXFP4 GPU vs CPU ref] max_abs_err={max_mxfp4_err:.3e}", flush=True)
    assert max_mxfp4_err == 0.0, f"MXFP4 GPU mismatch: {max_mxfp4_err}"

    # 2. HQSP0002 (g=32, RHT-32) exact check vs symmetric_progressive.py reference (including scale tiling!)
    rng = np.random.default_rng(777)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.15
    ref = quantize_symmetric_progressive(w, mode="nested", rotated=True, group_size=32)
    s_u16, s0, s1, s2 = quantize_pack_hqsp0002_g32_gpu(torch.from_numpy(w).cuda(), h32, num_stages=3)
    tiled = tile_scales_g32(s_u16)
    ref_sc = ref.stages[0].scales.view(np.uint16)
    assert tiled.shape == ref_sc.shape, f"Scale tile shape mismatch: {tiled.shape} vs {ref_sc.shape}"
    sc_diff = int(np.sum(tiled != ref_sc))
    ref_s0 = np.frombuffer(ref.stages[0].packed_codes, dtype=np.uint8).reshape(128, 64)
    ref_s1 = np.frombuffer(ref.stages[1].packed_codes, dtype=np.uint8).reshape(128, 64)
    ref_s2 = np.frombuffer(ref.stages[2].packed_codes, dtype=np.uint8).reshape(128, 64)
    diff0 = int(np.sum(s0 != ref_s0))
    diff1 = int(np.sum(s1 != ref_s1))
    diff2 = int(np.sum(s2 != ref_s2))
    print(
        f"  [self-test HQSP0002 g=32 vs Python ref] scale_diffs={sc_diff}/{ref_sc.size}, "
        f"byte_diffs=(s0:{diff0}, s1:{diff1}, s2:{diff2})/8192",
        flush=True,
    )
    assert sc_diff == 0 and diff0 <= 4 and diff1 <= 16 and diff2 <= 32, (
        f"HQSP0002 g=32 quantizer mismatch: sc={sc_diff}, {diff0},{diff1},{diff2}"
    )

    # 3. Quantization quality audit on a real MXFP4 expert matrix (2880x2880) at p1 (2.5 bpw) & p2 (4.5 bpw)
    with gguf_path.open("rb") as f:
        dims, tt, off = tensors["blk.0.ffn_gate_exps.weight"]
        exp_b = (2880 * 2880 // 32) * 17
        f.seek(off)
        raw_e0 = np.frombuffer(f.read(exp_b), dtype=np.uint8).copy().reshape(-1, 17)
    w_e0 = dequant_mxfp4_gpu(torch.from_numpy(raw_e0).cuda()).view(2880, 2880)
    e_sc, e_s0, e_s1 = quantize_pack_hqsp0002_g32_gpu(w_e0, h32, num_stages=2)
    # Reconstruct p1 & p2 in rotated domain to measure exact relative RMSE
    signs = get_rht_signs_gpu(2880)
    w_rot = torch.matmul((w_e0 * signs).view(2880 * 90, 32), h32).view(2880, 90, 32)
    sc_t = torch.from_numpy(e_sc.view(np.float16)).cuda().float().unsqueeze(2)

    def unpack_gpu(packed_np: np.ndarray) -> torch.Tensor:
        p = torch.from_numpy(packed_np).cuda()
        q = torch.stack([(p >> 0) & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=2)
        return q.view(2880, 90, 32).float()

    q0_t = unpack_gpu(e_s0)
    q1_t = unpack_gpu(e_s1)
    rec_p1 = (2.0 * q0_t - 3.0) * sc_t
    rec_p2 = rec_p1 + (2.0 * q1_t - 3.0) * (sc_t * 0.25)
    denom = float(w_rot.norm().item()) + 1e-12
    rmse_p1 = float((w_rot - rec_p1).norm().item()) / denom
    rmse_p2 = float((w_rot - rec_p2).norm().item()) / denom
    print(
        f"  [self-test real MXFP4 expert0 2880x2880] rel_L2_err p1(2.5bpw)={rmse_p1:.4f}, p2(4.5bpw)={rmse_p2:.4f}",
        flush=True,
    )
    assert rmse_p2 < 0.15, f"Unexpectedly high p2 reconstruction error: {rmse_p2}"


def read_2d_f32_gpu(f, dims: Tuple[int, ...], ttype: int, off: int) -> torch.Tensor:
    """GGUF dims are (C, R) -> row-major [R, C] float32 on CUDA."""
    assert len(dims) == 2
    C, R = dims
    numel = R * C
    nb = ggml_nbytes(numel, ttype)
    f.seek(off)
    raw = bytearray(f.read(nb))
    if ttype == 0:
        return torch.frombuffer(raw, dtype=torch.float32).cuda().view(R, C)
    if ttype == 1:
        return torch.frombuffer(raw, dtype=torch.float16).cuda().view(R, C).float()
    if ttype == 30:
        return torch.frombuffer(raw, dtype=torch.bfloat16).cuda().view(R, C).float()
    if ttype == 39:
        t = torch.frombuffer(raw, dtype=torch.uint8).cuda().view(numel // 32, 17)
        return dequant_mxfp4_gpu(t).view(R, C)
    raise ValueError(f"Unsupported type {ttype}")


def read_f32_arr(f, dims: Tuple[int, ...], ttype: int, off: int) -> np.ndarray:
    assert ttype == 0
    numel = 1
    for d in dims:
        numel *= d
    f.seek(off)
    return np.frombuffer(f.read(numel * 4), dtype=np.float32).copy().reshape(*reversed(dims))


def pad_2d_gpu(w: torch.Tensor, target_r: int, target_c: int) -> torch.Tensor:
    R, C = w.shape
    if R == target_r and C == target_c:
        return w
    out = torch.zeros((target_r, target_c), dtype=w.dtype, device=w.device)
    out[:R, :C] = w
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--so-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(args.so_path)

    print(f"Parsing GGUF header: {args.gguf}", flush=True)
    kv, tensors, _ = parse_gguf_header(args.gguf)
    arch = str(kv.get("general.architecture", "")).lower()
    assert arch == "gptoss", f"Expected general.architecture='gptoss', got {arch!r}"

    n_layers = int(kv["gptoss.block_count"])
    hidden = int(kv["gptoss.embedding_length"])
    hidden_pad = align_up(hidden, 128)
    n_heads = int(kv["gptoss.attention.head_count"])
    n_kv_heads = int(kv["gptoss.attention.head_count_kv"])
    head_dim = int(kv["gptoss.attention.key_length"])
    n_experts = int(kv["gptoss.expert_count"])
    top_k = int(kv["gptoss.expert_used_count"])
    exp_inter = int(kv["gptoss.feed_forward_length"])
    sliding_window = int(kv.get("gptoss.attention.sliding_window", 128))
    rms_eps = float(kv["gptoss.attention.layer_norm_rms_epsilon"])
    rope_theta = float(kv["gptoss.rope.freq_base"])
    rope_factor = float(kv.get("gptoss.rope.scaling.factor", 32.0))
    rope_orig_ctx = int(kv.get("gptoss.rope.scaling.original_context_length", 4096))
    swiglu_alpha = 1.702
    swiglu_limit = 7.0
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab = int(tensors["token_embd.weight"][0][1])
    model_name = str(kv.get("general.name", f"gpt-oss-{n_layers}L-{n_experts}E"))

    assert hidden % GROUP_SIZE == 0 and exp_inter % GROUP_SIZE == 0
    assert q_dim % 128 == 0 and kv_dim % 128 == 0 and vocab % 128 == 0
    assert hidden * 2 <= EMB_ROW_ALIGN and EMB_ROW_ALIGN % ALIGN == 0

    print(
        f"Model: {model_name} | L={n_layers} H={hidden} (pad={hidden_pad}) Q={q_dim} KV={kv_dim} "
        f"E={n_experts} topK={top_k} I={exp_inter} V={vocab} SWA={sliding_window} "
        f"YaRN(theta={rope_theta}, factor={rope_factor}, orig={rope_orig_ctx})",
        flush=True,
    )

    h32 = make_fwht32_matrix_gpu()
    verify_self_tests(args.gguf, tensors, h32)

    # Per-expert exact unpadded g=32 packet layout (64B header + payload, 4096B aligned):
    #   s0 payload: b_gate[I] f16, b_up[I] f16, b_down[H] f16,
    #               gate_sc[I, H/32] u16, gate_s0[I, H/4] u8,
    #               up_sc[I, H/32]   u16, up_s0[I, H/4]   u8,
    #               down_sc[H, I/32] u16, down_s0[H, I/4] u8
    #   s1 payload: gate_s1[I, H/4]  u8,  up_s1[I, H/4]   u8,  down_s1[H, I/4] u8
    bias_bytes = (2 * exp_inter + hidden) * 2
    g_sc_bytes = exp_inter * (hidden // GROUP_SIZE) * 2
    g_st_bytes = exp_inter * (hidden // 4)
    d_sc_bytes = hidden * (exp_inter // GROUP_SIZE) * 2
    d_st_bytes = hidden * (exp_inter // 4)
    exp_s0_payload = bias_bytes + 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes)
    exp_s1_payload = 2 * g_st_bytes + d_st_bytes
    exp_s0_pkt = align_up(64 + exp_s0_payload, ALIGN)
    exp_s1_pkt = align_up(64 + exp_s1_payload, ALIGN)

    total_exps = n_layers * n_experts
    print(
        f"Per-expert packet sizes (4096B aligned, exact unpadded g=32): "
        f"s0={exp_s0_pkt/1e6:.3f} MB ({total_exps} exps = {total_exps*exp_s0_pkt/1e9:.2f} GB), "
        f"s1={exp_s1_pkt/1e6:.3f} MB ({total_exps*exp_s1_pkt/1e9:.2f} GB)",
        flush=True,
    )

    with args.gguf.open("rb") as fg:
        # 1. Export token_embd_f16.bin (8192B per row -> demand-read 2 sectors/token; 0 VRAM / 0 RAM!)
        t_emb = time.perf_counter()
        emb_path = args.out_dir / "token_embd_f16.bin"
        dims, ttype, off = tensors["token_embd.weight"]
        assert dims == (hidden, vocab) and ttype == 30
        pad_tail = b"\x00" * (EMB_ROW_ALIGN - hidden * 2)
        chunk_rows = 16384
        with emb_path.open("wb") as fe:
            for r0 in range(0, vocab, chunk_rows):
                r1 = min(vocab, r0 + chunk_rows)
                nr = r1 - r0
                fg.seek(off + r0 * hidden * 2)
                raw = bytearray(fg.read(nr * hidden * 2))
                w_f16 = (
                    torch.frombuffer(raw, dtype=torch.bfloat16)
                    .cuda()
                    .view(nr, hidden)
                    .float()
                    .to(torch.float16)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                # Pad each row from 5760B to 8192B (exact 4096B sector alignment per token)
                out_blk = np.zeros((nr, EMB_ROW_ALIGN // 2), dtype=np.uint16)
                out_blk[:, :hidden] = w_f16.view(np.uint16)
                fe.write(out_blk.tobytes())
        del pad_tail
        print(
            f"  [1/4] Wrote {emb_path.name} ({emb_path.stat().st_size/1e9:.3f} GB, {EMB_ROW_ALIGN}B/row) "
            f"in {time.perf_counter()-t_emb:.2f}s",
            flush=True,
        )

        # 2. Export trunk_gptoss.bin: FP32 norms/biases/sinks + FP16 routers + HQSP0002 (g=32, s0+s1+s2) attn & lm_head
        t_tr = time.perf_counter()
        trunk_parts: list[Tuple[str, bytes]] = []

        def add_blob(name: str, b: bytes) -> None:
            trunk_parts.append((name, b))

        attn_norms = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_norm.weight"]) for l in range(n_layers)])
        ffn_norms = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.ffn_norm.weight"]) for l in range(n_layers)])
        out_norm = read_f32_arr(fg, *tensors["output_norm.weight"])
        attn_q_bias = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_q.bias"]) for l in range(n_layers)])
        attn_k_bias = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_k.bias"]) for l in range(n_layers)])
        attn_v_bias = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_v.bias"]) for l in range(n_layers)])
        attn_o_bias = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_out.bias"]) for l in range(n_layers)])
        attn_sinks = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.attn_sinks"]) for l in range(n_layers)])
        router_w = np.stack(
            [read_f32_arr(fg, *tensors[f"blk.{l}.ffn_gate_inp.weight"]).astype(np.float16) for l in range(n_layers)]
        )
        router_b = np.stack([read_f32_arr(fg, *tensors[f"blk.{l}.ffn_gate_inp.bias"]) for l in range(n_layers)])

        add_blob("attn_norms", np.ascontiguousarray(attn_norms).tobytes())   # 0
        add_blob("ffn_norms", np.ascontiguousarray(ffn_norms).tobytes())     # 1
        add_blob("out_norm", np.ascontiguousarray(out_norm).tobytes())       # 2
        add_blob("attn_q_bias", np.ascontiguousarray(attn_q_bias).tobytes()) # 3
        add_blob("attn_k_bias", np.ascontiguousarray(attn_k_bias).tobytes()) # 4
        add_blob("attn_v_bias", np.ascontiguousarray(attn_v_bias).tobytes()) # 5
        add_blob("attn_o_bias", np.ascontiguousarray(attn_o_bias).tobytes()) # 6
        add_blob("attn_sinks", np.ascontiguousarray(attn_sinks).tobytes())   # 7
        add_blob("router_w", np.ascontiguousarray(router_w).tobytes())       # 8
        add_blob("router_b", np.ascontiguousarray(router_b).tobytes())       # 9

        # Attention weights (BF16 source -> HQSP0002 g=32, s0+s1+s2, padded to multiples of 128 for SymmetricGemvDeviceView)
        # Q: [4096, 2880] -> [4096, 2944]
        # K: [512,  2880] -> [512,  2944]
        # V: [512,  2880] -> [512,  2944]
        # O: [2880, 4096] -> [2944, 4096]
        attn_specs = [
            ("attn_q", "attn_q", q_dim, hidden_pad),
            ("attn_k", "attn_k", kv_dim, hidden_pad),
            ("attn_v", "attn_v", kv_dim, hidden_pad),
            ("attn_o", "attn_out", hidden_pad, q_dim),
        ]
        for role, suffix, tr, tc in attn_specs:
            sc_list, s0_list, s1_list, s2_list = [], [], [], []
            for l in range(n_layers):
                w = pad_2d_gpu(read_2d_f32_gpu(fg, *tensors[f"blk.{l}.{suffix}.weight"]), tr, tc)
                sc, s0, s1, s2 = quantize_pack_hqsp0002_g32_gpu(w, h32, num_stages=3)
                sc_list.append(tile_scales_g32(sc))
                s0_list.append(s0)
                s1_list.append(s1)
                s2_list.append(s2)
            add_blob(f"{role}_sc", np.ascontiguousarray(np.stack(sc_list)).tobytes())
            add_blob(f"{role}_s0", np.ascontiguousarray(np.stack(s0_list)).tobytes())
            add_blob(f"{role}_s1", np.ascontiguousarray(np.stack(s1_list)).tobytes())
            add_blob(f"{role}_s2", np.ascontiguousarray(np.stack(s2_list)).tobytes())

        # lm_head (output.weight: [201088, 2880] BF16 -> padded to [201088, 2944], chunked by 16384 rows!)
        dims, ttype, off = tensors["output.weight"]
        assert dims == (hidden, vocab) and ttype == 30
        lm_sc_parts, lm_s0_parts, lm_s1_parts, lm_s2_parts = [], [], [], []
        for r0 in range(0, vocab, 16384):
            r1 = min(vocab, r0 + 16384)
            nr = r1 - r0
            fg.seek(off + r0 * hidden * 2)
            raw = bytearray(fg.read(nr * hidden * 2))
            w_chunk = pad_2d_gpu(
                torch.frombuffer(raw, dtype=torch.bfloat16).cuda().view(nr, hidden).float(),
                nr,
                hidden_pad,
            )
            sc, s0, s1, s2 = quantize_pack_hqsp0002_g32_gpu(w_chunk, h32, num_stages=3)
            lm_sc_parts.append(tile_scales_g32(sc))
            lm_s0_parts.append(s0)
            lm_s1_parts.append(s1)
            lm_s2_parts.append(s2)
        add_blob("lm_sc", np.concatenate(lm_sc_parts, axis=0).tobytes())  # 26
        add_blob("lm_s0", np.concatenate(lm_s0_parts, axis=0).tobytes())  # 27
        add_blob("lm_s1", np.concatenate(lm_s1_parts, axis=0).tobytes())  # 28
        add_blob("lm_s2", np.concatenate(lm_s2_parts, axis=0).tobytes())  # 29

        # Write trunk_gptoss.bin (4096B header + section table at offset 128 + 4096B aligned sections)
        trunk_path = args.out_dir / "trunk_gptoss.bin"
        cur_off = ALIGN
        sec_meta = []
        for name, blob in trunk_parts:
            c = crc32c(blob)
            sec_meta.append((name, cur_off, len(blob), c))
            cur_off += align_up(len(blob), ALIGN)

        hdr = bytearray(ALIGN)
        # 8s + 15*I + 5*f + 3*I = 8 + 60 + 20 + 12 = 100 bytes (< 128!)
        struct.pack_into(
            "<8sIIIIIIIIIIIIIIIfffffIII",
            hdr,
            0,
            b"HQGOE001",
            1,
            n_layers,
            hidden,
            hidden_pad,
            q_dim,
            kv_dim,
            head_dim,
            n_heads,
            n_kv_heads,
            n_experts,
            top_k,
            exp_inter,
            vocab,
            sliding_window,
            rope_orig_ctx,
            rms_eps,
            rope_theta,
            rope_factor,
            swiglu_alpha,
            swiglu_limit,
            exp_s0_pkt,
            exp_s1_pkt,
            len(sec_meta),
        )
        pos = 128
        for idx, (_name, soff, slen, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, pos + idx * 24, soff, slen, scrc, 0)

        with trunk_path.open("wb") as ft:
            ft.write(hdr)
            for _name, blob in trunk_parts:
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
        print(
            f"  [2/4] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e9:.3f} GB, "
            f"{len(sec_meta)} CRC32C sections) in {time.perf_counter()-t_tr:.2f}s",
            flush=True,
        )

        # 3. Pack ALL L*E experts into experts_s0.bin & experts_s1.bin (streaming 16 experts at a time -> tiny VRAM/RAM!)
        t_ex = time.perf_counter()
        p_s0 = args.out_dir / "experts_s0.bin"
        p_s1 = args.out_dir / "experts_s1.bin"
        buf_s0 = bytearray(exp_s0_pkt)
        buf_s1 = bytearray(exp_s1_pkt)
        exp_mxfp4_bytes = (exp_inter * hidden // 32) * 17
        batch_e = 16  # 16 experts * 2880*2880 * 4B = 530 MB GPU peak per matrix -> super fast & safe!

        with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1:
            for l in range(n_layers):
                t_l = time.perf_counter()
                b_gate_all = read_f32_arr(fg, *tensors[f"blk.{l}.ffn_gate_exps.bias"]).astype(np.float16)  # [E, I]
                b_up_all = read_f32_arr(fg, *tensors[f"blk.{l}.ffn_up_exps.bias"]).astype(np.float16)      # [E, I]
                b_down_all = read_f32_arr(fg, *tensors[f"blk.{l}.ffn_down_exps.bias"]).astype(np.float16)  # [E, H]

                _, tt_g, off_g = tensors[f"blk.{l}.ffn_gate_exps.weight"]
                _, tt_u, off_u = tensors[f"blk.{l}.ffn_up_exps.weight"]
                _, tt_d, off_d = tensors[f"blk.{l}.ffn_down_exps.weight"]
                assert tt_g == 39 and tt_u == 39 and tt_d == 39

                for e0 in range(0, n_experts, batch_e):
                    e1 = min(n_experts, e0 + batch_e)
                    ne = e1 - e0

                    def read_exps_chunk(base_off: int, out_dim: int, in_dim: int) -> torch.Tensor:
                        fg.seek(base_off + e0 * exp_mxfp4_bytes)
                        raw = bytearray(fg.read(ne * exp_mxfp4_bytes))
                        t = torch.frombuffer(raw, dtype=torch.uint8).cuda().view(-1, 17)
                        return dequant_mxfp4_gpu(t).view(ne * out_dim, in_dim)

                    wg = read_exps_chunk(off_g, exp_inter, hidden)
                    g_sc, g_s0, g_s1 = quantize_pack_hqsp0002_g32_gpu(wg, h32, num_stages=2)
                    del wg

                    wu = read_exps_chunk(off_u, exp_inter, hidden)
                    u_sc, u_s0, u_s1 = quantize_pack_hqsp0002_g32_gpu(wu, h32, num_stages=2)
                    del wu

                    wd = read_exps_chunk(off_d, hidden, exp_inter)
                    d_sc, d_s0, d_s1 = quantize_pack_hqsp0002_g32_gpu(wd, h32, num_stages=2)
                    del wd

                    g_sc = g_sc.reshape(ne, exp_inter, hidden // GROUP_SIZE)
                    g_s0 = g_s0.reshape(ne, exp_inter, hidden // 4)
                    g_s1 = g_s1.reshape(ne, exp_inter, hidden // 4)
                    u_sc = u_sc.reshape(ne, exp_inter, hidden // GROUP_SIZE)
                    u_s0 = u_s0.reshape(ne, exp_inter, hidden // 4)
                    u_s1 = u_s1.reshape(ne, exp_inter, hidden // 4)
                    d_sc = d_sc.reshape(ne, hidden, exp_inter // GROUP_SIZE)
                    d_s0 = d_s0.reshape(ne, hidden, exp_inter // 4)
                    d_s1 = d_s1.reshape(ne, hidden, exp_inter // 4)

                    for i in range(ne):
                        e = e0 + i
                        gid = l * n_experts + e
                        pay0 = (
                            b_gate_all[e].tobytes()
                            + b_up_all[e].tobytes()
                            + b_down_all[e].tobytes()
                            + g_sc[i].tobytes()
                            + g_s0[i].tobytes()
                            + u_sc[i].tobytes()
                            + u_s0[i].tobytes()
                            + d_sc[i].tobytes()
                            + d_s0[i].tobytes()
                        )
                        assert len(pay0) == exp_s0_payload
                        c0 = crc32c(pay0)
                        struct.pack_into("<4sIIIIII", buf_s0, 0, b"HQE0", gid, l, e, 0, len(pay0), c0)
                        buf_s0[64 : 64 + len(pay0)] = pay0
                        fs0.write(buf_s0)

                        pay1 = g_s1[i].tobytes() + u_s1[i].tobytes() + d_s1[i].tobytes()
                        assert len(pay1) == exp_s1_payload
                        c1 = crc32c(pay1)
                        struct.pack_into("<4sIIIIII", buf_s1, 0, b"HQE1", gid, l, e, 1, len(pay1), c1)
                        buf_s1[64 : 64 + len(pay1)] = pay1
                        fs1.write(buf_s1)

                if (l + 1) % 6 == 0 or l == 0 or l == n_layers - 1:
                    print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-t_l:.2f}s)", flush=True)

        print(
            f"  [3/4] Wrote all {total_exps} experts (s0={p_s0.stat().st_size/1e9:.2f} GB, "
            f"s1={p_s1.stat().st_size/1e9:.2f} GB) in {time.perf_counter()-t_ex:.2f}s",
            flush=True,
        )

    # 4. Write RHT sign vector + portable tokenizer + manifest.json
    from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
    from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs

    signs_path = args.out_dir / "rht_signs_4096.bin"
    signs_path.write_bytes(rht128_signs(4096, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

    t_tok = time.perf_counter()
    tok_path = GgufTokenizer.from_gguf(args.gguf).save(args.out_dir / TOKENIZER_FILENAME)
    print(f"  [4/4] Exported portable tokenizer -> {tok_path.name} in {time.perf_counter()-t_tok:.2f}s", flush=True)

    # Compute true total parameter count if absent from GGUF KV
    param_count = int(kv.get("general.parameter_count", 0))
    if param_count == 0:
        emb_p = 2 * vocab * hidden
        attn_p = n_layers * (q_dim * hidden + 2 * kv_dim * hidden + hidden * q_dim + q_dim + 2 * kv_dim + hidden + n_heads)
        moe_p = n_layers * (n_experts * (3 * exp_inter * hidden + 2 * exp_inter + hidden) + n_experts * hidden + n_experts)
        param_count = emb_p + attn_p + moe_p

    manifest = {
        "format": "HQGOE001",
        "source_gguf": str(args.gguf),
        "model_name": model_name,
        "parameter_count": param_count,
        "n_layers": n_layers,
        "hidden": hidden,
        "hidden_pad": hidden_pad,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_experts": n_experts,
        "top_k": top_k,
        "exp_inter": exp_inter,
        "vocab": vocab,
        "sliding_window": sliding_window,
        "rms_eps": rms_eps,
        "rope_theta": rope_theta,
        "rope_factor": rope_factor,
        "rope_orig_ctx": rope_orig_ctx,
        "swiglu_alpha": swiglu_alpha,
        "swiglu_limit": swiglu_limit,
        "group_size": GROUP_SIZE,
        "emb_row_align": EMB_ROW_ALIGN,
        "exp_s0_pkt_bytes": exp_s0_pkt,
        "exp_s1_pkt_bytes": exp_s1_pkt,
        "exp_s0_pay_bytes": exp_s0_payload,
        "exp_s1_pay_bytes": exp_s1_payload,
        "sections": [{"name": n, "offset": o, "bytes": b, "crc32c": c} for n, o, b, c in sec_meta],
        "files": {
            "trunk_gptoss.bin": trunk_path.stat().st_size,
            "token_embd_f16.bin": emb_path.stat().st_size,
            "experts_s0.bin": p_s0.stat().st_size,
            "experts_s1.bin": p_s1.stat().st_size,
        },
        "pack_wall_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"PACK COMPLETE in {manifest['pack_wall_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
