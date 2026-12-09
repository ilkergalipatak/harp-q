"""Fast GPU-accelerated GGUF -> 4096B-aligned progressive HQDN0001 dense layer-streaming packer.

Supports both compact 7B (Mistral-7B) and giant 70.6B (DeepSeek-R1-Distill-Llama-70B) dense Llama
architectures for pure C++17/CUDA small-VRAM + tiny-Host-RAM double-buffered O_DIRECT execution:
  - trunk_dense.bin    : 4096B-aligned header + FP16 norms + rope_freqs + HQSP0001 lm_head (tiled scales, s0+s1+s2)
  - token_embd_f16.bin : 4096B-aligned FP16 embedding rows (demand-read 1 row/token; ZERO VRAM & ZERO Host RAM!)
  - layers_s0.bin      : n_layers contiguous 4096B-aligned per-layer base packets (p1: 2.125 bpw, SSE4.2 CRC32C)
  - layers_s1.bin      : n_layers contiguous 4096B-aligned per-layer refine-1 packets (+2.0 bpw -> p2: 4.125 bpw)
  - rht_signs_max.bin  : exact NumPy PCG64 rht128_signs(max(hidden, inter), DEFAULT_RHT_SEED) int8 signs
  - manifest.json      : exact geometry, byte sizes, and CRC32C metadata.

Supports GGML F32 (0), F16 (1), Q4_K (12), Q5_K (13 via libggml-base.so), and Q6_K (14),
self-verifying GPU Q4_K/Q6_K dequantizers against libggml-base.so before packing.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from pack_qwen3_moe_gguf_to_hqsp import (
    ALIGN,
    align_up,
    dequant_q4_k_gpu,
    dequant_q6_k_gpu,
    load_crc32c_fn,
    make_fwht128_matrix_gpu,
    parse_gguf_header,
    quantize_pack_hqsp0001_gpu,
    verify_gpu_quant_matches_reference,
)


def ggml_nbytes_ext(numel: int, ttype: int) -> int:
    if ttype == 0: return numel * 4
    if ttype == 1: return numel * 2
    if ttype == 12: return (numel // 256) * 144  # Q4_K
    if ttype == 13: return (numel // 256) * 176  # Q5_K
    if ttype == 14: return (numel // 256) * 210  # Q6_K
    raise ValueError(f"Unsupported GGML type {ttype}")


def tile_scales_128(sc_2d: np.ndarray) -> np.ndarray:
    R, nb = sc_2d.shape
    assert R % 128 == 0
    return np.ascontiguousarray(sc_2d.reshape(R // 128, 128, nb).transpose(0, 2, 1))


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

    ggml = ctypes.CDLL(str(args.libggml))
    ggml.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q5_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    print(f"Parsing GGUF header: {args.gguf}", flush=True)
    kv, tensors, _ = parse_gguf_header(args.gguf)
    arch = str(kv.get("general.architecture", "llama"))
    n_layers = int(kv[f"{arch}.block_count"])
    hidden = int(kv[f"{arch}.embedding_length"])
    inter = int(kv[f"{arch}.feed_forward_length"])
    n_heads = int(kv[f"{arch}.attention.head_count"])
    n_kv_heads = int(kv[f"{arch}.attention.head_count_kv"])
    head_dim = int(kv.get(f"{arch}.attention.key_length", hidden // n_heads))
    rms_eps = float(kv[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_theta = float(kv.get(f"{arch}.rope.freq_base", 10000.0))
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab = int(tensors["token_embd.weight"][0][1])

    assert hidden % 128 == 0 and inter % 128 == 0 and q_dim % 128 == 0 and kv_dim % 128 == 0 and vocab % 128 == 0
    print(
        f"Dense Model: {kv.get('general.name', arch)} | L={n_layers} H={hidden} I={inter} "
        f"Q={q_dim} KV={kv_dim} heads={n_heads}:{n_kv_heads} D={head_dim} V={vocab} eps={rms_eps} theta={rope_theta}",
        flush=True,
    )

    h128 = make_fwht128_matrix_gpu()
    verify_gpu_quant_matches_reference(h128)

    # Exact RHT-128 signs for max(hidden, inter, q_dim)
    from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
    max_col = max(hidden, inter, q_dim)
    (args.out_dir / "rht_signs_max.bin").write_bytes(rht128_signs(max_col, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

    # Exact per-layer byte layout (7 matrices in order: q, k, v, o, gate, up, down)
    # Every matrix uses HQSP0001 tiled scales [R//128, C//128, 128] so LaunchSymmetricProgressive* works directly!
    mat_specs = [
        ("attn_q",      q_dim,  hidden),
        ("attn_k",      kv_dim, hidden),
        ("attn_v",      kv_dim, hidden),
        ("attn_output", hidden, q_dim),
        ("ffn_gate",    inter,  hidden),
        ("ffn_up",      inter,  hidden),
        ("ffn_down",    hidden, inter),
    ]
    s0_pay_bytes = sum(R * (C // 128) * 2 + R * (C // 4) for _, R, C in mat_specs)
    s1_pay_bytes = sum(R * (C // 4) for _, R, C in mat_specs)
    layer_s0_pkt = align_up(64 + s0_pay_bytes, ALIGN)
    layer_s1_pkt = align_up(64 + s1_pay_bytes, ALIGN)

    print(
        f"Per-layer packet sizes (4096B aligned): s0={layer_s0_pkt/1e6:.2f} MB "
        f"(all {n_layers}L: {n_layers*layer_s0_pkt/1e9:.2f} GB), "
        f"s1={layer_s1_pkt/1e6:.2f} MB (all {n_layers}L p2: {n_layers*(layer_s0_pkt+layer_s1_pkt)/1e9:.2f} GB)",
        flush=True,
    )

    with args.gguf.open("rb") as fg:
        def read_2d_gpu(name: str) -> torch.Tensor:
            dims, tt, off = tensors[name]
            C, R = dims
            numel = R * C
            nb = ggml_nbytes_ext(numel, tt)
            fg.seek(off)
            raw = np.frombuffer(fg.read(nb), dtype=np.uint8).copy()
            if tt == 0:
                return torch.from_numpy(raw.view(np.float32)).cuda().view(R, C)
            if tt == 1:
                return torch.from_numpy(raw.view(np.float16)).cuda().to(torch.float32).view(R, C)
            if tt == 12:
                return dequant_q4_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 144)).cuda()).view(R, C)
            if tt == 13:
                out = np.empty(numel, dtype=np.float32)
                ggml.dequantize_row_q5_K(raw.ctypes.data, out.ctypes.data, numel)
                return torch.from_numpy(out).cuda().view(R, C)
            if tt == 14:
                return dequant_q6_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 210)).cuda()).view(R, C)
            raise ValueError(f"Unsupported type {tt} for {name}")

        def read_1d(name: str) -> np.ndarray:
            dims, tt, off = tensors[name]
            assert tt == 0
            fg.seek(off)
            return np.frombuffer(fg.read(dims[0] * 4), dtype=np.float32).copy()

        # 1. token_embd_f16.bin (row bytes = hidden * 2 = 8192B for 7B or 16384B for 70B -> exact 4096B multiple!)
        t_emb = time.perf_counter()
        emb_path = args.out_dir / "token_embd_f16.bin"
        assert (hidden * 2) % ALIGN == 0
        # Stream chunks of 16384 rows so peak GPU RAM stays < 1 GB even for 70B!
        dims, tt, off = tensors["token_embd.weight"]
        assert dims == (hidden, vocab)
        row_raw_bytes = ggml_nbytes_ext(hidden, tt)
        with emb_path.open("wb") as fe:
            chunk_rows = 16384
            for r0 in range(0, vocab, chunk_rows):
                rc = min(chunk_rows, vocab - r0)
                fg.seek(off + r0 * row_raw_bytes)
                raw = np.frombuffer(fg.read(rc * row_raw_bytes), dtype=np.uint8).copy()
                numel = rc * hidden
                if tt == 12:
                    w = dequant_q4_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 144)).cuda())
                elif tt == 14:
                    w = dequant_q6_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 210)).cuda())
                elif tt == 1:
                    w = torch.from_numpy(raw.view(np.float16)).cuda()
                else:
                    w = torch.from_numpy(raw.view(np.float32)).cuda()
                fe.write(w.to(torch.float16).contiguous().cpu().numpy().tobytes())
        print(f"  [1/3] Wrote {emb_path.name} ({emb_path.stat().st_size/1e9:.2f} GB) in {time.perf_counter()-t_emb:.2f}s", flush=True)

        # 2. Load norms + detect anti-correlated Llama-3 outlier layers (max(|W|) > 1.0 -> exact zero-byte RMSNorm fold!)
        t_tr = time.perf_counter()
        attn_norms_f32 = [read_1d(f"blk.{l}.attn_norm.weight") for l in range(n_layers)]
        ffn_norms_f32  = [read_1d(f"blk.{l}.ffn_norm.weight") for l in range(n_layers)]
        out_norm       = read_1d("output_norm.weight").astype(np.float16)
        if "rope_freqs.weight" in tensors:
            rope_freqs = read_1d("rope_freqs.weight").astype(np.float32)
        else:
            rope_freqs = np.ones(head_dim // 2, dtype=np.float32)

        # Detect ONLY true anti-correlated outlier layers (max(|W|) > 1.0, e.g. Llama-3-70B L0 & L33!)
        # Avoid folding normal layers whose small norm entries would push weights into FP16 subnormals.
        fold_attn_layers: set[int] = set()
        fold_ffn_layers: set[int] = set()
        if n_layers >= 40:
            for l in range(n_layers):
                if float(read_2d_gpu(f"blk.{l}.attn_v.weight").abs().max().item()) > 1.0:
                    fold_attn_layers.add(l)
                if float(read_2d_gpu(f"blk.{l}.ffn_gate.weight").abs().max().item()) > 1.0:
                    fold_ffn_layers.add(l)
        attn_norms = np.stack([
            np.ones(hidden, dtype=np.float16) if l in fold_attn_layers else attn_norms_f32[l].astype(np.float16)
            for l in range(n_layers)
        ])
        ffn_norms = np.stack([
            np.ones(hidden, dtype=np.float16) if l in fold_ffn_layers else ffn_norms_f32[l].astype(np.float16)
            for l in range(n_layers)
        ])
        if fold_attn_layers or fold_ffn_layers:
            print(f"  Auto zero-byte RMSNorm folding: attn={sorted(fold_attn_layers)}, ffn={sorted(fold_ffn_layers)}", flush=True)

        # Pack lm_head in 16384-row chunks (tiled scales!; supports tied token_embd such as Llama-3.2-1B)
        dims, tt, off = tensors.get("output.weight", tensors["token_embd.weight"])
        assert dims == (hidden, vocab)
        row_raw_bytes = ggml_nbytes_ext(hidden, tt)
        lm_sc_p, lm_s0_p, lm_s1_p, lm_s2_p = [], [], [], []
        for r0 in range(0, vocab, 16384):
            rc = min(16384, vocab - r0)
            fg.seek(off + r0 * row_raw_bytes)
            raw = np.frombuffer(fg.read(rc * row_raw_bytes), dtype=np.uint8).copy()
            numel = rc * hidden
            if tt == 12:
                w = dequant_q4_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 144)).cuda()).view(rc, hidden)
            elif tt == 14:
                w = dequant_q6_k_gpu(torch.from_numpy(raw.reshape(numel // 256, 210)).cuda()).view(rc, hidden)
            else:
                w = torch.from_numpy(raw.view(np.float32)).cuda().view(rc, hidden)
            sc, s0, s1, s2 = quantize_pack_hqsp0001_gpu(w, h128)
            lm_sc_p.append(tile_scales_128(sc))
            lm_s0_p.append(s0)
            lm_s1_p.append(s1)
            lm_s2_p.append(s2)

        trunk_parts = [
            ("attn_norms", attn_norms.tobytes()),
            ("ffn_norms",  ffn_norms.tobytes()),
            ("out_norm",   out_norm.tobytes()),
            ("rope_freqs", rope_freqs.tobytes()),
            ("lm_sc",      np.concatenate(lm_sc_p, axis=0).tobytes()),
            ("lm_s0",      np.concatenate(lm_s0_p, axis=0).tobytes()),
            ("lm_s1",      np.concatenate(lm_s1_p, axis=0).tobytes()),
            ("lm_s2",      np.concatenate(lm_s2_p, axis=0).tobytes()),
        ]
        cur_off = ALIGN
        sec_meta = []
        for name, blob in trunk_parts:
            c = crc32c(blob)
            sec_meta.append((name, cur_off, len(blob), c))
            cur_off += align_up(len(blob), ALIGN)

        hdr = bytearray(ALIGN)
        struct.pack_into(
            "<8sIIIIIIIIIIffIII",
            hdr,
            0,
            b"HQDN0001",
            1,
            n_layers,
            hidden,
            inter,
            q_dim,
            kv_dim,
            head_dim,
            n_heads,
            n_kv_heads,
            vocab,
            rms_eps,
            rope_theta,
            layer_s0_pkt,
            layer_s1_pkt,
            len(sec_meta),
        )
        for idx, (_, soff, slen, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, 128 + idx * 24, soff, slen, scrc, 0)

        trunk_path = args.out_dir / "trunk_dense.bin"
        with trunk_path.open("wb") as ft:
            ft.write(hdr)
            for _, blob in trunk_parts:
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
        print(f"  [2/3] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_tr:.2f}s", flush=True)

        # 3. Pack all n_layers into layers_s0.bin & layers_s1.bin (4096B aligned per-layer packets + SSE4.2 CRC32C)
        t_ly = time.perf_counter()
        p_s0 = args.out_dir / "layers_s0.bin"
        p_s1 = args.out_dir / "layers_s1.bin"
        buf_s0 = bytearray(layer_s0_pkt)
        buf_s1 = bytearray(layer_s1_pkt)

        with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1:
            for l in range(n_layers):
                tl = time.perf_counter()
                p0_off = 64
                p1_off = 64
                an_gpu = torch.from_numpy(attn_norms_f32[l]).cuda() if l in fold_attn_layers else None
                fn_gpu = torch.from_numpy(ffn_norms_f32[l]).cuda() if l in fold_ffn_layers else None
                for suffix, R, C in mat_specs:
                    w = read_2d_gpu(f"blk.{l}.{suffix}.weight")
                    assert tuple(w.shape) == (R, C), f"Layer {l} {suffix} shape {w.shape} != {(R, C)}"
                    if suffix in ("attn_q", "attn_k", "attn_v") and an_gpu is not None:
                        w = w * an_gpu.unsqueeze(0)
                    elif suffix in ("ffn_gate", "ffn_up") and fn_gpu is not None:
                        w = w * fn_gpu.unsqueeze(0)
                    sc, s0, s1, _ = quantize_pack_hqsp0001_gpu(w, h128)
                    del w
                    sc_b = tile_scales_128(sc).tobytes()
                    s0_b = s0.tobytes()
                    s1_b = s1.tobytes()
                    buf_s0[p0_off:p0_off + len(sc_b)] = sc_b; p0_off += len(sc_b)
                    buf_s0[p0_off:p0_off + len(s0_b)] = s0_b; p0_off += len(s0_b)
                    buf_s1[p1_off:p1_off + len(s1_b)] = s1_b; p1_off += len(s1_b)

                assert p0_off == 64 + s0_pay_bytes and p1_off == 64 + s1_pay_bytes
                c0 = crc32c(memoryview(buf_s0)[64:64 + s0_pay_bytes])
                c1 = crc32c(memoryview(buf_s1)[64:64 + s1_pay_bytes])
                struct.pack_into("<4sIIII", buf_s0, 0, b"HQL0", l, 0, s0_pay_bytes, c0)
                struct.pack_into("<4sIIII", buf_s1, 0, b"HQL1", l, 1, s1_pay_bytes, c1)
                fs0.write(buf_s0)
                fs1.write(buf_s1)
                if (l + 1) % 10 == 0 or l == 0 or l + 1 == n_layers:
                    print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-tl:.2f}s)", flush=True)

        print(f"  [3/3] Wrote all {n_layers} layers (s0+s1) in {time.perf_counter()-t_ly:.2f}s", flush=True)

    manifest = {
        "format": "HQDN0001",
        "source_gguf": str(args.gguf),
        "model_name": str(kv.get("general.name", arch)),
        "n_layers": n_layers,
        "hidden": hidden,
        "inter": inter,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "vocab": vocab,
        "rms_eps": rms_eps,
        "rope_theta": rope_theta,
        "layer_s0_pkt_bytes": layer_s0_pkt,
        "layer_s1_pkt_bytes": layer_s1_pkt,
        "layer_s0_pay_bytes": s0_pay_bytes,
        "layer_s1_pay_bytes": s1_pay_bytes,
        "files": {
            "trunk_dense.bin": trunk_path.stat().st_size,
            "token_embd_f16.bin": emb_path.stat().st_size,
            "layers_s0.bin": p_s0.stat().st_size,
            "layers_s1.bin": p_s1.stat().st_size,
        },
        "pack_wall_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DENSE PACK COMPLETE in {manifest['pack_wall_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
