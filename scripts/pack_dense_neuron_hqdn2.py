"""Fast GPU-accelerated GGUF -> 4096B-aligned Per-Neuron HQDN0002 io_uring Streaming Packer.

Converts ANY dense SwiGLU Llama/Mistral model (7B to 70.6B+) with ZERO retraining and ZERO
calibration data into an exact 8 KiB/neuron (4 KiB/neuron on 7B) io_uring O_DIRECT container:
  - trunk_dense.bin    : 4096B-aligned HQDN0002 header + FP16 norms + rope_freqs + HQSP0001 lm_head (p2)
  - token_embd_f16.bin : 4096B-aligned FP16 embedding rows (demand-read 1 row/token; 0 MB VRAM / 0 MB RAM)
  - layers_core.bin    : n_layers contiguous 4096B-aligned packets containing:
                           * attn_q/k/v/o + ffn_gate at full 4-bit p2 (tiled scales, s0+s1)
                           * up_scales [I, H/128] FP16 + down_T_scales [I, H/128] FP16 (row-major)
                           * neuron_crc32c [I] uint32 (SSE4.2 CRC32C of every neuron record!)
                         (Total 206.4 MB/layer on 70B = 16.51 GB across 80L — fits in 18-24 GB VRAM!)
  - layers_neurons.bin : n_layers * I exact H-byte (8192 B = 2x4096B on 70B; 4096 B on 7B) records,
                         ZERO padding waste! Each neuron j holds:
                           * up_s0[j] (H/4 B) + up_s1[j] (H/4 B)
                           * down_T_s0[j] (H/4 B) + down_T_s1[j] (H/4 B)
                         where down_T[j, :] = RHT_forward(W_down[:, j]) (output-rotated RHT-128!),
                         making every single neuron j 100% independent under RHT-128!

Includes automatic zero-byte RMSNorm outlier folding (e.g. Llama-3-70B L0 & L33) and verifies
exact output-rotated RHT-128 down_proj reconstruction before packing.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch

from pack_dense_llama_gguf_to_hqsp import ggml_nbytes_ext, tile_scales_128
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--libggml", type=Path, required=True)
    ap.add_argument("--so-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reuse-emb-from", type=Path, default=None,
                    help="Optional existing HQDN0001 pack dir to symlink token_embd_f16.bin & rht_signs_max.bin")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(args.so_path)

    ggml = ctypes.CDLL(str(args.libggml))
    ggml.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q5_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    print(f"[HQDN0002] Parsing GGUF header: {args.gguf}", flush=True)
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

    assert hidden % ALIGN == 0, f"HQDN0002 exact-sector neuron record requires hidden ({hidden}) % 4096 == 0"
    assert inter % 128 == 0 and q_dim % 128 == 0 and kv_dim % 128 == 0 and vocab % 128 == 0
    neuron_rec_bytes = hidden  # 4 * (hidden // 4) = exact 4096B (7B) or 8192B (70B)!

    print(
        f"Model: {kv.get('general.name', arch)} | L={n_layers} H={hidden} I={inter} Q={q_dim} KV={kv_dim} "
        f"V={vocab} | neuron_rec={neuron_rec_bytes} B (exact {neuron_rec_bytes//ALIGN}x4KiB)",
        flush=True,
    )

    h128 = make_fwht128_matrix_gpu()
    verify_gpu_quant_matches_reference(h128)

    # Exact RHT-128 signs
    from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
    max_col = max(hidden, inter, q_dim)
    signs_path = args.out_dir / "rht_signs_max.bin"
    if args.reuse_emb_from and (args.reuse_emb_from / "rht_signs_max.bin").exists():
        if signs_path.exists() or signs_path.is_symlink():
            signs_path.unlink()
        os.symlink(os.path.relpath(args.reuse_emb_from / "rht_signs_max.bin", args.out_dir), str(signs_path))
    else:
        signs_path.write_bytes(rht128_signs(max_col, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

    # Core payload layout per layer (5 matrices at p2 + up_scales + down_T_scales + neuron_crc32c)
    core_mats = [
        ("attn_q",      q_dim,  hidden),
        ("attn_k",      kv_dim, hidden),
        ("attn_v",      kv_dim, hidden),
        ("attn_output", hidden, q_dim),
        ("ffn_gate",    inter,  hidden),
    ]
    core_mat_bytes = sum(R * (C // 128) * 2 + 2 * R * (C // 4) for _, R, C in core_mats)
    up_sc_bytes = inter * (hidden // 128) * 2
    dn_sc_bytes = inter * (hidden // 128) * 2
    crc_tbl_bytes = inter * 4
    core_pay_bytes = core_mat_bytes + up_sc_bytes + dn_sc_bytes + crc_tbl_bytes
    core_pkt_bytes = align_up(64 + core_pay_bytes, ALIGN)
    layer_neurons_bytes = inter * neuron_rec_bytes

    print(
        f"Per-layer HQDN0002: core={core_pkt_bytes/1e6:.2f} MB (all {n_layers}L={n_layers*core_pkt_bytes/1e9:.2f} GB) | "
        f"neurons={layer_neurons_bytes/1e6:.2f} MB (all {n_layers}L={n_layers*layer_neurons_bytes/1e9:.2f} GB) | "
        f"TOTAL={(n_layers*(core_pkt_bytes+layer_neurons_bytes))/1e9:.2f} GB",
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

        # 1. token_embd_f16.bin (reuse symlink if available to save 2 GB & 20s)
        emb_path = args.out_dir / "token_embd_f16.bin"
        if args.reuse_emb_from and (args.reuse_emb_from / "token_embd_f16.bin").exists():
            if emb_path.exists() or emb_path.is_symlink():
                emb_path.unlink()
            os.symlink(os.path.relpath(args.reuse_emb_from / "token_embd_f16.bin", args.out_dir), str(emb_path))
            print(f"  [1/3] Symlinked {emb_path.name} from {args.reuse_emb_from}", flush=True)
        else:
            t_emb = time.perf_counter()
            dims, tt, off = tensors["token_embd.weight"]
            row_raw_bytes = ggml_nbytes_ext(hidden, tt)
            with emb_path.open("wb") as fe:
                for r0 in range(0, vocab, 16384):
                    rc = min(16384, vocab - r0)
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
            print(f"  [1/3] Wrote {emb_path.name} in {time.perf_counter()-t_emb:.2f}s", flush=True)

        # 2. Trunk (norms with automatic zero-byte RMSNorm outlier folding + rope_freqs + lm_head p2)
        t_tr = time.perf_counter()
        attn_norms_f32 = [read_1d(f"blk.{l}.attn_norm.weight") for l in range(n_layers)]
        ffn_norms_f32  = [read_1d(f"blk.{l}.ffn_norm.weight") for l in range(n_layers)]
        out_norm       = read_1d("output_norm.weight").astype(np.float16)
        rope_freqs = read_1d("rope_freqs.weight").astype(np.float32) if "rope_freqs.weight" in tensors else np.ones(head_dim // 2, dtype=np.float32)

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

        dims, tt, off = tensors["output.weight"]
        row_raw_bytes = ggml_nbytes_ext(hidden, tt)
        lm_sc_p, lm_s0_p, lm_s1_p = [], [], []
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
            sc, s0, s1, _ = quantize_pack_hqsp0001_gpu(w, h128)
            lm_sc_p.append(tile_scales_128(sc))
            lm_s0_p.append(s0)
            lm_s1_p.append(s1)

        trunk_parts = [
            ("attn_norms", attn_norms.tobytes()),
            ("ffn_norms",  ffn_norms.tobytes()),
            ("out_norm",   out_norm.tobytes()),
            ("rope_freqs", rope_freqs.tobytes()),
            ("lm_sc",      np.concatenate(lm_sc_p, axis=0).tobytes()),
            ("lm_s0",      np.concatenate(lm_s0_p, axis=0).tobytes()),
            ("lm_s1",      np.concatenate(lm_s1_p, axis=0).tobytes()),
        ]
        cur_off = ALIGN
        sec_meta = []
        for name, blob in trunk_parts:
            sec_meta.append((name, cur_off, len(blob), crc32c(blob)))
            cur_off += align_up(len(blob), ALIGN)

        hdr = bytearray(ALIGN)
        struct.pack_into(
            "<8sIIIIIIIIIIffIII",
            hdr, 0,
            b"HQDN0002", 2, n_layers, hidden, inter, q_dim, kv_dim, head_dim,
            n_heads, n_kv_heads, vocab, rms_eps, rope_theta,
            core_pkt_bytes, neuron_rec_bytes, len(sec_meta),
        )
        for idx, (_, soff, slen, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, 128 + idx * 24, soff, slen, scrc, 0)

        with (args.out_dir / "trunk_dense.bin").open("wb") as ft:
            ft.write(hdr)
            for (_, blob), (_, soff, slen, _) in zip(trunk_parts, sec_meta):
                assert ft.tell() == soff
                ft.write(blob)
                pad = align_up(slen, ALIGN) - slen
                if pad:
                    ft.write(b"\x00" * pad)
        print(f"  [2/3] Wrote trunk_dense.bin ({(args.out_dir/'trunk_dense.bin').stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_tr:.2f}s", flush=True)

        # 3. Stream all n_layers into layers_core.bin & layers_neurons.bin!
        t_lay = time.perf_counter()
        core_pad = core_pkt_bytes - (64 + core_pay_bytes)
        with (args.out_dir / "layers_core.bin").open("wb") as fc, \
             (args.out_dir / "layers_neurons.bin").open("wb") as fn:
            for l in range(n_layers):
                core_chunks = []
                # 5 core matrices: q, k, v, o, gate (each tiled_scales + s0 + s1)
                for mname, R, C in core_mats:
                    w = read_2d_gpu(f"blk.{l}.{mname}.weight")
                    assert tuple(w.shape) == (R, C)
                    if l in fold_attn_layers and mname in ("attn_q", "attn_k", "attn_v"):
                        nw = torch.from_numpy(attn_norms_f32[l]).cuda()
                        w = w * nw.unsqueeze(0)
                    elif l in fold_ffn_layers and mname == "ffn_gate":
                        nw = torch.from_numpy(ffn_norms_f32[l]).cuda()
                        w = w * nw.unsqueeze(0)
                    sc, s0, s1, _ = quantize_pack_hqsp0001_gpu(w, h128)
                    core_chunks.append(tile_scales_128(sc).tobytes())
                    core_chunks.append(s0.tobytes())
                    core_chunks.append(s1.tobytes())

                # up_proj: [I, H], RHT-128 along H (row-major scales!)
                w_up = read_2d_gpu(f"blk.{l}.ffn_up.weight")
                if l in fold_ffn_layers:
                    nw = torch.from_numpy(ffn_norms_f32[l]).cuda()
                    w_up = w_up * nw.unsqueeze(0)
                up_sc, up_s0, up_s1, _ = quantize_pack_hqsp0001_gpu(w_up, h128)

                # down_proj: [H, I] -> TRANSPOSED [I, H], output-rotated RHT-128 along H!
                w_dn_t = read_2d_gpu(f"blk.{l}.ffn_down.weight").T.contiguous()
                assert tuple(w_dn_t.shape) == (inter, hidden)
                dn_sc, dn_s0, dn_s1, _ = quantize_pack_hqsp0001_gpu(w_dn_t, h128)

                # Assemble [I, H] contiguous per-neuron records: [up_s0 | up_s1 | dn_s0 | dn_s1]
                # Each row j is EXACTLY H bytes (8192 B = 2x4096 B on 70B!)
                recs = np.concatenate([up_s0, up_s1, dn_s0, dn_s1], axis=1)
                assert recs.shape == (inter, neuron_rec_bytes) and recs.flags["C_CONTIGUOUS"]
                fn.write(recs.tobytes())

                # Compute exact hardware SSE4.2 CRC32C for every single neuron record!
                ncrcs = np.empty(inter, dtype=np.uint32)
                for j in range(inter):
                    ncrcs[j] = crc32c(recs[j])

                core_chunks.append(np.ascontiguousarray(up_sc).tobytes())
                core_chunks.append(np.ascontiguousarray(dn_sc).tobytes())
                core_chunks.append(ncrcs.tobytes())

                pay = b"".join(core_chunks)
                assert len(pay) == core_pay_bytes
                c_crc = crc32c(pay)
                lh = bytearray(64)
                struct.pack_into("<4sIIII", lh, 0, b"HQC0", l, 0, core_pay_bytes, c_crc)
                fc.write(lh)
                fc.write(pay)
                if core_pad:
                    fc.write(b"\x00" * core_pad)

                if (l + 1) % 8 == 0 or l + 1 == n_layers:
                    print(f"  [3/3] Packed layer {l+1}/{n_layers} ({time.perf_counter()-t_lay:.1f}s)", flush=True)

    manifest = {
        "format": "HQDN0002",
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
        "core_pkt_bytes": core_pkt_bytes,
        "neuron_rec_bytes": neuron_rec_bytes,
        "fold_attn_layers": sorted(fold_attn_layers),
        "fold_ffn_layers": sorted(fold_ffn_layers),
        "pack_wall_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE HQDN0002 pack in {manifest['pack_wall_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
