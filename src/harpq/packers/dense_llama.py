"""Fast GPU-accelerated GGUF / BF16 .safetensors -> 4096B-aligned progressive HQDN0001 dense layer-streaming packer.

Supports both compact 1B-8B (Llama-3.2-1B, Mistral-7B, DeepSeek-R1-8B) and giant 70.6B
(DeepSeek-R1-Distill-Llama-70B) dense architectures for pure C++17/CUDA small-VRAM + tiny-Host-RAM
double-buffered O_DIRECT execution:
  - trunk_dense.bin    : 4096B-aligned header + FP16 norms + rope_freqs + HQSP0001 lm_head (tiled scales, s0+s1+s2)
  - token_embd_f16.bin : 4096B-aligned FP16 embedding rows (demand-read 1 row/token; ZERO VRAM & ZERO Host RAM!)
  - layers_s0.bin      : n_layers contiguous 4096B-aligned per-layer base packets (p1: 2.125 bpw, SSE4.2 CRC32C)
  - layers_s1.bin      : n_layers contiguous 4096B-aligned per-layer refine-1 packets (+2.0 bpw -> p2: 4.125 bpw)
  - rht_signs_max.bin  : exact NumPy PCG64 rht128_signs(max(hidden, inter, q_dim), DEFAULT_RHT_SEED) int8 signs
  - tokenizer.hqtok.json : portable tokenizer (extracted automatically for --safetensors)
  - manifest.json      : exact geometry, byte sizes, and CRC32C metadata.

Supports:
  - Direct single-pass BF16/FP16/F32 HF ``.safetensors`` (zero double-quantization, zero libggml, CPU or CUDA)
  - GGML F32 (0), F16 (1), Q4_K (12), Q5_K (13 via libggml-base.so), and Q6_K (14)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.safetensors_io import SafetensorsIndex

from .qwen4_moe import ALIGN, VALID_SCALE_MODES, GpuQuantizer, align_up, load_crc32c_fn, tile_scales_128

# HQDN0001 v2 architecture extension flags (stored at trunk header offset 72..128; 0 for v1 Llama/Mistral)
DENSE_FLAG_NORMED_EMBED = 1 << 0       # Weightless RMSNorm applied to token embeddings after lookup
DENSE_FLAG_POST_ATTN_MLP_NORM = 1 << 1  # Sections 8 & 9 hold post_attn_norms & post_ffn_norms (post_norm_eps)
DENSE_FLAG_QK_NORM_NOSCALE = 1 << 2    # Weightless per-head QK-Norm (rms_eps) + Q *= qk_scale_factor
DENSE_FLAG_ATTN_GATE_PROJ = 1 << 3     # 8th per-layer matrix self_attn.gate_proj [q_dim, hidden] -> attn *= sigmoid(gate)
DENSE_FLAG_SLIDING_NOPE = 1 << 4       # Hybrid SWA+RoPE local layers / full+NoPE global layers (period/offset)
DENSE_FLAG_LOGIT_SOFTCAP = 1 << 5      # logits = softcap * tanh(logits * (output_multiplier / softcap))

DENSE_EXT_V2_OFFSET = 72               # Byte offset inside trunk page 0 (DenseTrunkHeader ends at 68, SectionEntry starts at 128)
DENSE_EXT_V2_FMT = "<IIIIIIffffIIII"   # 56 bytes: 6x u32 + 4x f32 + 4x u32 reserved -> 72 + 56 = 128


def infer_sliding_nope_pattern(
    n_layers: int,
    layer_types: list[str] | None,
    layer_rope_theta: list[float] | None,
) -> tuple[int, int, list[bool]]:
    """Infer periodic global/NoPE pattern ``(period, offset, is_global_mask)`` from HF config."""
    is_global = [False] * n_layers
    if layer_types and len(layer_types) == n_layers:
        is_global = [str(t) == "full_attention" for t in layer_types]
    elif layer_rope_theta and len(layer_rope_theta) == n_layers:
        is_global = [float(t) == 0.0 for t in layer_rope_theta]
    else:
        return 0, 0, [True] * n_layers

    if all(is_global) or not any(is_global):
        return 0, 0, is_global

    global_idxs = [i for i, g in enumerate(is_global) if g]
    if len(global_idxs) == 1:
        period = n_layers
        offset = global_idxs[0]
    else:
        diffs = {global_idxs[k + 1] - global_idxs[k] for k in range(len(global_idxs) - 1)}
        if len(diffs) != 1:
            raise ValueError(
                f"Non-periodic global attention layer indices {global_idxs} are not supported by HQDN0001 v2"
            )
        period = next(iter(diffs))
        offset = global_idxs[0] % period

    for i in range(n_layers):
        expected = (i % period) == offset
        if is_global[i] != expected:
            raise ValueError(
                f"Layer {i} attention pattern mismatch (got global={is_global[i]}, expected period={period} offset={offset})"
            )
    return period, offset, is_global


def ggml_nbytes_ext(numel: int, ttype: int) -> int:
    if ttype == 0:
        return numel * 4
    if ttype == 1:
        return numel * 2
    if ttype == 12:
        return (numel // 256) * 144  # Q4_K
    if ttype == 13:
        return (numel // 256) * 176  # Q5_K
    if ttype == 14:
        return (numel // 256) * 210  # Q6_K
    raise ValueError(f"Unsupported GGML type {ttype}")


def compute_llama3_rope_freqs(
    head_dim: int,
    rope_theta: float,
    rope_scaling: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Compute per-pair RoPE frequency divisors matching ``harpq_run_dense_stream.cu`` (freq = base_freq / rope_freqs[i])."""
    half = head_dim // 2
    freqs = np.ones(half, dtype=np.float32)
    if not isinstance(rope_scaling, dict):
        return freqs
    rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
    if rtype == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_f = float(rope_scaling.get("low_freq_factor", 1.0))
        high_f = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192))
        low_wavelen = old_ctx / low_f
        high_wavelen = old_ctx / high_f
        for i in range(half):
            inv_freq = rope_theta ** (-2.0 * i / float(head_dim))
            wavelen = 2.0 * math.pi / inv_freq
            if wavelen < high_wavelen:
                scaled = inv_freq
            elif wavelen > low_wavelen:
                scaled = inv_freq / factor
            else:
                smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
                scaled = (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
            freqs[i] = np.float32(inv_freq / scaled)
    elif rtype == "linear":
        factor = float(rope_scaling.get("factor", 1.0))
        if factor > 0.0:
            freqs.fill(np.float32(factor))
    return freqs


def permute_rope_split_to_interleaved(w, n_heads: int, head_dim: int):
    """Permute HF split-half Q/K projection [n_heads * head_dim, hidden] to interleaved RoPE order."""
    rows, hidden = int(w.shape[0]), int(w.shape[1])
    assert rows == n_heads * head_dim, f"Expected {n_heads * head_dim} rows, got {rows}"
    half = head_dim // 2
    if isinstance(w, np.ndarray):
        return np.ascontiguousarray(
            w.reshape(n_heads, 2, half, hidden).transpose(0, 2, 1, 3).reshape(rows, hidden)
        )
    return w.view(n_heads, 2, half, hidden).permute(0, 2, 1, 3).contiguous().view(rows, hidden)


def pack_dense_safetensors(
    model_dir: Path,
    out_dir: Path,
    so_path: Optional[Path] = None,
    use_cuda: bool = True,
    scale_mode: str = "mse",
) -> dict:
    """Direct single-pass BF16/FP16/F32 HF .safetensors -> 4096B-aligned HQDN0001 packer (zero double-quantization)."""
    t0 = time.perf_counter()
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_SCALE_MODES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(so_path)

    print(f"[HQDN0001-BF16] Indexing safetensors checkpoint: {model_dir}", flush=True)
    st = SafetensorsIndex(model_dir)
    try:
        cfg = st.config
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        arch = str(tc.get("model_type") or cfg.get("model_type") or "llama").lower()
        is_muse = arch in ("muse_glimmer", "muse_glimmer_text") or str(cfg.get("model_type", "")).lower() == "muse_glimmer"
        n_layers = int(tc["num_hidden_layers"])
        hidden = int(tc["hidden_size"])
        inter = int(tc["intermediate_size"])
        n_heads = int(tc["num_attention_heads"])
        n_kv_heads = int(tc.get("num_key_value_heads", n_heads))
        head_dim = int(tc.get("head_dim", hidden // n_heads))
        rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
        layer_rope_theta = tc.get("layer_rope_theta") if isinstance(tc.get("layer_rope_theta"), list) else []
        layer_types = tc.get("layer_types") if isinstance(tc.get("layer_types"), list) else []
        default_rope_theta = next((float(t) for t in layer_rope_theta if float(t) > 0.0), 10000.0)
        rope_theta = float(tc.get("rope_theta", rope_params.get("rope_theta", default_rope_theta)))
        rope_scaling = tc.get("rope_scaling") or (
            rope_params if str(rope_params.get("rope_type", "default")).lower() not in ("", "default") else None
        )
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim

        # Auto-detect multimodal text backbone prefix (e.g. Muse-Glimmer uses model.language_model.*)
        if st.has("model.language_model.embed_tokens.weight"):
            lm_prefix = "model.language_model."
        elif st.has("model.embed_tokens.weight"):
            lm_prefix = "model."
        else:
            raise KeyError(
                f"Missing model.embed_tokens.weight / model.language_model.embed_tokens.weight in {st.model_dir}"
            )
        emb_name = f"{lm_prefix}embed_tokens.weight"
        emb_shape = st.shape(emb_name)
        vocab = int(emb_shape[0])
        vocab_padded = align_up(vocab, 128)
        assert int(emb_shape[1]) == hidden, f"embed_tokens shape {emb_shape} != hidden={hidden}"
        assert hidden % 128 == 0 and inter % 128 == 0 and q_dim % 128 == 0 and kv_dim % 128 == 0

        has_attn_gate = st.has(f"{lm_prefix}layers.0.self_attn.gate_proj.weight")
        has_post_ffn = st.has(f"{lm_prefix}layers.0.post_feedforward_layernorm.weight")
        sliding_window = int(tc.get("sliding_window") or 0)
        global_period, global_offset, is_global_mask = infer_sliding_nope_pattern(
            n_layers, layer_types, layer_rope_theta
        )
        post_norm_eps = float(tc.get("post_norm_eps", rms_eps))
        qk_scale_factor = float(tc.get("qk_scale_factor", 1.0))
        output_multiplier = float(tc.get("output_multiplier", 1.0))
        logit_softcap = float(tc.get("final_logit_softcapping") or 0.0)

        arch_flags = 0
        if is_muse:
            arch_flags |= DENSE_FLAG_NORMED_EMBED | DENSE_FLAG_QK_NORM_NOSCALE
        if has_post_ffn:
            arch_flags |= DENSE_FLAG_POST_ATTN_MLP_NORM
        if has_attn_gate:
            arch_flags |= DENSE_FLAG_ATTN_GATE_PROJ
        if sliding_window > 0 and global_period > 0:
            arch_flags |= DENSE_FLAG_SLIDING_NOPE
        if logit_softcap > 0.0:
            arch_flags |= DENSE_FLAG_LOGIT_SOFTCAP

        use_v2 = (arch_flags != 0) or (vocab_padded != vocab)
        trunk_version = 2 if use_v2 else 1
        emb_row_align = align_up(hidden * 2, ALIGN) if use_v2 else (hidden * 2)

        if not is_muse and (
            st.has(f"{lm_prefix}layers.0.self_attn.q_proj.bias") or st.has(f"{lm_prefix}layers.0.self_attn.q_norm.weight")
        ):
            print(
                "  [WARN] Checkpoint includes QKV biases or QK-norms; HQDN0001 v1 dense stream runtime omits those terms.",
                flush=True,
            )

        model_name = str(cfg.get("_name_or_path") or st.model_dir.name)
        if "/" in model_name:
            model_name = model_name.rsplit("/", 1)[-1]
        if not model_name or model_name.startswith("."):
            cand = out_dir.name
            for suf in ("_pack", "-pack"):
                if cand.lower().endswith(suf) and len(cand) > len(suf):
                    cand = cand[: -len(suf)]
            model_name = cand if (cand and not cand.startswith(".")) else arch

        print(
            f"[HQDN0001-BF16 v{trunk_version}] Dense Model: {model_name} ({arch}) | L={n_layers} H={hidden} I={inter} "
            f"Q={q_dim} KV={kv_dim} heads={n_heads}:{n_kv_heads} D={head_dim} V={vocab}"
            + (f" (padded {vocab_padded})" if vocab_padded != vocab else "")
            + f" eps={rms_eps} theta={rope_theta}"
            + (f" flags=0x{arch_flags:x} swa={sliding_window} global={global_offset}/{global_period}" if use_v2 else ""),
            flush=True,
        )

        quant = GpuQuantizer(use_cuda=use_cuda, scale_mode=scale_mode)
        quant.self_verify()

        # Portable tokenizer
        tok_path = out_dir / TOKENIZER_FILENAME
        GgufTokenizer.from_hf_dir(st.model_dir).save(tok_path)

        max_col = max(hidden, inter, q_dim)
        (out_dir / "rht_signs_max.bin").write_bytes(rht128_signs(max_col, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

        mat_specs = [
            ("self_attn.q_proj", q_dim, hidden),
            ("self_attn.k_proj", kv_dim, hidden),
            ("self_attn.v_proj", kv_dim, hidden),
            ("self_attn.o_proj", hidden, q_dim),
            ("mlp.gate_proj", inter, hidden),
            ("mlp.up_proj", inter, hidden),
            ("mlp.down_proj", hidden, inter),
        ]
        if has_attn_gate:
            mat_specs.append(("self_attn.gate_proj", q_dim, hidden))
        s0_pay_bytes = sum(R * (C // 128) * 2 + R * (C // 4) for _, R, C in mat_specs)
        s1_pay_bytes = sum(R * (C // 4) for _, R, C in mat_specs)
        layer_s0_pkt = align_up(64 + s0_pay_bytes, ALIGN)
        layer_s1_pkt = align_up(64 + s1_pay_bytes, ALIGN)

        # 1. token_embd_f16.bin (v2 pads each row to 4096B emb_row_align so O_DIRECT works for non-4096B rows like H=6656!)
        t_emb = time.perf_counter()
        emb_path = out_dir / "token_embd_f16.bin"
        total_emb_bytes = 0
        raw_row_bytes = hidden * 2
        pad_tail = emb_row_align - raw_row_bytes
        with emb_path.open("wb") as fe:
            for _r0, chunk_f32 in st.iter_rows_f32(emb_name, chunk_rows=16384):
                f16_blk = np.ascontiguousarray(chunk_f32.astype(np.float16))
                if pad_tail > 0:
                    nr = f16_blk.shape[0]
                    out_blk = np.zeros((nr, emb_row_align), dtype=np.uint8)
                    out_blk[:, :raw_row_bytes] = f16_blk.view(np.uint8).reshape(nr, raw_row_bytes)
                    b = out_blk.tobytes()
                else:
                    b = f16_blk.tobytes()
                fe.write(b)
                total_emb_bytes += len(b)
            pad = align_up(total_emb_bytes, ALIGN) - total_emb_bytes
            if pad:
                fe.write(b"\x00" * pad)
        print(
            f"  [1/3] Wrote {emb_path.name} ({emb_path.stat().st_size/1e9:.3f} GB, row_align={emb_row_align}B) "
            f"in {time.perf_counter()-t_emb:.2f}s",
            flush=True,
        )

        # 2. Norms + rope_freqs + lm_head -> trunk_dense.bin
        t_tr = time.perf_counter()
        norm_bias = 1.0 if is_muse else 0.0  # MuseGlimmerTextCenteredRMSNorm uses (1.0 + weight) for all 4 per-layer norms
        attn_norms_f32 = [st.read_f32(f"{lm_prefix}layers.{l}.input_layernorm.weight") + norm_bias for l in range(n_layers)]
        if has_post_ffn:
            ffn_norms_f32 = [
                st.read_f32(f"{lm_prefix}layers.{l}.pre_feedforward_layernorm.weight") + norm_bias
                for l in range(n_layers)
            ]
            post_attn_norms_f32 = [
                st.read_f32(f"{lm_prefix}layers.{l}.post_attention_layernorm.weight") + norm_bias
                for l in range(n_layers)
            ]
            post_ffn_norms_f32 = [
                st.read_f32(f"{lm_prefix}layers.{l}.post_feedforward_layernorm.weight") + norm_bias
                for l in range(n_layers)
            ]
        else:
            ffn_norms_f32 = [
                st.read_f32(f"{lm_prefix}layers.{l}.post_attention_layernorm.weight") + norm_bias
                for l in range(n_layers)
            ]
            post_attn_norms_f32 = []
            post_ffn_norms_f32 = []
        # NOTE: Final model norm is standard non-centered MuseGlimmerRMSNorm / LlamaRMSNorm!
        out_norm = st.read_f32(f"{lm_prefix}norm.weight").astype(np.float16)
        rope_freqs = compute_llama3_rope_freqs(head_dim, rope_theta, rope_scaling)

        fold_attn_layers: set[int] = set()
        fold_ffn_layers: set[int] = set()
        if n_layers >= 40:
            for l in range(n_layers):
                v_w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.self_attn.v_proj.weight", use_cuda=quant._use_cuda)
                v_max = float(np.max(np.abs(v_w))) if isinstance(v_w, np.ndarray) else float(v_w.abs().max().item())
                del v_w
                if v_max > 1.0:
                    fold_attn_layers.add(l)
                g_w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.mlp.gate_proj.weight", use_cuda=quant._use_cuda)
                g_max = float(np.max(np.abs(g_w))) if isinstance(g_w, np.ndarray) else float(g_w.abs().max().item())
                del g_w
                if g_max > 1.0:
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

        lm_name = "lm_head.weight" if st.has("lm_head.weight") else emb_name
        assert st.shape(lm_name) == (vocab, hidden), f"lm_head shape {st.shape(lm_name)}"
        lm_sc_p, lm_s0_p, lm_s1_p, lm_s2_p = [], [], [], []
        for _r0, w_sub in st.iter_rows_f32(lm_name, chunk_rows=16384):
            rem = w_sub.shape[0] % 128
            if rem != 0:
                pad_r = 128 - rem
                w_sub = np.pad(w_sub, ((0, pad_r), (0, 0)), mode="constant", constant_values=0.0)
            sc, s0, s1, s2 = quant.quantize_hqsp0001(w_sub, stages=3)
            lm_sc_p.append(tile_scales_128(sc))
            lm_s0_p.append(s0)
            lm_s1_p.append(s1)
            lm_s2_p.append(s2)

        trunk_parts = [
            ("attn_norms", np.ascontiguousarray(attn_norms).tobytes()),
            ("ffn_norms", np.ascontiguousarray(ffn_norms).tobytes()),
            ("out_norm", np.ascontiguousarray(out_norm).tobytes()),
            ("rope_freqs", np.ascontiguousarray(rope_freqs).tobytes()),
            ("lm_sc", np.concatenate(lm_sc_p, axis=0).tobytes()),
            ("lm_s0", np.concatenate(lm_s0_p, axis=0).tobytes()),
            ("lm_s1", np.concatenate(lm_s1_p, axis=0).tobytes()),
            ("lm_s2", np.concatenate(lm_s2_p, axis=0).tobytes()),
        ]
        if has_post_ffn:
            post_attn_norms = np.stack([w.astype(np.float16) for w in post_attn_norms_f32])
            post_ffn_norms = np.stack([w.astype(np.float16) for w in post_ffn_norms_f32])
            trunk_parts.append(("post_attn_norms", np.ascontiguousarray(post_attn_norms).tobytes()))
            trunk_parts.append(("post_ffn_norms", np.ascontiguousarray(post_ffn_norms).tobytes()))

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
            trunk_version,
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
        if use_v2:
            struct.pack_into(
                DENSE_EXT_V2_FMT,
                hdr,
                DENSE_EXT_V2_OFFSET,
                arch_flags,
                vocab_padded,
                emb_row_align,
                sliding_window,
                global_period,
                global_offset,
                post_norm_eps,
                qk_scale_factor,
                output_multiplier,
                logit_softcap,
                0,
                0,
                0,
                0,
            )
        for idx_s, (_, soff, slen, scrc) in enumerate(sec_meta):
            struct.pack_into("<QQII", hdr, 128 + idx_s * 24, soff, slen, scrc, 0)

        trunk_path = out_dir / "trunk_dense.bin"
        with trunk_path.open("wb") as ft:
            ft.write(hdr)
            for _, blob in trunk_parts:
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
        print(f"  [2/3] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_tr:.2f}s", flush=True)

        # 3. Pack all n_layers into layers_s0.bin & layers_s1.bin
        t_ly = time.perf_counter()
        p_s0 = out_dir / "layers_s0.bin"
        p_s1 = out_dir / "layers_s1.bin"
        buf_s0 = bytearray(layer_s0_pkt)
        buf_s1 = bytearray(layer_s1_pkt)

        with p_s0.open("wb") as fs0, p_s1.open("wb") as fs1:
            for l in range(n_layers):
                tl = time.perf_counter()
                p0_off = 64
                p1_off = 64
                an_vec = None
                fn_vec = None
                if l in fold_attn_layers:
                    an_vec = (
                        quant._torch.from_numpy(attn_norms_f32[l]).cuda().unsqueeze(0)
                        if quant._use_cuda
                        else attn_norms_f32[l][None, :]
                    )
                if l in fold_ffn_layers:
                    fn_vec = (
                        quant._torch.from_numpy(ffn_norms_f32[l]).cuda().unsqueeze(0)
                        if quant._use_cuda
                        else ffn_norms_f32[l][None, :]
                    )
                layer_uses_rope = not (bool(arch_flags & DENSE_FLAG_SLIDING_NOPE) and is_global_mask[l])

                for suffix, R, C in mat_specs:
                    w = st.read_f32_gpu_or_np(f"{lm_prefix}layers.{l}.{suffix}.weight", use_cuda=quant._use_cuda)
                    assert tuple(w.shape) == (R, C), f"Layer {l} {suffix} shape {w.shape} != {(R, C)}"
                    if layer_uses_rope and suffix == "self_attn.q_proj":
                        w = permute_rope_split_to_interleaved(w, n_heads, head_dim)
                    elif layer_uses_rope and suffix == "self_attn.k_proj":
                        w = permute_rope_split_to_interleaved(w, n_kv_heads, head_dim)
                    if suffix in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj") and an_vec is not None:
                        w = w * an_vec
                    elif suffix in ("mlp.gate_proj", "mlp.up_proj") and fn_vec is not None:
                        w = w * fn_vec
                    sc, s0, s1, _ = quant.quantize_hqsp0001(w, stages=2)
                    del w
                    sc_b = tile_scales_128(sc).tobytes()
                    s0_b = s0.tobytes()
                    s1_b = s1.tobytes()
                    buf_s0[p0_off : p0_off + len(sc_b)] = sc_b; p0_off += len(sc_b)
                    buf_s0[p0_off : p0_off + len(s0_b)] = s0_b; p0_off += len(s0_b)
                    buf_s1[p1_off : p1_off + len(s1_b)] = s1_b; p1_off += len(s1_b)

                assert p0_off == 64 + s0_pay_bytes and p1_off == 64 + s1_pay_bytes
                c0 = crc32c(memoryview(buf_s0)[64 : 64 + s0_pay_bytes])
                c1 = crc32c(memoryview(buf_s1)[64 : 64 + s1_pay_bytes])
                struct.pack_into("<4sIIII", buf_s0, 0, b"HQL0", l, 0, s0_pay_bytes, c0)
                struct.pack_into("<4sIIII", buf_s1, 0, b"HQL1", l, 1, s1_pay_bytes, c1)
                fs0.write(buf_s0)
                fs1.write(buf_s1)
                if (l + 1) % 10 == 0 or l == 0 or l + 1 == n_layers:
                    print(f"    Layer {l+1:2d}/{n_layers} packed ({time.perf_counter()-tl:.2f}s)", flush=True)

        print(f"  [3/3] Wrote all {n_layers} layers (s0+s1) in {time.perf_counter()-t_ly:.2f}s", flush=True)

        n_global_layers = sum(1 for g in is_global_mask if g) if (arch_flags & DENSE_FLAG_SLIDING_NOPE) else n_layers
        n_local_layers = n_layers - n_global_layers
        manifest = {
            "format": "HQDN0001",
            "version": trunk_version,
            "source_gguf": None,
            "source_safetensors": str(st.model_dir),
            "source_precision": "bf16_safetensors",
            "scale_mode": scale_mode,
            "model_name": model_name,
            "architecture": arch,
            "arch_flags": arch_flags,
            "n_layers": n_layers,
            "n_global_layers": n_global_layers,
            "n_local_layers": n_local_layers,
            "hidden": hidden,
            "inter": inter,
            "q_dim": q_dim,
            "kv_dim": kv_dim,
            "head_dim": head_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "vocab": vocab,
            "vocab_padded": vocab_padded,
            "emb_row_align": emb_row_align,
            "rms_eps": rms_eps,
            "post_norm_eps": post_norm_eps,
            "rope_theta": rope_theta,
            "sliding_window": sliding_window,
            "global_layer_period": global_period,
            "global_layer_offset": global_offset,
            "qk_scale_factor": qk_scale_factor,
            "output_multiplier": output_multiplier,
            "final_logit_softcapping": logit_softcap,
            "has_attn_gate": has_attn_gate,
            "layer_s0_pkt_bytes": layer_s0_pkt,
            "layer_s1_pkt_bytes": layer_s1_pkt,
            "layer_s0_pay_bytes": s0_pay_bytes,
            "layer_s1_pay_bytes": s1_pay_bytes,
            "files": {
                "trunk_dense.bin": trunk_path.stat().st_size,
                "token_embd_f16.bin": emb_path.stat().st_size,
                "layers_s0.bin": p_s0.stat().st_size,
                "layers_s1.bin": p_s1.stat().st_size,
                TOKENIZER_FILENAME: tok_path.stat().st_size,
            },
            "pack_wall_s": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[HQDN0001-BF16] DENSE PACK COMPLETE in {manifest['pack_wall_s']}s -> {out_dir}", flush=True)
        return manifest
    finally:
        st.close()


def _pack_dense_gguf(gguf_path: Path, libggml_path: Path, so_path: Path, out_dir: Path) -> None:
    import torch  # type: ignore

    from .qwen3_moe import (
        dequant_q4_k_gpu,
        dequant_q6_k_gpu,
        make_fwht128_matrix_gpu,
        parse_gguf_header,
        quantize_pack_hqsp0001_gpu,
        verify_gpu_quant_matches_reference,
    )

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    crc32c = load_crc32c_fn(so_path)

    ggml = ctypes.CDLL(str(libggml_path))
    ggml.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q5_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_q6_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    print(f"Parsing GGUF header: {gguf_path}", flush=True)
    kv, tensors, _ = parse_gguf_header(gguf_path)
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

    max_col = max(hidden, inter, q_dim)
    (out_dir / "rht_signs_max.bin").write_bytes(rht128_signs(max_col, DEFAULT_RHT_SEED).astype(np.int8).tobytes())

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

    with gguf_path.open("rb") as fg:
        def read_2d_gpu(name: str):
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

        # 1. token_embd_f16.bin
        t_emb = time.perf_counter()
        emb_path = out_dir / "token_embd_f16.bin"
        assert (hidden * 2) % ALIGN == 0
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

        # 2. Load norms + detect anti-correlated Llama-3 outlier layers
        t_tr = time.perf_counter()
        attn_norms_f32 = [read_1d(f"blk.{l}.attn_norm.weight") for l in range(n_layers)]
        ffn_norms_f32  = [read_1d(f"blk.{l}.ffn_norm.weight") for l in range(n_layers)]
        out_norm       = read_1d("output_norm.weight").astype(np.float16)
        if "rope_freqs.weight" in tensors:
            rope_freqs = read_1d("rope_freqs.weight").astype(np.float32)
        else:
            rope_freqs = np.ones(head_dim // 2, dtype=np.float32)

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

        trunk_path = out_dir / "trunk_dense.bin"
        with trunk_path.open("wb") as ft:
            ft.write(hdr)
            for _, blob in trunk_parts:
                ft.write(blob)
                pad = align_up(len(blob), ALIGN) - len(blob)
                if pad:
                    ft.write(b"\x00" * pad)
        print(f"  [2/3] Wrote {trunk_path.name} ({trunk_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_tr:.2f}s", flush=True)

        # 3. Pack all n_layers into layers_s0.bin & layers_s1.bin
        t_ly = time.perf_counter()
        p_s0 = out_dir / "layers_s0.bin"
        p_s1 = out_dir / "layers_s1.bin"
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
        "source_gguf": str(gguf_path),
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
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DENSE PACK COMPLETE in {manifest['pack_wall_s']}s -> {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack dense Llama/Mistral (GGUF or BF16 .safetensors) into 4096B-aligned HQDN0001"
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--gguf", type=Path, default=None)
    src_grp.add_argument("--safetensors", type=Path, default=None)
    ap.add_argument("--libggml", type=Path, default=None)
    ap.add_argument("--so-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scale-mode", choices=VALID_SCALE_MODES, default="mse", help="Per-group scale selection: mse (MSE-optimal clipping + LS) or absmax")
    ap.add_argument("--cpu", action="store_true", help="Force CPU packing without CUDA (safetensors only)")
    args = ap.parse_args()
    if args.safetensors is not None:
        pack_dense_safetensors(
            model_dir=args.safetensors,
            out_dir=args.out_dir,
            so_path=args.so_path,
            use_cuda=not args.cpu,
            scale_mode=args.scale_mode,
        )
    else:
        if args.libggml is None or args.so_path is None:
            ap.error("--libggml and --so-path are required when packing from --gguf")
        _pack_dense_gguf(args.gguf, args.libggml, args.so_path, args.out_dir)


if __name__ == "__main__":
    main()
