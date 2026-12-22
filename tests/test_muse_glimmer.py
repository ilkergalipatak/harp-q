"""Deterministic end-to-end tests for Meta Muse-Glimmer-1.5-30B (HQDN0001 v2) support in HARP-Q.

Covers:
  1. Safetensors discovery (`inspect_safetensors_dir`) and Hub vision-only shard skipping (`select_safetensors_shards`).
  2. Single-pass BF16-MSE packing (`pack_dense_safetensors`) into backward-compatible `HQDN0001` v2:
     - `model.language_model.*` prefix & vision tensor exclusion
     - 4096B-aligned padded embedding rows (`emb_row_align`)
     - Non-128-multiple `vocab` (`320 -> 384` padded `lm_head`)
     - 10 CRC32C-verified trunk sections (including centered `post_attn_norms` & `post_ffn_norms`)
     - 8th per-layer attention gate matrix (`self_attn.gate_proj`)
     - 3:1 interleaved sliding-window + RoPE vs full + NoPE pattern
  3. Exact deterministic CPU NumPy parity between official `MuseGlimmerTextModel` FP32 reference and unpacked
     `HQDN0001` v2 pack at `p1` (2-bit) and `p2` (4-bit), including ring-buffered SWA wrap-around over 10 tokens.
  4. Full-scale 30B (52L, H=6656, 13 global / 39 SWA-2048) VRAM & 256K-context `plan_execution` validation.
  5. Muse-Glimmer tokenizer (`from_hf_dir`, `detect_chat_style`, `stop_token_ids`, `<|eom|>` preservation)
     and streaming ATEM XML tool-calling + `to=self` / `to=commentary` / `to=user` parser.
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from harpq.gguf_tokenizer import GgufTokenizer
from harpq.hadamard_rotation import fwht128
from harpq.hub import HubFileEntry, classify_hf_files, select_safetensors_shards
from harpq.model_runtime import (
    GpuDevice,
    HostResources,
    inspect_model_pack,
    plan_execution,
    verify_model_pack,
)
from harpq.packers.dense_llama import (
    DENSE_EXT_V2_FMT,
    DENSE_EXT_V2_OFFSET,
    DENSE_FLAG_ATTN_GATE_PROJ,
    DENSE_FLAG_LOGIT_SOFTCAP,
    DENSE_FLAG_NORMED_EMBED,
    DENSE_FLAG_POST_ATTN_MLP_NORM,
    DENSE_FLAG_QK_NORM_NOSCALE,
    DENSE_FLAG_SLIDING_NOPE,
    pack_dense_safetensors,
    permute_rope_split_to_interleaved,
)
from harpq.safetensors_io import inspect_safetensors_dir
from harpq.tool_calling import (
    ToolCallStreamParser,
    build_tool_aware_prompt,
    detect_tool_family,
    parse_output_to_structured,
)


def _write_bf16_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a standard BF16 .safetensors file using pure NumPy."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u32 = f32.view(np.uint32)
        # Round-to-nearest-even float32 -> bfloat16
        lsb = (u32 >> 16) & np.uint32(1)
        bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
        raw = bf16.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _bf16_roundtrip(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    return (bf16.astype(np.uint32) << 16).view(np.float32).reshape(f32.shape)


def _build_synthetic_muse_glimmer_dir(root: Path, seed: int = 2026) -> tuple[Path, dict[str, np.ndarray], dict[str, Any]]:
    """Create a realistic sharded tiny MuseGlimmerForConditionalGeneration HF checkpoint."""
    rng = np.random.default_rng(seed)
    n_layers = 4
    hidden = 256
    inter = 512
    n_heads = 4
    n_kv_heads = 2
    head_dim = 64
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab = 320  # Intentionally NOT a multiple of 128 -> exercises vocab_padded = 384!
    sliding_window = 6
    rms_eps = 1e-5
    post_norm_eps = 1e-8
    rope_theta = 500000.0
    qk_scale = 3.87
    out_mult = 0.19611613513818404
    softcap = 20.0

    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    layer_rope_theta = [rope_theta, rope_theta, rope_theta, 0.0]

    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "_name_or_path": "meta-models/Muse-Glimmer-1.5-30B-TinyTest",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": n_layers,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": rms_eps,
            "post_norm_eps": post_norm_eps,
            "sliding_window": sliding_window,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "rope_parameters": {"rope_type": "default", "rope_theta": rope_theta},
            "qk_scale_factor": qk_scale,
            "output_multiplier": out_mult,
            "final_logit_softcapping": softcap,
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "pad_token_id": 10,
            "bos_token_id": 0,
            "eos_token_id": 1,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 128,
            "num_hidden_layers": 2,
        },
    }

    text_tensors: dict[str, np.ndarray] = {}
    scale = 0.08
    text_tensors["model.language_model.embed_tokens.weight"] = rng.normal(0, 0.35, (vocab, hidden)).astype(np.float32)
    text_tensors["model.language_model.norm.weight"] = (1.0 + rng.normal(0, 0.05, (hidden,))).astype(np.float32)
    text_tensors["lm_head.weight"] = rng.normal(0, 0.12, (vocab, hidden)).astype(np.float32)

    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        # Centered RMSNorm weights are initialized near 0 (effective scale = 1.0 + w)
        text_tensors[f"{p}.input_layernorm.weight"] = rng.normal(0, 0.08, (hidden,)).astype(np.float32)
        text_tensors[f"{p}.post_attention_layernorm.weight"] = rng.normal(0, 0.08, (hidden,)).astype(np.float32)
        text_tensors[f"{p}.pre_feedforward_layernorm.weight"] = rng.normal(0, 0.08, (hidden,)).astype(np.float32)
        text_tensors[f"{p}.post_feedforward_layernorm.weight"] = rng.normal(0, 0.08, (hidden,)).astype(np.float32)
        text_tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0, scale, (q_dim, hidden)).astype(np.float32)
        text_tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0, scale, (kv_dim, hidden)).astype(np.float32)
        text_tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0, scale, (kv_dim, hidden)).astype(np.float32)
        text_tensors[f"{p}.self_attn.gate_proj.weight"] = rng.normal(0, scale, (q_dim, hidden)).astype(np.float32)
        text_tensors[f"{p}.self_attn.o_proj.weight"] = rng.normal(0, scale, (hidden, q_dim)).astype(np.float32)
        text_tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, scale, (inter, hidden)).astype(np.float32)
        text_tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0, scale, (inter, hidden)).astype(np.float32)
        text_tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0, scale, (hidden, inter)).astype(np.float32)

    vision_tensors = {
        "model.vision_tower.patch_embed.weight": rng.normal(0, 0.05, (128, 3, 4, 4)).astype(np.float32),
        "model.vision_adapter.proj.weight": rng.normal(0, 0.05, (hidden, 128)).astype(np.float32),
        "model.vision_projection.weight": rng.normal(0, 0.05, (hidden, hidden)).astype(np.float32),
    }

    root.mkdir(parents=True, exist_ok=True)
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    _write_bf16_safetensors(root / shard1, text_tensors)
    _write_bf16_safetensors(root / shard2, vision_tensors)

    weight_map = {k: shard1 for k in text_tensors}
    weight_map.update({k: shard2 for k in vision_tensors})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Minimal HF tokenizer.json + tokenizer_config.json matching Muse-Glimmer special tokens
    special_toks = [
        "<|begin_of_text|>",  # 0
        "<|end_of_text|>",    # 1
        "<|start|>",          # 2
        "<|message|>",        # 3
        "<|eot|>",            # 4
        "<|eom|>",            # 5
        "<|patch|>",          # 6
        "<|video|>",          # 7
    ]
    base_vocab = {f"tok{i}": i + len(special_toks) for i in range(vocab - len(special_toks))}
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": idx, "content": s, "special": True} for idx, s in enumerate(special_toks)
        ],
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": base_vocab, "merges": []},
    }
    tok_cfg = {
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|end_of_text|>",
        "add_bos_token": False,
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    # Return BF16-rounded tensors so FP32 reference reflects exact on-disk weights!
    bf16_ref = {k: _bf16_roundtrip(v) for k, v in text_tensors.items()}
    return root, bf16_ref, config


def _rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    out = x32 * inv
    if w is not None:
        out = out * w.astype(np.float32)
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x32 = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x32))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _apply_rope_split_half(x: np.ndarray, pos_ids: np.ndarray, rope_theta: float) -> np.ndarray:
    """Exact HF split-half RoPE matching modeling_muse_glimmer.py."""
    # x: [T, n_heads, head_dim]
    T, _nh, D = x.shape
    half = D // 2
    inv_freq = rope_theta ** (-2.0 * np.arange(half, dtype=np.float32) / float(D))
    angles = pos_ids[:, None].astype(np.float32) * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _apply_rope_interleaved(x: np.ndarray, pos_ids: np.ndarray, rope_theta: float, rope_freqs: np.ndarray) -> np.ndarray:
    """Exact HARP-Q interleaved RoPE matching harpq_run_dense_stream.cu."""
    T, nh, D = x.shape
    half = D // 2
    base_freq = rope_theta ** (-2.0 * np.arange(half, dtype=np.float32) / float(D))
    freq = base_freq / rope_freqs.astype(np.float32)
    angles = pos_ids[:, None].astype(np.float32) * freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    pairs = x.reshape(T, nh, half, 2)
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    out = np.empty_like(pairs)
    out[..., 0] = x0 * cos - x1 * sin
    out[..., 1] = x0 * sin + x1 * cos
    return out.reshape(T, nh, D)


def _reference_muse_glimmer_forward(
    token_ids: list[int],
    weights: dict[str, np.ndarray],
    tc: dict[str, Any],
) -> np.ndarray:
    """Exact FP32 forward pass following modeling_muse_glimmer.py verbatim."""
    T = len(token_ids)
    pos_ids = np.arange(T, dtype=np.int32)
    L = int(tc["num_hidden_layers"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    D = int(tc["head_dim"])
    gqa = n_heads // n_kv
    eps = float(tc["rms_norm_eps"])
    post_eps = float(tc["post_norm_eps"])
    sw = int(tc["sliding_window"])
    qk_scale = float(tc["qk_scale_factor"])
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])
    attn_scale = D ** -0.5

    # 1. MuseGlimmerTextNormedEmbedding: lookup + weightless RMSNorm
    emb_w = weights["model.language_model.embed_tokens.weight"]
    h = _rmsnorm(emb_w[token_ids], None, eps)

    for l in range(L):
        p = f"model.language_model.layers.{l}"
        is_local = tc["layer_types"][l] == "sliding_attention"
        theta = float(tc["layer_rope_theta"][l])

        residual = h
        hn = _rmsnorm(h, 1.0 + weights[f"{p}.input_layernorm.weight"], eps)

        q = (hn @ weights[f"{p}.self_attn.q_proj.weight"].T).reshape(T, n_heads, D)
        k = (hn @ weights[f"{p}.self_attn.k_proj.weight"].T).reshape(T, n_kv, D)
        v = (hn @ weights[f"{p}.self_attn.v_proj.weight"].T).reshape(T, n_kv, D)
        gate = hn @ weights[f"{p}.self_attn.gate_proj.weight"].T

        q = _rmsnorm(q, None, eps) * qk_scale
        k = _rmsnorm(k, None, eps)
        if theta > 0.0:
            q = _apply_rope_split_half(q, pos_ids, theta)
            k = _apply_rope_split_half(k, pos_ids, theta)

        attn_out = np.zeros((T, n_heads, D), dtype=np.float32)
        for t in range(T):
            t0 = max(0, t - sw + 1) if is_local else 0
            for qh in range(n_heads):
                kvh = qh // gqa
                scores = (k[t0 : t + 1, kvh, :] @ q[t, qh, :]) * attn_scale
                scores -= np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                attn_out[t, qh, :] = probs @ v[t0 : t + 1, kvh, :]

        attn_flat = attn_out.reshape(T, n_heads * D) * _sigmoid(gate)
        o_out = attn_flat @ weights[f"{p}.self_attn.o_proj.weight"].T
        o_out = _rmsnorm(o_out, 1.0 + weights[f"{p}.post_attention_layernorm.weight"], post_eps)
        h = residual + o_out

        residual = h
        hn2 = _rmsnorm(h, 1.0 + weights[f"{p}.pre_feedforward_layernorm.weight"], eps)
        g_mlp = hn2 @ weights[f"{p}.mlp.gate_proj.weight"].T
        u_mlp = hn2 @ weights[f"{p}.mlp.up_proj.weight"].T
        mlp_out = (_silu(g_mlp) * u_mlp) @ weights[f"{p}.mlp.down_proj.weight"].T
        mlp_out = _rmsnorm(mlp_out, 1.0 + weights[f"{p}.post_feedforward_layernorm.weight"], post_eps)
        h = residual + mlp_out

    # Final norm is NON-centered MuseGlimmerRMSNorm!
    h = _rmsnorm(h, weights["model.language_model.norm.weight"], eps)
    logits = h @ weights["lm_head.weight"].T
    logits = softcap * np.tanh((logits * out_mult) / softcap)
    return logits


def _unpack_hqsp0001_matrix(
    scales_tiled: np.ndarray,
    s0_bytes: bytes,
    s1_bytes: bytes | None,
    R: int,
    C: int,
    rht_signs: np.ndarray,
    prefix: int,
) -> np.ndarray:
    """Exact CPU dequantizer for tiled-scale HQSP0001 progressive matrices (p1 or p2) + inverse RHT-128."""
    G = C // 128
    # Untile scales: tile_scales_128 maps [R, G] -> [R//128, G, 128] -> reshape back to [R, G]
    sc = scales_tiled.reshape(R // 128, G, 128).transpose(0, 2, 1).reshape(R, G).astype(np.float32)

    def _unpack_2bit(raw: bytes) -> np.ndarray:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(R, C // 4)
        out = np.empty((R, C), dtype=np.int32)
        out[:, 0::4] = arr & 3
        out[:, 1::4] = (arr >> 2) & 3
        out[:, 2::4] = (arr >> 4) & 3
        out[:, 3::4] = (arr >> 6) & 3
        return out

    q = _unpack_2bit(s0_bytes)
    if prefix == 1:
        # Exact HQSP0001 mid-riser 2-bit: levels {-3, -1, +1, +3} * scale
        val = 2.0 * q.astype(np.float32) - 3.0
    else:
        assert s1_bytes is not None
        q1 = _unpack_2bit(s1_bytes)
        # Exact HQSP0001 progressive 2+2-bit: (2*q0 - 3) + (2*q1 - 3) / 4 = (2*q4 - 15) / 4
        q4 = (q << 2) | q1
        val = (2.0 * q4.astype(np.float32) - 15.0) / 4.0

    w_rot = val.reshape(R, G, 128) * sc[:, :, None]
    w_rot = w_rot.reshape(R, C)
    # Inverse RHT-128: FWHT is self-inverse, followed by multiplying by signs
    w_unrot = fwht128(w_rot.reshape(R, G, 128)).reshape(R, C).astype(np.float32) * rht_signs[:C].astype(np.float32)[None, :]
    return w_unrot


def _run_unpacked_hqdn0001_v2_forward(
    pack_dir: Path,
    token_ids: list[int],
    prefix: int = 2,
    prefill_chunk: int = 4,
    override_fp32_weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Exact CPU mirror of harpq_run_dense_stream.cu v2 execution (including circular SWA KV ring!)."""
    with (pack_dir / "trunk_dense.bin").open("rb") as ft:
        hdr = ft.read(4096)
        (
            magic, ver, L, H, I, Q, KV, D, n_heads, n_kv, V,
            rms_eps, rope_theta, s0_pkt, s1_pkt, n_sec,
        ) = struct.unpack_from("<8sIIIIIIIIIIffIII", hdr, 0)
        assert magic == b"HQDN0001" and ver == 2
        (
            flags, V_pad, emb_row_align, sw, g_per, g_off,
            post_eps, qk_scale, out_mult, softcap,
            _r0, _r1, _r2, _r3,
        ) = struct.unpack_from(DENSE_EXT_V2_FMT, hdr, DENSE_EXT_V2_OFFSET)
        secs: list[bytes] = []
        for sidx in range(n_sec):
            soff, slen, _scrc, _ = struct.unpack_from("<QQII", hdr, 128 + sidx * 24)
            ft.seek(soff)
            secs.append(ft.read(slen))

    attn_norms = np.frombuffer(secs[0], dtype=np.float16).reshape(L, H).astype(np.float32)
    ffn_norms = np.frombuffer(secs[1], dtype=np.float16).reshape(L, H).astype(np.float32)
    out_norm = np.frombuffer(secs[2], dtype=np.float16).reshape(H).astype(np.float32)
    rope_freqs = np.frombuffer(secs[3], dtype=np.float32).reshape(D // 2)
    lm_sc = np.frombuffer(secs[4], dtype=np.float16)
    lm_s0 = secs[5]
    lm_s1 = secs[6]
    post_attn_norms = np.frombuffer(secs[8], dtype=np.float16).reshape(L, H).astype(np.float32)
    post_ffn_norms = np.frombuffer(secs[9], dtype=np.float16).reshape(L, H).astype(np.float32)

    rht_signs = np.frombuffer((pack_dir / "rht_signs_max.bin").read_bytes(), dtype=np.int8)
    has_attn_gate = bool(flags & DENSE_FLAG_ATTN_GATE_PROJ)
    if override_fp32_weights is not None:
        lm_w = override_fp32_weights["lm_head.weight"]
    else:
        lm_w_padded = _unpack_hqsp0001_matrix(lm_sc, lm_s0, lm_s1, V_pad, H, rht_signs, prefix=2)
        lm_w = lm_w_padded[:V, :]

    # Unpack layer weights once
    mat_dims = [
        ("q", Q, H), ("k", KV, H), ("v", KV, H), ("o", H, Q),
        ("gate", I, H), ("up", I, H), ("down", H, I),
    ]
    if has_attn_gate:
        mat_dims.append(("attn_gate", Q, H))

    layer_weights: list[dict[str, np.ndarray]] = []
    if override_fp32_weights is not None:
        for l in range(L):
            p = f"model.language_model.layers.{l}"
            is_local = bool(flags & DENSE_FLAG_SLIDING_NOPE) and ((l % g_per) != g_off)
            q_w = override_fp32_weights[f"{p}.self_attn.q_proj.weight"]
            k_w = override_fp32_weights[f"{p}.self_attn.k_proj.weight"]
            if is_local:
                q_w = permute_rope_split_to_interleaved(q_w, n_heads, D)
                k_w = permute_rope_split_to_interleaved(k_w, n_kv, D)
            layer_weights.append(
                {
                    "q": q_w,
                    "k": k_w,
                    "v": override_fp32_weights[f"{p}.self_attn.v_proj.weight"],
                    "o": override_fp32_weights[f"{p}.self_attn.o_proj.weight"],
                    "gate": override_fp32_weights[f"{p}.mlp.gate_proj.weight"],
                    "up": override_fp32_weights[f"{p}.mlp.up_proj.weight"],
                    "down": override_fp32_weights[f"{p}.mlp.down_proj.weight"],
                    "attn_gate": override_fp32_weights[f"{p}.self_attn.gate_proj.weight"],
                }
            )
    else:
        with (pack_dir / "layers_s0.bin").open("rb") as fs0, (pack_dir / "layers_s1.bin").open("rb") as fs1:
            for l in range(L):
                fs0.seek(l * s0_pkt + 64)
                pay0 = fs0.read(s0_pkt - 64)
                fs1.seek(l * s1_pkt + 64)
                pay1 = fs1.read(s1_pkt - 64)
                off0 = 0
                off1 = 0
                lw: dict[str, np.ndarray] = {}
                for name, R, C in mat_dims:
                    sc_b = R * (C // 128) * 2
                    st_b = R * (C // 4)
                    sc_arr = np.frombuffer(pay0[off0 : off0 + sc_b], dtype=np.float16)
                    off0 += sc_b
                    s0_b = pay0[off0 : off0 + st_b]
                    off0 += st_b
                    s1_b = pay1[off1 : off1 + st_b]
                    off1 += st_b
                    lw[name] = _unpack_hqsp0001_matrix(sc_arr, s0_b, s1_b, R, C, rht_signs, prefix=prefix)
                layer_weights.append(lw)

    # Ring-buffered per-layer KV caches mirroring harpq_run_dense_stream.cu (kv_cap = min(max_seq, sw + max_batch))
    T = len(token_ids)
    max_seq = T + 4
    gqa = n_heads // n_kv
    attn_scale = D ** -0.5
    k_caches: list[np.ndarray] = []
    v_caches: list[np.ndarray] = []
    kv_caps: list[int] = []
    for l in range(L):
        is_local = bool(flags & DENSE_FLAG_SLIDING_NOPE) and ((l % g_per) != g_off)
        cap = min(max_seq, sw + prefill_chunk) if is_local else max_seq
        kv_caps.append(cap)
        k_caches.append(np.zeros((n_kv, cap, D), dtype=np.float32))
        v_caches.append(np.zeros((n_kv, cap, D), dtype=np.float32))

    # Process in chunks of prefill_chunk (to test ring-buffer wrap + batched/decode transitions!)
    all_logits = np.zeros((T, V), dtype=np.float32)
    with (pack_dir / "token_embd_f16.bin").open("rb") as fe:
        for pos0 in range(0, T, prefill_chunk):
            chunk = token_ids[pos0 : pos0 + prefill_chunk]
            B = len(chunk)
            h = np.empty((B, H), dtype=np.float32)
            for b, tid in enumerate(chunk):
                fe.seek(tid * emb_row_align)
                h[b] = np.frombuffer(fe.read(H * 2), dtype=np.float16).astype(np.float32)
            if flags & DENSE_FLAG_NORMED_EMBED:
                h = _rmsnorm(h, None, rms_eps)

            pos_ids = np.arange(pos0, pos0 + B, dtype=np.int32)
            for l in range(L):
                lw = layer_weights[l]
                is_local = bool(flags & DENSE_FLAG_SLIDING_NOPE) and ((l % g_per) != g_off)
                apply_rope = not (bool(flags & DENSE_FLAG_SLIDING_NOPE) and not is_local)
                kv_cap = kv_caps[l]
                layer_sw = sw if is_local else 0

                residual = h
                hn = _rmsnorm(h, attn_norms[l], rms_eps)
                q = (hn @ lw["q"].T).reshape(B, n_heads, D)
                k = (hn @ lw["k"].T).reshape(B, n_kv, D)
                v = (hn @ lw["v"].T).reshape(B, n_kv, D)
                gate = (hn @ lw["attn_gate"].T) if has_attn_gate else None

                if flags & DENSE_FLAG_QK_NORM_NOSCALE:
                    q = _rmsnorm(q, None, rms_eps) * qk_scale
                    k = _rmsnorm(k, None, rms_eps)

                if apply_rope:
                    q = _apply_rope_interleaved(q, pos_ids, rope_theta, rope_freqs)
                    k = _apply_rope_interleaved(k, pos_ids, rope_theta, rope_freqs)

                # Write batch K/V into circular ring slots (mirrors InterleavedRopeWriteKvBatchF16Kernel)
                for b in range(B):
                    slot = (pos0 + b) % kv_cap
                    k_caches[l][:, slot, :] = k[b]
                    v_caches[l][:, slot, :] = v[b]

                # Causal / sliding-window attention reading from ring slots
                attn_out = np.zeros((B, n_heads, D), dtype=np.float32)
                for b in range(B):
                    seq_len = pos0 + b + 1
                    t_begin = max(0, seq_len - layer_sw) if layer_sw > 0 else 0
                    slots = [t % kv_cap for t in range(t_begin, seq_len)]
                    for qh in range(n_heads):
                        kvh = qh // gqa
                        ks = k_caches[l][kvh, slots, :]
                        vs = v_caches[l][kvh, slots, :]
                        scores = (ks @ q[b, qh, :]) * attn_scale
                        scores -= np.max(scores)
                        probs = np.exp(scores)
                        probs /= np.sum(probs)
                        attn_out[b, qh, :] = probs @ vs

                attn_flat = attn_out.reshape(B, Q)
                if gate is not None:
                    attn_flat = attn_flat * _sigmoid(gate)
                o_out = attn_flat @ lw["o"].T
                if flags & DENSE_FLAG_POST_ATTN_MLP_NORM:
                    o_out = _rmsnorm(o_out, post_attn_norms[l], post_eps)
                h = residual + o_out

                residual = h
                hn2 = _rmsnorm(h, ffn_norms[l], rms_eps)
                mlp_out = (_silu(hn2 @ lw["gate"].T) * (hn2 @ lw["up"].T)) @ lw["down"].T
                if flags & DENSE_FLAG_POST_ATTN_MLP_NORM:
                    mlp_out = _rmsnorm(mlp_out, post_ffn_norms[l], post_eps)
                h = residual + mlp_out

            h_final = _rmsnorm(h, out_norm, rms_eps)
            logits = h_final @ lm_w.T
            if flags & DENSE_FLAG_LOGIT_SOFTCAP and softcap > 0.0:
                logits = softcap * np.tanh((logits * out_mult) / softcap)
            all_logits[pos0 : pos0 + B] = logits

    return all_logits


class MuseGlimmerEndToEndTests(unittest.TestCase):
    def test_hub_skips_muse_glimmer_vision_only_shards(self) -> None:
        files = [
            HubFileEntry("config.json", 4096),
            HubFileEntry("model.safetensors.index.json", 32768),
            HubFileEntry("tokenizer.json", 1_000_000),
            HubFileEntry("tokenizer_config.json", 2048),
            HubFileEntry("chat_template.jinja", 8192),
            HubFileEntry("model-00001-of-00002.safetensors", 50_000_000_000),
            HubFileEntry("model-00002-of-00002.safetensors", 3_600_000_000),
        ]
        insp = classify_hf_files("meta-models/Muse-Glimmer-1.5-30B", files)
        self.assertEqual(insp.kind, "safetensors")
        wmap = {
            "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00001-of-00002.safetensors",
            "model.vision_tower.patch_embed.weight": "model-00002-of-00002.safetensors",
            "model.vision_adapter.proj.weight": "model-00002-of-00002.safetensors",
            "model.vision_projection.weight": "model-00002-of-00002.safetensors",
        }
        selected, skipped = select_safetensors_shards(insp, wmap, skip_visual=True)
        self.assertEqual([f.path for f in selected], ["model-00001-of-00002.safetensors"])
        self.assertEqual([f.path for f in skipped], ["model-00002-of-00002.safetensors"])

    def test_pack_verify_and_exact_cpu_forward_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st_dir = Path(tmp) / "muse_glimmer_bf16"
            pack_dir = Path(tmp) / "muse_glimmer_pack"
            _build_synthetic_muse_glimmer_dir(st_dir)
            _, ref_weights, cfg = _build_synthetic_muse_glimmer_dir(st_dir)

            # 1. Inspection recognizes Muse-Glimmer as supported HQDN0001 dense BF16
            st_info = inspect_safetensors_dir(st_dir)
            self.assertTrue(st_info.supported_for_pack)
            self.assertFalse(st_info.is_moe)
            self.assertEqual(st_info.recommended_format, "HQDN0001")
            self.assertEqual(st_info.n_layers, 4)
            self.assertEqual(st_info.vocab_size, 320)

            # 2. Pack directly from BF16 safetensors (CPU path, MSE scale mode)
            manifest = pack_dense_safetensors(st_dir, pack_dir, use_cuda=False, scale_mode="mse")
            self.assertEqual(manifest["format"], "HQDN0001")
            self.assertEqual(manifest["version"], 2)
            self.assertEqual(manifest["vocab"], 320)
            self.assertEqual(manifest["vocab_padded"], 384)
            self.assertEqual(manifest["emb_row_align"], 4096)
            self.assertEqual(manifest["sliding_window"], 6)
            self.assertEqual(manifest["global_layer_period"], 4)
            self.assertEqual(manifest["global_layer_offset"], 3)
            self.assertEqual(manifest["n_global_layers"], 1)
            self.assertEqual(manifest["n_local_layers"], 3)
            self.assertTrue(manifest["has_attn_gate"])
            expected_flags = (
                DENSE_FLAG_NORMED_EMBED
                | DENSE_FLAG_POST_ATTN_MLP_NORM
                | DENSE_FLAG_QK_NORM_NOSCALE
                | DENSE_FLAG_ATTN_GATE_PROJ
                | DENSE_FLAG_SLIDING_NOPE
                | DENSE_FLAG_LOGIT_SOFTCAP
            )
            self.assertEqual(manifest["arch_flags"], expected_flags)

            # 3. Verify binary header fields, alignment, and exhaustive CRC32C
            with (pack_dir / "trunk_dense.bin").open("rb") as ft:
                hdr = ft.read(4096)
            fields = struct.unpack_from("<8sIIIIIIIIIIffIII", hdr, 0)
            self.assertEqual(fields[0], b"HQDN0001")
            self.assertEqual(fields[1], 2)   # version 2
            self.assertEqual(fields[10], 320)  # exact unpadded vocab
            self.assertEqual(fields[15], 10)   # 8 base + post_attn_norms + post_ffn_norms
            ext = struct.unpack_from(DENSE_EXT_V2_FMT, hdr, DENSE_EXT_V2_OFFSET)
            self.assertEqual(ext[0], expected_flags)
            self.assertEqual(ext[1], 384)
            self.assertEqual(ext[2], 4096)
            self.assertEqual(ext[3], 6)
            self.assertEqual(ext[4], 4)
            self.assertEqual(ext[5], 3)
            self.assertAlmostEqual(ext[6], 1e-8, places=10)
            self.assertAlmostEqual(ext[7], 3.87, places=5)
            self.assertAlmostEqual(ext[8], 0.19611613513818404, places=5)
            self.assertAlmostEqual(ext[9], 20.0, places=5)
            self.assertEqual((pack_dir / "token_embd_f16.bin").stat().st_size, 320 * 4096)

            info = inspect_model_pack(pack_dir)
            self.assertEqual(info.format, "HQDN0001")
            self.assertTrue(info.has_tokenizer)
            # Only 1 global layer grows with context -> kv_bytes_per_token = 2 * 1 * 128 * 2 = 512
            self.assertEqual(info.kv_bytes_per_token, 512)

            rep = verify_model_pack(pack_dir, deep=True)
            self.assertTrue(rep.verified, f"Verification errors: {rep.errors}")
            self.assertEqual(rep.trunk_sections_checked, 10)
            self.assertEqual(rep.packets_checked, 8)  # 4 layers * (s0 + s1)

            # 4. Exact architectural equivalence check (FP32 weights through HQDN0001 v2 runtime path:
            #    interleaved RoPE, NoPE, circular SWA ring, centered post-norms, QK-norm*3.87, sigmoid gate, softcap!)
            tok_ids = [0, 12, 45, 78, 123, 211, 305, 19, 88, 319]
            ref_logits = _reference_muse_glimmer_forward(tok_ids, ref_weights, cfg["text_config"])
            fp32_v2_logits = _run_unpacked_hqdn0001_v2_forward(
                pack_dir, tok_ids, prefix=2, prefill_chunk=4, override_fp32_weights=ref_weights
            )
            # Only FP16 rounding of stored norms/embeddings separates exact HF reference from v2 runtime path!
            max_arch_err = float(np.max(np.abs(ref_logits - fp32_v2_logits)))
            self.assertLess(max_arch_err, 5e-3, f"Architectural mismatch between HF ref and HQDN0001 v2 path: {max_arch_err}")

            # 5. Progressive quantized parity over 10 tokens (exceeds sliding_window=6 -> tests SWA ring wrap!)
            p1_logits = _run_unpacked_hqdn0001_v2_forward(pack_dir, tok_ids, prefix=1, prefill_chunk=4)
            p2_logits_chunk4 = _run_unpacked_hqdn0001_v2_forward(pack_dir, tok_ids, prefix=2, prefill_chunk=4)
            p2_logits_tok1 = _run_unpacked_hqdn0001_v2_forward(pack_dir, tok_ids, prefix=2, prefill_chunk=1)

            # Chunked prefill (B=4) + circular SWA ring MUST match token-by-token decode (B=1) identically!
            np.testing.assert_allclose(p2_logits_chunk4, p2_logits_tok1, atol=1e-5, rtol=1e-5)

            # Progressive quality monotonicity: p2 (4-bit) MUST strictly improve RMSE & cosine over p1 (2-bit)
            rmse_p1 = float(np.sqrt(np.mean((ref_logits - p1_logits) ** 2)))
            rmse_p2 = float(np.sqrt(np.mean((ref_logits - p2_logits_chunk4) ** 2)))
            self.assertLess(rmse_p2, rmse_p1 * 0.45, f"Expected sharp p1->p2 error drop: p1={rmse_p1:.4f}, p2={rmse_p2:.4f}")

            cos_p2_list: list[float] = []
            for t in range(len(tok_ids)):
                a = ref_logits[t]
                c1 = float(np.dot(a, p1_logits[t]) / (np.linalg.norm(a) * np.linalg.norm(p1_logits[t]) + 1e-12))
                c2 = float(np.dot(a, p2_logits_chunk4[t]) / (np.linalg.norm(a) * np.linalg.norm(p2_logits_chunk4[t]) + 1e-12))
                self.assertGreater(c2, c1 + 0.25, f"Expected p2 >> p1 cosine at pos {t}: p1={c1:.4f}, p2={c2:.4f}")
                self.assertGreater(c2, 0.78, f"Low p2 logit cosine sim at pos {t}: {c2:.4f}")
                cos_p2_list.append(c2)
            self.assertGreater(float(np.mean(cos_p2_list)), 0.88)

            # 5. Tamper resilience: flipping 1 bit in layers_s1.bin is caught by verify_model_pack
            s1_fp = pack_dir / "layers_s1.bin"
            raw_s1 = bytearray(s1_fp.read_bytes())
            raw_s1[64 + 17] ^= 0x01
            s1_fp.write_bytes(raw_s1)
            bad_rep = verify_model_pack(pack_dir, deep=True)
            self.assertFalse(bad_rep.verified)
            self.assertTrue(any("CRC32C mismatch" in e for e in bad_rep.errors))

    def test_full_scale_30b_vram_and_256k_context_planner(self) -> None:
        """Verify Muse-Glimmer-1.5-30B (52L, 13 global / 39 SWA-2048) fits 100% resident on 1x 24 GB RTX 4090 at 256K!"""
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "muse_30b_pack"
            pdir.mkdir()
            # Realistic 30B sizes: 52 layers, ~249.5 MB/layer p2 -> 12.97 GB weights, ~0.70 GB trunk
            s0_pkt = 128_516_096
            s1_pkt = 120_963_072
            manifest = {
                "format": "HQDN0001",
                "version": 2,
                "model_name": "Muse-Glimmer-1.5-30B",
                "architecture": "muse_glimmer_text",
                "arch_flags": 0x3F,
                "n_layers": 52,
                "n_global_layers": 13,
                "n_local_layers": 39,
                "hidden": 6656,
                "inter": 19968,
                "q_dim": 4096,
                "kv_dim": 256,
                "head_dim": 128,
                "n_heads": 32,
                "n_kv_heads": 2,
                "vocab": 202048,
                "vocab_padded": 202112,
                "emb_row_align": 16384,
                "sliding_window": 2048,
                "global_layer_period": 4,
                "global_layer_offset": 3,
                "layer_s0_pkt_bytes": s0_pkt,
                "layer_s1_pkt_bytes": s1_pkt,
            }
            (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for fname, sz in (
                ("trunk_dense.bin", 710_000_000),
                ("token_embd_f16.bin", 4096),
                ("rht_signs_max.bin", 4096),
                ("layers_s0.bin", 4096),
                ("layers_s1.bin", 4096),
            ):
                with (pdir / fname).open("wb") as f:
                    f.truncate(sz)

            fake_host = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=64.0,
                available_ram_gb=48.0,
                free_disk_gb=500.0,
                cuda_available=True,
                gpu_name="NVIDIA GeForce RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=23.2,
                io_uring_available=False,
                gpus=(GpuDevice(index=0, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.2),),
            )
            plan = plan_execution(
                pdir,
                vram_budget="auto",
                max_seq=262144,  # 256K native context!
                host=fake_host,
                require_binary=False,
            )
            self.assertEqual(plan.binary_name, "harpq_run_dense_stream")
            self.assertEqual(plan.engine_mode, "dense_p2_res52")
            self.assertIn("--resident-layers", plan.engine_args)
            res_idx = plan.engine_args.index("--resident-layers")
            self.assertEqual(plan.engine_args[res_idx + 1], "52")
            # Hybrid SWA KV at 256K: 13 global * 262144 * 1024 B = 3.49 GB + 39 local * 2176 * 1024 B = 0.087 GB -> ~3.58 GB!
            self.assertLess(plan.estimated_kv_gb, 3.8)
            self.assertLess(plan.estimated_vram_gb, 21.5)

            # Verify zero-repack 8GB / 10GB / 12GB GPUs automatically select 100% VRAM-resident mixed p1+p2
            # and keep lm_head=p1 (empirical Dual-EB RCO: lm_head dNLL/MB is 9x-749x below layer matrices)!
            for vgb, seq, exp_lm in ((8.0, 4096, "1"), (10.0, 8192, "1"), (12.0, 8192, "1")):
                low_host = HostResources(
                    platform_name="Linux",
                    machine="x86_64",
                    total_ram_gb=16.0,
                    available_ram_gb=12.0,
                    free_disk_gb=500.0,
                    cuda_available=True,
                    gpu_name=f"RTX-{int(vgb)}GB",
                    gpu_total_vram_gb=vgb,
                    gpu_free_vram_gb=vgb - 0.1,
                    io_uring_available=False,
                    gpus=(GpuDevice(index=0, name=f"RTX-{int(vgb)}GB", total_vram_gb=vgb, free_vram_gb=vgb - 0.1),),
                )
                mplan = plan_execution(
                    pdir,
                    vram_budget=vgb,
                    max_seq=seq,
                    host=low_host,
                    require_binary=False,
                )
                self.assertTrue(mplan.engine_mode.startswith("dense_mixed_"), mplan.engine_mode)
                self.assertTrue(mplan.engine_mode.endswith("_res52"), mplan.engine_mode)
                self.assertEqual(mplan.estimated_ssd_gb_per_tok, 0.0)
                self.assertIn("--s1-budget-mb", mplan.engine_args)
                self.assertIn("--lm-head-prefix", mplan.engine_args)
                lm_idx = mplan.engine_args.index("--lm-head-prefix")
                self.assertEqual(mplan.engine_args[lm_idx + 1], exp_lm)
                self.assertLessEqual(mplan.estimated_vram_gb, vgb + 0.05)

    def test_muse_glimmer_tokenizer_and_streaming_tool_parser(self) -> None:
        toks = [
            "<|begin_of_text|>",  # 0
            "<|end_of_text|>",    # 1
            "<|start|>",          # 2
            "<|message|>",        # 3
            "<|eot|>",            # 4
            "<|eom|>",            # 5
            "hello",              # 6
        ]
        tok = GgufTokenizer(
            model_type="gpt2",
            tokens=toks,
            token_types=[3] * 6 + [1],
            bos_token_id=0,
            eos_token_id=1,
            add_bos_token=False,
            architecture="muse_glimmer_text",
            model_name="Muse-Glimmer-1.5-30B",
        )
        self.assertEqual(tok.detect_chat_style(), "muse_glimmer")
        self.assertEqual(detect_tool_family(tok, pack_format="HQDN0001"), "muse_glimmer")
        # Stop tokens MUST include <|eot|> (4) and <|end_of_text|> (1), and MUST NOT include <|eom|> (5)!
        self.assertIn(1, tok.stop_token_ids)
        self.assertIn(4, tok.stop_token_ids)
        self.assertNotIn(5, tok.stop_token_ids)

        decoded = tok.decode([0, 2, 3, 6, 5, 4, 1], skip_special_tokens=True)
        self.assertEqual(decoded, "<|message|>hello<|eom|>")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "offset": {"type": "integer"},
                            "tags": {"type": "array"},
                        },
                        "required": ["file_path"],
                    },
                },
            }
        ]
        body = {
            "tools": tools,
            "reasoning_effort": "high",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Inspect app.py"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need to read app.py first.",
                    "content": "Checking app.py.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Read", "arguments": '{"file_path": "app.py", "offset": 5}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "Read", "content": "print('ok')"},
            ],
        }
        prompt, schemas, prefilled, fam = build_tool_aware_prompt(body, tok, pack_format="HQDN0001")
        self.assertEqual(fam, "muse_glimmer")
        self.assertFalse(prefilled)
        self.assertIn("<|begin_of_text|><|start|>system<|message|>", prompt)
        self.assertIn("Reasoning strength: 256.", prompt)
        self.assertIn('<atem:invoke name="Read">', prompt)
        self.assertIn('<atem:parameter name="file_path">app.py</atem:parameter>', prompt)
        self.assertIn('<|start|>tool Read<|message|><tool_output name="Read">\nprint(\'ok\')\n</tool_output><|eot|>', prompt)
        self.assertTrue(prompt.endswith("<|start|>assistant"))

        # Stream a complete multi-message assistant turn char-by-char (thinking -> commentary -> parallel ATEM tool calls!)
        raw_stream = (
            " to=self<|message|>Plan: read two files.<|eom|>"
            "assistant to=commentary<|message|>Reading files now.<|eom|>"
            'assistant to=Read<|message|><atem:function_calls>\n'
            '<atem:invoke name="Read">\n'
            '<atem:parameter name="file_path">  spaced.py  </atem:parameter>\n'
            '<atem:parameter name="offset">42</atem:parameter>\n'
            '<atem:parameter name="tags">["a", "b"]</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|>'
            'assistant to=Read<|message|><atem:function_calls>\n'
            '<atem:invoke name="Read">\n'
            '<atem:parameter name="file_path">other.py</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>'
        )
        parser = ToolCallStreamParser(tool_schemas=schemas, prefilled_thinking=False, enable_tool_parsing=True, family="muse_glimmer")
        evts: list[tuple[str, Any]] = []
        for ch in raw_stream:
            evts.extend(parser.feed(ch))
        evts.extend(parser.flush())

        thinking = "".join(v for k, v in evts if k == "thinking")
        text = "".join(v for k, v in evts if k == "text")
        tcalls = [v for k, v in evts if k == "tool_use"]
        self.assertEqual(thinking, "Plan: read two files.")
        self.assertEqual(text, "Reading files now.")
        self.assertEqual(len(tcalls), 2)
        self.assertEqual(tcalls[0]["name"], "Read")
        # Spaces in string parameters MUST be preserved verbatim per Muse-Glimmer chat_template.jinja!
        self.assertEqual(tcalls[0]["input"]["file_path"], "  spaced.py  ")
        self.assertEqual(tcalls[0]["input"]["offset"], 42)
        self.assertEqual(tcalls[0]["input"]["tags"], ["a", "b"])
        self.assertEqual(tcalls[1]["input"]["file_path"], "other.py")

        # Also test direct final-answer turn (thinking -> user) and thinking-disabled plain text
        blocks, has_tc = parse_output_to_structured(
            " to=self<|message|>2+2=4.<|eom|>assistant to=user<|message|>The answer is 4.",
            tool_schemas=schemas,
            family="muse_glimmer",
        )
        self.assertFalse(has_tc)
        self.assertEqual(blocks[0], {"type": "thinking", "thinking": "2+2=4."})
        self.assertEqual(blocks[1], {"type": "text", "text": "The answer is 4."})

        blocks_plain, has_tc2 = parse_output_to_structured(
            "Hello direct answer!",
            tool_schemas={},
            family="muse_glimmer",
        )
        self.assertFalse(has_tc2)
        self.assertEqual(blocks_plain, [{"type": "text", "text": "Hello direct answer!"}])

    def test_muse_glimmer_hardened_tool_harness_and_o200k_pretok(self) -> None:
        from harpq.tool_calling import blocks_to_ollama_message

        # 1. Verify o200k_base pre-tokenizer produces native Muse-Glimmer merged tokens (=self, :function, _calls)
        vocab = [
            "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>",
            "assistant", "Ġto", "=self", "<", "atem", ":function", "_calls", ">", "get", "_weather",
            "=", "self", ":", "function", "_", "calls", "weather", "Ġ", "to",
        ]
        tok = GgufTokenizer(
            model_type="gpt2",
            tokens=vocab,
            merges=[],
            token_types=[3] * 6 + [1] * (len(vocab) - 6),
            bos_token_id=0,
            eos_token_id=1,
            add_bos_token=False,
            architecture="muse_glimmer_text",
            model_name="Muse-Glimmer-1.5-30B",
        )
        ids = tok.encode("<|start|>assistant to=self<|message|><atem:function_calls>get_weather", add_bos=False)
        pieces = [tok.tokens[i] for i in ids]
        self.assertIn("=self", pieces)
        self.assertIn(":function", pieces)
        self.assertIn("_calls", pieces)
        self.assertIn("_weather", pieces)

        # 2. Verify official few-shot ATEM examples, Current date, multi-turn Anthropic & Ollama tool_name resolution
        tools = [
            {
                "name": "Read",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["file_path"],
                },
            },
            {
                "name": "Grep",
                "description": "Search text",
                "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}},
            },
        ]
        body = {
            "tools": tools,
            "current_date": "2026-12-22",
            "messages": [
                {"role": "user", "content": "Check files"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"file_path": "a.py"}},
                        {"type": "tool_use", "id": "toolu_02", "name": "Grep", "input": {"pattern": "TODO"}},
                    ],
                },
                # Intermediate assistant turn without tools must NOT erase toolu_01/toolu_02 names!
                {"role": "assistant", "content": "Waiting for tool outputs."},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "line 1"},
                        {"type": "tool_result", "tool_use_id": "toolu_02", "content": "match 2"},
                    ],
                },
                # Ollama-style tool message with tool_name instead of name
                {"role": "tool", "tool_name": "Grep", "content": "match 3"},
            ],
        }
        prompt, schemas, _pf, fam = build_tool_aware_prompt(body, tok, pack_format="HQDN0001")
        self.assertEqual(fam, "muse_glimmer")
        self.assertIn("Current date: 2026-12-22.", prompt)
        self.assertIn("to=example_tool_name_1.example_function_name_1", prompt)
        self.assertIn("to=example_tool_name_2.example_function_name_2", prompt)
        self.assertIn('<|start|>tool Read<|message|><tool_output name="Read">\nline 1\n</tool_output><|eot|>', prompt)
        self.assertIn('<|start|>tool Grep<|message|><tool_output name="Grep">\nmatch 2\n</tool_output><|eot|>', prompt)
        self.assertIn('<|start|>tool Grep<|message|><tool_output name="Grep">\nmatch 3\n</tool_output><|eot|>', prompt)

        # 3a. Model follows few-shot example WITHOUT <|message|> and short <128 byte turn
        short_no_msg = (
            ' to=Read\n\n<atem:function_calls>\n'
            '<atem:invoke name="functions.Read">\n'
            '<atem:parameter name="file_path">main.py</atem:parameter>\n'
            '<atem:parameter name="limit">20</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>'
        )
        blocks_a, has_a = parse_output_to_structured(short_no_msg, tool_schemas=schemas, family="muse_glimmer")
        self.assertTrue(has_a)
        tc_a = [b for b in blocks_a if b["type"] == "tool_use"]
        self.assertEqual(len(tc_a), 1)
        self.assertEqual(tc_a[0]["name"], "Read")  # normalized from functions.Read!
        self.assertEqual(tc_a[0]["input"], {"file_path": "main.py", "limit": 20})

        # Verify Ollama conversion preserves id + index for Open WebUI correlation
        oll_msg, oll_has_tc = blocks_to_ollama_message(blocks_a)
        self.assertTrue(oll_has_tc)
        self.assertTrue(str(oll_msg["tool_calls"][0]["id"]).startswith("call_"))
        self.assertEqual(oll_msg["tool_calls"][0]["function"]["name"], "Read")

        # 3b. Tool call leaked directly inside to=self without <|eom|>
        leaked = (
            ' to=self<|message|>Need to grep.<atem:function_calls>'
            '<atem:invoke name="Grep"><atem:parameter name="pattern">foo</atem:parameter></atem:invoke>'
            '</atem:function_calls>'
        )
        blocks_b, has_b = parse_output_to_structured(leaked, tool_schemas=schemas, family="muse_glimmer")
        self.assertTrue(has_b)
        self.assertEqual(blocks_b[0], {"type": "thinking", "thinking": "Need to grep."})
        self.assertEqual(blocks_b[1]["type"], "tool_use")
        self.assertEqual(blocks_b[1]["name"], "Grep")
        self.assertEqual(blocks_b[1]["input"], {"pattern": "foo"})

        # 3c. Bare <atem:invoke> inside to=commentary (missing <atem:function_calls> wrapper)
        bare_inv = ' to=commentary<|message|>Checking now.<atem:invoke name="Read"><atem:parameter name="file_path">x.py</atem:parameter></atem:invoke>'
        blocks_c, has_c = parse_output_to_structured(bare_inv, tool_schemas=schemas, family="muse_glimmer")
        self.assertTrue(has_c)
        self.assertEqual(blocks_c[0], {"type": "text", "text": "Checking now."})
        self.assertEqual(blocks_c[1]["type"], "tool_use")
        self.assertEqual(blocks_c[1]["name"], "Read")
        self.assertEqual(blocks_c[1]["input"], {"file_path": "x.py"})

        # 3d. Spurious `to=tool<|message|>` with empty body must NOT emit a fake tool named "tool"
        bogus_blocks, bogus_has = parse_output_to_structured(
            " to=tool<|message|>",
            tool_schemas=schemas,
            family="muse_glimmer",
        )
        self.assertFalse(bogus_has)
        self.assertEqual(bogus_blocks, [{"type": "text", "text": ""}])

    def test_phase2_3_4_dflash2_calibrate_and_q8_kv_planning(self) -> None:
        from harpq.calibrate import calibrate_dense_pack_energy
        from harpq.model_manager import detect_dense_dflash2_asset
        from harpq.model_runtime import PreflightError, _dense_kv_bytes

        # 1. Phase 3: Deterministic CPU energy calibration on synthetic 4L Muse-Glimmer HQDN0001 v2 pack
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir, _weights, _cfg = _build_synthetic_muse_glimmer_dir(root / "hf_src", seed=4090)
            pack_dir = root / "pack_v2"
            pack_dense_safetensors(src_dir, pack_dir, scale_mode="absmax")

            rep1 = calibrate_dense_pack_energy(pack_dir)
            rep2 = calibrate_dense_pack_energy(pack_dir)
            self.assertEqual(rep1["method"], "bitplane_energy_rco")
            self.assertEqual(rep1["n_layers"], 4)
            self.assertEqual(rep1["n_matrices"], 32)  # 4 layers * 8 matrices (incl. attn_gate)
            self.assertEqual(rep1["matrices"], rep2["matrices"])
            self.assertTrue((pack_dir / "sensitivity.json").is_file())
            self.assertGreater(rep1["matrices"]["L0.v"], rep1["matrices"]["L0.k"])
            self.assertGreater(rep1["matrices"]["L0.k"], rep1["matrices"]["L0.o"])
            self.assertGreater(rep1["matrices"]["L0.o"], rep1["matrices"]["L0.gate"])

        # 2. Phase 2 + Phase 4: Exact Q8_0 KV math, <pack_dir>/dflash2 auto-discovery, and 8GB..4x24GB planning
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "muse_30b_full"
            pdir.mkdir()
            H, I, Q, KV = 6656, 19968, 4096, 256
            mat_s0 = lambda r, c: r * (c // 128) * 2 + r * (c // 4)
            mat_s1 = lambda r, c: r * (c // 4)
            s0_pay = 2 * mat_s0(Q, H) + 2 * mat_s0(KV, H) + mat_s0(H, Q) + 2 * mat_s0(I, H) + mat_s0(H, I)
            s1_pay = 2 * mat_s1(Q, H) + 2 * mat_s1(KV, H) + mat_s1(H, Q) + 2 * mat_s1(I, H) + mat_s1(H, I)
            align = lambda n: ((n + 4095) // 4096) * 4096
            manifest = {
                "format": "HQDN0001",
                "version": 2,
                "model_name": "Muse-Glimmer-1.5-30B",
                "architecture": "muse_glimmer_text",
                "n_layers": 52,
                "n_local_layers": 39,
                "n_global_layers": 13,
                "hidden": H,
                "inter": I,
                "q_dim": Q,
                "kv_dim": KV,
                "head_dim": 128,
                "n_heads": 32,
                "n_kv_heads": 2,
                "vocab": 202048,
                "vocab_padded": 202112,
                "emb_row_align": 16384,
                "sliding_window": 2048,
                "global_layer_period": 4,
                "global_layer_offset": 3,
                "layer_s0_pkt_bytes": align(64 + s0_pay),
                "layer_s1_pkt_bytes": align(64 + s1_pay),
            }
            (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for fname, sz in (
                ("trunk_dense.bin", 710_000_000),
                ("token_embd_f16.bin", 4096),
                ("rht_signs_max.bin", 4096),
                ("layers_s0.bin", 4096),
                ("layers_s1.bin", 4096),
            ):
                with (pdir / fname).open("wb") as f:
                    f.truncate(sz)

            # Exact 1.88235x Q8_0 KV compression ratio (136 B vs 256 B per KV head per token)
            kv_fp16 = _dense_kv_bytes(manifest, 262144, kv_quant="fp16")
            kv_q8 = _dense_kv_bytes(manifest, 262144, kv_quant="q8_0")
            self.assertAlmostEqual(kv_fp16 / kv_q8, 256.0 / 136.0, places=6)
            with self.assertRaises(PreflightError):
                _dense_kv_bytes(manifest, 4096, kv_quant="bogus_quant")

            # Add DFlash-2 drafter directory (5.544 GB BF16 safetensors -> ~3.20 GB est Q8_128 VRAM)
            df_dir = pdir / "dflash2"
            df_dir.mkdir()
            (df_dir / "config.json").write_text("{}", encoding="utf-8")
            with (df_dir / "model.safetensors").open("wb") as f:
                f.truncate(5_544_000_000)
            self.assertEqual(detect_dense_dflash2_asset(pdir), df_dir.resolve())

            # 4x RTX 4090 serving at 256K: fits 4 independent replicas with BOTH DFlash-2 AND auto Q8_0 KV!
            quad_host = HostResources(
                platform_name="Windows",
                machine="AMD64",
                total_ram_gb=128.0,
                available_ram_gb=96.0,
                free_disk_gb=500.0,
                cuda_available=True,
                gpu_name="NVIDIA GeForce RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=23.5,
                io_uring_available=False,
                gpus=tuple(
                    GpuDevice(index=i, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.5)
                    for i in range(4)
                ),
            )
            qplan = plan_execution(
                pdir,
                vram_budget="auto",
                max_seq=262144,
                for_serving=True,
                host=quad_host,
                require_binary=False,
            )
            self.assertEqual(qplan.multi_gpu_strategy, "replica")
            self.assertEqual(qplan.replica_gpu_ids, (0, 1, 2, 3))
            self.assertEqual(qplan.engine_mode, "dense_p2_res52_dflash2")
            self.assertIn("--dflash2-dir", qplan.engine_args)
            self.assertIn("--kv-quant", qplan.engine_args)
            self.assertEqual(qplan.engine_args[qplan.engine_args.index("--kv-quant") + 1], "q8_0")
            self.assertLess(qplan.estimated_kv_gb, 2.0)

            # 8 GB GPU at 32K & 64K: auto-selects Q8_0 KV AND disables DFlash-2 to protect 100% VRAM-resident mixed weights!
            host_8g = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=16.0,
                available_ram_gb=12.0,
                free_disk_gb=200.0,
                cuda_available=True,
                gpu_name="RTX-4060-8GB",
                gpu_total_vram_gb=8.0,
                gpu_free_vram_gb=7.9,
                io_uring_available=False,
                gpus=(GpuDevice(index=0, name="RTX-4060-8GB", total_vram_gb=8.0, free_vram_gb=7.9),),
            )
            for seq in (32768, 65536):
                p8 = plan_execution(pdir, vram_budget=8.0, max_seq=seq, host=host_8g, require_binary=False)
                self.assertTrue(p8.engine_mode.startswith("dense_mixed_"), p8.engine_mode)
                self.assertNotIn("--dflash2-dir", p8.engine_args)
                self.assertIn("--kv-quant", p8.engine_args)
                self.assertEqual(p8.engine_args[p8.engine_args.index("--kv-quant") + 1], "q8_0")
                self.assertEqual(p8.estimated_ssd_gb_per_tok, 0.0)
                self.assertLessEqual(p8.estimated_vram_gb, 8.05)

            # Explicit --kv-quant fp16 is always honored
            p_fp16 = plan_execution(pdir, vram_budget=22.9, max_seq=262144, kv_quant="fp16", host=quad_host, require_binary=False)
            self.assertNotIn("--kv-quant", p_fp16.engine_args)
            self.assertGreater(p_fp16.estimated_kv_gb, 3.4)

            # Verify multi-model hot-swap isolation: Qwen4 server args (--dflash2-dir qwen4, --kv-quant rht2)
            # must NOT leak onto Muse-Glimmer HQDN0001; it must pick entry.dflash2_dir + q8_0 KV instead!
            import argparse
            from unittest.mock import patch
            from harpq.cli import _build_session_for_pack
            from harpq.model_manager import _make_entry

            GgufTokenizer(
                model_type="gpt2",
                tokens=["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"],
                merges=[],
                token_types=[3] * 6,
                bos_token_id=0,
                eos_token_id=1,
                add_bos_token=False,
                architecture="muse_glimmer_text",
                model_name="Muse-Glimmer-1.5-30B",
            ).save(pdir / "tokenizer.hqtok.json")
            entry = _make_entry(inspect_model_pack(pdir))
            self.assertEqual(entry.dflash2_dir, df_dir.resolve())
            fake_args = argparse.Namespace(
                pack_dir=str(Path(td) / "other_qwen4_pack"),
                vram="21.5G",
                max_seq=524288,
                mode="resident_p2",
                prefix=None,
                spec_mode="none",
                spec_k=12,
                active_frac=0.4,
                protect_ends=4,
                max_gap=1,
                ple_table=Path(td) / "qwen4_ngram_q8.gguf",
                ple_cache_mb=None,
                kv_quant="rht2",
                kv_grow=True,
                mtp=0,
                mtp_tau=None,
                dflash2_dir=Path(td) / "dflash2_qwen4",
                ngram_lookup=True,
                trunk_prefix=None,
                gpus="0,1,2,3",
                multi_gpu_strategy="auto",
                max_gpus=None,
                native_build=None,
                gguf=None,
                draft_pack=None,
                draft_k=8,
                draft_vram="auto",
                draft_prefix=None,
            )
            with (
                patch("harpq.model_runtime.query_host_resources", return_value=quad_host),
                patch("harpq.model_runtime.find_native_binary", return_value=Path("/fake/harpq_run_dense_stream")),
            ):
                sess = _build_session_for_pack(pdir, fake_args, for_serving=True, entry=entry)
            self.assertEqual(sess.plan.multi_gpu_strategy, "replica")
            self.assertEqual(sess.plan.max_seq, 262144)
            self.assertIn("--dflash2-dir", sess.plan.engine_args)
            df_arg = sess.plan.engine_args[sess.plan.engine_args.index("--dflash2-dir") + 1]
            self.assertEqual(Path(df_arg).resolve(), df_dir.resolve())
            self.assertIn("--kv-quant", sess.plan.engine_args)
            self.assertEqual(sess.plan.engine_args[sess.plan.engine_args.index("--kv-quant") + 1], "q8_0")


if __name__ == "__main__":
    unittest.main()
