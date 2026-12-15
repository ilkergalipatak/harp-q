"""Deterministic unit tests for direct single-pass BF16 .safetensors -> HARP-Q packing and Hub pull."""

from __future__ import annotations

import http.server
import json
import socketserver
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from harpq.cli import main as cli_main
from harpq.gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
from harpq.hub import HubFileEntry, classify_hf_files, pull_model_from_hub, select_safetensors_shards
from harpq.model_runtime import inspect_model_pack, verify_model_pack
from harpq.packers.dense_llama import (
    compute_llama3_rope_freqs,
    pack_dense_safetensors,
    permute_rope_split_to_interleaved,
)
from harpq.packers.qwen4_moe import pack_qwen4_gguf, pack_qwen4_safetensors
from harpq.safetensors_io import SafetensorsIndex, inspect_safetensors_dir, is_safetensors_source


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    lsb = (u32 >> 16) & np.uint32(1)
    u32_r = u32 + np.uint32(0x7FFF) + lsb
    u16 = (u32_r >> 16).astype(np.uint16)
    return u16.tobytes()


def _bf16_roundtrip_f32(arr: np.ndarray) -> np.ndarray:
    raw = _f32_to_bf16_bytes(arr)
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape).copy()


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a valid .safetensors file. tensors: name -> (dtype_str, np_array)."""
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dt, arr) in tensors.items():
        if dt == "BF16":
            raw = _f32_to_bf16_bytes(arr)
        elif dt == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dt == "I64":
            raw = np.ascontiguousarray(arr, dtype=np.int64).tobytes()
        else:
            raise ValueError(dt)
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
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


def _write_gguf(
    path: Path,
    kv: dict[str, tuple[int, object]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> None:
    """Write a minimal valid GGUF v3 file for exact parity tests."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))

    def wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def wval(t: int, v: object) -> bytes:
        if t == 4:
            return struct.pack("<I", int(v))  # type: ignore[arg-type]
        if t == 5:
            return struct.pack("<i", int(v))  # type: ignore[arg-type]
        if t == 6:
            return struct.pack("<f", float(v))  # type: ignore[arg-type]
        if t == 8:
            return wstr(str(v))
        if t == 10:
            return struct.pack("<Q", int(v))  # type: ignore[arg-type]
        if t == 9:
            et, items = v  # type: ignore[misc]
            out = bytearray(struct.pack("<IQ", et, len(items)))
            for it in items:
                out += wval(et, it)
            return bytes(out)
        raise ValueError(f"Unsupported kv type {t}")

    for k, (t, v) in kv.items():
        buf += wstr(k)
        buf += struct.pack("<I", t)
        buf += wval(t, v)

    align = 32
    rel = 0
    aligned_blobs: list[tuple[int, bytes]] = []
    for name, dims, ttype, raw in tensors:
        buf += wstr(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", ttype, rel)
        aligned_blobs.append((rel, raw))
        rel = (rel + len(raw) + align - 1) & ~(align - 1)

    pad_hdr = ((len(buf) + align - 1) & ~(align - 1)) - len(buf)
    buf += b"\x00" * pad_hdr
    data_start = len(buf)
    for rel_off, raw in aligned_blobs:
        cur = len(buf) - data_start
        if rel_off > cur:
            buf += b"\x00" * (rel_off - cur)
        buf += raw
    path.write_bytes(bytes(buf))


def _write_synthetic_hf_tokenizer(
    dest_dir: Path,
    *,
    vocab_size: int = 256,
    subdir: str = "",
    chat_template: str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
) -> None:
    target = (dest_dir / subdir) if subdir else dest_dir
    target.mkdir(parents=True, exist_ok=True)
    # Minimal BPE vocab covering ASCII printable bytes + special tokens
    vocab: dict[str, int] = {}
    for i in range(vocab_size - 6):
        if 33 <= i <= 126:
            vocab[chr(i)] = i
        elif i == 32:
            vocab["\u0120"] = i  # GPT-2 space marker
        else:
            vocab[f"<tok_{i}>"] = i
    vocab["\u0120world"] = vocab_size - 6
    specials = [
        (vocab_size - 5, "<|im_start|>"),
        (vocab_size - 4, "<|im_end|>"),
        (vocab_size - 3, "<think>"),
        (vocab_size - 2, "</think>"),
        (vocab_size - 1, "<tool_call>"),
    ]
    added_tokens = []
    for tid, content in specials:
        vocab[content] = tid
        added_tokens.append({"id": tid, "content": content, "special": True})

    tok_json = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [["\u0120", "w"], ["\u0120w", "o"], ["\u0120wo", "r"], ["\u0120wor", "l"], ["\u0120worl", "d"]],
        },
    }
    (target / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (target / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "bos_token": "<|im_start|>",
                "chat_template": chat_template,
            }
        ),
        encoding="utf-8",
    )


def _build_synthetic_qwen4_pair(st_dir: Path, gguf_path: Path, ple_gguf_path: Path) -> None:
    """Create mathematically identical HF BF16 .safetensors + GGUF Qwen4 checkpoints (2L: L0 DeltaNet+PLE, L1 QSA + MTP)."""
    rng = np.random.default_rng(20261215)
    H = 128
    hc = 2
    hc_dim = hc * H  # 256
    lr = 128
    n_heads = 2
    n_kv_heads = 1
    head_dim = 64
    rope_dims = 16
    idx_n_heads = 1
    idx_head_dim = 128
    ssm_n_k = 2
    ssm_n_v = 4
    ssm_ratio = ssm_n_v // ssm_n_k  # 2
    ssm_hd = 64
    ssm_ck = 4
    qk_dim = ssm_n_k * ssm_hd  # 128
    v_dim = ssm_n_v * ssm_hd  # 256
    E = 4
    top_k = 2
    EI = 128
    SI = 128
    V = 256
    ple_ng = 3
    ple_hpn = 2
    ple_nh = (ple_ng - 1) * ple_hpn  # 4
    ple_hd = 64
    ple_embed_dim = ple_nh * ple_hd  # 256
    ple_ck = 4
    ple_rows_per_shard = 64
    ple_n_rows = 2 * ple_rows_per_shard  # 128

    def rbf(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return _bf16_roundtrip_f32((rng.standard_normal(shape) * scale).astype(np.float32))

    lp = "model.language_model."
    st_shard0: dict[str, tuple[str, np.ndarray]] = {}
    st_shard1: dict[str, tuple[str, np.ndarray]] = {}
    st_ple_shard: dict[str, tuple[str, np.ndarray]] = {}
    st_vis_shard: dict[str, tuple[str, np.ndarray]] = {}
    gg_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_gg_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = tuple(reversed(a.shape))
        gg_tensors.append((name, dims, 0, a.tobytes()))

    def add_gg_bf16(name: str, arr: np.ndarray) -> None:
        raw = _f32_to_bf16_bytes(arr)
        dims = tuple(reversed(arr.shape))
        gg_tensors.append((name, dims, 30, raw))

    # Embeddings & lm_head
    emb = rbf((V, H))
    lm_w = rbf((V, H))
    st_shard0[f"{lp}embed_tokens.weight"] = ("BF16", emb)
    st_shard0["lm_head.weight"] = ("BF16", lm_w)
    add_gg_bf16("token_embd.weight", emb)
    add_gg_bf16("output.weight", lm_w)

    # Output HC
    ohc_norm = rbf((hc_dim,))
    ohc_down = rbf((lr, hc_dim))
    ohc_up = rbf((hc_dim, lr))
    st_shard0[f"{lp}hyper_connection_mixer.hc_norm.weight"] = ("BF16", ohc_norm)
    st_shard0[f"{lp}hyper_connection_mixer.input_mix_weight_down.weight"] = ("BF16", ohc_down)
    st_shard0[f"{lp}hyper_connection_mixer.input_mix_weight_up.weight"] = ("BF16", ohc_up)
    add_gg_f32("output_hc_norm.weight", ohc_norm + 1.0)
    add_gg_bf16("output_hc_down.weight", ohc_down)
    add_gg_bf16("output_hc_up.weight", ohc_up)

    # Per-layer common (HC + MoE)
    for l in range(2):
        tgt = st_shard0 if l == 0 else st_shard1
        for mod, gpre in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
            hn = rbf((hc_dim,))
            hd_w = rbf((lr, hc_dim))
            hi_w = rbf((hc, hc_dim))
            hu_w = rbf((hc_dim, lr))
            tgt[f"{lp}layers.{l}.{mod}.hc_norm.weight"] = ("BF16", hn)
            tgt[f"{lp}layers.{l}.{mod}.input_mix_weight_down.weight"] = ("BF16", hd_w)
            tgt[f"{lp}layers.{l}.{mod}.block_inject_weight.weight"] = ("BF16", hi_w)
            tgt[f"{lp}layers.{l}.{mod}.input_mix_weight_up.weight"] = ("BF16", hu_w)
            add_gg_f32(f"blk.{l}.{gpre}_norm.weight", hn + 1.0)
            add_gg_bf16(f"blk.{l}.{gpre}_down_inject.weight", np.concatenate([hd_w, hi_w], axis=0))
            add_gg_bf16(f"blk.{l}.{gpre}_up.weight", hu_w)

        router = rbf((E, H))
        sh_gi = rbf((1, H))
        sh_g = rbf((SI, H))
        sh_u = rbf((SI, H))
        sh_d = rbf((H, SI))
        ex_gu = rbf((E, 2 * EI, H))
        ex_d = rbf((E, H, EI))
        tgt[f"{lp}layers.{l}.mlp.gate.weight"] = ("BF16", router)
        tgt[f"{lp}layers.{l}.mlp.shared_expert_gate.weight"] = ("BF16", sh_gi)
        tgt[f"{lp}layers.{l}.mlp.shared_expert.gate_proj.weight"] = ("BF16", sh_g)
        tgt[f"{lp}layers.{l}.mlp.shared_expert.up_proj.weight"] = ("BF16", sh_u)
        tgt[f"{lp}layers.{l}.mlp.shared_expert.down_proj.weight"] = ("BF16", sh_d)
        tgt[f"{lp}layers.{l}.mlp.experts.gate_up_proj"] = ("BF16", ex_gu)
        tgt[f"{lp}layers.{l}.mlp.experts.down_proj"] = ("BF16", ex_d)
        add_gg_bf16(f"blk.{l}.ffn_gate_inp.weight", router)
        add_gg_bf16(f"blk.{l}.ffn_gate_inp_shexp.weight", sh_gi.reshape(H))
        add_gg_bf16(f"blk.{l}.ffn_gate_shexp.weight", sh_g)
        add_gg_bf16(f"blk.{l}.ffn_up_shexp.weight", sh_u)
        add_gg_bf16(f"blk.{l}.ffn_down_shexp.weight", sh_d)
        add_gg_bf16(f"blk.{l}.ffn_gate_up_exps.weight", ex_gu)
        add_gg_bf16(f"blk.{l}.ffn_down_exps.weight", ex_d)

    # Layer 0: Gated DeltaNet + PLE
    qkv = rbf((2 * qk_dim + v_dim, H))
    z = rbf((v_dim, H))
    out_p = rbf((H, v_dim))
    conv1d = rbf((2 * qk_dim + v_dim, 1, ssm_ck))
    dt_bias = rbf((ssm_n_v,))
    a_log = rbf((ssm_n_v,), scale=0.2)
    ssm_norm = rbf((ssm_hd,))
    in_b = rbf((ssm_n_v, H))
    in_a = rbf((ssm_n_v, H))
    st_shard0[f"{lp}layers.0.linear_attn.in_proj_qkv.weight"] = ("BF16", qkv)
    st_shard0[f"{lp}layers.0.linear_attn.in_proj_z.weight"] = ("BF16", z)
    st_shard0[f"{lp}layers.0.linear_attn.out_proj.weight"] = ("BF16", out_p)
    st_shard0[f"{lp}layers.0.linear_attn.conv1d.weight"] = ("BF16", conv1d)
    st_shard0[f"{lp}layers.0.linear_attn.dt_bias"] = ("BF16", dt_bias)
    st_shard0[f"{lp}layers.0.linear_attn.A_log"] = ("BF16", a_log)
    st_shard0[f"{lp}layers.0.linear_attn.norm.weight"] = ("BF16", ssm_norm)
    st_shard0[f"{lp}layers.0.linear_attn.in_proj_b.weight"] = ("BF16", in_b)
    st_shard0[f"{lp}layers.0.linear_attn.in_proj_a.weight"] = ("BF16", in_a)

    # Regrouped GGUF equivalents for layer 0
    v_reg = qkv[2 * qk_dim :].reshape(ssm_n_k, ssm_ratio, ssm_hd, H).transpose(1, 0, 2, 3).reshape(v_dim, H)
    z_reg = z.reshape(ssm_n_k, ssm_ratio, ssm_hd, H).transpose(1, 0, 2, 3).reshape(v_dim, H)
    out_reg = out_p.reshape(H, ssm_n_k, ssm_ratio, ssm_hd).transpose(0, 2, 1, 3).reshape(H, v_dim)
    c2d = conv1d.reshape(2 * qk_dim + v_dim, ssm_ck)
    cv_reg = c2d[2 * qk_dim :].reshape(ssm_n_k, ssm_ratio, ssm_hd, ssm_ck).transpose(1, 0, 2, 3).reshape(v_dim, ssm_ck)
    dt_reg = dt_bias.reshape(ssm_n_k, ssm_ratio).T.reshape(ssm_n_v)
    a_reg = -np.exp(a_log.reshape(ssm_n_k, ssm_ratio).T.reshape(ssm_n_v)).astype(np.float32)
    b_reg = in_b.reshape(ssm_n_k, ssm_ratio, H).transpose(1, 0, 2).reshape(ssm_n_v, H)
    ia_reg = in_a.reshape(ssm_n_k, ssm_ratio, H).transpose(1, 0, 2).reshape(ssm_n_v, H)
    add_gg_bf16("blk.0.attn_qkv_gate.weight", np.concatenate([qkv[: 2 * qk_dim], v_reg, z_reg], axis=0))
    add_gg_bf16("blk.0.ssm_out.weight", out_reg)
    add_gg_f32("blk.0.ssm_conv1d.weight", np.concatenate([c2d[: 2 * qk_dim], cv_reg], axis=0))
    add_gg_f32("blk.0.ssm_dt.bias", dt_reg)
    add_gg_f32("blk.0.ssm_a", a_reg)
    add_gg_f32("blk.0.ssm_norm.weight", ssm_norm)  # plain w, NO +1.0
    add_gg_bf16("blk.0.ssm_beta_alpha.weight", np.concatenate([b_reg, ia_reg], axis=0))

    # Layer 0 PLE block + 2 BF16 PLE shards + Q8_0 PLE sidecar GGUF
    ple_k = rbf((hc_dim, ple_embed_dim))
    ple_v = rbf((H, ple_embed_dim))
    ple_nk = rbf((hc_dim,))
    ple_nq = rbf((hc_dim,))
    ple_nc = rbf((hc_dim,))
    ple_c1d = rbf((hc_dim, 1, ple_ck))
    mults = np.array([131, 257, 521], dtype=np.int64)
    offs = np.array([0, 32, 64, 96], dtype=np.int64)
    vocs = np.array([32, 32, 32, 32], dtype=np.int64)
    st_shard0[f"{lp}layers.0.ple.key_proj.weight"] = ("BF16", ple_k)
    st_shard0[f"{lp}layers.0.ple.value_proj.weight"] = ("BF16", ple_v)
    st_shard0[f"{lp}layers.0.ple.norm_key.weight"] = ("BF16", ple_nk)
    st_shard0[f"{lp}layers.0.ple.norm_query.weight"] = ("BF16", ple_nq)
    st_shard0[f"{lp}layers.0.ple.norm_conv.weight"] = ("BF16", ple_nc)
    st_shard0[f"{lp}layers.0.ple.conv1d.weight"] = ("BF16", ple_c1d)
    st_shard0[f"{lp}layers.0.ple.ple_embedding.layer_multipliers"] = ("I64", mults)
    st_shard0[f"{lp}layers.0.ple.ple_embedding.ngram_heads_offsets"] = ("I64", offs)
    st_shard0[f"{lp}layers.0.ple.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", vocs)

    ple_s0 = rbf((ple_rows_per_shard, ple_hd))
    ple_s1 = rbf((ple_rows_per_shard, ple_hd))
    st_ple_shard[f"{lp}layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ("BF16", ple_s0)
    st_ple_shard[f"{lp}layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight"] = ("BF16", ple_s1)
    # Visual-only dummy shard to prove shard filtering skips it
    st_vis_shard["model.visual.patch_embed.proj.weight"] = ("BF16", rbf((16, 16)))

    add_gg_bf16("blk.0.ple_key.weight", ple_k)
    add_gg_bf16("blk.0.ple_value.weight", ple_v)
    add_gg_f32("blk.0.ple_norm_key.weight", ple_nk + 1.0)
    add_gg_f32("blk.0.ple_norm_query.weight", ple_nq + 1.0)
    add_gg_f32("blk.0.ple_norm_conv.weight", ple_nc + 1.0)
    add_gg_f32("blk.0.ple_conv1d.weight", ple_c1d.reshape(hc_dim, ple_ck))

    # Write a standalone Q8_0 PLE GGUF (34B per 32 floats -> 68B per 64-dim row)
    ple_q8_raw = bytes((i % 251) for i in range(ple_n_rows * ((ple_hd // 32) * 34)))
    _write_gguf(
        ple_gguf_path,
        kv={
            "general.architecture": (8, "qwen4exp"),
            "qwen4exp.ple.layer_multipliers": (9, (10, [int(x) for x in mults])),
            "qwen4exp.ple.head_offsets": (9, (4, [int(x) for x in offs])),
            "qwen4exp.ple.head_vocab_sizes": (9, (4, [int(x) for x in vocs])),
        },
        tensors=[("per_layer_token_embd.weight", (ple_hd, ple_n_rows), 8, ple_q8_raw)],
    )

    # Layer 1: QSA full attention
    q_w = rbf((2 * n_heads * head_dim, H))
    k_w = rbf((n_kv_heads * head_dim, H))
    v_w = rbf((n_kv_heads * head_dim, H))
    o_w = rbf((H, n_heads * head_dim))
    qn = rbf((head_dim,))
    kn = rbf((head_dim,))
    iqn = rbf((idx_head_dim,))
    ikn = rbf((idx_head_dim,))
    iqk = rbf((idx_n_heads * idx_head_dim + idx_head_dim, H))
    st_shard1[f"{lp}layers.1.self_attn.q_proj.weight"] = ("BF16", q_w)
    st_shard1[f"{lp}layers.1.self_attn.k_proj.weight"] = ("BF16", k_w)
    st_shard1[f"{lp}layers.1.self_attn.v_proj.weight"] = ("BF16", v_w)
    st_shard1[f"{lp}layers.1.self_attn.o_proj.weight"] = ("BF16", o_w)
    st_shard1[f"{lp}layers.1.self_attn.q_norm.weight"] = ("BF16", qn)
    st_shard1[f"{lp}layers.1.self_attn.k_norm.weight"] = ("BF16", kn)
    st_shard1[f"{lp}layers.1.self_attn.indexer.q_layernorm.weight"] = ("BF16", iqn)
    st_shard1[f"{lp}layers.1.self_attn.indexer.k_layernorm.weight"] = ("BF16", ikn)
    st_shard1[f"{lp}layers.1.self_attn.indexer.index_qk_proj.weight"] = ("BF16", iqk)
    add_gg_bf16("blk.1.attn_q.weight", q_w)
    add_gg_bf16("blk.1.attn_k.weight", k_w)
    add_gg_bf16("blk.1.attn_v.weight", v_w)
    add_gg_bf16("blk.1.attn_output.weight", o_w)
    add_gg_f32("blk.1.attn_q_norm.weight", qn + 1.0)
    add_gg_f32("blk.1.attn_k_norm.weight", kn + 1.0)
    add_gg_f32("blk.1.indexer.q_norm.weight", iqn + 1.0)
    add_gg_f32("blk.1.indexer.k_norm.weight", ikn + 1.0)
    add_gg_bf16("blk.1.indexer.q_proj.weight", iqk[: idx_n_heads * idx_head_dim, :])
    add_gg_bf16("blk.1.indexer.k_proj.weight", iqk[idx_n_heads * idx_head_dim :, :])

    # MTP block (blk.2 in GGUF, mtp.layers.0 in HF)
    m_en = rbf((H,))
    m_hn = rbf((hc_dim,))
    m_hchn = rbf((hc_dim,))
    m_fce = rbf((H, H))
    m_fch = rbf((H, H))
    m_hchd = rbf((lr, hc_dim))
    m_hchu = rbf((hc_dim, lr))
    st_shard1["mtp.pre_fc_norm_embedding.weight"] = ("BF16", m_en)
    st_shard1["mtp.pre_fc_norm_hidden.weight"] = ("BF16", m_hn)
    st_shard1["mtp.hyper_connection_mixer.hc_norm.weight"] = ("BF16", m_hchn)
    st_shard1["mtp.fc_embedding.weight"] = ("BF16", m_fce)
    st_shard1["mtp.fc_hidden.weight"] = ("BF16", m_fch)
    st_shard1["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = ("BF16", m_hchd)
    st_shard1["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = ("BF16", m_hchu)
    add_gg_f32("blk.2.nextn.enorm.weight", m_en + 1.0)
    add_gg_f32("blk.2.nextn.hnorm.weight", m_hn + 1.0)
    add_gg_f32("blk.2.nextn.hc_head_norm.weight", m_hchn + 1.0)
    add_gg_bf16("blk.2.nextn.eh_proj.weight", np.concatenate([m_fce, m_fch], axis=1))
    add_gg_bf16("blk.2.nextn.hc_head_down.weight", m_hchd)
    add_gg_bf16("blk.2.nextn.hc_head_up.weight", m_hchu)

    for mod, gpre in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
        hn = rbf((hc_dim,))
        hd_w = rbf((lr, hc_dim))
        hi_w = rbf((hc, hc_dim))
        hu_w = rbf((hc_dim, lr))
        st_shard1[f"mtp.layers.0.{mod}.hc_norm.weight"] = ("BF16", hn)
        st_shard1[f"mtp.layers.0.{mod}.input_mix_weight_down.weight"] = ("BF16", hd_w)
        st_shard1[f"mtp.layers.0.{mod}.block_inject_weight.weight"] = ("BF16", hi_w)
        st_shard1[f"mtp.layers.0.{mod}.input_mix_weight_up.weight"] = ("BF16", hu_w)
        add_gg_f32(f"blk.2.{gpre}_norm.weight", hn + 1.0)
        add_gg_bf16(f"blk.2.{gpre}_down_inject.weight", np.concatenate([hd_w, hi_w], axis=0))
        add_gg_bf16(f"blk.2.{gpre}_up.weight", hu_w)

    mq_w = rbf((2 * n_heads * head_dim, H))
    mk_w = rbf((n_kv_heads * head_dim, H))
    mv_w = rbf((n_kv_heads * head_dim, H))
    mo_w = rbf((H, n_heads * head_dim))
    mqn = rbf((head_dim,))
    mkn = rbf((head_dim,))
    miqn = rbf((idx_head_dim,))
    mikn = rbf((idx_head_dim,))
    miqk = rbf((idx_n_heads * idx_head_dim + idx_head_dim, H))
    m_router = rbf((E, H))
    m_sh_gi = rbf((1, H))
    m_sh_g = rbf((SI, H))
    m_sh_u = rbf((SI, H))
    m_sh_d = rbf((H, SI))
    m_ex_gu = rbf((E, 2 * EI, H))
    m_ex_d = rbf((E, H, EI))

    st_shard1["mtp.layers.0.self_attn.q_proj.weight"] = ("BF16", mq_w)
    st_shard1["mtp.layers.0.self_attn.k_proj.weight"] = ("BF16", mk_w)
    st_shard1["mtp.layers.0.self_attn.v_proj.weight"] = ("BF16", mv_w)
    st_shard1["mtp.layers.0.self_attn.o_proj.weight"] = ("BF16", mo_w)
    st_shard1["mtp.layers.0.self_attn.q_norm.weight"] = ("BF16", mqn)
    st_shard1["mtp.layers.0.self_attn.k_norm.weight"] = ("BF16", mkn)
    st_shard1["mtp.layers.0.self_attn.indexer.q_layernorm.weight"] = ("BF16", miqn)
    st_shard1["mtp.layers.0.self_attn.indexer.k_layernorm.weight"] = ("BF16", mikn)
    st_shard1["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] = ("BF16", miqk)
    st_shard1["mtp.layers.0.mlp.gate.weight"] = ("BF16", m_router)
    st_shard1["mtp.layers.0.mlp.shared_expert_gate.weight"] = ("BF16", m_sh_gi)
    st_shard1["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = ("BF16", m_sh_g)
    st_shard1["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = ("BF16", m_sh_u)
    st_shard1["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = ("BF16", m_sh_d)
    st_shard1["mtp.layers.0.mlp.experts.gate_up_proj"] = ("BF16", m_ex_gu)
    st_shard1["mtp.layers.0.mlp.experts.down_proj"] = ("BF16", m_ex_d)

    add_gg_bf16("blk.2.attn_q.weight", mq_w)
    add_gg_bf16("blk.2.attn_k.weight", mk_w)
    add_gg_bf16("blk.2.attn_v.weight", mv_w)
    add_gg_bf16("blk.2.attn_output.weight", mo_w)
    add_gg_f32("blk.2.attn_q_norm.weight", mqn + 1.0)
    add_gg_f32("blk.2.attn_k_norm.weight", mkn + 1.0)
    add_gg_f32("blk.2.indexer.q_norm.weight", miqn + 1.0)
    add_gg_f32("blk.2.indexer.k_norm.weight", mikn + 1.0)
    add_gg_bf16("blk.2.indexer.q_proj.weight", miqk[: idx_n_heads * idx_head_dim, :])
    add_gg_bf16("blk.2.indexer.k_proj.weight", miqk[idx_n_heads * idx_head_dim :, :])
    add_gg_bf16("blk.2.ffn_gate_inp.weight", m_router)
    add_gg_bf16("blk.2.ffn_gate_inp_shexp.weight", m_sh_gi.reshape(H))
    add_gg_bf16("blk.2.ffn_gate_shexp.weight", m_sh_g)
    add_gg_bf16("blk.2.ffn_up_shexp.weight", m_sh_u)
    add_gg_bf16("blk.2.ffn_down_shexp.weight", m_sh_d)
    add_gg_bf16("blk.2.ffn_gate_up_exps.weight", m_ex_gu)
    add_gg_bf16("blk.2.ffn_down_exps.weight", m_ex_d)

    # Write sharded safetensors dir
    st_dir.mkdir(parents=True, exist_ok=True)
    _write_safetensors(st_dir / "model-00001-of-00004.safetensors", st_shard0)
    _write_safetensors(st_dir / "model-00002-of-00004.safetensors", st_shard1)
    _write_safetensors(st_dir / "model-00003-of-00004.safetensors", st_ple_shard)
    _write_safetensors(st_dir / "model-00004-of-00004.safetensors", st_vis_shard)
    weight_map = {}
    for k in st_shard0:
        weight_map[k] = "model-00001-of-00004.safetensors"
    for k in st_shard1:
        weight_map[k] = "model-00002-of-00004.safetensors"
    for k in st_ple_shard:
        weight_map[k] = "model-00003-of-00004.safetensors"
    for k in st_vis_shard:
        weight_map[k] = "model-00004-of-00004.safetensors"
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    (st_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "_name_or_path": "Qwen/Qwen4-Tiny-Parity",
                "image_token_id": 250,
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 2,
                    "hidden_size": H,
                    "hc_count": hc,
                    "hc_lowrank": lr,
                    "num_attention_heads": n_heads,
                    "num_key_value_heads": n_kv_heads,
                    "head_dim": head_dim,
                    "partial_rotary_factor": rope_dims / head_dim,
                    "rope_theta": 10000000.0,
                    "indexer_n_heads": idx_n_heads,
                    "indexer_head_dim": idx_head_dim,
                    "indexer_budget": 128,
                    "indexer_compress_ratio": 4,
                    "linear_conv_kernel_dim": ssm_ck,
                    "linear_key_head_dim": ssm_hd,
                    "linear_value_head_dim": ssm_hd,
                    "linear_num_key_heads": ssm_n_k,
                    "linear_num_value_heads": ssm_n_v,
                    "full_attention_interval": 2,
                    "num_experts": E,
                    "num_experts_per_tok": top_k,
                    "moe_intermediate_size": EI,
                    "shared_expert_intermediate_size": SI,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": V,
                    "eos_token_id": 252,
                    "ngram_size": ple_ng,
                    "heads_per_ngram": ple_hpn,
                    "ple_embed_dim": ple_embed_dim,
                    "ple_conv_kernel_size": ple_ck,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_synthetic_hf_tokenizer(st_dir, vocab_size=V, subdir="tokenizer-compat")

    # Write matching GGUF (with tokenizer metadata so pack_qwen4_gguf succeeds)
    tok_list = [f"t{i}" for i in range(V)]
    tok_types = [1] * V
    _write_gguf(
        gguf_path,
        kv={
            "general.architecture": (8, "qwen4exp"),
            "general.name": (8, "Qwen4-Tiny-Parity"),
            "qwen4exp.block_count": (4, 3),  # 2 trunk + 1 MTP
            "qwen4exp.nextn_predict_layers": (4, 1),
            "qwen4exp.embedding_length": (4, H),
            "qwen4exp.hyper_connection.count": (4, hc),
            "qwen4exp.hyper_connection.low_rank": (4, lr),
            "qwen4exp.attention.head_count": (4, n_heads),
            "qwen4exp.attention.head_count_kv": (4, n_kv_heads),
            "qwen4exp.attention.key_length": (4, head_dim),
            "qwen4exp.rope.dimension_count": (4, rope_dims),
            "qwen4exp.attention.indexer.head_count": (4, idx_n_heads),
            "qwen4exp.attention.indexer.key_length": (4, idx_head_dim),
            "qwen4exp.attention.indexer.top_k": (4, 128),
            "qwen4exp.attention.compress_ratios": (9, (4, [0, 4])),
            "qwen4exp.ssm.conv_kernel": (4, ssm_ck),
            "qwen4exp.ssm.state_size": (4, ssm_hd),
            "qwen4exp.ssm.group_count": (4, ssm_n_k),
            "qwen4exp.ssm.time_step_rank": (4, ssm_n_v),
            "qwen4exp.full_attention_interval": (4, 2),
            "qwen4exp.expert_count": (4, E),
            "qwen4exp.expert_used_count": (4, top_k),
            "qwen4exp.expert_feed_forward_length": (4, EI),
            "qwen4exp.expert_shared_feed_forward_length": (4, SI),
            "qwen4exp.attention.layer_norm_rms_epsilon": (6, 1e-6),
            "qwen4exp.rope.freq_base": (6, 10000000.0),
            "qwen4exp.ple.layers": (9, (4, [0])),
            "qwen4exp.ple.ngram_size": (4, ple_ng),
            "qwen4exp.ple.heads_per_ngram": (4, ple_hpn),
            "qwen4exp.embedding_length_per_layer_input": (4, ple_hd),
            "qwen4exp.ple.conv_kernel": (4, ple_ck),
            "qwen4exp.ple.eos_token_id": (4, 252),
            "qwen4exp.ple.image_token_id": (4, 250),
            "tokenizer.ggml.model": (8, "gpt2"),
            "tokenizer.ggml.tokens": (9, (8, tok_list)),
            "tokenizer.ggml.token_type": (9, (5, tok_types)),
            "tokenizer.ggml.eos_token_id": (4, 252),
            "tokenizer.ggml.bos_token_id": (4, 251),
        },
        tensors=gg_tensors,
    )


def _build_synthetic_dense_safetensors(st_dir: Path) -> None:
    rng = np.random.default_rng(777)
    H = 256
    I = 512
    n_heads = 4
    n_kv_heads = 2
    head_dim = 64
    V = 256
    L = 2

    def rbf(shape: tuple[int, ...]) -> np.ndarray:
        return _bf16_roundtrip_f32((rng.standard_normal(shape) * 0.05).astype(np.float32))

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": ("BF16", rbf((V, H))),
        "model.norm.weight": ("BF16", rbf((H,))),
        "lm_head.weight": ("BF16", rbf((V, H))),
    }
    for l in range(L):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", rbf((H,)))
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", rbf((H,)))
        tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", rbf((n_heads * head_dim, H)))
        tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", rbf((n_kv_heads * head_dim, H)))
        tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", rbf((n_kv_heads * head_dim, H)))
        tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", rbf((H, n_heads * head_dim)))
        tensors[f"{p}.mlp.gate_proj.weight"] = ("BF16", rbf((I, H)))
        tensors[f"{p}.mlp.up_proj.weight"] = ("BF16", rbf((I, H)))
        tensors[f"{p}.mlp.down_proj.weight"] = ("BF16", rbf((H, I)))

    st_dir.mkdir(parents=True, exist_ok=True)
    _write_safetensors(st_dir / "model.safetensors", tensors)
    (st_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "_name_or_path": "meta-llama/Llama-Tiny-BF16",
                "num_hidden_layers": L,
                "hidden_size": H,
                "intermediate_size": I,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "head_dim": head_dim,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192,
                },
                "vocab_size": V,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_synthetic_hf_tokenizer(st_dir, vocab_size=V)


class TestSafetensorsPackAndHub(unittest.TestCase):
    def test_hf_tokenizer_loads_from_tokenizer_compat_and_preserves_specials(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "_name_or_path": "Qwen4-Test"}))
            _write_synthetic_hf_tokenizer(d, vocab_size=256, subdir="tokenizer-compat")
            tok = GgufTokenizer.from_hf_dir(d)
            self.assertEqual(tok.vocab_size, 256)
            self.assertEqual(tok.eos_token_id, 252)
            ids = tok.encode("<|im_start|><think>hi world</think><tool_call>")
            self.assertIn(251, ids)
            self.assertIn(253, ids)
            self.assertIn(254, ids)
            self.assertIn(255, ids)
            self.assertEqual(tok.decode(ids), "<think>hi world</think><tool_call>")
            self.assertEqual(
                tok.decode(ids, skip_special_tokens=False),
                "<|im_start|><think>hi world</think><tool_call>",
            )
            saved = tok.save(d / TOKENIZER_FILENAME)
            tok2 = GgufTokenizer.load(saved)
            self.assertEqual(tok2.encode("<tool_call>hi"), tok.encode("<tool_call>hi"))

    def test_qwen4_bf16_safetensors_bit_exact_parity_vs_gguf_and_deep_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st_dir = root / "qwen4_bf16"
            gguf_path = root / "qwen4.gguf"
            ple_gguf_path = root / "qwen4_ple_q8.gguf"
            out_st = root / "pack_from_bf16"
            out_gg = root / "pack_from_gguf"
            out_st_ple_bf16 = root / "pack_from_bf16_native_ple"

            _build_synthetic_qwen4_pair(st_dir, gguf_path, ple_gguf_path)

            self.assertTrue(is_safetensors_source(st_dir))
            st_info = inspect_safetensors_dir(st_dir)
            self.assertEqual(st_info.recommended_format, "HQQW4001")
            self.assertTrue(st_info.supported_for_pack)
            self.assertTrue(st_info.has_hf_tokenizer)

            # 1. Pack directly from BF16 safetensors reusing Q8_0 PLE GGUF (zero libggml!)
            m_st = pack_qwen4_safetensors(
                st_dir, out_st, ple_gguf=ple_gguf_path, ple_mode="reference", stages=2, use_cuda=False
            )
            # 2. Pack equivalent GGUF
            m_gg = pack_qwen4_gguf(
                gguf_path, out_gg, ple_gguf=ple_gguf_path, ple_mode="reference", stages=2, use_cuda=False
            )

            # Deep CRC32C verify both packs
            rep_st = verify_model_pack(out_st, deep=True)
            rep_gg = verify_model_pack(out_gg, deep=True)
            self.assertTrue(rep_st.verified, rep_st.errors)
            self.assertTrue(rep_gg.verified, rep_gg.errors)
            self.assertEqual(m_st["source_precision"], "bf16_safetensors")

            # BIT-FOR-BIT EXACT BINARY PARITY across ALL 6 binary files!
            for fname in (
                "trunk_qwen4.bin",
                "token_embd_f16.bin",
                "experts_s0.bin",
                "experts_s1.bin",
                "mtp_qwen4.bin",
                "rht_signs.bin",
            ):
                b_st = (out_st / fname).read_bytes()
                b_gg = (out_gg / fname).read_bytes()
                self.assertEqual(len(b_st), len(b_gg), f"{fname} size mismatch")
                self.assertEqual(b_st, b_gg, f"{fname} binary mismatch between BF16 safetensors and GGUF pack!")

            # 3. Also test packing native BF16 PLE shards directly (no --ple-gguf -> ple_table.bin ttype=30)
            m_ple = pack_qwen4_safetensors(st_dir, out_st_ple_bf16, ple_gguf=None, stages=2, use_cuda=False)
            self.assertEqual(m_ple["ple"]["ttype"], 30)
            self.assertEqual(m_ple["ple"]["n_rows"], 128)
            self.assertEqual(m_ple["ple"]["row_bytes"], 128)
            self.assertTrue((out_st_ple_bf16 / "ple_table.bin").is_file())
            self.assertEqual((out_st_ple_bf16 / "ple_table.bin").stat().st_size % 4096, 0)
            rep_ple = verify_model_pack(out_st_ple_bf16, deep=True)
            self.assertTrue(rep_ple.verified, rep_ple.errors)

    def test_dense_bf16_safetensors_pack_rope_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st_dir = root / "llama_bf16"
            out_dir = root / "llama_pack"
            _build_synthetic_dense_safetensors(st_dir)

            # Verify split-half -> interleaved RoPE permutation invertibility & order
            w_test = np.arange(2 * 6 * 4, dtype=np.float32).reshape(2 * 6, 4)
            w_inter = permute_rope_split_to_interleaved(w_test, n_heads=2, head_dim=6)
            # Head 0 row 0 -> 0, row 1 -> 3, row 2 -> 1, row 3 -> 4, row 4 -> 2, row 5 -> 5
            np.testing.assert_array_equal(w_inter[0], w_test[0])
            np.testing.assert_array_equal(w_inter[1], w_test[3])
            np.testing.assert_array_equal(w_inter[2], w_test[1])
            np.testing.assert_array_equal(w_inter[3], w_test[4])

            # Verify Llama-3 smooth RoPE frequency divisors
            rf = compute_llama3_rope_freqs(
                64,
                500000.0,
                {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
            )
            self.assertEqual(rf.shape, (32,))
            self.assertAlmostEqual(float(rf[0]), 1.0, places=5)
            self.assertAlmostEqual(float(rf[-1]), 8.0, places=5)
            self.assertTrue(np.all(np.diff(rf) >= -1e-6))

            # Pack via CLI (dry-run + real CPU pack, ZERO libggml!)
            self.assertEqual(cli_main(["pack", str(st_dir), "-o", str(out_dir), "--dry-run"]), 0)
            self.assertEqual(cli_main(["pack", str(st_dir), "-o", str(out_dir), "--cpu"]), 0)

            rep = verify_model_pack(out_dir, deep=True)
            self.assertTrue(rep.verified, rep.errors)
            info = inspect_model_pack(out_dir)
            self.assertEqual(info.format, "HQDN0001")
            self.assertTrue(info.has_tokenizer)
            self.assertEqual(info.manifest["source_precision"], "bf16_safetensors")

    def test_hub_classify_and_smart_safetensors_pull_skips_visual_and_ple_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo_dir = root / "mock_hf_repo"
            gguf_unused = root / "unused.gguf"
            ple_gguf = root / "qwen4_ple_q8.gguf"
            out_pack = root / "pulled_qwen4_pack"
            _build_synthetic_qwen4_pair(repo_dir, gguf_unused, ple_gguf)

            # Build file listing mirroring HF tree API
            all_files: list[HubFileEntry] = []
            for p in sorted(repo_dir.rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(repo_dir)).replace("\\", "/")
                    all_files.append(HubFileEntry(path=rel, size=p.stat().st_size))

            insp = classify_hf_files("Qwen/Qwen4-Tiny-Parity", all_files)
            self.assertEqual(insp.kind, "safetensors")
            self.assertEqual(len(insp.safetensors_files), 4)

            wmap = json.loads((repo_dir / "model.safetensors.index.json").read_text())["weight_map"]
            sel_all, skip_vis = select_safetensors_shards(insp, wmap, skip_visual=True, skip_ple_shards=False)
            self.assertEqual([f.path for f in skip_vis], ["model-00004-of-00004.safetensors"])
            self.assertEqual(len(sel_all), 3)

            sel_lm, skip_ple_vis = select_safetensors_shards(insp, wmap, skip_visual=True, skip_ple_shards=True)
            self.assertEqual(
                sorted(f.path for f in skip_ple_vis),
                ["model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"],
            )
            self.assertEqual(
                sorted(f.path for f in sel_lm),
                ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors"],
            )

            # Spin up local mock HF HTTP server and run full pull_model_from_hub!
            requested_paths: list[str] = []

            class MockHFHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:
                    return

                def do_GET(self) -> None:
                    requested_paths.append(self.path)
                    if self.path.startswith("/api/models/Qwen/Qwen4-Tiny-Parity/tree/main"):
                        payload = [
                            {"type": "file", "path": fe.path, "size": fe.size, "oid": "abc"}
                            for fe in all_files
                        ]
                        raw = json.dumps(payload).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    prefix = "/Qwen/Qwen4-Tiny-Parity/resolve/main/"
                    if self.path.startswith(prefix):
                        rel = self.path[len(prefix) :]
                        fp = repo_dir / rel
                        if fp.is_file():
                            raw = fp.read_bytes()
                            self.send_response(200)
                            self.send_header("Content-Length", str(len(raw)))
                            self.end_headers()
                            self.wfile.write(raw)
                            return
                    self.send_response(404)
                    self.end_headers()

            with socketserver.ThreadingTCPServer(("127.0.0.1", 0), MockHFHandler) as httpd:
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                try:
                    endpoint = f"http://127.0.0.1:{port}"
                    plan = pull_model_from_hub(
                        "Qwen/Qwen4-Tiny-Parity",
                        output_dir=out_pack,
                        ple_gguf=ple_gguf,
                        endpoint=endpoint,
                        dry_run=True,
                        notify_server=False,
                    )
                    self.assertEqual(plan["mode"], "safetensors_auto_pack")
                    self.assertEqual(len(plan["selected_shards"]), 2)
                    self.assertEqual(len(plan["skipped_shards"]), 2)

                    res = pull_model_from_hub(
                        "Qwen/Qwen4-Tiny-Parity",
                        output_dir=out_pack,
                        ple_gguf=ple_gguf,
                        endpoint=endpoint,
                        keep_gguf=False,
                        notify_server=False,
                        pack_callback=lambda src, dst: (
                            pack_qwen4_safetensors(src, dst, ple_gguf=ple_gguf, use_cuda=False),
                            0,
                        )[1],
                    )
                    self.assertTrue(res["verified"])
                    self.assertEqual(res["format"], "HQQW4001")
                    # Staging dir cleaned up automatically
                    self.assertFalse((out_pack / ".safetensors_download").exists())
                    # Verify skipped shards were NEVER requested over HTTP!
                    self.assertFalse(any("00003-of-00004" in p for p in requested_paths))
                    self.assertFalse(any("00004-of-00004" in p for p in requested_paths))
                finally:
                    httpd.shutdown()

    def test_mse_scale_clipping_beats_absmax_and_preserves_zero_rows(self) -> None:
        from harpq.hadamard_rotation import DEFAULT_RHT_SEED, fwht128, rht128_signs
        from harpq.packers.qwen4_moe import GpuQuantizer, quantize_pack_hqsp0001_np

        def _deq_rot(sc_u16: np.ndarray, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray | None, prefix: int) -> np.ndarray:
            R, nb = sc_u16.shape
            C = nb * 128
            s1 = sc_u16.view(np.float16).astype(np.float32)

            def _u2(p: np.ndarray) -> np.ndarray:
                out = np.empty((R, C), dtype=np.float32)
                out[:, 0::4] = p & 3
                out[:, 1::4] = (p >> 2) & 3
                out[:, 2::4] = (p >> 4) & 3
                out[:, 3::4] = (p >> 6) & 3
                return out.reshape(R, nb, 128)

            acc = (2.0 * _u2(p0) - 3.0) * s1[:, :, None]
            if prefix >= 2:
                acc = acc + (2.0 * _u2(p1) - 3.0) * (s1 * 0.25)[:, :, None]
            if prefix >= 3:
                assert p2 is not None
                acc = acc + (2.0 * _u2(p2) - 3.0) * (s1 * 0.0625)[:, :, None]
            return acc

        rng = np.random.default_rng(20261215)
        w = (rng.standard_t(df=4.5, size=(128, 256)) * 0.025).astype(np.float32)
        w[:, ::32] *= 4.0  # channel outliers
        w[0, :] = 0.0  # all-zero row invariant
        signs = rht128_signs(256, DEFAULT_RHT_SEED).astype(np.float32)
        w_rot = fwht128((w * signs).reshape(128 * 2, 128)).reshape(128, 2, 128)

        # Stage-2 (4-bit experts / dense layers): MSE beats absmax on BOTH p1 and p2 and on every single group!
        sc_a2, a2_0, a2_1, _ = quantize_pack_hqsp0001_np(w, stages=2, scale_mode="absmax")
        sc_m2, m2_0, m2_1, _ = quantize_pack_hqsp0001_np(w, stages=2, scale_mode="mse")
        self.assertTrue(np.all(sc_m2[0] == 0))
        self.assertTrue(np.all(m2_0[0] == 0) and np.all(m2_1[0] == 0))

        err_a2_p1 = np.mean((w_rot - _deq_rot(sc_a2, a2_0, a2_1, None, 1)) ** 2)
        err_m2_p1 = np.mean((w_rot - _deq_rot(sc_m2, m2_0, m2_1, None, 1)) ** 2)
        err_a2_p2 = np.mean((w_rot - _deq_rot(sc_a2, a2_0, a2_1, None, 2)) ** 2, axis=2)
        err_m2_p2 = np.mean((w_rot - _deq_rot(sc_m2, m2_0, m2_1, None, 2)) ** 2, axis=2)
        self.assertLess(err_m2_p1, err_a2_p1 * 0.88)
        self.assertLess(float(err_m2_p2.mean()), float(err_a2_p2.mean()) * 0.86)
        self.assertTrue(np.all(err_m2_p2 <= err_a2_p2 + 1e-10))

        # Stage-3 (6-bit trunk / lm_head): MSE beats absmax on p3 AND every single group!
        sc_a3, a3_0, a3_1, a3_2 = quantize_pack_hqsp0001_np(w, stages=3, scale_mode="absmax")
        sc_m3, m3_0, m3_1, m3_2 = quantize_pack_hqsp0001_np(w, stages=3, scale_mode="mse")
        err_a3_p3 = np.mean((w_rot - _deq_rot(sc_a3, a3_0, a3_1, a3_2, 3)) ** 2, axis=2)
        err_m3_p3 = np.mean((w_rot - _deq_rot(sc_m3, m3_0, m3_1, m3_2, 3)) ** 2, axis=2)
        self.assertLess(float(err_m3_p3.mean()), float(err_a3_p3.mean()) * 0.90)
        self.assertTrue(np.all(err_m3_p3 <= err_a3_p3 + 1e-10))

        # GpuQuantizer CPU fallback matches reference identically and passes self_verify()
        q = GpuQuantizer(use_cuda=False, scale_mode="mse")
        q.self_verify()
        sc_q2, q2_0, q2_1, _ = q.quantize_hqsp0001(w, stages=2)
        self.assertTrue(np.array_equal(sc_q2, sc_m2))
        self.assertTrue(np.array_equal(q2_0, m2_0))
        self.assertTrue(np.array_equal(q2_1, m2_1))

    def test_dense_bf16_scale_mode_manifest_and_cli_dry_run(self) -> None:
        from harpq.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st_dir = root / "dense_bf16"
            _build_synthetic_dense_safetensors(st_dir)

            out_mse = root / "pack_mse"
            out_abs = root / "pack_abs"
            m_mse = pack_dense_safetensors(st_dir, out_mse, use_cuda=False, scale_mode="mse")
            m_abs = pack_dense_safetensors(st_dir, out_abs, use_cuda=False, scale_mode="absmax")
            self.assertEqual(m_mse["scale_mode"], "mse")
            self.assertEqual(m_abs["scale_mode"], "absmax")
            # Same binary layout & size, different optimized scales/codes
            self.assertEqual(
                (out_mse / "layers_s0.bin").stat().st_size,
                (out_abs / "layers_s0.bin").stat().st_size,
            )
            self.assertNotEqual(
                (out_mse / "layers_s0.bin").read_bytes(),
                (out_abs / "layers_s0.bin").read_bytes(),
            )
            self.assertTrue(verify_model_pack(out_mse, deep=True).verified)

            # CLI dry-run exposes scale_mode cleanly
            rc = cli_main(["pack", str(st_dir), "-o", str(root / "dry_out"), "--scale-mode", "mse", "--dry-run"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
