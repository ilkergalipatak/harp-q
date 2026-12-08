"""G62: 4th Model Architecture — Full 36-layer Qwen2.5-3B live on exclusive 0 MiB RTX 4090.

First live end-to-end validation of:
  - Non-zero Q/K/V attention biases (bias != nullptr inside libharpq_sym_gemv.so FP16 CUDA kernel!)
  - 8:1 GQA (16 Q heads : 2 KV heads, k/v dim = 256), 151,936 vocab (tied embeddings), RoPE theta=1,000,000
  - 36 layers x 7 linear matrices = 252 matrices (all dims 2048/256/11008 exact multiples of 128)
  - Real Linux O_DIRECT cold boot + SSE4.2 CRC32C + parent_sha256 chaining (756/756 O_DIRECT reads)
  - Untouched WikiText-2 TEST (16 x 512 = 8,176 targets) across BF16 vs HARP-Q (p1, p2, q4_equal_attn, p3)
  - Zero-Shot Reasoning (800 real questions: ARC-Easy, ARC-Challenge, BoolQ, HellaSwag) BF16 vs HARP-Q
  - 1-bit tamper fault injection + resilient single-matrix fallback
  - Exclusive-GPU FP16 Static-KV CUDA Graph decode (p1, p2, q4_equal_attn, p3, live mid-sentence p2->p3)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import ChecksumMismatchError, sha256_file as digest
from harpq.symmetric_pack import (
    SymmetricPackReader,
    SymmetricPackWriter,
    register_native_crc32c_lib,
)
from harpq.symmetric_progressive import SymmetricProgressiveMatrix, SymmetricStage
from run_g50_mistral_live_cuda import GpuPackedMatrix, pack_sym_nest_rht_gpu
from run_g53_cudagraph_and_longctx import bootstrap_delta_nll, build_longctx_panel, rotate_half
from run_g55_fp16_fused_cudagraph import SymFusedF16CudaLib
from run_g60_exclusive_abba import query_gpu_telemetry
from run_g61_mistral_diverse_tests import prepare_mc_tasks, rmsnorm, score_mc_runner


def load_safetensors_index(model_dir: Path) -> dict[str, Path]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        return {k: model_dir / v for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    out = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = shard
    return out


def build_panel_generic(text_path: Path, tok, n_docs: int, seq_len: int) -> np.ndarray:
    """Build deterministic non-overlapping (n_docs, seq_len) panel supporting both BOS and BOS-less tokenizers (Qwen2.5/Qwen3)."""
    ids = tok.encode(text_path.read_text(encoding="utf-8"), add_special_tokens=False)
    bos = tok.bos_token_id
    rows = []
    if bos is not None:
        step = seq_len - 1
        assert len(ids) >= n_docs * step
        for i in range(n_docs):
            rows.append([int(bos)] + [int(x) for x in ids[i * step : (i + 1) * step]])
    else:
        assert len(ids) >= n_docs * seq_len
        for i in range(n_docs):
            rows.append([int(x) for x in ids[i * seq_len : (i + 1) * seq_len]])
    return np.asarray(rows, dtype=np.int64)


def get_rope_theta(cfg) -> float:
    rt = getattr(cfg, "rope_theta", None)
    if rt is not None:
        return float(rt)
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict) and "rope_theta" in rs:
        return float(rs["rope_theta"])
    return 1000000.0


def build_rope_tables(max_seq: int, head_dim: int, theta: float, device: t.device, dtype: t.dtype) -> tuple[t.Tensor, t.Tensor]:
    inv_freq = 1.0 / (theta ** (t.arange(0, head_dim, 2, device=device, dtype=t.float32) / head_dim))
    pos = t.arange(max_seq, device=device, dtype=t.float32)
    freqs = t.outer(pos, inv_freq)
    emb = t.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()


def gqa_sdpa_general(
    q: t.Tensor,      # (1, n_heads, q_len, head_dim)
    k_all: t.Tensor,  # (1, n_kv, kv_len, head_dim)
    v_all: t.Tensor,  # (1, n_kv, kv_len, head_dim)
    start_pos: int,
) -> t.Tensor:
    _, n_heads, q_len, head_dim = q.shape
    n_kv = k_all.shape[1]
    kv_len = k_all.shape[2]
    rep = n_heads // n_kv
    k_exp = k_all.unsqueeze(2).expand(1, n_kv, rep, kv_len, head_dim).reshape(1, n_heads, kv_len, head_dim)
    v_exp = v_all.unsqueeze(2).expand(1, n_kv, rep, kv_len, head_dim).reshape(1, n_heads, kv_len, head_dim)
    if q_len == 1:
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
    elif start_pos == 0 and q_len == kv_len:
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
    else:
        q_pos = t.arange(start_pos, start_pos + q_len, device=q.device).unsqueeze(1)
        k_pos = t.arange(kv_len, device=q.device).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos <= q_pos))
    return out.transpose(1, 2).reshape(q_len, n_heads * head_dim).contiguous()


def gemv_f16_with_bias(
    f16_lib: SymFusedF16CudaLib,
    x_rot: t.Tensor,
    pm: GpuPackedMatrix,
    prefix: int,
    bias_f16: t.Tensor | None,
    out: t.Tensor,
) -> None:
    """Invoke harpq_sym_gemv_prerotated_batch_f16_cuda with optional native device FP16 bias."""
    c0, c1, c2, c3, s0 = f16_lib._ptrs(pm, prefix)
    b_ptr = bias_f16.data_ptr() if bias_f16 is not None else 0
    stream = t.cuda.current_stream().cuda_stream
    err = f16_lib.lib.harpq_sym_gemv_prerotated_batch_f16_cuda(
        x_rot.data_ptr(), b_ptr, out.data_ptr(),
        x_rot.shape[0], pm.rows, pm.cols, pm.rows, pm.cols, prefix,
        c0, c1, c2, c3, s0, 0, 0, 0, stream,
    )
    if err != 0:
        raise RuntimeError(f"harpq_sym_gemv_prerotated_batch_f16_cuda(bias) err={err}")


class DenseQwen25Runner:
    """Full in-VRAM native BF16 Qwen2.5-3B runner (~6.2 GB VRAM)."""

    def __init__(self, cfg, w_idx: dict[str, Path], device: t.device, max_seq: int = 2048) -> None:
        self.device = device
        self.dtype = t.bfloat16
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = self.hidden // self.n_heads
        self.eps = float(cfg.rms_norm_eps)

        def load(key: str) -> t.Tensor:
            with safe_open(str(w_idx[key]), framework="pt", device="cpu") as f:
                return f.get_tensor(key).to(device=device, dtype=self.dtype).contiguous()

        self.embed_w = load("model.embed_tokens.weight")
        self.norm_w = load("model.norm.weight")
        self.lm_head_w = self.embed_w if bool(getattr(cfg, "tie_word_embeddings", False)) or ("lm_head.weight" not in w_idx) else load("lm_head.weight")
        self.in_norm_w = [load(f"model.layers.{i}.input_layernorm.weight") for i in range(self.n_layers)]
        self.post_norm_w = [load(f"model.layers.{i}.post_attention_layernorm.weight") for i in range(self.n_layers)]
        self.cos_table, self.sin_table = build_rope_tables(max_seq, self.head_dim, get_rope_theta(cfg), device, self.dtype)

        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            self.layers.append((
                load(f"{p}.self_attn.q_proj.weight"), load(f"{p}.self_attn.q_proj.bias"),
                load(f"{p}.self_attn.k_proj.weight"), load(f"{p}.self_attn.k_proj.bias"),
                load(f"{p}.self_attn.v_proj.weight"), load(f"{p}.self_attn.v_proj.bias"),
                load(f"{p}.self_attn.o_proj.weight"),
                load(f"{p}.mlp.gate_proj.weight"),
                load(f"{p}.mlp.up_proj.weight"),
                load(f"{p}.mlp.down_proj.weight"),
            ))

    @t.no_grad()
    def _forward_chunk(self, ids_t: t.Tensor, start_pos: int, past_k, past_v, return_kv: bool, only_last_logits: bool):
        seq = int(ids_t.shape[0])
        h = F.embedding(ids_t, self.embed_w)
        cos = self.cos_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        sin = self.sin_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        new_k = [] if return_kv else None
        new_v = [] if return_kv else None

        for i in range(self.n_layers):
            wq, bq, wk, bk, wv, bv, wo, wg, wu, wd = self.layers[i]
            hn = rmsnorm(h, self.in_norm_w[i], self.eps)
            q = F.linear(hn, wq, bq).view(1, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = F.linear(hn, wk, bk).view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
            v = F.linear(hn, wv, bv).view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            if past_k is not None:
                k_all = t.cat((past_k[i], k), dim=2)
                v_all = t.cat((past_v[i], v), dim=2)
            else:
                k_all, v_all = k, v
            if return_kv:
                new_k.append(k_all)
                new_v.append(v_all)
            ao = gqa_sdpa_general(q, k_all, v_all, start_pos)
            h = h + F.linear(ao, wo)
            hn2 = rmsnorm(h, self.post_norm_w[i], self.eps)
            mid = F.silu(F.linear(hn2, wg)) * F.linear(hn2, wu)
            h = h + F.linear(mid, wd)

        h_sel = h[-1:] if only_last_logits else h
        hf = rmsnorm(h_sel, self.norm_w, self.eps)
        logits = F.linear(hf, self.lm_head_w).float()
        return logits, new_k, new_v

    @t.no_grad()
    def score_panel(self, panel_ids: np.ndarray) -> np.ndarray:
        rows = []
        for d_i in range(panel_ids.shape[0]):
            inp = t.from_numpy(panel_ids[d_i, :-1].copy()).to(self.device)
            lbl = t.from_numpy(panel_ids[d_i, 1:].copy()).to(self.device)
            logits, _, _ = self._forward_chunk(inp, 0, None, None, return_kv=False, only_last_logits=False)
            ld = logits.double()
            loss = ld.logsumexp(-1) - ld.gather(1, lbl[:, None])[:, 0]
            rows.append(loss.cpu().numpy())
        t.cuda.synchronize()
        return np.stack(rows)

    @t.no_grad()
    def prefill_and_last_logits(self, ids: list[int], chunk_size: int = 512):
        past_k, past_v, last_logits = None, None, None
        for start in range(0, len(ids), chunk_size):
            end = min(len(ids), start + chunk_size)
            chunk = t.tensor(ids[start:end], device=self.device, dtype=t.long)
            last_logits, past_k, past_v = self._forward_chunk(
                chunk, start, past_k, past_v, return_kv=True, only_last_logits=(end == len(ids))
            )
        return past_k, past_v, last_logits[0]

    @t.no_grad()
    def continuation_logits(self, ids: list[int], past_k, past_v, start_pos: int) -> t.Tensor:
        chunk = t.tensor(ids, device=self.device, dtype=t.long)
        logits, _, _ = self._forward_chunk(chunk, start_pos, past_k, past_v, return_kv=False, only_last_logits=False)
        return logits


class HarpqQwen25Runner:
    """Zero-weight-materialization HARP-Q FP16 CUDA runner for Qwen2.5-3B (with native bias != nullptr)."""

    def __init__(
        self,
        cfg,
        w_idx: dict[str, Path],
        f16_lib: SymFusedF16CudaLib,
        packed_map: dict[str, GpuPackedMatrix],
        signs_by_dim: dict[int, t.Tensor],
        device: t.device,
        max_seq: int = 2048,
        chunk_size: int = 512,
    ) -> None:
        self.lib = f16_lib
        self.device = device
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.inter = int(cfg.intermediate_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = self.hidden // self.n_heads
        self.kv_dim = self.n_kv * self.head_dim
        self.eps = float(cfg.rms_norm_eps)
        self.chunk_size = chunk_size
        self.mode = "p3"

        def load_f16(key: str) -> t.Tensor:
            with safe_open(str(w_idx[key]), framework="pt", device="cpu") as f:
                return f.get_tensor(key).to(device=device, dtype=t.float16).contiguous()

        self.embed_w = load_f16("model.embed_tokens.weight")
        self.norm_w = load_f16("model.norm.weight")
        self.lm_head_w = self.embed_w if bool(getattr(cfg, "tie_word_embeddings", False)) or ("lm_head.weight" not in w_idx) else load_f16("lm_head.weight")
        self.in_norm_w = [load_f16(f"model.layers.{i}.input_layernorm.weight") for i in range(self.n_layers)]
        self.post_norm_w = [load_f16(f"model.layers.{i}.post_attention_layernorm.weight") for i in range(self.n_layers)]
        self.q_bias = [load_f16(f"model.layers.{i}.self_attn.q_proj.bias") for i in range(self.n_layers)]
        self.k_bias = [load_f16(f"model.layers.{i}.self_attn.k_proj.bias") for i in range(self.n_layers)]
        self.v_bias = [load_f16(f"model.layers.{i}.self_attn.v_proj.bias") for i in range(self.n_layers)]
        self.cos_table, self.sin_table = build_rope_tables(max_seq, self.head_dim, get_rope_theta(cfg), device, t.float16)

        self.signs_h = signs_by_dim[self.hidden]
        self.signs_i = signs_by_dim[self.inter]
        self.packed_map = packed_map

        self._rot_h = t.empty((chunk_size, self.hidden), device=device, dtype=t.float16)
        self._rot_i = t.empty((chunk_size, self.inter), device=device, dtype=t.float16)
        self._q = t.empty((chunk_size, self.hidden), device=device, dtype=t.float16)
        self._k = t.empty((chunk_size, self.kv_dim), device=device, dtype=t.float16)
        self._v = t.empty((chunk_size, self.kv_dim), device=device, dtype=t.float16)
        self._o = t.empty((chunk_size, self.hidden), device=device, dtype=t.float16)
        self._mid = t.empty((chunk_size, self.inter), device=device, dtype=t.float16)
        self._down = t.empty((chunk_size, self.hidden), device=device, dtype=t.float16)

    def _prefix(self, name: str, pm: GpuPackedMatrix) -> int:
        if self.mode == "p1":
            req = 1
        elif self.mode == "p2":
            req = 2
        elif self.mode == "p3":
            req = 3
        elif self.mode == "q4_equal_attn":
            req = 3 if ".self_attn." in name else 2
        else:
            raise ValueError(self.mode)
        return min(req, len(pm.codes))

    @t.no_grad()
    def _forward_chunk(self, ids_t: t.Tensor, start_pos: int, past_k, past_v, return_kv: bool, only_last_logits: bool):
        seq = int(ids_t.shape[0])
        rot_h = self._rot_h[:seq]
        rot_i = self._rot_i[:seq]
        qb = self._q[:seq]
        kb = self._k[:seq]
        vb = self._v[:seq]
        ob = self._o[:seq]
        mb = self._mid[:seq]
        db = self._down[:seq]

        h = F.embedding(ids_t, self.embed_w)
        cos = self.cos_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        sin = self.sin_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        new_k = [] if return_kv else None
        new_v = [] if return_kv else None

        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            nq, nk, nv, no = f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.o_proj"
            ng, nu, nd = f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj", f"{p}.mlp.down_proj"
            pm_q, pm_k, pm_v, pm_o = self.packed_map[nq], self.packed_map[nk], self.packed_map[nv], self.packed_map[no]
            pm_g, pm_u, pm_d = self.packed_map[ng], self.packed_map[nu], self.packed_map[nd]

            hn = rmsnorm(h, self.in_norm_w[i], self.eps).contiguous()
            self.lib.rht128_f16(hn, self.signs_h, rot_h)
            # Native device bias != nullptr inside libharpq_sym_gemv.so!
            gemv_f16_with_bias(self.lib, rot_h, pm_q, self._prefix(nq, pm_q), self.q_bias[i], qb)
            gemv_f16_with_bias(self.lib, rot_h, pm_k, self._prefix(nk, pm_k), self.k_bias[i], kb)
            gemv_f16_with_bias(self.lib, rot_h, pm_v, self._prefix(nv, pm_v), self.v_bias[i], vb)

            q = qb.view(1, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = kb.view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
            v = vb.view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            if past_k is not None:
                k_all = t.cat((past_k[i], k), dim=2)
                v_all = t.cat((past_v[i], v), dim=2)
            else:
                k_all, v_all = k.clone(), v.clone()
            if return_kv:
                new_k.append(k_all)
                new_v.append(v_all)

            ao = gqa_sdpa_general(q, k_all, v_all, start_pos)
            self.lib.rht128_f16(ao, self.signs_h, rot_h)
            gemv_f16_with_bias(self.lib, rot_h, pm_o, self._prefix(no, pm_o), None, ob)
            h = h + ob

            hn2 = rmsnorm(h, self.post_norm_w[i], self.eps).contiguous()
            self.lib.rht128_f16(hn2, self.signs_h, rot_h)
            self.lib.fused_gate_up_silu_f16(
                rot_h, pm_g, self._prefix(ng, pm_g), pm_u, self._prefix(nu, pm_u), mb
            )
            self.lib.rht128_f16(mb, self.signs_i, rot_i)
            gemv_f16_with_bias(self.lib, rot_i, pm_d, self._prefix(nd, pm_d), None, db)
            h = h + db

        h_sel = h[-1:] if only_last_logits else h
        hf = rmsnorm(h_sel, self.norm_w, self.eps)
        logits = F.linear(hf, self.lm_head_w).float()
        return logits, new_k, new_v

    @t.no_grad()
    def score_panel(self, panel_ids: np.ndarray) -> np.ndarray:
        rows = []
        for d_i in range(panel_ids.shape[0]):
            inp = t.from_numpy(panel_ids[d_i, :-1].copy()).to(self.device)
            lbl = t.from_numpy(panel_ids[d_i, 1:].copy()).to(self.device)
            logits, _, _ = self._forward_chunk(inp, 0, None, None, return_kv=False, only_last_logits=False)
            ld = logits.double()
            loss = ld.logsumexp(-1) - ld.gather(1, lbl[:, None])[:, 0]
            rows.append(loss.cpu().numpy())
        t.cuda.synchronize()
        return np.stack(rows)

    @t.no_grad()
    def prefill_and_last_logits(self, ids: list[int], chunk_size: int = 512):
        past_k, past_v, last_logits = None, None, None
        for start in range(0, len(ids), chunk_size):
            end = min(len(ids), start + chunk_size)
            chunk = t.tensor(ids[start:end], device=self.device, dtype=t.long)
            last_logits, past_k, past_v = self._forward_chunk(
                chunk, start, past_k, past_v, return_kv=True, only_last_logits=(end == len(ids))
            )
        return past_k, past_v, last_logits[0]

    @t.no_grad()
    def continuation_logits(self, ids: list[int], past_k, past_v, start_pos: int) -> t.Tensor:
        chunk = t.tensor(ids, device=self.device, dtype=t.long)
        logits, _, _ = self._forward_chunk(chunk, start_pos, past_k, past_v, return_kv=False, only_last_logits=False)
        return logits


class Qwen25CudaGraphRunner:
    """Static-KV FP16 CUDA Graph decode engine for Qwen2.5-3B with native Q/K/V biases."""

    def __init__(self, base: HarpqQwen25Runner, max_seq: int = 256) -> None:
        self.base = base
        self.device = base.device
        self.max_seq = max_seq
        self.inv_sqrt_hd = float(base.head_dim ** -0.5)
        self.rep = base.n_heads // base.n_kv

        self.k_cache = [t.zeros((1, base.n_kv, max_seq, base.head_dim), device=self.device, dtype=t.float16) for _ in range(base.n_layers)]
        self.v_cache = [t.zeros((1, base.n_kv, max_seq, base.head_dim), device=self.device, dtype=t.float16) for _ in range(base.n_layers)]
        self.d_tok = t.zeros((1,), device=self.device, dtype=t.long)
        self.d_pos = t.zeros((1,), device=self.device, dtype=t.long)
        self.d_next_tok = t.zeros((1,), device=self.device, dtype=t.long)
        self.d_seq_arange = t.arange(max_seq, device=self.device, dtype=t.long).view(1, 1, 1, max_seq)
        self.d_zero = t.zeros((1,), device=self.device, dtype=t.float16)
        self.d_neginf = t.full((1,), -65000.0, device=self.device, dtype=t.float16)

        self.d_rot_h = t.empty((1, base.hidden), device=self.device, dtype=t.float16)
        self.d_rot_i = t.empty((1, base.inter), device=self.device, dtype=t.float16)
        self.d_q = t.empty((1, base.hidden), device=self.device, dtype=t.float16)
        self.d_k = t.empty((1, base.kv_dim), device=self.device, dtype=t.float16)
        self.d_v = t.empty((1, base.kv_dim), device=self.device, dtype=t.float16)
        self.d_o = t.empty((1, base.hidden), device=self.device, dtype=t.float16)
        self.d_mid = t.empty((1, base.inter), device=self.device, dtype=t.float16)
        self.d_down = t.empty((1, base.hidden), device=self.device, dtype=t.float16)

        self.graphs: dict[str, t.cuda.CUDAGraph] = {}
        self.graph_pool = t.cuda.graph_pool_handle()

    def reset_kv(self) -> None:
        for i in range(self.base.n_layers):
            self.k_cache[i].zero_()
            self.v_cache[i].zero_()

    def _step_ops(self, mode: str) -> None:
        b = self.base
        b.mode = mode
        h = F.embedding(self.d_tok, b.embed_w)
        cos = b.cos_table.index_select(0, self.d_pos).view(1, 1, 1, b.head_dim)
        sin = b.sin_table.index_select(0, self.d_pos).view(1, 1, 1, b.head_dim)
        mask = t.where(self.d_seq_arange <= self.d_pos.view(1, 1, 1, 1), self.d_zero, self.d_neginf)

        for i in range(b.n_layers):
            p = f"model.layers.{i}"
            nq, nk, nv, no = f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.o_proj"
            ng, nu, nd = f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj", f"{p}.mlp.down_proj"
            pm_q, pm_k, pm_v, pm_o = b.packed_map[nq], b.packed_map[nk], b.packed_map[nv], b.packed_map[no]
            pm_g, pm_u, pm_d = b.packed_map[ng], b.packed_map[nu], b.packed_map[nd]

            hn = rmsnorm(h, b.in_norm_w[i], b.eps).contiguous()
            b.lib.rht128_f16(hn, b.signs_h, self.d_rot_h)
            gemv_f16_with_bias(b.lib, self.d_rot_h, pm_q, b._prefix(nq, pm_q), b.q_bias[i], self.d_q)
            gemv_f16_with_bias(b.lib, self.d_rot_h, pm_k, b._prefix(nk, pm_k), b.k_bias[i], self.d_k)
            gemv_f16_with_bias(b.lib, self.d_rot_h, pm_v, b._prefix(nv, pm_v), b.v_bias[i], self.d_v)

            q = self.d_q.view(1, b.n_heads, 1, b.head_dim)
            k = self.d_k.view(1, b.n_kv, 1, b.head_dim)
            v = self.d_v.view(1, b.n_kv, 1, b.head_dim)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)

            scores = t.matmul(q.view(1, b.n_kv, self.rep, b.head_dim), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_hd
            probs = F.softmax(scores + mask, dim=-1, dtype=t.float32).to(t.float16)
            ao = t.matmul(probs, self.v_cache[i]).reshape(1, b.hidden).contiguous()
            b.lib.rht128_f16(ao, b.signs_h, self.d_rot_h)
            gemv_f16_with_bias(b.lib, self.d_rot_h, pm_o, b._prefix(no, pm_o), None, self.d_o)
            h = h + self.d_o

            hn2 = rmsnorm(h, b.post_norm_w[i], b.eps).contiguous()
            b.lib.rht128_f16(hn2, b.signs_h, self.d_rot_h)
            b.lib.fused_gate_up_silu_f16(
                self.d_rot_h, pm_g, b._prefix(ng, pm_g), pm_u, b._prefix(nu, pm_u), self.d_mid
            )
            b.lib.rht128_f16(self.d_mid, b.signs_i, self.d_rot_i)
            gemv_f16_with_bias(b.lib, self.d_rot_i, pm_d, b._prefix(nd, pm_d), None, self.d_down)
            h = h + self.d_down

        hf = rmsnorm(h, b.norm_w, b.eps)
        logits = F.linear(hf, b.lm_head_w)
        self.d_next_tok.copy_(logits.argmax(dim=-1))

    @t.no_grad()
    def capture_all(self, modes: tuple[str, ...] = ("p1", "p2", "q4_equal_attn", "p3")) -> None:
        s = t.cuda.Stream(device=self.device)
        s.wait_stream(t.cuda.current_stream(self.device))
        with t.cuda.stream(s):
            for mode in modes:
                self.reset_kv()
                self.d_tok.fill_(1)
                self.d_pos.fill_(0)
                for _ in range(3):
                    self._step_ops(mode)
        t.cuda.current_stream(self.device).wait_stream(s)
        t.cuda.synchronize()
        for mode in modes:
            self.reset_kv()
            self.d_tok.fill_(1)
            self.d_pos.fill_(0)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self.graph_pool):
                self._step_ops(mode)
            self.graphs[mode] = g
        t.cuda.synchronize()

    @t.no_grad()
    def generate(self, prompt_ids: list[int], gen_len: int, schedule_fn) -> tuple[list[int], float]:
        self.reset_kv()
        g_init = self.graphs[schedule_fn(-1)]
        for idx, tid in enumerate(prompt_ids):
            self.d_tok.fill_(tid)
            self.d_pos.fill_(idx)
            g_init.replay()
        t.cuda.synchronize()

        out_buf = t.empty((gen_len,), device=self.device, dtype=t.long)
        out_buf[0].copy_(self.d_next_tok[0])
        self.d_tok.copy_(self.d_next_tok)
        self.d_pos.fill_(len(prompt_ids))

        t.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(gen_len - 1):
            self.graphs[schedule_fn(step)].replay()
            out_buf[step + 1].copy_(self.d_next_tok[0])
            self.d_tok.copy_(self.d_next_tok)
            self.d_pos.add_(1)
        t.cuda.synchronize()
        return out_buf.cpu().tolist(), time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    t_all = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    print(f"G62 PRE-CHECK GPU {tel_start['index']} ({tel_start['uuid']}): used={tel_start['memory_used_mib']} MiB, util={tel_start['utilization_gpu_pct']}%, exclusive={tel_start['exclusive_idle']}", flush=True)
    assert tel_start["exclusive_idle"], f"GPU not idle: {tel_start}"

    device = t.device("cuda:0")
    assert register_native_crc32c_lib(a.so_path)
    f16_lib = SymFusedF16CudaLib(a.so_path)
    cfg = AutoConfig.from_pretrained(a.model_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.model_dir)
    n_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    print(f"Qwen2.5-3B loaded: layers={n_layers}, hidden={hidden}, inter={inter}, heads={cfg.num_attention_heads}:{cfg.num_key_value_heads}, vocab={cfg.vocab_size}, tied={cfg.tie_word_embeddings}", flush=True)

    # Build untouched WikiText-2 TEST panel (16 x 512 = 8,176 targets) + 800 zero-shot tasks
    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    np.save(a.out / "qwen25_3b_wikitest_panel_ids.npy", test_panel, allow_pickle=False)
    tasks = prepare_mc_tasks(a.eval_dir, tok)

    # STEP 1: Evaluate unmodified native BF16 Qwen2.5-3B on WikiText-2 TEST + 800 zero-shot Qs
    print("\n=== G62 STEP 1: NATIVE BF16 QWEN2.5-3B BASELINE ===", flush=True)
    dense = DenseQwen25Runner(cfg, w_idx, device)
    t_bf = time.perf_counter()
    bf_loss = dense.score_panel(test_panel)
    bf_wikitest_s = round(time.perf_counter() - t_bf, 2)
    np.save(a.out / "qwen25_3b_loss_bf16.npy", bf_loss, allow_pickle=False)
    print(f"Qwen2.5-3B WikiTest 16x512 [bf16]: PPL={np.exp(bf_loss.mean()):.4f} ({bf_wikitest_s}s)", flush=True)
    bf_mc, bf_preds = score_mc_runner(dense, tasks, "qwen25_bf16")
    (a.out / "g62_preds_bf16.json").write_text(json.dumps(bf_preds))
    del dense
    t.cuda.empty_cache()
    gc.collect()

    # STEP 2: Serialize ALL 36 layers x 7 linear matrices = 252 matrices into ONE HQSP0001 pack!
    print("\n=== G62 STEP 2: SERIALIZE 252 MATRICES INTO HQSP0001 ===", flush=True)
    order = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        order.extend([
            f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.o_proj",
            f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj", f"{p}.mlp.down_proj",
        ])
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (hidden, inter)
    }

    t_pack = time.perf_counter()
    bf16_linear_bytes = 0
    with SymmetricPackWriter(
        a.pack_dir,
        max_stages=3,
        metadata={
            "model": "Qwen/Qwen2.5-3B",
            "layers": n_layers,
            "matrix_count": len(order),
            "has_qkv_bias": True,
            "seed": a.seed,
        },
    ) as writer:
        for idx_m, n in enumerate(order):
            with safe_open(str(w_idx[n + ".weight"]), framework="pt", device="cpu") as f:
                w_gpu = f.get_tensor(n + ".weight").float().to(device)
            rows, cols = int(w_gpu.shape[0]), int(w_gpu.shape[1])
            assert rows % 128 == 0 and cols % 128 == 0, f"Unexpected shape {rows}x{cols} for {n}"
            bf16_linear_bytes += rows * cols * 2
            pm = pack_sym_nest_rht_gpu(w_gpu, signs_by_dim[cols], stage_count=3, is_q6k_tier=False)
            s0_arr = pm.scale0_u16.cpu().numpy().view(np.float16).reshape(rows // 128, cols // 128, 128, 1)
            stages = (
                SymmetricStage(packed_codes=pm.codes[0].cpu().numpy().tobytes(), scales=s0_arr),
                SymmetricStage(packed_codes=pm.codes[1].cpu().numpy().tobytes(), scales=None),
                SymmetricStage(packed_codes=pm.codes[2].cpu().numpy().tobytes(), scales=None),
            )
            mat = SymmetricProgressiveMatrix(
                original_shape=(rows, cols),
                padded_shape=(rows, cols),
                tile_shape=(128, 128),
                group_size=128,
                mode="nested",
                rotated=True,
                seed=a.seed,
                stages=stages,
            )
            writer.add_matrix(n, mat)
            del w_gpu, pm, mat, stages
        manifest = writer.finalize()
    pack_build_s = round(time.perf_counter() - t_pack, 2)
    meta_bytes = (a.pack_dir / "manifest.json").stat().st_size + (a.pack_dir / "index.bin").stat().st_size
    base_b = manifest["stage_file_bytes"]["base.pack"]
    ref1_b = manifest["stage_file_bytes"]["refine-1.pack"]
    ref2_b = manifest["stage_file_bytes"]["refine-2.pack"]
    print(
        f"Qwen2.5-3B HQSP0001 built in {pack_build_s}s | BF16 linear={bf16_linear_bytes/1e9:.3f} GB | "
        f"p1={base_b/1e9:.3f} GB, p2={(base_b+ref1_b)/1e9:.3f} GB ({100*((base_b+ref1_b+meta_bytes)-bf16_linear_bytes)/bf16_linear_bytes:+.1f}%), "
        f"p3={(base_b+ref1_b+ref2_b)/1e9:.3f} GB ({100*((base_b+ref1_b+ref2_b+meta_bytes)-bf16_linear_bytes)/bf16_linear_bytes:+.1f}%)",
        flush=True,
    )

    # STEP 3: Cold-boot real Linux O_DIRECT incremental stage streaming (756/756 O_DIRECT reads!)
    print("\n=== G62 STEP 3: COLD O_DIRECT STREAMING + WIKITEST-2 (16x512) ===", flush=True)
    t.cuda.empty_cache()
    gc.collect()
    t.cuda.reset_peak_memory_stats(device)

    reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
    packed_map: dict[str, GpuPackedMatrix] = {}
    sha_chain: dict[tuple[str, int], str] = {}
    runner = HarpqQwen25Runner(cfg, w_idx, f16_lib, packed_map, signs_by_dim, device)

    def stream_and_eval(tag: str, stage_idx: int, subset: list[str], mode: str) -> dict:
        t_s = time.perf_counter()
        s_disk = 0
        for n in subset:
            rec = reader.records[(n, stage_idx)]
            rows, cols = rec.orig_rows, rec.orig_cols
            parent = sha_chain[(n, stage_idx - 1)] if stage_idx > 0 else None
            res = reader.load_stage(n, stage_idx, expected_parent_sha256=parent)
            assert res.used_odirect, f"O_DIRECT not used for {n} stage {stage_idx}"
            sha_chain[(n, stage_idx)] = res.sha256
            s_disk += res.disk_bytes_read
            code_gpu = t.from_numpy(
                np.frombuffer(res.stage.packed_codes, dtype=np.uint8).reshape(rows, cols // 4).copy()
            ).to(device, non_blocking=True)
            if stage_idx == 0:
                s0_u16 = t.from_numpy(
                    np.ascontiguousarray(res.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()
                ).to(device, non_blocking=True)
                packed_map[n] = GpuPackedMatrix(rows, cols, [code_gpu], s0_u16, is_q6k_tier=False)
            else:
                packed_map[n].codes.append(code_gpu)
        t.cuda.synchronize()
        stream_s = time.perf_counter() - t_s
        runner.mode = mode
        t_e = time.perf_counter()
        arr = runner.score_panel(test_panel)
        eval_s = round(time.perf_counter() - t_e, 2)
        np.save(a.out / f"qwen25_3b_loss_{mode}.npy", arr, allow_pickle=False)
        vs_bf = bootstrap_delta_nll(arr.mean(axis=1), bf_loss.mean(axis=1))
        rec_out = {
            "stage_index": stage_idx,
            "odirect_reads": len(subset),
            "delta_disk_bytes": s_disk,
            "stream_verify_h2d_s": round(stream_s, 3),
            "effective_end_to_end_gbps": round((s_disk / 1e9) / stream_s, 3),
            "resident_vram_gb": round(t.cuda.memory_allocated(device) / 1e9, 3),
            "mode": mode,
            "all511_nll": float(arr.mean()),
            "all511_ppl": float(np.exp(arr.mean())),
            "eval_s": eval_s,
            "vs_bf16": vs_bf,
        }
        print(
            f"Qwen2.5-3B O_DIRECT [{tag:16s}] reads={len(subset):3d} delta={s_disk/1e6:6.1f} MB ({stream_s:.2f}s) | "
            f"VRAM={rec_out['resident_vram_gb']:.2f} GB | PPL={rec_out['all511_ppl']:.4f} "
            f"(ΔvsBF16={vs_bf['ppl_pct_vs_ref']:+.2f}%)",
            flush=True,
        )
        return rec_out

    attn_order = [n for n in order if ".self_attn." in n]
    mlp_order = [n for n in order if ".mlp." in n]
    streaming = {
        "A_boot_p1": stream_and_eval("A_boot_p1", 0, order, "p1"),
        "B_upgrade_p2": stream_and_eval("B_upgrade_p2", 1, order, "p2"),
        "C_upgrade_attn_p3": stream_and_eval("C_upgrade_attn_p3", 2, attn_order, "q4_equal_attn"),
        "D_upgrade_full_p3": stream_and_eval("D_upgrade_full_p3", 2, mlp_order, "p3"),
    }

    # Verify exact native CUDA FP16 bias != nullptr parity on Layer 0 q_proj!
    with t.no_grad():
        x_probe = t.randn((4, hidden), device=device, dtype=t.float16)
        x_rot_probe = t.empty_like(x_probe)
        f16_lib.rht128_f16(x_probe, signs_by_dim[hidden], x_rot_probe)
        out_nobias = t.empty((4, hidden), device=device, dtype=t.float16)
        out_withbias = t.empty((4, hidden), device=device, dtype=t.float16)
        pm0 = packed_map["model.layers.0.self_attn.q_proj"]
        gemv_f16_with_bias(f16_lib, x_rot_probe, pm0, 3, None, out_nobias)
        gemv_f16_with_bias(f16_lib, x_rot_probe, pm0, 3, runner.q_bias[0], out_withbias)
        bias_max_err = float((out_withbias.float() - (out_nobias.float() + runner.q_bias[0].float())).abs().max().item())
        bias_norm = float(runner.q_bias[0].float().abs().max().item())
        assert bias_norm > 0.1 and bias_max_err < 1e-2, f"Bias parity failed: norm={bias_norm}, err={bias_max_err}"
        print(f"Native CUDA FP16 bias != nullptr check PASS: max_abs_bias={bias_norm:.3f}, kernel_vs_add_max_err={bias_max_err:.2e}", flush=True)

    # STEP 4: Zero-Shot Reasoning (800 real questions) across HARP-Q p2, q4_equal_attn, p3
    print("\n=== G62 STEP 4: ZERO-SHOT REASONING (800 Qs) ===", flush=True)
    mc_results = {"bf16": bf_mc}
    for tier in ("p2", "q4_equal_attn", "p3"):
        runner.mode = tier
        mc_sum, preds = score_mc_runner(runner, tasks, f"qwen25_{tier}")
        mc_results[f"harpq_{tier}"] = mc_sum
        (a.out / f"g62_preds_{tier}.json").write_text(json.dumps(preds))

    # STEP 5: 1-bit tamper fault injection + resilient single-matrix fallback!
    print("\n=== G62 STEP 5: 1-BIT TAMPER RESILIENCE ===", flush=True)
    target_name = "model.layers.0.self_attn.q_proj"
    rec2 = reader.records[(target_name, 2)]
    ref2_path = a.pack_dir / rec2.file_name
    flip_pos = rec2.offset + 256
    tamper_caught = False
    tamper_err = ""
    with open(ref2_path, "r+b") as fh:
        fh.seek(flip_pos)
        orig_byte = fh.read(1)
        try:
            fh.seek(flip_pos)
            fh.write(bytes([orig_byte[0] ^ 0x01]))
            fh.flush()
            os.fsync(fh.fileno())
            try:
                reader.load_stage(target_name, 2, expected_parent_sha256=sha_chain[(target_name, 1)])
            except ChecksumMismatchError as exc:
                tamper_caught = True
                tamper_err = str(exc)
        finally:
            fh.seek(flip_pos)
            fh.write(orig_byte)
            fh.flush()
            os.fsync(fh.fileno())
    assert tamper_caught
    assert reader.load_stage(target_name, 2, expected_parent_sha256=sha_chain[(target_name, 1)]).sha256 == sha_chain[(target_name, 2)]
    saved_c2 = packed_map[target_name].codes.pop()
    runner.mode = "p3"
    res_loss = runner.score_panel(test_panel)
    packed_map[target_name].codes.append(saved_c2)
    fault_res = {
        "target_matrix": target_name,
        "tamper_caught_by_odirect_crc32c": True,
        "tamper_error": tamper_err,
        "pack_restored_sha256_verified": True,
        "matrices_at_p3": len(order) - 1,
        "matrices_at_p2": 1,
        "resilient_ppl": float(np.exp(res_loss.mean())),
        "clean_p3_ppl": streaming["D_upgrade_full_p3"]["all511_ppl"],
        "ppl_delta": round(float(np.exp(res_loss.mean())) - streaming["D_upgrade_full_p3"]["all511_ppl"], 5),
    }
    print(f"Qwen2.5-3B Tamper Resilience PASS: 251x p3 + 1x p2 PPL={fault_res['resilient_ppl']:.4f} (Δ={fault_res['ppl_delta']:+.5f})", flush=True)

    # STEP 6: Exclusive-GPU FP16 Static-KV CUDA Graph Decode Benchmark (d=16, tg=64) + Live Mid-Sentence Upgrade!
    print("\n=== G62 STEP 6: EXCLUSIVE-GPU FP16 CUDA GRAPH DECODE (d=16, tg=64) ===", flush=True)
    cg = Qwen25CudaGraphRunner(runner, max_seq=256)
    cg.capture_all(("p1", "p2", "q4_equal_attn", "p3"))
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for modern neural network inference and large language models"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)[:16]
    assert len(prompt_ids) == 16

    cg_results = {}
    schedules = [
        ("p1", lambda _s: "p1"),
        ("p2", lambda _s: "p2"),
        ("q4_equal_attn", lambda _s: "q4_equal_attn"),
        ("p3", lambda _s: "p3"),
        ("dynamic_p2_to_p3", lambda s: "p2" if s < 32 else "p3"),
    ]
    for sname, sched in schedules:
        for _ in range(2):
            cg.generate(prompt_ids, 64, sched)
        samples = []
        last_toks = []
        for _ in range(5):
            toks, dt = cg.generate(prompt_ids, 64, sched)
            samples.append(float(63.0 / dt))
            last_toks = toks
        med = float(np.median(samples))
        cg_results[sname] = {
            "median_ts": round(med, 2),
            "avg_ts": round(float(np.mean(samples)), 2),
            "stddev_ts": round(float(np.std(samples)), 2),
            "samples_ts": [round(x, 2) for x in samples],
            "ms_per_tok": round(1000.0 / med, 3),
            "text_preview": tok.decode(last_toks, skip_special_tokens=True)[:120],
        }
        print(f"  [Qwen2.5-3B CUDA Graph] {sname:17s}: median={med:6.2f} tok/s ({1000.0/med:.2f} ms/tok)", flush=True)

    peak_vram_gb = round(t.cuda.max_memory_allocated(device) / 1e9, 3)
    del cg, runner, packed_map
    t.cuda.empty_cache()
    gc.collect()
    time.sleep(1.5)
    tel_end = query_gpu_telemetry(a.gpu_uuid)

    receipt = {
        "experiment": "G62_qwen25_3b_hqsp_odirect_bias_live_cuda",
        "gpu_uuid": a.gpu_uuid,
        "host_nvidia_smi_exclusive_verified": bool(tel_start["exclusive_idle"] and tel_end["exclusive_idle"]),
        "telemetry": {"start": tel_start, "end": tel_end},
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "model": "Qwen/Qwen2.5-3B",
        "architecture": {
            "layers": n_layers,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "vocab_size": int(cfg.vocab_size),
            "rope_theta": get_rope_theta(cfg),
            "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
            "has_qkv_bias": True,
            "matrix_count": len(order),
        },
        "native_cuda_f16_bias_parity": {
            "layer0_q_proj_max_abs_bias": round(bias_norm, 4),
            "kernel_vs_separate_add_max_err": bias_max_err,
        },
        "disk_footprint": {
            "bf16_linear_bytes": bf16_linear_bytes,
            "meta_bytes": meta_bytes,
            "p1_base_disk_bytes": base_b,
            "p2_total_disk_bytes": base_b + ref1_b,
            "p3_total_disk_bytes": base_b + ref1_b + ref2_b,
            "p2_vs_bf16_pct": round(100.0 * ((base_b + ref1_b + meta_bytes) - bf16_linear_bytes) / bf16_linear_bytes, 3),
            "p3_vs_bf16_pct": round(100.0 * ((base_b + ref1_b + ref2_b + meta_bytes) - bf16_linear_bytes) / bf16_linear_bytes, 3),
            "pack_build_s": pack_build_s,
        },
        "bf16_wikitest_16x512": {
            "all511_nll": float(bf_loss.mean()),
            "all511_ppl": float(np.exp(bf_loss.mean())),
            "eval_s": bf_wikitest_s,
        },
        "streaming_stages_wikitest_16x512": streaming,
        "zeroshot_800q": mc_results,
        "fault_resilience": fault_res,
        "exclusive_cuda_graph_decode_tg64_d16": cg_results,
        "peak_vram_gb": peak_vram_gb,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    (a.out / "receipt_g62.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG62 COMPLETE in {receipt['total_wall_s']}s | peak VRAM={peak_vram_gb:.2f} GB!", flush=True)


if __name__ == "__main__":
    main()
