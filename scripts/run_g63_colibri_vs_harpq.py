"""G63: Direct Upstream JustVugg/colibri (3f367b9, CUDA sm_89) vs HARP-Q vs llama.cpp Head-to-Head.

Two complementary, strictly exclusive-GPU (0 MiB host nvidia-smi verified) benchmark suites:
  Part A — Exact Same-Model Triple Head-to-Head on 5th Architecture Qwen/Qwen3-1.7B (28 layers, QK-Norm, 16:8 GQA, 151,936 vocab):
    1. Native BF16 baseline (WikiText-2 TEST 16x512 = 8,176 targets + 800 zero-shot reasoning Qs)
    2. HARP-Q (HQSP0001 O_DIRECT + libharpq_sym_gemv.so sm_89 FP16 Fused QKV + GateUpSiLU Static-KV CUDA Graph,
       packed from original BF16 safetensors; p1, p2, q4_equal_attn, p3, dynamic p2->p3; both fp16_lmhead & p3_lmhead!)
    3. Real compiled upstream Colibri c/qwen36 (commit 3f367b9, CUDA=1 sm_89) on Qwen3-1.7B-Q4_K_M.gguf:
       exact teacher-forced WikiText-2 TEST PPL on the IDENTICAL 16x512 token IDs + exclusive-GPU decode tok/s (d=16, tg=64)
    4. llama.cpp llama-bench (CUDA sm_89, -ngl 99, FP16 KV, -fa 1) on Qwen3-1.7B-Q4_K_M.gguf at matched (d=16, tg=64 & 128)

  Part B — Colibri Home-Turf Large-Model Suite on Already-Installed Windows Ollama GGUFs (Zero Conversion):
    Real compiled upstream Colibri c/qwen36 (CUDA=1 sm_89, CUDA_EXPERT_GB=auto) vs llama.cpp llama-bench on:
      - qwen3:8b        ( 5.23 GB dense, fits 100% in RTX 4090 VRAM)
      - qwen3-coder:30b (18.56 GB 30B-A3B MoE, 128 experts/layer)
      - qwen3.6:35b     (23.94 GB 35B-A3B MoE, >24 GB VRAM -> showcases Colibri's VRAM+RAM hot-expert tiering!)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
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
from run_g62_qwen25_3b_live_cuda import build_panel_generic, build_rope_tables, get_rope_theta, gqa_sdpa_general, load_safetensors_index


def head_rmsnorm(x: t.Tensor, w: t.Tensor, eps: float) -> t.Tensor:
    """Qwen3 per-head QK-Norm RMSNorm over last dimension (head_dim=128)."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return (xf * t.rsqrt(var + eps)).to(w.dtype) * w


class DenseQwen3Runner:
    """Full in-VRAM native BF16 Qwen3-1.7B runner (with QK-Norm)."""

    def __init__(self, cfg, w_idx: dict[str, Path], device: t.device, max_seq: int = 2048) -> None:
        self.device = device
        self.dtype = t.bfloat16
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden // self.n_heads))
        self.eps = float(cfg.rms_norm_eps)

        def load(key: str) -> t.Tensor:
            with safe_open(str(w_idx[key]), framework="pt", device="cpu") as f:
                return f.get_tensor(key).to(device=device, dtype=self.dtype).contiguous()

        self.embed_w = load("model.embed_tokens.weight")
        self.norm_w = load("model.norm.weight")
        self.lm_head_w = self.embed_w if bool(getattr(cfg, "tie_word_embeddings", False)) or ("lm_head.weight" not in w_idx) else load("lm_head.weight")
        self.in_norm_w = [load(f"model.layers.{i}.input_layernorm.weight") for i in range(self.n_layers)]
        self.post_norm_w = [load(f"model.layers.{i}.post_attention_layernorm.weight") for i in range(self.n_layers)]
        self.q_norm_w = [load(f"model.layers.{i}.self_attn.q_norm.weight") for i in range(self.n_layers)]
        self.k_norm_w = [load(f"model.layers.{i}.self_attn.k_norm.weight") for i in range(self.n_layers)]
        self.cos_table, self.sin_table = build_rope_tables(max_seq, self.head_dim, get_rope_theta(cfg), device, self.dtype)

        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            self.layers.append((
                load(f"{p}.self_attn.q_proj.weight"),
                load(f"{p}.self_attn.k_proj.weight"),
                load(f"{p}.self_attn.v_proj.weight"),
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
            wq, wk, wv, wo, wg, wu, wd = self.layers[i]
            hn = rmsnorm(h, self.in_norm_w[i], self.eps)
            q = head_rmsnorm(F.linear(hn, wq).view(1, seq, self.n_heads, self.head_dim), self.q_norm_w[i], self.eps).transpose(1, 2)
            k = head_rmsnorm(F.linear(hn, wk).view(1, seq, self.n_kv, self.head_dim), self.k_norm_w[i], self.eps).transpose(1, 2)
            v = F.linear(hn, wv).view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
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


class HarpqQwen3Runner:
    """Zero-weight-materialization HARP-Q FP16 Fused QKV + Fused GateUpSiLU Qwen3-1.7B runner (with QK-Norm)."""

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
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden // self.n_heads))
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.vocab_size = int(cfg.vocab_size)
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
        self.q_norm_w = [load_f16(f"model.layers.{i}.self_attn.q_norm.weight") for i in range(self.n_layers)]
        self.k_norm_w = [load_f16(f"model.layers.{i}.self_attn.k_norm.weight") for i in range(self.n_layers)]
        self.cos_table, self.sin_table = build_rope_tables(max_seq, self.head_dim, get_rope_theta(cfg), device, t.float16)

        self.signs_h = signs_by_dim[self.hidden]
        self.signs_i = signs_by_dim[self.inter]
        self.packed_map = packed_map

        self._rot_h = t.empty((chunk_size, self.hidden), device=device, dtype=t.float16)
        self._rot_i = t.empty((chunk_size, self.inter), device=device, dtype=t.float16)
        self._q = t.empty((chunk_size, self.q_dim), device=device, dtype=t.float16)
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
        rot_h, rot_i = self._rot_h[:seq], self._rot_i[:seq]
        qb, kb, vb, ob = self._q[:seq], self._k[:seq], self._v[:seq], self._o[:seq]
        mb, db = self._mid[:seq], self._down[:seq]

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
            self.lib.fused_qkv_f16(
                rot_h,
                pm_q, self._prefix(nq, pm_q),
                pm_k, self._prefix(nk, pm_k),
                pm_v, self._prefix(nv, pm_v),
                qb, kb, vb,
            )
            q = head_rmsnorm(qb.view(1, seq, self.n_heads, self.head_dim), self.q_norm_w[i], self.eps).transpose(1, 2)
            k = head_rmsnorm(kb.view(1, seq, self.n_kv, self.head_dim), self.k_norm_w[i], self.eps).transpose(1, 2)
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
            self.lib.gemv_f16(rot_h, pm_o, self._prefix(no, pm_o), ob)
            h = h + ob

            hn2 = rmsnorm(h, self.post_norm_w[i], self.eps).contiguous()
            self.lib.rht128_f16(hn2, self.signs_h, rot_h)
            self.lib.fused_gate_up_silu_f16(
                rot_h, pm_g, self._prefix(ng, pm_g), pm_u, self._prefix(nu, pm_u), mb
            )
            self.lib.rht128_f16(mb, self.signs_i, rot_i)
            self.lib.gemv_f16(rot_i, pm_d, self._prefix(nd, pm_d), db)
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


class Qwen3CudaGraphRunner:
    """Static-KV FP16 Fused QKV + GateUpSiLU CUDA Graph engine for Qwen3-1.7B (with QK-Norm & optional p3 lm_head)."""

    def __init__(self, base: HarpqQwen3Runner, max_seq: int = 256, lm_head_pm: GpuPackedMatrix | None = None) -> None:
        self.base = base
        self.device = base.device
        self.max_seq = max_seq
        self.lm_head_pm = lm_head_pm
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
        self.d_q = t.empty((1, base.q_dim), device=self.device, dtype=t.float16)
        self.d_k = t.empty((1, base.kv_dim), device=self.device, dtype=t.float16)
        self.d_v = t.empty((1, base.kv_dim), device=self.device, dtype=t.float16)
        self.d_o = t.empty((1, base.hidden), device=self.device, dtype=t.float16)
        self.d_mid = t.empty((1, base.inter), device=self.device, dtype=t.float16)
        self.d_down = t.empty((1, base.hidden), device=self.device, dtype=t.float16)
        self.d_logits = t.empty((1, base.vocab_size), device=self.device, dtype=t.float16) if lm_head_pm is not None else None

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
            b.lib.fused_qkv_f16(
                self.d_rot_h,
                pm_q, b._prefix(nq, pm_q),
                pm_k, b._prefix(nk, pm_k),
                pm_v, b._prefix(nv, pm_v),
                self.d_q, self.d_k, self.d_v,
            )
            q = head_rmsnorm(self.d_q.view(1, b.n_heads, 1, b.head_dim), b.q_norm_w[i], b.eps)
            k = head_rmsnorm(self.d_k.view(1, b.n_kv, 1, b.head_dim), b.k_norm_w[i], b.eps)
            v = self.d_v.view(1, b.n_kv, 1, b.head_dim)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)

            scores = t.matmul(q.view(1, b.n_kv, self.rep, b.head_dim), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_hd
            probs = F.softmax(scores + mask, dim=-1, dtype=t.float32).to(t.float16)
            ao = t.matmul(probs, self.v_cache[i]).reshape(1, b.hidden).contiguous()
            b.lib.rht128_f16(ao, b.signs_h, self.d_rot_h)
            b.lib.gemv_f16(self.d_rot_h, pm_o, b._prefix(no, pm_o), self.d_o)
            h = h + self.d_o

            hn2 = rmsnorm(h, b.post_norm_w[i], b.eps).contiguous()
            b.lib.rht128_f16(hn2, b.signs_h, self.d_rot_h)
            b.lib.fused_gate_up_silu_f16(
                self.d_rot_h, pm_g, b._prefix(ng, pm_g), pm_u, b._prefix(nu, pm_u), self.d_mid
            )
            b.lib.rht128_f16(self.d_mid, b.signs_i, self.d_rot_i)
            b.lib.gemv_f16(self.d_rot_i, pm_d, b._prefix(nd, pm_d), self.d_down)
            h = h + self.d_down

        hf = rmsnorm(h, b.norm_w, b.eps).contiguous()
        if self.lm_head_pm is not None:
            b.lib.rht128_f16(hf, b.signs_h, self.d_rot_h)
            b.lib.gemv_f16(self.d_rot_h, self.lm_head_pm, 3, self.d_logits)
            self.d_next_tok.copy_(self.d_logits.argmax(dim=-1))
        else:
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


def run_colibri_qwen36_decode(
    colibri_bin: Path,
    gguf_path: Path,
    prompt_arg: Path,
    n_new: int,
    repeats: int,
    extra_env: dict[str, str] | None = None,
    cap: int = 0,
    ebits: int = 4,
    timeout_s: int = 240,
) -> dict:
    """Run real compiled upstream Colibri c/qwen36 (CUDA=1 sm_89) and parse speed, RSS, and telemetry."""
    env = dict(os.environ)
    env.update({
        "SNAP": str(gguf_path),
        "COLI_CUDA": "1",
        "COLI_GPUS": "0",
        "CUDA_EXPERT_GB": "auto",
        "COLI_TIMERS": "1",
        "Q36_KV": "f16",
        "N_NEW": str(n_new),
        "SEED": "42",
        "COLI_TEMP": "0",
    })
    if extra_env:
        env.update(extra_env)

    speeds_e2e = []
    step_ms_vals = []
    ttft_vals = []
    rss_vals = []
    vram_vals = []
    hit_rates = []
    last_log = ""
    errors = []

    for r in range(repeats):
        cmd = [str(colibri_bin), str(cap), str(ebits), str(prompt_arg)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        wall = round(time.perf_counter() - t0, 2)
        combined = proc.stdout + "\n" + proc.stderr
        last_log = combined[-3500:]
        if proc.returncode != 0:
            errors.append({"repeat": r, "rc": proc.returncode, "wall_s": wall, "tail": combined[-1200:]})
            continue
        m_spd = re.findall(r"Speed:\s+([0-9.]+)\s+tok/s", combined)
        m_step = re.findall(r"step\(\)\s+total:\s+([0-9.]+)\s+ms/token", combined)
        m_ttft = re.findall(r"TTFT:\s+([0-9.]+)\s+s", combined)
        m_rss = re.findall(r"PEAK RSS:\s+([0-9.]+)\s+GB", combined)
        m_vram = re.findall(r"([0-9.]+)\s+GB\s+VRAM\s+used", combined)
        m_hit = re.findall(r"decode VRAM hit rate:\s+([0-9.]+)\s*%", combined)
        if m_spd:
            speeds_e2e.append(float(m_spd[-1]))
        if m_step and float(m_step[-1]) > 0:
            step_ms_vals.append(float(m_step[-1]))
        if m_ttft:
            ttft_vals.append(float(m_ttft[-1]))
        if m_rss:
            rss_vals.append(float(m_rss[-1]))
        if m_vram:
            vram_vals.append(float(m_vram[-1]))
        if m_hit:
            hit_rates.append(float(m_hit[-1]))

    pure_decode_samples = [1000.0 / ms for ms in step_ms_vals]
    # Primary headline tok/s is pure steady-state decode (1000 / step_ms) matching llama-bench & HARP-Q; fallback to e2e Speed.
    primary_samples = pure_decode_samples if pure_decode_samples else speeds_e2e
    return {
        "ok": len(primary_samples) > 0,
        "repeats_ok": len(primary_samples),
        "repeats_requested": repeats,
        "median_ts": round(float(np.median(primary_samples)), 2) if primary_samples else None,
        "avg_ts": round(float(np.mean(primary_samples)), 2) if primary_samples else None,
        "stddev_ts": round(float(np.std(primary_samples)), 2) if primary_samples else None,
        "samples_ts": [round(x, 2) for x in primary_samples],
        "step_ms_median": round(float(np.median(step_ms_vals)), 3) if step_ms_vals else None,
        "e2e_speed_median_ts": round(float(np.median(speeds_e2e)), 2) if speeds_e2e else None,
        "ttft_median_s": round(float(np.median(ttft_vals)), 3) if ttft_vals else None,
        "peak_rss_gb": round(float(np.median(rss_vals)), 2) if rss_vals else None,
        "vram_used_gb": round(float(np.median(vram_vals)), 2) if vram_vals else None,
        "decode_vram_hit_rate_pct": round(float(np.median(hit_rates)), 2) if hit_rates else None,
        "errors": errors,
        "log_tail": last_log,
    }


def run_colibri_qwen36_ppl(colibri_bin: Path, gguf_path: Path, panel_ids: np.ndarray, tmp_dir: Path) -> dict:
    """Measure exact teacher-forced NLL/PPL of Colibri c/qwen36 (CUDA=1) on identical WikiText-2 TEST token IDs."""
    env = dict(os.environ)
    env.update({
        "SNAP": str(gguf_path),
        "COLI_CUDA": "1",
        "COLI_GPUS": "0",
        "CUDA_EXPERT_GB": "auto",
        "PPL": "1",
        "Q36_KV": "f16",
    })
    doc_nlls = []
    doc_tokens = []
    last_log = ""
    t0 = time.perf_counter()
    for d_i in range(panel_ids.shape[0]):
        ids = [int(x) for x in panel_ids[d_i].tolist()]
        ref_path = tmp_dir / f"colibri_ppl_doc{d_i}.json"
        # prompt_ids=[ids[0]], full_ids=ids -> tf_nll scores all len(ids)-1 = 511 targets!
        ref_path.write_text(json.dumps({"prompt_ids": ids[:1], "full_ids": ids}))
        proc = subprocess.run([str(colibri_bin), "0", "4", str(ref_path)], env=env, capture_output=True, text=True, timeout=180)
        combined = proc.stdout + "\n" + proc.stderr
        last_log = combined[-2000:]
        ref_path.unlink(missing_ok=True)
        assert proc.returncode == 0, f"Colibri PPL failed on doc {d_i}: {combined[-1000:]}"
        m = re.search(r"TF-NLL:\s+([0-9.]+)\s+nats/token\s+over\s+(\d+)\s+tokens\s*\|\s*ppl\s*=\s*([0-9.]+)", combined)
        assert m is not None, f"Could not parse TF-NLL from Colibri output: {combined[-1000:]}"
        doc_nlls.append(float(m.group(1)))
        doc_tokens.append(int(m.group(2)))
    mean_nll = float(np.average(doc_nlls, weights=doc_tokens))
    return {
        "n_docs": len(doc_nlls),
        "total_tokens_scored": int(sum(doc_tokens)),
        "doc_nlls": doc_nlls,
        "mean_nll": mean_nll,
        "ppl": float(np.exp(mean_nll)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "log_tail": last_log,
    }


def run_llama_bench_model(llama_bench: Path, lib_dir: Path, gguf: Path, ngl: int = 99, repeats: int = 5) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    out = {}
    for name, extra in (
        ("tg64_d16_fa1", ["-p", "0", "-n", "64", "-d", "16", "-fa", "1"]),
        ("tg128_d16_fa1", ["-p", "0", "-n", "128", "-d", "16", "-fa", "1"]),
    ):
        cmd = [
            str(llama_bench), "-m", str(gguf), "-ngl", str(ngl), "-sm", "none", "-mg", "0",
            "-ctk", "f16", "-ctv", "f16", "-mmp", "1", "-r", str(repeats), "-o", "json", *extra,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0:
            out[name] = {"ok": False, "rc": proc.returncode, "stderr_tail": proc.stderr[-800:]}
            continue
        rec = json.loads(proc.stdout)[0]
        med = float(np.median(rec["samples_ts"])) if rec.get("samples_ts") else float(rec["avg_ts"])
        out[name] = {
            "ok": True,
            "ngl": ngl,
            "median_ts": round(med, 2),
            "avg_ts": round(float(rec["avg_ts"]), 2),
            "stddev_ts": round(float(rec["stddev_ts"]), 2),
            "samples_ts": [round(float(x), 2) for x in rec.get("samples_ts", [])],
            "model_size_bytes": int(rec["model_size"]),
        }
    return out


def run_part_a_qwen3_17b(a: argparse.Namespace) -> dict:
    """Part A: Exact same-model triple head-to-head on Qwen/Qwen3-1.7B (HARP-Q vs Colibri vs llama.cpp)."""
    print("\n=== G63 PART A: EXACT SAME-MODEL TRIPLE HEAD-TO-HEAD (Qwen3-1.7B) ===", flush=True)
    device = t.device("cuda:0")
    assert register_native_crc32c_lib(a.so_path)
    f16_lib = SymFusedF16CudaLib(a.so_path)
    cfg = AutoConfig.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.qwen3_17b_dir)

    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    np.save(a.out / "qwen3_17b_wikitest_panel_ids.npy", test_panel, allow_pickle=False)
    tasks = prepare_mc_tasks(a.eval_dir, tok)

    # 1. Native BF16 baseline
    dense = DenseQwen3Runner(cfg, w_idx, device)
    bf_loss = dense.score_panel(test_panel)
    np.save(a.out / "qwen3_17b_loss_bf16.npy", bf_loss, allow_pickle=False)
    print(f"Qwen3-1.7B WikiTest 16x512 [bf16]: PPL={np.exp(bf_loss.mean()):.4f}", flush=True)
    bf_mc, bf_preds = score_mc_runner(dense, tasks, "qwen3_17b_bf16")
    (a.out / "g63_qwen3_17b_preds_bf16.json").write_text(json.dumps(bf_preds))
    del dense
    t.cuda.empty_cache()
    gc.collect()

    # 2. Pack Qwen3-1.7B (28 layers x 7 = 196 matrices) into HQSP0001
    n_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    order = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        order.extend([
            f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.o_proj",
            f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj", f"{p}.mlp.down_proj",
        ])
    signs_by_dim = {dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device) for dim in (hidden, inter)}

    t_pack = time.perf_counter()
    bf16_linear_bytes = 0
    with SymmetricPackWriter(
        a.qwen3_17b_pack, max_stages=3,
        metadata={"model": "Qwen/Qwen3-1.7B", "layers": n_layers, "matrix_count": len(order), "qk_norm": True, "seed": a.seed},
    ) as writer:
        for n in order:
            with safe_open(str(w_idx[n + ".weight"]), framework="pt", device="cpu") as f:
                w_gpu = f.get_tensor(n + ".weight").float().to(device)
            rows, cols = int(w_gpu.shape[0]), int(w_gpu.shape[1])
            assert rows % 128 == 0 and cols % 128 == 0
            bf16_linear_bytes += rows * cols * 2
            pm = pack_sym_nest_rht_gpu(w_gpu, signs_by_dim[cols], stage_count=3, is_q6k_tier=False)
            s0_arr = pm.scale0_u16.cpu().numpy().view(np.float16).reshape(rows // 128, cols // 128, 128, 1)
            stages = (
                SymmetricStage(packed_codes=pm.codes[0].cpu().numpy().tobytes(), scales=s0_arr),
                SymmetricStage(packed_codes=pm.codes[1].cpu().numpy().tobytes(), scales=None),
                SymmetricStage(packed_codes=pm.codes[2].cpu().numpy().tobytes(), scales=None),
            )
            writer.add_matrix(n, SymmetricProgressiveMatrix((rows, cols), (rows, cols), (128, 128), 128, "nested", True, a.seed, stages))
            del w_gpu, pm, stages
        manifest = writer.finalize()
    pack_build_s = round(time.perf_counter() - t_pack, 2)
    meta_bytes = (a.qwen3_17b_pack / "manifest.json").stat().st_size + (a.qwen3_17b_pack / "index.bin").stat().st_size
    base_b = manifest["stage_file_bytes"]["base.pack"]
    ref1_b = manifest["stage_file_bytes"]["refine-1.pack"]
    ref2_b = manifest["stage_file_bytes"]["refine-2.pack"]

    # 3. Cold O_DIRECT boot + WikiText-2 TEST + Zero-Shot 800 Qs + Exclusive CUDA Graph Decode
    reader = SymmetricPackReader(a.qwen3_17b_pack, use_odirect=True)
    packed_map: dict[str, GpuPackedMatrix] = {}
    sha_chain: dict[tuple[str, int], str] = {}
    t_od = time.perf_counter()
    od_bytes = 0
    for st_i in range(3):
        for n in order:
            rec = reader.records[(n, st_i)]
            rows, cols = rec.orig_rows, rec.orig_cols
            res = reader.load_stage(n, st_i, expected_parent_sha256=(sha_chain[(n, st_i - 1)] if st_i > 0 else None))
            assert res.used_odirect
            sha_chain[(n, st_i)] = res.sha256
            od_bytes += res.disk_bytes_read
            cg_t = t.from_numpy(np.frombuffer(res.stage.packed_codes, dtype=np.uint8).reshape(rows, cols // 4).copy()).to(device, non_blocking=True)
            if st_i == 0:
                s0_u16 = t.from_numpy(np.ascontiguousarray(res.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()).to(device, non_blocking=True)
                packed_map[n] = GpuPackedMatrix(rows, cols, [cg_t], s0_u16, is_q6k_tier=False)
            else:
                packed_map[n].codes.append(cg_t)
    t.cuda.synchronize()
    od_boot_s = round(time.perf_counter() - t_od, 3)

    runner = HarpqQwen3Runner(cfg, w_idx, f16_lib, packed_map, signs_by_dim, device)
    harpq_wikitest = {}
    harpq_mc = {"bf16": bf_mc}
    for tier in ("p1", "p2", "q4_equal_attn", "p3"):
        runner.mode = tier
        arr = runner.score_panel(test_panel)
        np.save(a.out / f"qwen3_17b_loss_{tier}.npy", arr, allow_pickle=False)
        vs_bf = bootstrap_delta_nll(arr.mean(axis=1), bf_loss.mean(axis=1))
        harpq_wikitest[tier] = {
            "all511_nll": float(arr.mean()),
            "all511_ppl": float(np.exp(arr.mean())),
            "vs_bf16": vs_bf,
        }
        print(f"Qwen3-1.7B WikiTest 16x512 [harpq_{tier:13s}]: PPL={harpq_wikitest[tier]['all511_ppl']:.4f} (ΔvsBF16={vs_bf['ppl_pct_vs_ref']:+.2f}%)", flush=True)
        if tier in ("p2", "q4_equal_attn", "p3"):
            mc_s, preds = score_mc_runner(runner, tasks, f"qwen3_17b_{tier}")
            harpq_mc[f"harpq_{tier}"] = mc_s
            (a.out / f"g63_qwen3_17b_preds_{tier}.json").write_text(json.dumps(preds))

    # Exclusive-GPU CUDA Graph decode (both fp16_lmhead and p3_lmhead!)
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for modern neural network inference and large language models"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)[:16]
    assert len(prompt_ids) == 16
    lm_head_pm = pack_sym_nest_rht_gpu(runner.lm_head_w.float(), signs_by_dim[hidden], stage_count=3, is_q6k_tier=True)

    harpq_decode = {}
    for vname, q_lm in (("fp16_lmhead", None), ("p3_lmhead", lm_head_pm)):
        t.cuda.reset_peak_memory_stats(device)
        cg = Qwen3CudaGraphRunner(runner, max_seq=256, lm_head_pm=q_lm)
        cg.capture_all(("p1", "p2", "q4_equal_attn", "p3"))
        v_out = {"peak_vram_gb": round(t.cuda.max_memory_allocated(device) / 1e9, 3), "tiers": {}}
        for sname, sched in (
            ("p1", lambda _s: "p1"),
            ("p2", lambda _s: "p2"),
            ("q4_equal_attn", lambda _s: "q4_equal_attn"),
            ("p3", lambda _s: "p3"),
            ("dynamic_p2_to_p3", lambda s: "p2" if s < 32 else "p3"),
        ):
            for _ in range(2):
                cg.generate(prompt_ids, 64, sched)
            samples = []
            for _ in range(5):
                _, dt = cg.generate(prompt_ids, 64, sched)
                samples.append(float(63.0 / dt))
            med = float(np.median(samples))
            v_out["tiers"][sname] = {
                "median_ts": round(med, 2),
                "avg_ts": round(float(np.mean(samples)), 2),
                "stddev_ts": round(float(np.std(samples)), 2),
                "samples_ts": [round(x, 2) for x in samples],
                "ms_per_tok": round(1000.0 / med, 3),
            }
            print(f"  [Qwen3-1.7B HARP-Q {vname:11s}] {sname:17s}: median={med:6.2f} tok/s", flush=True)
        harpq_decode[vname] = v_out
        del cg
        t.cuda.empty_cache()

    # Release ALL PyTorch GPU memory cleanly by returning from isolated subprocess!
    return {
        "model": "Qwen/Qwen3-1.7B",
        "gguf_file": str(a.qwen3_17b_gguf),
        "gguf_bytes": a.qwen3_17b_gguf.stat().st_size,
        "prompt_ids": prompt_ids,
        "hqsp_disk_footprint": {
            "bf16_linear_bytes": bf16_linear_bytes,
            "meta_bytes": meta_bytes,
            "p1_bytes": base_b,
            "p2_bytes": base_b + ref1_b,
            "p3_bytes": base_b + ref1_b + ref2_b,
            "pack_build_s": pack_build_s,
            "odirect_boot_588reads_s": od_boot_s,
            "odirect_bytes_read": od_bytes,
        },
        "wikitest_16x512": {
            "bf16": {"all511_nll": float(bf_loss.mean()), "all511_ppl": float(np.exp(bf_loss.mean()))},
            "harpq": harpq_wikitest,
        },
        "zeroshot_800q": harpq_mc,
        "decode_tg64_d16": {
            "harpq": harpq_decode,
        },
    }


def run_part_a_colibri_and_llama(a: argparse.Namespace, torch_part: dict) -> dict:
    """Run Colibri c/qwen36 and llama.cpp AFTER PyTorch subprocess exited (verified 0 MiB GPU!)."""
    tel_mid = query_gpu_telemetry(a.gpu_uuid)
    assert tel_mid["exclusive_idle"], f"GPU not idle before Colibri/llama.cpp: {tel_mid}"
    test_panel = np.load(a.out / "qwen3_17b_wikitest_panel_ids.npy", allow_pickle=False)
    bf_loss = np.load(a.out / "qwen3_17b_loss_bf16.npy", allow_pickle=False)
    prompt_ids = torch_part["prompt_ids"]

    print("\n--- Upstream Colibri c/qwen36 (CUDA=1 sm_89) on Qwen3-1.7B-Q4_K_M.gguf ---", flush=True)
    colibri_ppl = run_colibri_qwen36_ppl(a.colibri_qwen36, a.qwen3_17b_gguf, test_panel, a.out)
    vs_bf_col = bootstrap_delta_nll(np.array(colibri_ppl["doc_nlls"]), bf_loss.mean(axis=1))
    colibri_ppl["vs_bf16"] = vs_bf_col
    print(f"Qwen3-1.7B WikiTest 16x512 [Colibri Q4_K_M]: PPL={colibri_ppl['ppl']:.4f} (ΔvsBF16={vs_bf_col['ppl_pct_vs_ref']:+.2f}%, {colibri_ppl['elapsed_s']}s)", flush=True)

    ref_gen = a.out / "qwen3_17b_gen_ref.json"
    ref_gen.write_text(json.dumps({"prompt_ids": prompt_ids, "full_ids": prompt_ids + [1] * 128}))
    colibri_dec_cuda = run_colibri_qwen36_decode(a.colibri_qwen36, a.qwen3_17b_gguf, ref_gen, n_new=128, repeats=5)
    print(f"  [Qwen3-1.7B Colibri CUDA=1] tg128_d16: pure_decode={colibri_dec_cuda['median_ts']} tok/s (e2e={colibri_dec_cuda['e2e_speed_median_ts']}, step={colibri_dec_cuda['step_ms_median']}ms, VRAM={colibri_dec_cuda['vram_used_gb']}GB, RSS={colibri_dec_cuda['peak_rss_gb']}GB)", flush=True)
    ref_gen.unlink(missing_ok=True)
    time.sleep(1.5)

    tel_before_llama = query_gpu_telemetry(a.gpu_uuid)
    assert tel_before_llama["exclusive_idle"], f"GPU not idle before llama.cpp: {tel_before_llama}"
    llama_dec = run_llama_bench_model(a.llama_bench, a.llama_lib_dir, a.qwen3_17b_gguf, ngl=99, repeats=5)
    print(f"  [Qwen3-1.7B llama.cpp FA1 ] tg64_d16: median={llama_dec['tg64_d16_fa1'].get('median_ts')} tok/s | tg128_d16: {llama_dec['tg128_d16_fa1'].get('median_ts')} tok/s", flush=True)

    torch_part["wikitest_16x512"]["colibri_q4_k_m"] = colibri_ppl
    torch_part["decode_tg64_d16"]["colibri_qwen36_cuda"] = colibri_dec_cuda
    torch_part["decode_tg64_d16"]["llama_cpp_q4_k_m_fa1"] = llama_dec
    torch_part["telemetry_before_colibri"] = tel_mid
    torch_part["telemetry_before_llama"] = tel_before_llama
    return torch_part


def run_part_b_large_models(a: argparse.Namespace) -> dict:
    """Part B: Real Upstream Colibri c/qwen36 (CUDA=1 sm_89) vs llama.cpp on already-installed 8B / 30B-MoE / 35B-MoE GGUFs."""
    print("\n=== G63 PART B: COLIBRI HOME-TURF SUITE (8B Dense, 30B MoE, 35B >24GB MoE) ===", flush=True)
    prompt_txt = a.out / "colibri_large_prompt.txt"
    prompt_txt.write_text("Explain why memory bandwidth limits autoregressive LLM decoding speed on modern GPUs in three concise bullet points.")

    models = [
        ("qwen3_8b_dense", a.ollama_blobs / "sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f", 99),
        ("qwen3_coder_30b_moe", a.ollama_blobs / "sha256-1194192cf2a187eb02722edcc3f77b11d21f537048ce04b67ccf8ba78863006a", 99),
        ("qwen36_35b_moe_gt24gb", a.ollama_blobs / "sha256-f5ee307a2982106a6eb82b62b2c00b575c9072145a759ae4660378acda8dcf2d", 99),
    ]
    results = {}
    for name, gguf_path, ngl in models:
        if not gguf_path.exists():
            results[name] = {"skipped": True, "reason": f"missing {gguf_path}"}
            continue
        size_gb = round(gguf_path.stat().st_size / 1e9, 2)
        print(f"\n--- Large Model: {name} ({size_gb} GB) ---", flush=True)
        tel_pre = query_gpu_telemetry(a.gpu_uuid)
        col_cuda = run_colibri_qwen36_decode(
            a.colibri_qwen36, gguf_path, prompt_txt, n_new=128, repeats=3, timeout_s=300
        )
        print(
            f"  [Colibri CUDA=1 {name:22s}] ok={col_cuda['ok']} pure_decode={col_cuda['median_ts']} tok/s "
            f"(e2e={col_cuda['e2e_speed_median_ts']}) | VRAM={col_cuda['vram_used_gb']} GB | RSS={col_cuda['peak_rss_gb']} GB | hit={col_cuda['decode_vram_hit_rate_pct']}%",
            flush=True,
        )
        time.sleep(2.0)
        llama_res = run_llama_bench_model(a.llama_bench, a.llama_lib_dir, gguf_path, ngl=ngl, repeats=3)
        print(
            f"  [llama.cpp ngl={ngl:2d} {name:20s}] tg64_fa1={llama_res['tg64_d16_fa1'].get('median_ts')} "
            f"(ok={llama_res['tg64_d16_fa1'].get('ok')})",
            flush=True,
        )
        # If llama.cpp OOMs at ngl=99 on >24GB model, also test partial GPU offload ngl=28 honestly!
        llama_partial = None
        if not llama_res["tg64_d16_fa1"].get("ok"):
            time.sleep(1.5)
            llama_partial = run_llama_bench_model(a.llama_bench, a.llama_lib_dir, gguf_path, ngl=24, repeats=3)
            print(
                f"  [llama.cpp ngl=24 {name:20s}] tg64_fa1={llama_partial['tg64_d16_fa1'].get('median_ts')} "
                f"(ok={llama_partial['tg64_d16_fa1'].get('ok')})",
                flush=True,
            )
        time.sleep(1.5)
        tel_post = query_gpu_telemetry(a.gpu_uuid)
        results[name] = {
            "gguf_bytes": gguf_path.stat().st_size,
            "size_gb": size_gb,
            "telemetry_pre": tel_pre,
            "telemetry_post": tel_post,
            "colibri_qwen36_cuda": col_cuda,
            "llama_cpp_ngl99": llama_res,
            "llama_cpp_partial_ngl24": llama_partial,
        }
    prompt_txt.unlink(missing_ok=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--colibri-qwen36", type=Path, required=True)
    p.add_argument("--llama-bench", type=Path, required=True)
    p.add_argument("--llama-lib-dir", type=Path, required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--qwen3-17b-dir", type=Path, required=True)
    p.add_argument("--qwen3-17b-gguf", type=Path, required=True)
    p.add_argument("--qwen3-17b-pack", type=Path, required=True)
    p.add_argument("--ollama-blobs", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=("all", "part_a", "part_b", "part_a_torch_worker"), default="all")
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    if a.part == "part_a_torch_worker":
        assert a.worker_out is not None
        a.out.mkdir(parents=True, exist_ok=True)
        res = run_part_a_qwen3_17b(a)
        a.worker_out.write_text(json.dumps(res))
        return

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    print(f"G63 PRE-CHECK GPU {tel_start['index']} ({tel_start['uuid']}): used={tel_start['memory_used_mib']} MiB, util={tel_start['utilization_gpu_pct']}%, exclusive={tel_start['exclusive_idle']}", flush=True)
    assert tel_start["exclusive_idle"], f"GPU not idle: {tel_start}"

    out_data: dict = {
        "experiment": "G63_colibri_3f367b9_vs_harpq_vs_llamacpp",
        "colibri_commit": "3f367b9",
        "colibri_version": "v2.4.0",
        "gpu_uuid": a.gpu_uuid,
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "colibri_qwen36_sha256": digest(a.colibri_qwen36),
        "telemetry_start": tel_start,
    }
    if a.part in ("all", "part_a"):
        wout = a.out / "tmp_part_a_torch.json"
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--gpu-uuid", a.gpu_uuid,
            "--colibri-qwen36", str(a.colibri_qwen36),
            "--llama-bench", str(a.llama_bench),
            "--llama-lib-dir", str(a.llama_lib_dir),
            "--so-path", str(a.so_path),
            "--qwen3-17b-dir", str(a.qwen3_17b_dir),
            "--qwen3-17b-gguf", str(a.qwen3_17b_gguf),
            "--qwen3-17b-pack", str(a.qwen3_17b_pack),
            "--ollama-blobs", str(a.ollama_blobs),
            "--test-text", str(a.test_text),
            "--eval-dir", str(a.eval_dir),
            "--out", str(a.out),
            "--seed", str(a.seed),
            "--part", "part_a_torch_worker",
            "--worker-out", str(wout),
        ]
        subprocess.run(cmd, check=True)
        torch_part = json.loads(wout.read_text())
        wout.unlink()
        time.sleep(2.0)
        out_data["part_a_qwen3_17b_triple_head_to_head"] = run_part_a_colibri_and_llama(a, torch_part)
    if a.part in ("all", "part_b"):
        out_data["part_b_colibri_large_models_8b_30b_35b"] = run_part_b_large_models(a)

    tel_end = query_gpu_telemetry(a.gpu_uuid)
    out_data["telemetry_end"] = tel_end
    out_data["host_nvidia_smi_exclusive_verified"] = bool(tel_start["exclusive_idle"] and tel_end["exclusive_idle"])
    out_data["total_wall_s"] = round(time.perf_counter() - t0, 2)
    fname = "receipt_g63.json" if a.part == "all" else f"receipt_g63_{a.part}.json"
    (a.out / fname).write_text(json.dumps(out_data, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG63 ({a.part}) COMPLETE in {out_data['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
