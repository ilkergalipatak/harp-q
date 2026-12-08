"""G61: Diverse Capability & Scaling Tests on Mistral-7B-v0.1 (Exclusive 0 MiB RTX 4090).

Runs three orthogonal real-world capability and scaling test suites on identical Mistral-7B-v0.1:
  Part A — Zero-Shot Reasoning Accuracy (800 real questions, standard lm-eval acc & acc_norm):
    ARC-Easy (200 test), ARC-Challenge (200 test), BoolQ (200 val), HellaSwag (200 val)
    comparing BF16, GGUF Q4_K_M, and HARP-Q (p2, q4tier, q4_equal_attn, p3) from ONE HQSP0001 O_DIRECT pack.
  Part B — Long-Context Passkey / Needle-in-a-Haystack Retrieval (512, 1024, 2048, 4096 tokens x 5 depths = 20 trials/tier):
    exact 6-digit passkey greedy KV-cache generation across BF16, GGUF Q4_K_M, and HARP-Q (p2, q4tier, q4_equal_attn, p3).
  Part C — Exclusive-GPU Context-Depth Decode Scaling (d = 16, 256, 512, 1024, 2048; tg = 64):
    head-to-head llama.cpp Q4_K_M CUDA sm_89 (-fa 1) vs HARP-Q FP16 Fused Static-KV CUDA Graph (p3_lmhead: p2, q4tier, p3)
    in isolated subprocesses with host nvidia-smi pre/post 0-MiB exclusivity verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
from run_g50_mistral_live_cuda import GpuPackedMatrix, load_bf16_index, pack_sym_nest_rht_gpu
from run_g53_cudagraph_and_longctx import rotate_half
from run_g55_fp16_fused_cudagraph import SymFusedF16CudaLib
from run_g60_exclusive_abba import Fp16FusedWithQuantLmHead, query_gpu_telemetry
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


def rmsnorm(x: t.Tensor, w: t.Tensor, eps: float) -> t.Tensor:
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return (xf * t.rsqrt(var + eps)).to(w.dtype) * w


def gqa_sdpa(
    q: t.Tensor,  # (1, 32, q_len, 128)
    k_all: t.Tensor,  # (1, 8, kv_len, 128)
    v_all: t.Tensor,  # (1, 8, kv_len, 128)
    start_pos: int,
) -> t.Tensor:
    """Exact GQA (32:8) causal attention via PyTorch SDPA."""
    q_len = q.shape[2]
    kv_len = k_all.shape[2]
    k_exp = k_all.unsqueeze(2).expand(1, 8, 4, kv_len, 128).reshape(1, 32, kv_len, 128)
    v_exp = v_all.unsqueeze(2).expand(1, 8, 4, kv_len, 128).reshape(1, 32, kv_len, 128)
    if q_len == 1:
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
    elif start_pos == 0 and q_len == kv_len:
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
    else:
        q_pos = t.arange(start_pos, start_pos + q_len, device=q.device).unsqueeze(1)
        k_pos = t.arange(kv_len, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos  # bool mask: True = attend
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
    return out.transpose(1, 2).reshape(q_len, 4096).contiguous()


class DenseMistralKvRunner:
    """Full in-VRAM Mistral-7B runner for BF16 or dequantized GGUF Q4_K_M on a 24 GB RTX 4090."""

    def __init__(
        self,
        net,
        cfg,
        weight_loader,
        dtype: t.dtype,
        device: t.device,
        max_seq: int = 4608,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.n_layers = cfg.num_hidden_layers
        self.eps = float(cfg.rms_norm_eps)

        self.embed_w = net.model.embed_tokens.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.norm_w = net.model.norm.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.lm_head_w = net.lm_head.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.in_norm_w = [
            net.model.layers[i].input_layernorm.weight.detach().to(device=device, dtype=dtype).contiguous()
            for i in range(self.n_layers)
        ]
        self.post_norm_w = [
            net.model.layers[i].post_attention_layernorm.weight.detach().to(device=device, dtype=dtype).contiguous()
            for i in range(self.n_layers)
        ]

        dummy = t.zeros((1, max_seq, 128), device=device, dtype=t.float32)
        pos_ids = t.arange(max_seq, device=device, dtype=t.long).unsqueeze(0)
        cos, sin = net.model.rotary_emb(dummy, pos_ids)
        self.cos_table = cos[0].to(dtype).contiguous()
        self.sin_table = sin[0].to(dtype).contiguous()

        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            wq = weight_loader(f"{p}.self_attn.q_proj").to(device=device, dtype=dtype).contiguous()
            wk = weight_loader(f"{p}.self_attn.k_proj").to(device=device, dtype=dtype).contiguous()
            wv = weight_loader(f"{p}.self_attn.v_proj").to(device=device, dtype=dtype).contiguous()
            wo = weight_loader(f"{p}.self_attn.o_proj").to(device=device, dtype=dtype).contiguous()
            wg = weight_loader(f"{p}.mlp.gate_proj").to(device=device, dtype=dtype).contiguous()
            wu = weight_loader(f"{p}.mlp.up_proj").to(device=device, dtype=dtype).contiguous()
            wd = weight_loader(f"{p}.mlp.down_proj").to(device=device, dtype=dtype).contiguous()
            self.layers.append((wq, wk, wv, wo, wg, wu, wd))

    @t.no_grad()
    def _forward_chunk(
        self,
        ids_t: t.Tensor,
        start_pos: int,
        past_k: list[t.Tensor] | None,
        past_v: list[t.Tensor] | None,
        return_kv: bool,
        only_last_logits: bool,
    ) -> tuple[t.Tensor, list[t.Tensor] | None, list[t.Tensor] | None]:
        seq = int(ids_t.shape[0])
        h = F.embedding(ids_t, self.embed_w)
        cos = self.cos_table[start_pos : start_pos + seq].view(1, 1, seq, 128)
        sin = self.sin_table[start_pos : start_pos + seq].view(1, 1, seq, 128)
        new_k: list[t.Tensor] | None = [] if return_kv else None
        new_v: list[t.Tensor] | None = [] if return_kv else None

        for i in range(self.n_layers):
            wq, wk, wv, wo, wg, wu, wd = self.layers[i]
            hn = rmsnorm(h, self.in_norm_w[i], self.eps)
            q = F.linear(hn, wq).view(1, seq, 32, 128).transpose(1, 2)
            k = F.linear(hn, wk).view(1, seq, 8, 128).transpose(1, 2)
            v = F.linear(hn, wv).view(1, seq, 8, 128).transpose(1, 2)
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

            ao = gqa_sdpa(q, k_all, v_all, start_pos)
            h = h + F.linear(ao, wo)

            hn2 = rmsnorm(h, self.post_norm_w[i], self.eps)
            mid = F.silu(F.linear(hn2, wg)) * F.linear(hn2, wu)
            h = h + F.linear(mid, wd)

        h_sel = h[-1:] if only_last_logits else h
        hf = rmsnorm(h_sel, self.norm_w, self.eps)
        logits = F.linear(hf, self.lm_head_w).float()
        return logits, new_k, new_v

    @t.no_grad()
    def prefill_and_last_logits(self, ids: list[int], chunk_size: int = 512) -> tuple[list[t.Tensor], list[t.Tensor], t.Tensor]:
        past_k, past_v = None, None
        last_logits = None
        for start in range(0, len(ids), chunk_size):
            end = min(len(ids), start + chunk_size)
            chunk = t.tensor(ids[start:end], device=self.device, dtype=t.long)
            last_logits, past_k, past_v = self._forward_chunk(
                chunk, start, past_k, past_v, return_kv=True, only_last_logits=(end == len(ids))
            )
        assert past_k is not None and past_v is not None and last_logits is not None
        return past_k, past_v, last_logits[0]

    @t.no_grad()
    def continuation_logits(self, ids: list[int], past_k: list[t.Tensor], past_v: list[t.Tensor], start_pos: int) -> t.Tensor:
        chunk = t.tensor(ids, device=self.device, dtype=t.long)
        logits, _, _ = self._forward_chunk(chunk, start_pos, past_k, past_v, return_kv=False, only_last_logits=False)
        return logits

    @t.no_grad()
    def greedy_generate(self, prompt_ids: list[int], gen_len: int) -> list[int]:
        past_k, past_v, last_logits = self.prefill_and_last_logits(prompt_ids)
        nxt = int(last_logits.argmax().item())
        out = [nxt]
        pos = len(prompt_ids)
        for _ in range(gen_len - 1):
            tok_t = t.tensor([nxt], device=self.device, dtype=t.long)
            logits, past_k, past_v = self._forward_chunk(tok_t, pos, past_k, past_v, return_kv=True, only_last_logits=True)
            nxt = int(logits[0].argmax().item())
            out.append(nxt)
            pos += 1
        return out


class HarpqF16KvRunner:
    """Zero-weight-materialization HARP-Q FP16 Fused CUDA KV-cache runner (all tiers from ONE HQSP0001 pack)."""

    def __init__(
        self,
        net,
        cfg,
        f16_lib: SymFusedF16CudaLib,
        packed_map: dict[str, GpuPackedMatrix],
        signs_by_dim: dict[int, t.Tensor],
        equal_attn_p3: set[str],
        device: t.device,
        max_seq: int = 4608,
        chunk_size: int = 512,
    ) -> None:
        self.lib = f16_lib
        self.device = device
        self.n_layers = cfg.num_hidden_layers
        self.eps = float(cfg.rms_norm_eps)
        self.equal_attn_p3 = equal_attn_p3
        self.mode = "q4tier"
        self.chunk_size = chunk_size

        self.embed_w = net.model.embed_tokens.weight.detach().to(device=device, dtype=t.float16).contiguous()
        self.norm_w = net.model.norm.weight.detach().to(device=device, dtype=t.float16).contiguous()
        self.lm_head_w = net.lm_head.weight.detach().to(device=device, dtype=t.float16).contiguous()
        self.in_norm_w = [
            net.model.layers[i].input_layernorm.weight.detach().to(device=device, dtype=t.float16).contiguous()
            for i in range(self.n_layers)
        ]
        self.post_norm_w = [
            net.model.layers[i].post_attention_layernorm.weight.detach().to(device=device, dtype=t.float16).contiguous()
            for i in range(self.n_layers)
        ]
        self.signs_4096 = signs_by_dim[4096]
        self.signs_14336 = signs_by_dim[14336]

        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            names = (
                f"{p}.self_attn.q_proj",
                f"{p}.self_attn.k_proj",
                f"{p}.self_attn.v_proj",
                f"{p}.self_attn.o_proj",
                f"{p}.mlp.gate_proj",
                f"{p}.mlp.up_proj",
                f"{p}.mlp.down_proj",
            )
            self.layers.append(tuple((n, packed_map[n]) for n in names))

        dummy = t.zeros((1, max_seq, 128), device=device, dtype=t.float32)
        pos_ids = t.arange(max_seq, device=device, dtype=t.long).unsqueeze(0)
        cos, sin = net.model.rotary_emb(dummy, pos_ids)
        self.cos_table = cos[0].to(t.float16).contiguous()
        self.sin_table = sin[0].to(t.float16).contiguous()

        # Reusable scratch buffers sized up to chunk_size (tiny < 40 MB)
        self._rot4 = t.empty((chunk_size, 4096), device=device, dtype=t.float16)
        self._rot14 = t.empty((chunk_size, 14336), device=device, dtype=t.float16)
        self._q = t.empty((chunk_size, 4096), device=device, dtype=t.float16)
        self._k = t.empty((chunk_size, 1024), device=device, dtype=t.float16)
        self._v = t.empty((chunk_size, 1024), device=device, dtype=t.float16)
        self._o = t.empty((chunk_size, 4096), device=device, dtype=t.float16)
        self._mid = t.empty((chunk_size, 14336), device=device, dtype=t.float16)
        self._down = t.empty((chunk_size, 4096), device=device, dtype=t.float16)

    def _prefix(self, name: str, pm: GpuPackedMatrix) -> int:
        if self.mode == "p1":
            return 1
        if self.mode == "p2":
            return 2
        if self.mode == "p3":
            return 3
        if self.mode == "q4tier":
            return 3 if pm.is_q6k_tier else 2
        if self.mode == "q4_equal_attn":
            return 3 if name in self.equal_attn_p3 else 2
        raise ValueError(self.mode)

    @t.no_grad()
    def _forward_chunk(
        self,
        ids_t: t.Tensor,
        start_pos: int,
        past_k: list[t.Tensor] | None,
        past_v: list[t.Tensor] | None,
        return_kv: bool,
        only_last_logits: bool,
    ) -> tuple[t.Tensor, list[t.Tensor] | None, list[t.Tensor] | None]:
        seq = int(ids_t.shape[0])
        assert seq <= self.chunk_size
        rot4 = self._rot4[:seq]
        rot14 = self._rot14[:seq]
        qb = self._q[:seq]
        kb = self._k[:seq]
        vb = self._v[:seq]
        ob = self._o[:seq]
        mb = self._mid[:seq]
        db = self._down[:seq]

        h = F.embedding(ids_t, self.embed_w)
        cos = self.cos_table[start_pos : start_pos + seq].view(1, 1, seq, 128)
        sin = self.sin_table[start_pos : start_pos + seq].view(1, 1, seq, 128)
        new_k: list[t.Tensor] | None = [] if return_kv else None
        new_v: list[t.Tensor] | None = [] if return_kv else None

        for i in range(self.n_layers):
            (nq, pm_q), (nk, pm_k), (nv, pm_v), (no, pm_o), (ng, pm_g), (nu, pm_u), (nd, pm_d) = self.layers[i]
            hn = rmsnorm(h, self.in_norm_w[i], self.eps).contiguous()
            self.lib.rht128_f16(hn, self.signs_4096, rot4)
            self.lib.fused_qkv_f16(
                rot4,
                pm_q, self._prefix(nq, pm_q),
                pm_k, self._prefix(nk, pm_k),
                pm_v, self._prefix(nv, pm_v),
                qb, kb, vb,
            )
            q = qb.view(1, seq, 32, 128).transpose(1, 2)
            k = kb.view(1, seq, 8, 128).transpose(1, 2)
            v = vb.view(1, seq, 8, 128).transpose(1, 2)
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

            ao = gqa_sdpa(q, k_all, v_all, start_pos)
            self.lib.rht128_f16(ao, self.signs_4096, rot4)
            self.lib.gemv_f16(rot4, pm_o, self._prefix(no, pm_o), ob)
            h = h + ob

            hn2 = rmsnorm(h, self.post_norm_w[i], self.eps).contiguous()
            self.lib.rht128_f16(hn2, self.signs_4096, rot4)
            self.lib.fused_gate_up_silu_f16(
                rot4,
                pm_g, self._prefix(ng, pm_g),
                pm_u, self._prefix(nu, pm_u),
                mb,
            )
            self.lib.rht128_f16(mb, self.signs_14336, rot14)
            self.lib.gemv_f16(rot14, pm_d, self._prefix(nd, pm_d), db)
            h = h + db

        h_sel = h[-1:] if only_last_logits else h
        hf = rmsnorm(h_sel, self.norm_w, self.eps)
        logits = F.linear(hf, self.lm_head_w).float()
        return logits, new_k, new_v

    @t.no_grad()
    def prefill_and_last_logits(self, ids: list[int], chunk_size: int = 512) -> tuple[list[t.Tensor], list[t.Tensor], t.Tensor]:
        past_k, past_v = None, None
        last_logits = None
        for start in range(0, len(ids), chunk_size):
            end = min(len(ids), start + chunk_size)
            chunk = t.tensor(ids[start:end], device=self.device, dtype=t.long)
            last_logits, past_k, past_v = self._forward_chunk(
                chunk, start, past_k, past_v, return_kv=True, only_last_logits=(end == len(ids))
            )
        assert past_k is not None and past_v is not None and last_logits is not None
        return past_k, past_v, last_logits[0]

    @t.no_grad()
    def continuation_logits(self, ids: list[int], past_k: list[t.Tensor], past_v: list[t.Tensor], start_pos: int) -> t.Tensor:
        chunk = t.tensor(ids, device=self.device, dtype=t.long)
        logits, _, _ = self._forward_chunk(chunk, start_pos, past_k, past_v, return_kv=False, only_last_logits=False)
        return logits

    @t.no_grad()
    def greedy_generate(self, prompt_ids: list[int], gen_len: int) -> list[int]:
        past_k, past_v, last_logits = self.prefill_and_last_logits(prompt_ids)
        nxt = int(last_logits.argmax().item())
        out = [nxt]
        pos = len(prompt_ids)
        for _ in range(gen_len - 1):
            tok_t = t.tensor([nxt], device=self.device, dtype=t.long)
            logits, past_k, past_v = self._forward_chunk(tok_t, pos, past_k, past_v, return_kv=True, only_last_logits=True)
            nxt = int(logits[0].argmax().item())
            out.append(nxt)
            pos += 1
        return out


def prepare_mc_tasks(eval_dir: Path, tok) -> dict[str, list[dict]]:
    """Pre-tokenize all 4 zero-shot tasks deterministically once so every model sees identical token IDs."""
    tasks = {}
    for name in ("arc_easy", "arc_challenge", "boolq", "hellaswag"):
        rows = [json.loads(line) for line in (eval_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        prepped = []
        for r in rows:
            p_ids = tok.encode(r["prompt"], add_special_tokens=True)
            # Cap extremely long BoolQ passages to 1024 tokens from the right so everything stays fast and uniform
            if len(p_ids) > 1024:
                p_ids = [p_ids[0]] + p_ids[-1023:]
            c_ids_list = []
            c_chars = []
            for ch in r["choices"]:
                full_ids = tok.encode(r["prompt"] + ch, add_special_tokens=True)
                if len(p_ids) <= 1024 and len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
                    c_ids = full_ids[len(p_ids) :]
                else:
                    c_ids = tok.encode(ch, add_special_tokens=False)
                assert len(c_ids) >= 1, f"Empty choice tokens for {r['id']} choice={ch!r}"
                c_ids_list.append(c_ids)
                c_chars.append(max(1, len(ch.strip())))
            prepped.append({
                "id": r["id"],
                "prompt_ids": p_ids,
                "choice_ids": c_ids_list,
                "choice_chars": c_chars,
                "gold": int(r["gold"]),
            })
        tasks[name] = prepped
    return tasks


def score_mc_runner(runner, tasks: dict[str, list[dict]], label: str) -> tuple[dict, dict]:
    """Evaluate all 800 zero-shot reasoning questions via shared-prompt KV-cached log-likelihoods."""
    summary = {}
    preds_all = {}
    t_all = time.perf_counter()
    for tname, items in tasks.items():
        t0 = time.perf_counter()
        correct_raw = 0
        correct_norm = 0
        preds_task = []
        for item in items:
            p_ids = item["prompt_ids"]
            past_k, past_v, last_logits = runner.prefill_and_last_logits(p_ids)
            lp0 = F.log_softmax(last_logits.double(), dim=-1)
            raw_scores = []
            norm_scores = []
            for c_ids, c_len in zip(item["choice_ids"], item["choice_chars"]):
                ll = float(lp0[c_ids[0]].item())
                if len(c_ids) > 1:
                    c_logits = runner.continuation_logits(c_ids[:-1], past_k, past_v, start_pos=len(p_ids))
                    c_lp = F.log_softmax(c_logits.double(), dim=-1)
                    for j in range(len(c_ids) - 1):
                        ll += float(c_lp[j, c_ids[j + 1]].item())
                raw_scores.append(ll)
                norm_scores.append(ll / c_len)
            pred_raw = int(np.argmax(raw_scores))
            pred_norm = int(np.argmax(norm_scores))
            gold = item["gold"]
            if pred_raw == gold:
                correct_raw += 1
            if pred_norm == gold:
                correct_norm += 1
            preds_task.append({
                "id": item["id"],
                "gold": gold,
                "pred_raw": pred_raw,
                "pred_norm": pred_norm,
                "raw_scores": [round(x, 5) for x in raw_scores],
            })
        n = len(items)
        use_norm = tname in ("arc_easy", "arc_challenge", "hellaswag")
        primary = correct_norm / n if use_norm else correct_raw / n
        summary[tname] = {
            "n": n,
            "acc": round(correct_raw / n, 4),
            "acc_norm": round(correct_norm / n, 4),
            "primary_metric": "acc_norm" if use_norm else "acc",
            "primary_score": round(primary, 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        preds_all[tname] = preds_task
    macro_avg = round(float(np.mean([summary[k]["primary_score"] for k in summary])), 4)
    summary["macro_avg_4task"] = macro_avg
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    print(
        f"  [G61-A {label:16s}] ARC-E={summary['arc_easy']['primary_score']*100:5.2f}% "
        f"ARC-C={summary['arc_challenge']['primary_score']*100:5.2f}% "
        f"BoolQ={summary['boolq']['primary_score']*100:5.2f}% "
        f"Hella={summary['hellaswag']['primary_score']*100:5.2f}% "
        f"| Macro={macro_avg*100:5.2f}% ({summary['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary, preds_all


def build_passkey_trials(tok) -> list[dict]:
    """Deterministic 20-trial passkey retrieval suite: lengths {512, 1024, 2048, 4096} x depths {0.1, 0.3, 0.5, 0.7, 0.9}."""
    rng = random.Random(20260409)
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
    filler_toks = tok.encode(filler, add_special_tokens=False)
    header = "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information there.\n\n"
    header_toks = tok.encode(header, add_special_tokens=True)
    suffix = "\nWhat is the pass key? The pass key is "
    suffix_toks = tok.encode(suffix, add_special_tokens=False)

    trials = []
    for target_len in (512, 1024, 2048, 4096):
        for depth in (0.10, 0.30, 0.50, 0.70, 0.90):
            code = str(rng.randint(100000, 999999))
            needle = f"\nThe pass key is {code}. Remember it. {code} is the pass key.\n"
            needle_toks = tok.encode(needle, add_special_tokens=False)
            avail = target_len - len(header_toks) - len(needle_toks) - len(suffix_toks)
            assert avail > 40
            before_budget = int(round(avail * depth))
            after_budget = avail - before_budget
            rep_before = (before_budget // len(filler_toks)) + 1
            rep_after = (after_budget // len(filler_toks)) + 1
            before_toks = (filler_toks * rep_before)[:before_budget]
            after_toks = (filler_toks * rep_after)[:after_budget]
            prompt_ids = header_toks + before_toks + needle_toks + after_toks + suffix_toks
            assert len(prompt_ids) == target_len
            trials.append({
                "context_len": target_len,
                "depth": depth,
                "code": code,
                "prompt_ids": prompt_ids,
            })
    return trials


def score_passkey_runner(runner, trials: list[dict], tok, label: str) -> dict:
    """Run all 20 long-context passkey trials via real greedy KV-cache decoding."""
    t0 = time.perf_counter()
    by_len: dict[str, dict] = {}
    records = []
    hits = 0
    for tr in trials:
        gen_ids = runner.greedy_generate(tr["prompt_ids"], gen_len=10)
        gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
        digits = re.findall(r"\d{6}", gen_txt)
        exact = bool(digits and digits[0] == tr["code"])
        if exact:
            hits += 1
        cl = str(tr["context_len"])
        if cl not in by_len:
            by_len[cl] = {"hits": 0, "total": 0}
        by_len[cl]["total"] += 1
        if exact:
            by_len[cl]["hits"] += 1
        records.append({
            "context_len": tr["context_len"],
            "depth": tr["depth"],
            "code": tr["code"],
            "generated": gen_txt.strip()[:40],
            "exact_match": exact,
        })
    for cl in by_len:
        by_len[cl]["acc"] = round(by_len[cl]["hits"] / by_len[cl]["total"], 4)
    out = {
        "total_hits": hits,
        "total_trials": len(trials),
        "overall_acc": round(hits / len(trials), 4),
        "by_context_len": by_len,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "trials": records,
    }
    print(
        f"  [G61-B {label:16s}] Passkey {hits:2d}/{len(trials)} ({out['overall_acc']*100:5.1f}%) | "
        f"512={by_len['512']['hits']}/5, 1024={by_len['1024']['hits']}/5, "
        f"2048={by_len['2048']['hits']}/5, 4096={by_len['4096']['hits']}/5 ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def run_harpq_depth_scaling_worker(
    so_path: Path,
    gguf: Path,
    lib: Path,
    tok_dir: Path,
    pack_dir: Path,
    seed: int,
    depths: list[int],
    gen_len: int,
    out_json: Path,
) -> None:
    """Isolated subprocess worker for HARP-Q context-depth decode scaling (d=16..2048, tg=64)."""
    device = t.device("cuda:0")
    assert register_native_crc32c_lib(so_path)
    f16_lib = SymFusedF16CudaLib(so_path)
    bank = GgufBank(gguf, lib, device)
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, trust_remote_code=False)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    class Dummy:
        def linear(self, name, x, _p=None): raise NotImplementedError

    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        Dummy(),
    )
    for n in sorted(shared):
        p, k = n.rsplit(".", 1)
        setattr(net.get_submodule(p), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    reader = SymmetricPackReader(pack_dir, use_odirect=True)
    q6k_tier = set(reader.manifest["metadata"]["q6k_tier_matrices"])
    equal_attn_p3 = {n for n in order if ".self_attn." in n} | q6k_tier
    packed_map: dict[str, GpuPackedMatrix] = {}
    for n in order:
        rec0 = reader.records[(n, 0)]
        rows, cols = rec0.orig_rows, rec0.orig_cols
        r0 = reader.load_stage(n, 0)
        r1 = reader.load_stage(n, 1, expected_parent_sha256=r0.sha256)
        r2 = reader.load_stage(n, 2, expected_parent_sha256=r1.sha256)
        assert r0.used_odirect and r1.used_odirect and r2.used_odirect
        codes = [
            t.from_numpy(np.frombuffer(r.stage.packed_codes, dtype=np.uint8).reshape(rows, cols // 4).copy()).to(device, non_blocking=True)
            for r in (r0, r1, r2)
        ]
        s0_u16 = t.from_numpy(
            np.ascontiguousarray(r0.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()
        ).to(device, non_blocking=True)
        packed_map[n] = GpuPackedMatrix(rows, cols, codes, s0_u16, is_q6k_tier=(n in q6k_tier))
    t.cuda.synchronize()
    lm_head_pm = pack_sym_nest_rht_gpu(net.lm_head.weight.detach().float(), signs_by_dim[4096], stage_count=3, is_q6k_tier=True)

    base_text = "In computer architecture, memory bandwidth is often the primary bottleneck for modern neural network inference and large language models. " * 200
    base_ids = tok.encode(base_text, add_special_tokens=True)

    results = {}
    for depth in depths:
        max_seq = depth + gen_len + 32
        prompt_ids = base_ids[:depth]
        assert len(prompt_ids) == depth
        runner = Fp16FusedWithQuantLmHead(
            net, cfg, f16_lib, packed_map, signs_by_dim, equal_attn_p3, device,
            max_seq=max_seq, lm_head_pm=lm_head_pm,
        )
        runner.lm_head_w = t.empty((0,), device=device, dtype=t.float16)
        t.cuda.reset_peak_memory_stats(device)
        runner.capture_all(("p2", "q4tier", "p3"))
        peak_gb = round(t.cuda.max_memory_allocated(device) / 1e9, 3)

        d_res = {"max_seq_bucket": max_seq, "peak_vram_gb": peak_gb, "tiers": {}}
        for tier in ("p2", "q4tier", "p3"):
            sched = (lambda _s, m=tier: m)
            for _ in range(2):
                runner.generate(prompt_ids, gen_len, sched)
            samples = []
            for _ in range(5):
                _, dt = runner.generate(prompt_ids, gen_len, sched)
                samples.append(float((gen_len - 1) / dt))
            med = float(np.median(samples))
            d_res["tiers"][tier] = {
                "median_ts": round(med, 2),
                "avg_ts": round(float(np.mean(samples)), 2),
                "stddev_ts": round(float(np.std(samples)), 2),
                "samples_ts": [round(x, 2) for x in samples],
                "ms_per_tok": round(1000.0 / med, 3),
            }
            print(f"  [G61-C HARP-Q d={depth:4d}] {tier:6s}: median={med:6.2f} tok/s (VRAM={peak_gb:.2f} GB)", flush=True)
        results[str(depth)] = d_res
        del runner
        t.cuda.empty_cache()
        gc.collect()

    out_json.write_text(json.dumps(results, indent=2))


def run_part_ab_worker(a: argparse.Namespace, mode: str, out_json: Path) -> None:
    """Isolated subprocess worker for Part A (800 zero-shot Qs) + Part B (20 passkeys up to 4096t)."""
    device = t.device("cuda:0")
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    tasks = prepare_mc_tasks(a.eval_dir, tok)
    passkeys = build_passkey_trials(tok)

    class Dummy:
        def linear(self, name, x, _p=None): raise NotImplementedError

    net, _st, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        Dummy(),
    )
    if mode == "gguf_q4_k_m":
        for n in sorted(shared):
            p, k = n.rsplit(".", 1)
            setattr(net.get_submodule(p), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    else:
        bf16_index_shared = load_bf16_index(a.model_dir)
        for n in sorted(shared):
            p, k = n.rsplit(".", 1)
            with safe_open(str(bf16_index_shared[n]), framework="pt", device="cpu") as f:
                ten = f.get_tensor(n).float().to(device)
            setattr(net.get_submodule(p), k, t.nn.Parameter(ten, requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    out: dict = {"mode": mode, "mc": {}, "passkey": {}, "preds": {}}

    if mode == "bf16":
        bf16_index = load_bf16_index(a.model_dir)
        def load_bf16(name: str) -> t.Tensor:
            with safe_open(str(bf16_index[name + ".weight"]), framework="pt", device="cpu") as f:
                return f.get_tensor(name + ".weight")
        runner = DenseMistralKvRunner(net, cfg, load_bf16, dtype=t.bfloat16, device=device)
        mc_sum, preds = score_mc_runner(runner, tasks, "bf16")
        pk_sum = score_passkey_runner(runner, passkeys, tok, "bf16")
        out["mc"]["bf16"] = mc_sum
        out["passkey"]["bf16"] = pk_sum
        out["preds"]["bf16"] = preds
    elif mode == "gguf_q4_k_m":
        runner = DenseMistralKvRunner(
            net, cfg, lambda name: bank.tensor(name, allow_repeat=True), dtype=t.float16, device=device
        )
        mc_sum, preds = score_mc_runner(runner, tasks, "gguf_q4_k_m")
        pk_sum = score_passkey_runner(runner, passkeys, tok, "gguf_q4_k_m")
        out["mc"]["gguf_q4_k_m"] = mc_sum
        out["passkey"]["gguf_q4_k_m"] = pk_sum
        out["preds"]["gguf_q4_k_m"] = preds
    elif mode == "harpq_all":
        assert register_native_crc32c_lib(a.so_path)
        f16_lib = SymFusedF16CudaLib(a.so_path)
        signs_by_dim = {
            dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
            for dim in (4096, 14336)
        }
        reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
        q6k_tier = set(reader.manifest["metadata"]["q6k_tier_matrices"])
        equal_attn_p3 = {n for n in order if ".self_attn." in n} | q6k_tier
        packed_map: dict[str, GpuPackedMatrix] = {}
        for n in order:
            rec0 = reader.records[(n, 0)]
            rows, cols = rec0.orig_rows, rec0.orig_cols
            r0 = reader.load_stage(n, 0)
            r1 = reader.load_stage(n, 1, expected_parent_sha256=r0.sha256)
            r2 = reader.load_stage(n, 2, expected_parent_sha256=r1.sha256)
            assert r0.used_odirect and r1.used_odirect and r2.used_odirect
            codes = [
                t.from_numpy(np.frombuffer(r.stage.packed_codes, dtype=np.uint8).reshape(rows, cols // 4).copy()).to(device, non_blocking=True)
                for r in (r0, r1, r2)
            ]
            s0_u16 = t.from_numpy(
                np.ascontiguousarray(r0.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()
            ).to(device, non_blocking=True)
            packed_map[n] = GpuPackedMatrix(rows, cols, codes, s0_u16, is_q6k_tier=(n in q6k_tier))
        t.cuda.synchronize()

        runner = HarpqF16KvRunner(net, cfg, f16_lib, packed_map, signs_by_dim, equal_attn_p3, device)
        for tier in ("p2", "q4tier", "q4_equal_attn", "p3"):
            runner.mode = tier
            mc_sum, preds = score_mc_runner(runner, tasks, f"harpq_{tier}")
            pk_sum = score_passkey_runner(runner, passkeys, tok, f"harpq_{tier}")
            out["mc"][f"harpq_{tier}"] = mc_sum
            out["passkey"][f"harpq_{tier}"] = pk_sum
            out["preds"][f"harpq_{tier}"] = preds
    else:
        raise ValueError(mode)

    out_json.write_text(json.dumps(out))


def run_llama_depth_scaling(llama_bench: Path, lib_dir: Path, gguf: Path, depths: list[int], gen_len: int) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    out = {}
    for d in depths:
        cmd = [
            str(llama_bench), "-m", str(gguf), "-ngl", "99",
            "-ctk", "f16", "-ctv", "f16", "-mmp", "1", "-r", "5", "-o", "json",
            "-p", "0", "-n", str(gen_len), "-d", str(d), "-fa", "1",
        ]
        arr = json.loads(subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.DEVNULL))
        rec = arr[0]
        med = float(np.median(rec["samples_ts"])) if rec.get("samples_ts") else float(rec["avg_ts"])
        out[str(d)] = {
            "median_ts": round(med, 2),
            "avg_ts": round(float(rec["avg_ts"]), 2),
            "stddev_ts": round(float(rec["stddev_ts"]), 2),
            "samples_ts": [round(float(x), 2) for x in rec.get("samples_ts", [])],
            "ms_per_tok": round(1000.0 / med, 3),
        }
        print(f"  [G61-C llama.cpp d={d:4d}] FA1   : median={med:6.2f} tok/s (avg={rec['avg_ts']:.2f} ± {rec['stddev_ts']:.2f})", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--llama-bench", type=Path, required=True)
    p.add_argument("--llama-lib-dir", type=Path, required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    p.add_argument("--worker", choices=("none", "bf16", "gguf_q4_k_m", "harpq_all", "depth_scaling"), default="none")
    p.add_argument("--worker-out", type=Path, default=None)
    a = p.parse_args()

    depths = [16, 256, 512, 1024, 2048]
    gen_len = 64

    if a.worker in ("bf16", "gguf_q4_k_m", "harpq_all"):
        assert a.worker_out is not None
        run_part_ab_worker(a, a.worker, a.worker_out)
        return
    if a.worker == "depth_scaling":
        assert a.worker_out is not None
        run_harpq_depth_scaling_worker(
            a.so_path, a.gguf, a.lib, a.tok_dir, a.pack_dir, a.seed, depths, gen_len, a.worker_out
        )
        return

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel_start = query_gpu_telemetry(a.gpu_uuid)
    print(f"G61 PRE-CHECK GPU {tel_start['index']} ({tel_start['uuid']}): used={tel_start['memory_used_mib']} MiB, util={tel_start['utilization_gpu_pct']}%, exclusive={tel_start['exclusive_idle']}", flush=True)
    assert tel_start["exclusive_idle"], f"GPU not idle: {tel_start}"

    def spawn_worker(wmode: str) -> dict:
        wout = a.out / f"tmp_worker_{wmode}.json"
        cmd = [
            "python3", str(Path(__file__).resolve()),
            "--gpu-uuid", a.gpu_uuid,
            "--llama-bench", str(a.llama_bench),
            "--llama-lib-dir", str(a.llama_lib_dir),
            "--so-path", str(a.so_path),
            "--gguf", str(a.gguf),
            "--lib", str(a.lib),
            "--model-dir", str(a.model_dir),
            "--tok-dir", str(a.tok_dir),
            "--pack-dir", str(a.pack_dir),
            "--eval-dir", str(a.eval_dir),
            "--out", str(a.out),
            "--seed", str(a.seed),
            "--worker", wmode,
            "--worker-out", str(wout),
        ]
        subprocess.run(cmd, check=True)
        data = json.loads(wout.read_text())
        wout.unlink()
        time.sleep(1.5)
        return data

    # Parts A & B: Zero-Shot Reasoning (800 Qs) + Long-Context Passkey (20 trials up to 4096t)
    mc_results = {}
    passkey_results = {}
    print("\n=== G61 PART A & B: ZERO-SHOT REASONING (800 Qs) + PASSKEY (512..4096t) ===", flush=True)
    for wmode in ("bf16", "gguf_q4_k_m", "harpq_all"):
        res = spawn_worker(wmode)
        for k, v in res["mc"].items():
            mc_results[k] = v
        for k, v in res["passkey"].items():
            passkey_results[k] = v
        for k, v in res["preds"].items():
            (a.out / f"g61_preds_{k}.json").write_text(json.dumps(v))

    # Part C: Exclusive-GPU Context-Depth Decode Scaling (d = 16, 256, 512, 1024, 2048; tg = 64)
    print("\n=== G61 PART C: EXCLUSIVE-GPU CONTEXT-DEPTH DECODE SCALING (d=16..2048) ===", flush=True)
    tel_c_pre = query_gpu_telemetry(a.gpu_uuid)
    assert tel_c_pre["exclusive_idle"], f"GPU not idle before Part C: {tel_c_pre}"
    llama_depth = run_llama_depth_scaling(a.llama_bench, a.llama_lib_dir, a.gguf, depths, gen_len)
    time.sleep(2.0)
    tel_c_mid = query_gpu_telemetry(a.gpu_uuid)
    assert tel_c_mid["exclusive_idle"], f"GPU not idle mid Part C: {tel_c_mid}"
    harpq_depth = spawn_worker("depth_scaling")
    tel_end = query_gpu_telemetry(a.gpu_uuid)
    assert tel_end["exclusive_idle"], f"GPU not idle after G61: {tel_end}"

    depth_comparison = {}
    for d in depths:
        ds = str(d)
        l_ts = llama_depth[ds]["median_ts"]
        depth_comparison[ds] = {
            "llama_q4km_fa1_ts": l_ts,
            "harpq_p2_ts": harpq_depth[ds]["tiers"]["p2"]["median_ts"],
            "harpq_q4tier_ts": harpq_depth[ds]["tiers"]["q4tier"]["median_ts"],
            "harpq_p3_ts": harpq_depth[ds]["tiers"]["p3"]["median_ts"],
            "q4tier_vs_llama_pct": round(100.0 * (harpq_depth[ds]["tiers"]["q4tier"]["median_ts"] - l_ts) / l_ts, 2),
            "p2_vs_llama_pct": round(100.0 * (harpq_depth[ds]["tiers"]["p2"]["median_ts"] - l_ts) / l_ts, 2),
            "harpq_peak_vram_gb": harpq_depth[ds]["peak_vram_gb"],
        }

    eval_manifest = json.loads((a.eval_dir / "manifest.json").read_text())
    receipt = {
        "experiment": "G61_mistral7b_zeroshot_passkey_depth_scaling",
        "gpu_uuid": a.gpu_uuid,
        "host_nvidia_smi_exclusive_verified": True,
        "telemetry": {"start": tel_start, "before_part_c": tel_c_pre, "mid_part_c": tel_c_mid, "end": tel_end},
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "eval_dataset_manifest": eval_manifest,
        "part_a_zeroshot_800q": mc_results,
        "part_b_passkey_512_4096": passkey_results,
        "part_c_depth_scaling": {
            "depths": depths,
            "gen_len": gen_len,
            "llama_q4km_fa1": llama_depth,
            "harpq_p3_lmhead": harpq_depth,
            "summary": depth_comparison,
        },
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g61.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG61 COMPLETE in {receipt['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
