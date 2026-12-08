"""G53: Static-KV CUDA Graph live decode acceleration + 512-token long-context 5-way proof on RTX 4090.

Boots full 32-layer Mistral-7B directly from the sealed HQSP0001 pack via Linux O_DIRECT (zero BF16
weights needed for HARP-Q runtime!), then delivers two decisive proofs:
  1. Static-KV-Cache CUDA Graph capture across ALL 4 progressive tiers (p1, p2, q4tier, p3) sharing
     ONE resident VRAM weight bank AND ONE shared static KV cache:
       - Verifies 64/64 exact token parity against Eager HuggingFace MistralForCausalLM on every tier
         AND on live mid-generation CUDA-Graph tier switching (g_p2 -> g_q4tier -> g_p3).
       - Measures exact Eager vs CUDA-Graph live decode latency & speedup (honestly tagged with
         used_before_mib & exclusive_gpu_verified).
  2. 512-token long-context WikiText-2 validation (16 non-overlapping 512-token docs = 8,176 targets,
     8x longer context & 4x more tokens than G42/G50):
       - Evaluates HARP-Q p2, q4tier, p3 (live sm_89 CUDA from HQSP0001 O_DIRECT) head-to-head
         against native GGUF Q4_K_M (libggml-base.so) and original BF16 safetensors with paired
         document-level 95% bootstrap CIs and win counts!
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
from run_g50_mistral_live_cuda import (
    GpuPackedMatrix,
    LiveSymMistralEngine,
    SymGemvCudaLib,
    load_bf16_index,
)
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


def rotate_half(x: t.Tensor) -> t.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return t.cat((-x2, x1), dim=-1)


def bootstrap_delta_nll(a_doc: np.ndarray, b_doc: np.ndarray, seed: int = 20261208, n_boot: int = 4000) -> dict:
    """Paired document-level bootstrap for (a - b) mean NLL difference and PPL pct change."""
    diff = a_doc - b_doc
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    samples = diff[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    mean_d = float(diff.mean())
    return {
        "delta_nll": mean_d,
        "ci95": [float(lo), float(hi)],
        "ppl_pct_vs_ref": round(100.0 * (np.exp(mean_d) - 1.0), 3),
        "wins_for_a": int((diff < 0.0).sum()),
        "total_docs": int(len(diff)),
    }


class StaticKvCudaGraphMistral:
    """Static-KV-cache Mistral-7B single-token decode engine with 1 shared KV cache across 4 CUDA graphs."""

    def __init__(
        self,
        net,
        cfg,
        cuda_lib: SymGemvCudaLib,
        packed_map: dict[str, GpuPackedMatrix],
        signs_by_dim: dict[int, t.Tensor],
        device: t.device,
        max_seq: int = 256,
    ) -> None:
        self.lib = cuda_lib
        self.device = device
        self.max_seq = max_seq
        self.n_layers = cfg.num_hidden_layers
        self.eps = float(cfg.rms_norm_eps)
        self.inv_sqrt_128 = float(128.0 ** -0.5)

        self.embed_w = net.model.embed_tokens.weight.detach()
        self.norm_w = net.model.norm.weight.detach()
        self.lm_head_w = net.lm_head.weight.detach()
        self.in_norm_w = [net.model.layers[i].input_layernorm.weight.detach() for i in range(self.n_layers)]
        self.post_norm_w = [net.model.layers[i].post_attention_layernorm.weight.detach() for i in range(self.n_layers)]

        self.signs_4096 = signs_by_dim[4096]
        self.signs_14336 = signs_by_dim[14336]
        self.layers_pm = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            self.layers_pm.append(
                (
                    packed_map[f"{p}.self_attn.q_proj"],
                    packed_map[f"{p}.self_attn.k_proj"],
                    packed_map[f"{p}.self_attn.v_proj"],
                    packed_map[f"{p}.self_attn.o_proj"],
                    packed_map[f"{p}.mlp.gate_proj"],
                    packed_map[f"{p}.mlp.up_proj"],
                    packed_map[f"{p}.mlp.down_proj"],
                )
            )

        # Precompute exact HuggingFace RoPE cos/sin tables for positions [0, max_seq)
        dummy = t.zeros((1, max_seq, 128), device=device, dtype=t.float32)
        pos_ids = t.arange(max_seq, device=device, dtype=t.long).unsqueeze(0)
        cos, sin = net.model.rotary_emb(dummy, pos_ids)
        self.cos_table = cos[0].contiguous()  # (max_seq, 128)
        self.sin_table = sin[0].contiguous()  # (max_seq, 128)

        # Shared static KV cache across ALL 4 progressive tiers
        self.k_cache = [t.zeros((1, 8, max_seq, 128), device=device, dtype=t.float32) for _ in range(self.n_layers)]
        self.v_cache = [t.zeros((1, 8, max_seq, 128), device=device, dtype=t.float32) for _ in range(self.n_layers)]

        # Static graph I/O and scratch tensors
        self.d_tok = t.zeros((1,), device=device, dtype=t.long)
        self.d_pos = t.zeros((1,), device=device, dtype=t.long)
        self.d_next_tok = t.zeros((1,), device=device, dtype=t.long)
        self.d_seq_arange = t.arange(max_seq, device=device, dtype=t.long).view(1, 1, 1, max_seq)
        self.d_zero = t.zeros((1,), device=device, dtype=t.float32)
        self.d_neginf = t.full((1,), -1e9, device=device, dtype=t.float32)

        self.d_rot4096 = t.empty((1, 4096), device=device, dtype=t.float32)
        self.d_rot14336 = t.empty((1, 14336), device=device, dtype=t.float32)
        self.d_q = t.empty((1, 4096), device=device, dtype=t.float32)
        self.d_k = t.empty((1, 1024), device=device, dtype=t.float32)
        self.d_v = t.empty((1, 1024), device=device, dtype=t.float32)
        self.d_o = t.empty((1, 4096), device=device, dtype=t.float32)
        self.d_gate = t.empty((1, 14336), device=device, dtype=t.float32)
        self.d_up = t.empty((1, 14336), device=device, dtype=t.float32)
        self.d_down = t.empty((1, 4096), device=device, dtype=t.float32)

        self.graphs: dict[str, t.cuda.CUDAGraph] = {}
        self.graph_pool = t.cuda.graph_pool_handle()

    def reset_kv(self) -> None:
        for i in range(self.n_layers):
            self.k_cache[i].zero_()
            self.v_cache[i].zero_()

    @staticmethod
    def _prefix_for(mode: str, pm: GpuPackedMatrix) -> int:
        if mode == "p1":
            return 1
        if mode == "p2":
            return 2
        if mode == "p3":
            return 3
        if mode == "q4tier":
            return 3 if pm.is_q6k_tier else 2
        raise ValueError(mode)

    def _decode_step_ops(self, mode: str) -> None:
        h = F.embedding(self.d_tok, self.embed_w)  # (1, 4096)
        cos = self.cos_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        sin = self.sin_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        mask = t.where(self.d_seq_arange <= self.d_pos.view(1, 1, 1, 1), self.d_zero, self.d_neginf)

        for i in range(self.n_layers):
            pm_q, pm_k, pm_v, pm_o, pm_gate, pm_up, pm_down = self.layers_pm[i]
            var = (h * h).mean(dim=-1, keepdim=True)
            h_norm = ((h * t.rsqrt(var + self.eps)) * self.in_norm_w[i]).contiguous()

            self.lib.rht128_batch(h_norm, self.signs_4096, self.d_rot4096)
            self.lib.gemv_prerotated(self.d_rot4096, pm_q, self._prefix_for(mode, pm_q), self.d_q)
            self.lib.gemv_prerotated(self.d_rot4096, pm_k, self._prefix_for(mode, pm_k), self.d_k)
            self.lib.gemv_prerotated(self.d_rot4096, pm_v, self._prefix_for(mode, pm_v), self.d_v)

            q = self.d_q.view(1, 32, 1, 128)
            k = self.d_k.view(1, 8, 1, 128)
            v = self.d_v.view(1, 8, 1, 128)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)

            scores = t.matmul(q.view(1, 8, 4, 128), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_128
            probs = F.softmax(scores + mask, dim=-1)
            attn_out = t.matmul(probs, self.v_cache[i]).reshape(1, 4096).contiguous()

            self.lib.rht128_batch(attn_out, self.signs_4096, self.d_rot4096)
            self.lib.gemv_prerotated(self.d_rot4096, pm_o, self._prefix_for(mode, pm_o), self.d_o)
            h = h + self.d_o

            var2 = (h * h).mean(dim=-1, keepdim=True)
            h_norm2 = ((h * t.rsqrt(var2 + self.eps)) * self.post_norm_w[i]).contiguous()

            self.lib.rht128_batch(h_norm2, self.signs_4096, self.d_rot4096)
            self.lib.gemv_prerotated(self.d_rot4096, pm_gate, self._prefix_for(mode, pm_gate), self.d_gate)
            self.lib.gemv_prerotated(self.d_rot4096, pm_up, self._prefix_for(mode, pm_up), self.d_up)
            mlp_mid = (F.silu(self.d_gate) * self.d_up).contiguous()

            self.lib.rht128_batch(mlp_mid, self.signs_14336, self.d_rot14336)
            self.lib.gemv_prerotated(self.d_rot14336, pm_down, self._prefix_for(mode, pm_down), self.d_down)
            h = h + self.d_down

        var_f = (h * h).mean(dim=-1, keepdim=True)
        h_f = (h * t.rsqrt(var_f + self.eps)) * self.norm_w
        logits = F.linear(h_f, self.lm_head_w)
        self.d_next_tok.copy_(logits.argmax(dim=-1))

    @t.no_grad()
    def capture_all(self, modes: tuple[str, ...] = ("p1", "p2", "q4tier", "p3")) -> None:
        s = t.cuda.Stream(device=self.device)
        s.wait_stream(t.cuda.current_stream(self.device))
        with t.cuda.stream(s):
            for mode in modes:
                self.reset_kv()
                self.d_tok.fill_(1)
                self.d_pos.fill_(0)
                for _ in range(3):
                    self._decode_step_ops(mode)
        t.cuda.current_stream(self.device).wait_stream(s)
        t.cuda.synchronize()

        for mode in modes:
            self.reset_kv()
            self.d_tok.fill_(1)
            self.d_pos.fill_(0)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self.graph_pool):
                self._decode_step_ops(mode)
            self.graphs[mode] = g
        t.cuda.synchronize()

    @t.no_grad()
    def generate(self, prompt_ids: list[int], gen_len: int, schedule_fn) -> tuple[list[int], float]:
        self.reset_kv()
        # Prefill prompt token-by-token via captured graph (reuses exact static KV cache)
        init_mode = schedule_fn(-1)
        g_init = self.graphs[init_mode]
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
        dt = time.perf_counter() - t0
        return out_buf.cpu().tolist(), dt


def build_longctx_panel(source_path: Path, tok, n_docs: int = 16, seq_len: int = 512) -> np.ndarray:
    """Build deterministic non-overlapping 512-token chunks from sealed WikiText-2 validation split."""
    if source_path.suffix == ".txt":
        full_text = source_path.read_text(encoding="utf-8")
    else:
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(str(source_path))
            texts = [x for x in table.column("text").to_pylist() if isinstance(x, str) and x.strip()]
        except ImportError:
            import pandas as pd
            df = pd.read_parquet(str(source_path))
            texts = [x for x in df["text"].tolist() if isinstance(x, str) and x.strip()]
        full_text = "\n\n".join(texts)
    ids = tok.encode(full_text, add_special_tokens=False)
    bos = int(tok.bos_token_id)
    stride = seq_len - 1
    assert len(ids) >= n_docs * stride, f"not enough validation tokens: {len(ids)}"
    rows = []
    for i in range(n_docs):
        chunk = [bos] + ids[i * stride : (i + 1) * stride]
        assert len(chunk) == seq_len
        rows.append(chunk)
    return np.asarray(rows, dtype=np.int64)


@t.no_grad()
def score_layerwise_gpu(
    panel_ids: np.ndarray,
    net,
    cfg,
    weight_loader_fn,
    device: t.device,
) -> np.ndarray:
    """Exact layer-by-layer FP32 GPU forward (constant < 1.5 GB VRAM) for BF16 or GGUF Q4_K_M baselines."""
    n_docs, seq_len = panel_ids.shape
    seq = seq_len - 1
    eps = float(cfg.rms_norm_eps)
    inv_sqrt_128 = float(128.0 ** -0.5)
    embed_w = net.model.embed_tokens.weight.detach()
    norm_w = net.model.norm.weight.detach()
    lm_head_w = net.lm_head.weight.detach()

    # Exact RoPE & causal mask
    pos_ids = t.arange(seq, device=device, dtype=t.long).unsqueeze(0)
    cos, sin = net.model.rotary_emb(t.zeros((1, seq, 128), device=device, dtype=t.float32), pos_ids)
    cos = cos.unsqueeze(1)  # (1, 1, seq, 128)
    sin = sin.unsqueeze(1)
    causal = t.triu(t.full((1, 1, seq, seq), -1e9, device=device, dtype=t.float32), diagonal=1)

    # Keep per-doc hidden states in CPU pinned/regular RAM (16 * 511 * 4096 * 4 = 134 MB)
    inp_t = t.from_numpy(panel_ids[:, :-1].copy()).to(device)
    hidden_cpu = F.embedding(inp_t, embed_w).cpu()  # (n_docs, seq, 4096)
    del inp_t

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        in_nw = net.model.layers[i].input_layernorm.weight.detach()
        post_nw = net.model.layers[i].post_attention_layernorm.weight.detach()
        wq = weight_loader_fn(f"{p}.self_attn.q_proj")
        wk = weight_loader_fn(f"{p}.self_attn.k_proj")
        wv = weight_loader_fn(f"{p}.self_attn.v_proj")
        wo = weight_loader_fn(f"{p}.self_attn.o_proj")
        wgate = weight_loader_fn(f"{p}.mlp.gate_proj")
        wup = weight_loader_fn(f"{p}.mlp.up_proj")
        wdown = weight_loader_fn(f"{p}.mlp.down_proj")

        for d in range(n_docs):
            h = hidden_cpu[d : d + 1].to(device)
            var = (h * h).mean(dim=-1, keepdim=True)
            hn = (h * t.rsqrt(var + eps)) * in_nw
            q = F.linear(hn, wq).view(1, seq, 32, 128).transpose(1, 2)
            k = F.linear(hn, wk).view(1, seq, 8, 128).transpose(1, 2)
            v = F.linear(hn, wv).view(1, seq, 8, 128).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            k_rep = k.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
            v_rep = v.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
            scores = t.matmul(q, k_rep.transpose(-1, -2)) * inv_sqrt_128 + causal
            probs = F.softmax(scores, dim=-1)
            attn = t.matmul(probs, v_rep).transpose(1, 2).reshape(1, seq, 4096)
            h = h + F.linear(attn, wo)

            var2 = (h * h).mean(dim=-1, keepdim=True)
            hn2 = (h * t.rsqrt(var2 + eps)) * post_nw
            mlp = F.linear(F.silu(F.linear(hn2, wgate)) * F.linear(hn2, wup), wdown)
            h = h + mlp
            hidden_cpu[d : d + 1] = h.cpu()

        del wq, wk, wv, wo, wgate, wup, wdown

    rows_nll = []
    for d in range(n_docs):
        h = hidden_cpu[d : d + 1].to(device)
        var_f = (h * h).mean(dim=-1, keepdim=True)
        hf = (h * t.rsqrt(var_f + eps)) * norm_w
        logits = F.linear(hf, lm_head_w)[0].double()
        lbl = t.from_numpy(panel_ids[d, 1:].copy()).to(device)
        loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
        rows_nll.append(loss.cpu().numpy())
    t.cuda.synchronize()
    return np.stack(rows_nll)


def run(a: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    assert t.cuda.is_available()
    device = t.device("cuda:0")
    prop = t.cuda.get_device_properties(device)
    free_before, total_mem = t.cuda.mem_get_info(device)
    used_before_mib = (total_mem - free_before) // (1024 * 1024)
    exclusive_idle = used_before_mib <= 768
    print(f"G53 GPU: {prop.name} (sm_{prop.major}{prop.minor}) used_before={used_before_mib} MiB exclusive={exclusive_idle}", flush=True)

    assert register_native_crc32c_lib(a.so_path)
    cuda_lib = SymGemvCudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    class BridgeAdapter:
        def __init__(self):
            self.eng = None
        def linear(self, name, x, _prefix=None):
            return self.eng.linear(name, x)

    adapter = BridgeAdapter()
    net, _state, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        adapter,
    )
    for n in sorted(shared):
        parent, k = n.rsplit(".", 1)
        setattr(net.get_submodule(parent), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    # Boot full 32-layer Mistral-7B directly from HQSP0001 pack via Linux O_DIRECT!
    t_boot = time.perf_counter()
    reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
    q6k_tier = set(reader.manifest["metadata"]["q6k_tier_matrices"])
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
    odirect_boot_s = round(time.perf_counter() - t_boot, 2)
    print(f"Booted all 224 layers (p1+p2+p3) from HQSP0001 via O_DIRECT in {odirect_boot_s}s", flush=True)

    engine = LiveSymMistralEngine(cuda_lib, packed_map, signs_by_dim)
    adapter.eng = engine

    # =========================================================================
    # PROOF A: Static-KV CUDA Graph capture & verification vs Eager PyTorch
    # =========================================================================
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)
    gen_len = 64

    def run_eager(schedule_fn) -> tuple[list[int], float]:
        engine.mode = schedule_fn(-1)
        inp = t.tensor([prompt_ids], device=device, dtype=t.long)
        with t.no_grad():
            out = net(input_ids=inp, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            toks = [nxt]
            t.cuda.synchronize()
            t0 = time.perf_counter()
            for step in range(gen_len - 1):
                engine.mode = schedule_fn(step)
                out = net(input_ids=t.tensor([[nxt]], device=device, dtype=t.long), past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                toks.append(nxt)
            t.cuda.synchronize()
            dt = time.perf_counter() - t0
        return toks, dt

    runner = StaticKvCudaGraphMistral(net, cfg, cuda_lib, packed_map, signs_by_dim, device, max_seq=256)
    t_cap = time.perf_counter()
    runner.capture_all(("p1", "p2", "q4tier", "p3"))
    capture_s = round(time.perf_counter() - t_cap, 2)
    print(f"Captured all 4 CUDA Graphs (p1, p2, q4tier, p3) sharing 1 static KV cache in {capture_s}s", flush=True)

    cudagraph_results = {}
    schedules = [
        ("p1", lambda _s: "p1"),
        ("p2", lambda _s: "p2"),
        ("q4tier", lambda _s: "q4tier"),
        ("p3", lambda _s: "p3"),
        ("dynamic_p2_q4t_p3", lambda s: "p2" if s < 16 else ("q4tier" if s < 32 else "p3")),
    ]
    for label, sched in schedules:
        # Warmup 1 call then time 3 repeats of CUDA Graph vs Eager
        eager_toks, eager_dt = run_eager(sched)
        _warm_toks, _ = runner.generate(prompt_ids, gen_len, sched)
        cg_dts = []
        cg_toks = None
        for _ in range(3):
            cg_toks, dt = runner.generate(prompt_ids, gen_len, sched)
            cg_dts.append(dt)
        cg_med_dt = float(np.median(cg_dts))
        matches = sum(int(x == y) for x, y in zip(eager_toks, cg_toks))
        eager_tps = (gen_len - 1) / eager_dt
        cg_tps = (gen_len - 1) / cg_med_dt
        cudagraph_results[label] = {
            "gen_tokens": gen_len,
            "exact_token_matches_vs_eager": matches,
            "eager_decode_s": round(eager_dt, 4),
            "eager_diag_tok_s": round(eager_tps, 2),
            "cudagraph_median_decode_s": round(cg_med_dt, 4),
            "cudagraph_diag_tok_s": round(cg_tps, 2),
            "cudagraph_ms_per_tok": round(1000.0 * cg_med_dt / (gen_len - 1), 3),
            "speedup_cudagraph_vs_eager": round(cg_tps / eager_tps, 3),
            "text": tok.decode(cg_toks, skip_special_tokens=True),
        }
        print(
            f"CUDAGraph [{label:17s}] match={matches:2d}/{gen_len} | "
            f"eager={eager_tps:6.2f} tok/s -> CUDAGraph={cg_tps:6.2f} tok/s "
            f"({cudagraph_results[label]['cudagraph_ms_per_tok']:.2f} ms/tok, "
            f"{cudagraph_results[label]['speedup_cudagraph_vs_eager']:.2f}x)",
            flush=True,
        )
        assert matches == gen_len, f"CUDA Graph token mismatch on {label}: {matches}/{gen_len}"

    peak_cudagraph_vram_gb = round(t.cuda.max_memory_allocated(device) / 1e9, 3)

    # Free graphs before long-context prefill evaluation (saves scratch VRAM)
    del runner
    t.cuda.empty_cache()
    gc.collect()

    # =========================================================================
    # PROOF B: 512-token Long-Context WikiText-2 (16 docs = 8,176 targets)
    # =========================================================================
    long_panel = build_longctx_panel(a.wiki_text if a.wiki_text else a.wiki_parquet, tok, n_docs=16, seq_len=512)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "longctx_panel_ids.npy", long_panel, allow_pickle=False)
    print(f"Long-context WikiText-2 panel built: shape={long_panel.shape} ({long_panel.shape[0]*(long_panel.shape[1]-1)} targets)", flush=True)

    long_losses: dict[str, np.ndarray] = {}
    long_timings: dict[str, float] = {}
    with t.no_grad():
        for mode in ("p2", "q4tier", "p3"):
            engine.mode = mode
            t_m = time.perf_counter()
            rows = []
            for d_i in range(long_panel.shape[0]):
                inp = t.from_numpy(long_panel[d_i : d_i + 1, :-1].copy()).to(device)
                lbl = t.from_numpy(long_panel[d_i, 1:].copy()).to(device)
                logits = net(input_ids=inp, use_cache=False).logits[0].double()
                loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
                rows.append(loss.cpu().numpy())
            t.cuda.synchronize()
            arr = np.stack(rows)
            long_losses[mode] = arr
            long_timings[mode] = round(time.perf_counter() - t_m, 2)
            np.save(a.out / f"longctx_loss_{mode}.npy", arr, allow_pickle=False)
            print(f"LongCtx 512t HARP-Q [{mode:6s}] ({long_timings[mode]:4.1f}s) | PPL={np.exp(arr.mean()):.4f}", flush=True)

    # Free HARP-Q packed VRAM before running exact layer-by-layer GGUF Q4_K_M and BF16 baselines on GPU
    del packed_map, engine
    adapter.eng = None
    t.cuda.empty_cache()
    gc.collect()

    # Baseline 1: Native GGUF Q4_K_M (libggml-base.so)
    t_q4 = time.perf_counter()
    arr_q4 = score_layerwise_gpu(long_panel, net, cfg, lambda name: bank.tensor(name, allow_repeat=True), device)
    long_losses["gguf_q4_k_m"] = arr_q4
    long_timings["gguf_q4_k_m"] = round(time.perf_counter() - t_q4, 2)
    np.save(a.out / "longctx_loss_gguf_q4_k_m.npy", arr_q4, allow_pickle=False)
    print(f"LongCtx 512t [gguf_q4_k_m] ({long_timings['gguf_q4_k_m']:4.1f}s) | PPL={np.exp(arr_q4.mean()):.4f}", flush=True)

    # Baseline 2: Original BF16 safetensors
    bf16_index = load_bf16_index(a.model_dir)
    def load_bf16_gpu(name: str) -> t.Tensor:
        with safe_open(str(bf16_index[name + ".weight"]), framework="pt", device="cpu") as f:
            return f.get_tensor(name + ".weight").float().to(device)

    t_bf = time.perf_counter()
    arr_bf16 = score_layerwise_gpu(long_panel, net, cfg, load_bf16_gpu, device)
    long_losses["bf16"] = arr_bf16
    long_timings["bf16"] = round(time.perf_counter() - t_bf, 2)
    np.save(a.out / "longctx_loss_bf16.npy", arr_bf16, allow_pickle=False)
    print(f"LongCtx 512t [bf16       ] ({long_timings['bf16']:4.1f}s) | PPL={np.exp(arr_bf16.mean()):.4f}", flush=True)

    # Compute full summary + paired bootstrap CIs vs GGUF Q4_K_M and vs BF16
    q4_doc = arr_q4.mean(axis=1)
    bf_doc = arr_bf16.mean(axis=1)
    longctx_summary = {}
    for k, arr in long_losses.items():
        doc_means = arr.mean(axis=1)
        longctx_summary[k] = {
            "all511_nll": float(arr.mean()),
            "all511_ppl": float(np.exp(arr.mean())),
            "pos1_nll": float(arr[:, 1:].mean()),
            "pos1_ppl": float(np.exp(arr[:, 1:].mean())),
            "elapsed_s": long_timings[k],
            "vs_gguf_q4_k_m": bootstrap_delta_nll(doc_means, q4_doc),
            "vs_bf16": bootstrap_delta_nll(doc_means, bf_doc),
        }

    receipt = {
        "experiment": "G53_cudagraph_decode_and_512tok_longctx",
        "device": prop.name,
        "sm": f"{prop.major}{prop.minor}",
        "used_before_mib": int(used_before_mib),
        "exclusive_gpu_verified": bool(exclusive_idle),
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "odirect_boot_s": odirect_boot_s,
        "cudagraph_capture_s": capture_s,
        "peak_cudagraph_vram_gb": peak_cudagraph_vram_gb,
        "cudagraph_decode": cudagraph_results,
        "longctx_panel": {
            "source_parquet_sha256": digest(a.wiki_parquet),
            "panel_ids_sha256": digest(a.out / "longctx_panel_ids.npy"),
            "n_docs": int(long_panel.shape[0]),
            "seq_len": int(long_panel.shape[1]),
            "total_targets": int(long_panel.shape[0] * (long_panel.shape[1] - 1)),
        },
        "longctx_results": longctx_summary,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    }
    (a.out / "receipt_g53.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"G53 COMPLETE in {receipt['total_wall_s']}s!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--wiki-parquet", type=Path, required=True)
    p.add_argument("--wiki-text", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    run(p.parse_args())


if __name__ == "__main__":
    main()
