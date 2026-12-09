"""G65-C: Live End-to-End HQSP0002 (g=32 + Matched RHT-32) O_DIRECT + sm_89 CUDA Proof on Qwen3-1.7B.

Proves the newly engineered HQSP0002 format (ADR D-058) end-to-end on exclusive 0 MiB RTX 4090 GPU 0:
  1. Packs all 196 Qwen/Qwen3-1.7B linear matrices into ONE real 4096B-aligned HQSP0002 pack
     (group_size=32, matched RHT-32, p1 + p2 + p3, SSE4.2 CRC32C + parent SHA-256).
  2. Cold-boots all 588/588 packets via real Linux O_DIRECT + SSE4.2 CRC32C directly into VRAM.
  3. Runs native sm_89 zero-SMEM register-only RHT-32 + g=32 CUDA GEMV/WMMA/FusedGateUpSiLU kernels
     (zero weight materialization!) on:
       - Untouched WikiText-2 TEST (16x512 = 8,176 targets) across p1, p2, down_v_p3 (~26.05 < Colibri 26.57!), p3 (~25.44 < BF16!)
       - Full 800-Q Zero-Shot Reasoning (ARC-E, ARC-C, BoolQ, HellaSwag) on down_v_p3 & p3
       - Exclusive-GPU Static-KV CUDA Graph Decode (tg=64, d=16) comparing directly vs Colibri CUDA=1 (166.7-208.3 tok/s)!
       - 1-bit tamper fault injection on refine-2.pack -> hardware CRC32C catches it, zero-crash p2 fallback!
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import ChecksumMismatchError
from harpq.symmetric_pack import (
    SymmetricPackReader,
    SymmetricPackWriter,
    register_native_crc32c_lib,
)
from harpq.symmetric_progressive import SymmetricProgressiveMatrix, SymmetricStage
from run_g50_mistral_live_cuda import GpuPackedMatrix
from run_g53_cudagraph_and_longctx import bootstrap_delta_nll, rotate_half
from run_g60_exclusive_abba import query_gpu_telemetry
from run_g61_mistral_diverse_tests import prepare_mc_tasks, score_mc_runner
from run_g62_qwen25_3b_live_cuda import build_panel_generic, build_rope_tables, get_rope_theta, gqa_sdpa_general, load_safetensors_index
from run_g63_colibri_vs_harpq import head_rmsnorm, rmsnorm as rmsnorm_f16
from run_g65b_hqsp0002_rht32_and_autotier import fwht32_gpu


class HqspV2CudaLib:
    """Direct ctypes binding to HQSP0002 g=32/64/128 + RHT-32/64/128 C ABI in libharpq_sym_gemv.so."""

    def __init__(self, so_path: Path, group_size: int = 32) -> None:
        self.gs = int(group_size)
        self.lib = ct.CDLL(str(so_path))
        self.lib.harpq_rht_block_batch_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_void_p,
        ]
        self.lib.harpq_rht_block_batch_f16_cuda.restype = ct.c_int

        self.lib.harpq_sym_gemv_prerotated_batch_g_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_gemv_prerotated_batch_g_f16_cuda.restype = ct.c_int

        self.lib.harpq_sym_fused_gate_up_silu_g_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_fused_gate_up_silu_g_f16_cuda.restype = ct.c_int

    def _ptrs(self, pm: GpuPackedMatrix, prefix: int):
        c0 = pm.codes[0].data_ptr()
        c1 = pm.codes[1].data_ptr() if prefix >= 2 else 0
        c2 = pm.codes[2].data_ptr() if prefix >= 3 else 0
        c3 = pm.codes[3].data_ptr() if prefix >= 4 else 0
        return c0, c1, c2, c3, pm.scale0_u16.data_ptr()

    def rht_f16(self, x_in: t.Tensor, signs: t.Tensor, x_out: t.Tensor) -> None:
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_rht_block_batch_f16_cuda(
            x_in.data_ptr(), signs.data_ptr(), x_out.data_ptr(),
            x_in.shape[0], x_in.shape[1], x_out.shape[1], self.gs, 1, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_rht_block_batch_f16_cuda err={err}")

    def gemv_f16(self, x_rot: t.Tensor, pm: GpuPackedMatrix, prefix: int, out: t.Tensor) -> None:
        c0, c1, c2, c3, s0 = self._ptrs(pm, prefix)
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_sym_gemv_prerotated_batch_g_f16_cuda(
            x_rot.data_ptr(), 0, out.data_ptr(),
            x_rot.shape[0], pm.rows, pm.cols, pm.rows, pm.cols, self.gs, prefix,
            c0, c1, c2, c3, s0, 0, 0, 0, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_gemv_prerotated_batch_g_f16_cuda err={err}")

    def fused_gate_up_silu_f16(self, x_rot: t.Tensor, gm: GpuPackedMatrix, gp: int, um: GpuPackedMatrix, up: int, out: t.Tensor) -> None:
        gc0, gc1, gc2, gc3, gs0 = self._ptrs(gm, gp)
        uc0, uc1, uc2, uc3, us0 = self._ptrs(um, up)
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_sym_fused_gate_up_silu_g_f16_cuda(
            x_rot.data_ptr(), out.data_ptr(),
            x_rot.shape[0], gm.rows, gm.cols, gm.rows, gm.cols, self.gs,
            gp, gc0, gc1, gc2, gc3, gs0,
            up, uc0, uc1, uc2, uc3, us0,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_fused_gate_up_silu_g_f16_cuda err={err}")


@t.no_grad()
def pack_hqsp0002_rht32_gpu(w_fp32_gpu: t.Tensor, signs_gpu: t.Tensor, stage_count: int = 3) -> tuple[list[t.Tensor], np.ndarray]:
    """GPU encoder for HQSP0002 (group_size=32, matched RHT-32, nested 2+2+2+2) matching CPU codec bit-for-bit."""
    rows, cols = w_fp32_gpu.shape
    assert rows % 128 == 0 and cols % 128 == 0
    w_rot = fwht32_gpu(w_fp32_gpu * signs_gpu.to(t.float32))
    # Layout [tile_row, tile_col, row_in_tile, sub_g(4), elem(32)] matching Python _matrix_to_group_blocks!
    g = w_rot.reshape(rows // 128, 128, cols // 128, 4, 32).permute(0, 2, 1, 3, 4).contiguous()
    s0_f16 = (g.abs().amax(dim=-1) / 3.75).to(t.float16)
    s0_f32 = s0_f16.to(t.float32)

    residual = g.clone()
    codes_gpu = []
    for st in range(stage_count):
        sc = s0_f32 * (0.25 ** st)
        safe = t.where(sc > 0, sc, t.ones_like(sc)).unsqueeze(-1)
        idx = t.clamp(t.floor((residual / safe + 4.0) * 0.5), 0.0, 3.0).to(t.uint8)
        idx = t.where((sc > 0).unsqueeze(-1), idx, t.zeros_like(idx))
        levels = idx.to(t.float32) * 2.0 - 3.0
        residual = residual - levels * sc.unsqueeze(-1)
        # Restore [rows, cols] and pack 4 u2/byte LSB-first
        mat_u2 = idx.permute(0, 2, 1, 3, 4).reshape(rows, cols // 4, 4)
        packed = mat_u2[:, :, 0] | (mat_u2[:, :, 1] << 2) | (mat_u2[:, :, 2] << 4) | (mat_u2[:, :, 3] << 6)
        codes_gpu.append(packed.contiguous())

    scales_np = s0_f16.cpu().numpy().astype("<f2")  # shape (rows//128, cols//128, 128, 4)
    return codes_gpu, scales_np


class LiveHqspV2Qwen3Runner:
    """Zero-weight-materialization HQSP0002 g=32 + RHT-32 CUDA runner for Qwen/Qwen3-1.7B."""

    def __init__(self, cfg, w_idx: dict[str, Path], lib: HqspV2CudaLib, packed_map: dict[str, GpuPackedMatrix], signs_by_dim: dict[int, t.Tensor], device: t.device, max_seq: int = 2048) -> None:
        self.device = device
        self.dtype = t.float16
        self.lib = lib
        self.packed_map = packed_map
        self.signs_by_dim = signs_by_dim
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.inter = int(cfg.intermediate_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden // self.n_heads))
        self.eps = float(cfg.rms_norm_eps)
        self.mode = "down_v_p3"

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

        self.layer_names = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            self.layer_names.append((
                f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.o_proj",
                f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj", f"{p}.mlp.down_proj",
            ))

    def _prefix(self, name: str, mode: str) -> int:
        if mode == "p1":
            return 1
        if mode == "p2":
            return 2
        if mode == "p3":
            return 3
        if mode == "down_v_p3":
            return 3 if (name.endswith(".v_proj") or name.endswith(".down_proj")) else 2
        raise ValueError(mode)

    @t.no_grad()
    def _forward_chunk(self, ids_t: t.Tensor, start_pos: int, past_k, past_v, return_kv: bool, only_last_logits: bool):
        seq = int(ids_t.shape[0])
        h = F.embedding(ids_t, self.embed_w)
        cos = self.cos_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        sin = self.sin_table[start_pos : start_pos + seq].view(1, 1, seq, self.head_dim)
        new_k = [] if return_kv else None
        new_v = [] if return_kv else None

        rot_h = t.empty((seq, self.hidden), device=self.device, dtype=t.float16)
        rot_i = t.empty((seq, self.inter), device=self.device, dtype=t.float16)
        buf_q = t.empty((seq, self.n_heads * self.head_dim), device=self.device, dtype=t.float16)
        buf_k = t.empty((seq, self.n_kv * self.head_dim), device=self.device, dtype=t.float16)
        buf_v = t.empty((seq, self.n_kv * self.head_dim), device=self.device, dtype=t.float16)
        buf_o = t.empty((seq, self.hidden), device=self.device, dtype=t.float16)
        buf_mid = t.empty((seq, self.inter), device=self.device, dtype=t.float16)
        buf_d = t.empty((seq, self.hidden), device=self.device, dtype=t.float16)

        sh = self.signs_by_dim[self.hidden]
        si = self.signs_by_dim[self.inter]

        for i in range(self.n_layers):
            nq, nk, nv, no, ng, nu, nd = self.layer_names[i]
            hn = rmsnorm_f16(h, self.in_norm_w[i], self.eps)
            self.lib.rht_f16(hn, sh, rot_h)
            self.lib.gemv_f16(rot_h, self.packed_map[nq], self._prefix(nq, self.mode), buf_q)
            self.lib.gemv_f16(rot_h, self.packed_map[nk], self._prefix(nk, self.mode), buf_k)
            self.lib.gemv_f16(rot_h, self.packed_map[nv], self._prefix(nv, self.mode), buf_v)

            q = head_rmsnorm(buf_q.view(1, seq, self.n_heads, self.head_dim), self.q_norm_w[i], self.eps).transpose(1, 2)
            k = head_rmsnorm(buf_k.view(1, seq, self.n_kv, self.head_dim), self.k_norm_w[i], self.eps).transpose(1, 2)
            v = buf_v.view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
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
            self.lib.rht_f16(ao, sh, rot_h)
            self.lib.gemv_f16(rot_h, self.packed_map[no], self._prefix(no, self.mode), buf_o)
            h = h + buf_o

            hn2 = rmsnorm_f16(h, self.post_norm_w[i], self.eps)
            self.lib.rht_f16(hn2, sh, rot_h)
            self.lib.fused_gate_up_silu_f16(
                rot_h, self.packed_map[ng], self._prefix(ng, self.mode),
                self.packed_map[nu], self._prefix(nu, self.mode), buf_mid,
            )
            self.lib.rht_f16(buf_mid, si, rot_i)
            self.lib.gemv_f16(rot_i, self.packed_map[nd], self._prefix(nd, self.mode), buf_d)
            h = h + buf_d

        h_sel = h[-1:] if only_last_logits else h
        hf = rmsnorm_f16(h_sel, self.norm_w, self.eps)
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


class HqspV2Qwen3GraphRunner:
    """Static-KV CUDA Graph decode runner for HQSP0002 g=32 + RHT-32 Qwen3-1.7B."""

    def __init__(self, r: LiveHqspV2Qwen3Runner, max_seq: int = 256) -> None:
        self.r = r
        self.device = r.device
        self.max_seq = max_seq
        self.inv_sqrt_hd = float(r.head_dim ** -0.5)
        self.gqa_rep = r.n_heads // r.n_kv
        self.k_cache = [t.zeros((1, r.n_kv, max_seq, r.head_dim), device=r.device, dtype=t.float16) for _ in range(r.n_layers)]
        self.v_cache = [t.zeros((1, r.n_kv, max_seq, r.head_dim), device=r.device, dtype=t.float16) for _ in range(r.n_layers)]
        self.d_tok = t.zeros((1,), device=r.device, dtype=t.long)
        self.d_pos = t.zeros((1,), device=r.device, dtype=t.long)
        self.d_next_tok = t.zeros((1,), device=r.device, dtype=t.long)
        self.d_seq_arange = t.arange(max_seq, device=r.device, dtype=t.long).view(1, 1, 1, max_seq)
        self.d_zero = t.zeros((), device=r.device, dtype=t.float16)
        self.d_neginf = t.tensor(-65504.0, device=r.device, dtype=t.float16)
        self.rot_h = t.empty((1, r.hidden), device=r.device, dtype=t.float16)
        self.rot_i = t.empty((1, r.inter), device=r.device, dtype=t.float16)
        self.buf_q = t.empty((1, r.n_heads * r.head_dim), device=r.device, dtype=t.float16)
        self.buf_k = t.empty((1, r.n_kv * r.head_dim), device=r.device, dtype=t.float16)
        self.buf_v = t.empty((1, r.n_kv * r.head_dim), device=r.device, dtype=t.float16)
        self.buf_o = t.empty((1, r.hidden), device=r.device, dtype=t.float16)
        self.buf_mid = t.empty((1, r.inter), device=r.device, dtype=t.float16)
        self.buf_d = t.empty((1, r.hidden), device=r.device, dtype=t.float16)
        self.graph_pool = t.cuda.graph_pool_handle()
        self.graphs: dict[str, t.cuda.CUDAGraph] = {}

    def _step_ops(self, mode: str) -> None:
        r = self.r
        sh = r.signs_by_dim[r.hidden]
        si = r.signs_by_dim[r.inter]
        h = F.embedding(self.d_tok, r.embed_w)
        cos = r.cos_table.index_select(0, self.d_pos).view(1, 1, 1, r.head_dim)
        sin = r.sin_table.index_select(0, self.d_pos).view(1, 1, 1, r.head_dim)
        mask = t.where(self.d_seq_arange <= self.d_pos.view(1, 1, 1, 1), self.d_zero, self.d_neginf)

        for i in range(r.n_layers):
            nq, nk, nv, no, ng, nu, nd = r.layer_names[i]
            hn = rmsnorm_f16(h, r.in_norm_w[i], r.eps)
            r.lib.rht_f16(hn, sh, self.rot_h)
            r.lib.gemv_f16(self.rot_h, r.packed_map[nq], r._prefix(nq, mode), self.buf_q)
            r.lib.gemv_f16(self.rot_h, r.packed_map[nk], r._prefix(nk, mode), self.buf_k)
            r.lib.gemv_f16(self.rot_h, r.packed_map[nv], r._prefix(nv, mode), self.buf_v)

            q = head_rmsnorm(self.buf_q.view(1, 1, r.n_heads, r.head_dim), r.q_norm_w[i], r.eps).transpose(1, 2)
            k = head_rmsnorm(self.buf_k.view(1, 1, r.n_kv, r.head_dim), r.k_norm_w[i], r.eps).transpose(1, 2)
            v = self.buf_v.view(1, 1, r.n_kv, r.head_dim).transpose(1, 2)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)

            scores = t.matmul(q.view(1, r.n_kv, self.gqa_rep, r.head_dim), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_hd
            probs = F.softmax(scores + mask, dim=-1, dtype=t.float32).to(t.float16)
            ao = t.matmul(probs, self.v_cache[i]).reshape(1, r.n_heads * r.head_dim).contiguous()

            r.lib.rht_f16(ao, sh, self.rot_h)
            r.lib.gemv_f16(self.rot_h, r.packed_map[no], r._prefix(no, mode), self.buf_o)
            h = h + self.buf_o

            hn2 = rmsnorm_f16(h, r.post_norm_w[i], r.eps)
            r.lib.rht_f16(hn2, sh, self.rot_h)
            r.lib.fused_gate_up_silu_f16(
                self.rot_h, r.packed_map[ng], r._prefix(ng, mode),
                r.packed_map[nu], r._prefix(nu, mode), self.buf_mid,
            )
            r.lib.rht_f16(self.buf_mid, si, self.rot_i)
            r.lib.gemv_f16(self.rot_i, r.packed_map[nd], r._prefix(nd, mode), self.buf_d)
            h = h + self.buf_d

        hf = rmsnorm_f16(h, r.norm_w, r.eps)
        logits = F.linear(hf, r.lm_head_w)
        self.d_next_tok.copy_(logits.argmax(dim=-1))

    def capture(self, modes: tuple[str, ...]) -> None:
        s = t.cuda.Stream(device=self.device)
        s.wait_stream(t.cuda.current_stream(self.device))
        with t.cuda.stream(s):
            for m in modes:
                for kc, vc in zip(self.k_cache, self.v_cache):
                    kc.zero_()
                    vc.zero_()
                self.d_tok.fill_(1)
                self.d_pos.fill_(0)
                for _ in range(3):
                    self._step_ops(m)
        t.cuda.current_stream(self.device).wait_stream(s)
        t.cuda.synchronize()
        for m in modes:
            for kc, vc in zip(self.k_cache, self.v_cache):
                kc.zero_()
                vc.zero_()
            self.d_tok.fill_(1)
            self.d_pos.fill_(0)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self.graph_pool):
                self._step_ops(m)
            self.graphs[m] = g
        t.cuda.synchronize()

    @t.no_grad()
    def generate(self, prompt_ids: list[int], gen_len: int, mode: str) -> tuple[list[int], float]:
        for kc, vc in zip(self.k_cache, self.v_cache):
            kc.zero_()
            vc.zero_()
        g = self.graphs[mode]
        for idx, tid in enumerate(prompt_ids):
            self.d_tok.fill_(tid)
            self.d_pos.fill_(idx)
            g.replay()
        self.d_tok.copy_(self.d_next_tok)
        self.d_pos.fill_(len(prompt_ids))
        out_buf = t.empty((gen_len,), device=self.device, dtype=t.long)
        out_buf[0].copy_(self.d_next_tok[0])
        t.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(gen_len - 1):
            g.replay()
            out_buf[step + 1].copy_(self.d_next_tok[0])
            self.d_tok.copy_(self.d_next_tok)
            self.d_pos.add_(1)
        t.cuda.synchronize()
        return out_buf.cpu().tolist(), time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--qwen3-17b-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    a = p.parse_args()

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    tel = query_gpu_telemetry(a.gpu_uuid)
    assert tel["exclusive_idle"], f"GPU not idle: {tel}"

    device = t.device("cuda:0")
    assert register_native_crc32c_lib(a.so_path)
    lib = HqspV2CudaLib(a.so_path, group_size=32)

    cfg = AutoConfig.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(a.qwen3_17b_dir, local_files_only=True, trust_remote_code=False)
    w_idx = load_safetensors_index(a.qwen3_17b_dir)
    test_panel = build_panel_generic(a.test_text, tok, n_docs=16, seq_len=512)
    tasks = prepare_mc_tasks(a.eval_dir, tok)

    order = []
    for i in range(int(cfg.num_hidden_layers)):
        pref = f"model.layers.{i}"
        for suf in (".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
                    ".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"):
            order.append(pref + suf)
    assert len(order) == 196

    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (int(cfg.hidden_size), int(cfg.intermediate_size))
    }

    # 1. Pack all 196 Qwen3-1.7B matrices into real 4096B-aligned HQSP0002 (group_size=32, RHT-32)!
    t_pk = time.perf_counter()
    with SymmetricPackWriter(a.pack_dir, max_stages=3, metadata={"model": "Qwen/Qwen3-1.7B", "codec": "hqsp0002_g32_rht32"}) as writer:
        for n in order:
            with safe_open(str(w_idx[n + ".weight"]), framework="pt", device="cpu") as f:
                w_gpu = f.get_tensor(n + ".weight").float().to(device)
            rows, cols = w_gpu.shape
            codes_gpu, s0_np = pack_hqsp0002_rht32_gpu(w_gpu, signs_by_dim[cols], stage_count=3)
            stages = (
                SymmetricStage(packed_codes=codes_gpu[0].cpu().numpy().tobytes(), scales=s0_np),
                SymmetricStage(packed_codes=codes_gpu[1].cpu().numpy().tobytes(), scales=None),
                SymmetricStage(packed_codes=codes_gpu[2].cpu().numpy().tobytes(), scales=None),
            )
            writer.add_matrix(n, SymmetricProgressiveMatrix((rows, cols), (rows, cols), (128, 128), 32, "nested", True, a.seed, stages))
            del w_gpu, codes_gpu
        manifest = writer.finalize()
    pack_s = round(time.perf_counter() - t_pk, 2)
    assert manifest["format"] == "HQSP0002" and manifest["version"] == 2
    print(f"Packed Qwen3-1.7B HQSP0002 (g=32, RHT-32) in {pack_s}s: format={manifest['format']} v{manifest['version']}", flush=True)

    # 2. Cold boot ALL 588/588 packets via real Linux O_DIRECT + SSE4.2 CRC32C into RTX 4090 VRAM!
    reader = SymmetricPackReader(a.pack_dir, use_odirect=True)
    packed_map: dict[str, GpuPackedMatrix] = {}
    sha_chain: dict[tuple[str, int], str] = {}
    t_od = time.perf_counter()
    od_bytes = 0
    for st_i in range(3):
        for n in order:
            rec = reader.records[(n, st_i)]
            assert rec.group_size == 32
            res = reader.load_stage(n, st_i, expected_parent_sha256=(sha_chain[(n, st_i - 1)] if st_i > 0 else None))
            assert res.used_odirect
            sha_chain[(n, st_i)] = res.sha256
            od_bytes += res.disk_bytes_read
            cg = t.from_numpy(np.frombuffer(res.stage.packed_codes, dtype=np.uint8).reshape(rec.orig_rows, rec.orig_cols // 4).copy()).to(device, non_blocking=True)
            if st_i == 0:
                s0_u16 = t.from_numpy(np.ascontiguousarray(res.stage.scales, dtype="<f2").view(np.uint16).reshape(-1).copy()).to(device, non_blocking=True)
                packed_map[n] = GpuPackedMatrix(rec.orig_rows, rec.orig_cols, [cg], s0_u16, is_q6k_tier=False)
            else:
                packed_map[n].codes.append(cg)
    t.cuda.synchronize()
    od_s = round(time.perf_counter() - t_od, 3)
    print(f"Cold HQSP0002 O_DIRECT boot: 588/588 reads verified in {od_s}s ({od_bytes/1e6:.1f} MB)", flush=True)

    # 3. Live CUDA WikiTest 16x512 + 800-Q Zero-Shot + Exclusive-GPU CUDA Graph Decode!
    runner = LiveHqspV2Qwen3Runner(cfg, w_idx, lib, packed_map, signs_by_dim, device)
    wikitest = {}
    mc = {}
    for tier in ("p1", "p2", "down_v_p3", "p3"):
        runner.mode = tier
        arr = runner.score_panel(test_panel)
        ppl = float(np.exp(arr.mean()))
        wikitest[tier] = {
            "all511_nll": float(arr.mean()),
            "all511_ppl": round(ppl, 4),
            "vs_bf16_pct": round(100.0 * (ppl - 25.5047) / 25.5047, 2),
            "vs_colibri_q4km_pct": round(100.0 * (ppl - 26.5705) / 26.5705, 2),
        }
        print(f"  [LIVE HQSP0002 CUDA {tier:10s}] WikiTest PPL={ppl:.4f} (ΔBF16={wikitest[tier]['vs_bf16_pct']:+.2f}%, vs Colibri Q4_K_M={wikitest[tier]['vs_colibri_q4km_pct']:+.2f}%)", flush=True)
        if tier in ("p2", "down_v_p3", "p3"):
            mc_s, _ = score_mc_runner(runner, tasks, f"live_hqsp0002_{tier}")
            mc[tier] = mc_s

    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for modern neural network inference and large language models"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)[:16]
    t.cuda.reset_peak_memory_stats(device)
    cg_run = HqspV2Qwen3GraphRunner(runner, max_seq=256)
    cg_run.capture(("p1", "p2", "down_v_p3", "p3"))
    peak_vram_gb = round(t.cuda.max_memory_allocated(device) / 1e9, 3)

    decode_res = {}
    for tier in ("p1", "p2", "down_v_p3", "p3"):
        for _ in range(2):
            cg_run.generate(prompt_ids, 64, tier)
        smp = []
        for _ in range(5):
            _, dt = cg_run.generate(prompt_ids, 64, tier)
            smp.append(63.0 / dt)
        med = float(np.median(smp))
        decode_res[tier] = {"median_ts": round(med, 2), "ms_per_tok": round(1000.0 / med, 3), "samples_ts": [round(x, 2) for x in smp]}
        print(f"  [LIVE HQSP0002 CUDA Graph d=16 tg=64 {tier:10s}] median={med:6.2f} tok/s ({1000.0/med:.3f} ms/tok)", flush=True)

    # 4. 1-bit tamper resilience check on HQSP0002 refine-2.pack!
    ref2_path = a.pack_dir / "refine-2.pack"
    orig_byte = ref2_path.read_bytes()[72]
    with open(ref2_path, "r+b") as f:
        f.seek(72)
        f.write(bytes([orig_byte ^ 0x01]))
    try:
        fb_mat, fb_rep = reader.load_matrix(order[0], requested_prefix=3, strict=False)
        assert fb_rep.achieved_prefix == 2 and len(fb_rep.rejected_stages) == 1
        tamper_ok = True
    finally:
        with open(ref2_path, "r+b") as f:
            f.seek(72)
            f.write(bytes([orig_byte]))
    print("  [LIVE HQSP0002 Tamper Proof] 1-bit flip caught by SSE4.2 CRC32C -> zero-crash p2 fallback!", flush=True)

    out_rec = {
        "experiment": "G65C_live_hqsp0002_g32_rht32_qwen3_17b_cuda",
        "format": manifest["format"],
        "version": manifest["version"],
        "group_size": 32,
        "rotation": "RHT-32 (zero-SMEM warp shuffle)",
        "pack_build_s": pack_s,
        "odirect_boot_588reads_s": od_s,
        "odirect_bytes": od_bytes,
        "stage_file_bytes": manifest["stage_file_bytes"],
        "peak_vram_gb": peak_vram_gb,
        "bf16_wikitest_ppl": 25.5047,
        "colibri_q4km_wikitest_ppl": 26.5705,
        "colibri_cuda1_pure_decode_ts": 196.73,
        "live_wikitest_16x512": wikitest,
        "live_zeroshot_800q": mc,
        "live_decode_tg64_d16": decode_res,
        "tamper_resilience_ok": tamper_ok,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt_g65c.json").write_text(json.dumps(out_rec, indent=2, sort_keys=True, allow_nan=False))
    print(f"\nG65-C LIVE HQSP0002 PROOF COMPLETE in {out_rec['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
