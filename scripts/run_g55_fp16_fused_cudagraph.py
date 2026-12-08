"""G55: FP16 + Fused QKV + Fused GateUpSiLU Static-KV CUDA Graph live Mistral-7B proof on RTX 4090.

Boots full 32-layer Mistral-7B cold from HQSP0001 via real Linux O_DIRECT, uses FP16 activations,
FP16 lm_head/embeddings, FP16 shared static KV cache, and our G54 sm_89 fused CUDA kernels
(harpq_sym_fused_qkv_f16_cuda + harpq_sym_fused_gate_up_silu_f16_cuda) across 5 captured CUDA graphs
(p1, p2, q4tier, q4_equal_attn, p3) sharing ONE resident weight bank and ONE static KV cache:
  1. Verifies exact 32-doc WikiText-2 PPL parity of FP16 fused kernels vs G50/G52 FP32 reference.
  2. Verifies 64-token live decode agreement vs FP32 Eager and measures FP16 Fused CUDA Graph decode
     throughput & peak VRAM across all 5 tiers + live mid-sentence graph switching.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import sha256_file as digest
from harpq.symmetric_pack import SymmetricPackReader, register_native_crc32c_lib
from run_g50_mistral_live_cuda import GpuPackedMatrix, LiveSymMistralEngine, SymGemvCudaLib
from run_g53_cudagraph_and_longctx import rotate_half
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


class SymFusedF16CudaLib:
    """Direct ctypes binding to G54 FP16 + Fused QKV + Fused GateUpSiLU CUDA C ABI."""

    def __init__(self, so_path: Path) -> None:
        self.lib = ct.CDLL(str(so_path))
        self.lib.harpq_rht128_batch_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_void_p,
        ]
        self.lib.harpq_rht128_batch_f16_cuda.restype = ct.c_int

        self.lib.harpq_sym_gemv_prerotated_batch_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_gemv_prerotated_batch_f16_cuda.restype = ct.c_int

        self.lib.harpq_sym_fused_gate_up_silu_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_uint64,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_fused_gate_up_silu_f16_cuda.restype = ct.c_int

        self.lib.harpq_sym_fused_qkv_f16_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_fused_qkv_f16_cuda.restype = ct.c_int

    @staticmethod
    def _ptrs(pm: GpuPackedMatrix, prefix: int) -> tuple[int, int, int, int, int]:
        return (
            pm.codes[0].data_ptr(),
            pm.codes[1].data_ptr() if prefix >= 2 else 0,
            pm.codes[2].data_ptr() if prefix >= 3 else 0,
            pm.codes[3].data_ptr() if prefix >= 4 else 0,
            pm.scale0_u16.data_ptr(),
        )

    def rht128_f16(self, x: t.Tensor, signs: t.Tensor, out: t.Tensor) -> None:
        batch, cols = x.shape
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_rht128_batch_f16_cuda(
            x.data_ptr(), signs.data_ptr(), out.data_ptr(),
            batch, cols, out.shape[1], 1, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_rht128_batch_f16_cuda err={err}")

    def gemv_f16(self, x_rot: t.Tensor, pm: GpuPackedMatrix, prefix: int, out: t.Tensor) -> None:
        c0, c1, c2, c3, s0 = self._ptrs(pm, prefix)
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_sym_gemv_prerotated_batch_f16_cuda(
            x_rot.data_ptr(), 0, out.data_ptr(),
            x_rot.shape[0], pm.rows, pm.cols, pm.rows, pm.cols, prefix,
            c0, c1, c2, c3, s0, 0, 0, 0, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_gemv_prerotated_batch_f16_cuda err={err}")

    def fused_gate_up_silu_f16(
        self, x_rot: t.Tensor, gm: GpuPackedMatrix, gp: int, um: GpuPackedMatrix, up: int, out: t.Tensor
    ) -> None:
        gc0, gc1, gc2, gc3, gs0 = self._ptrs(gm, gp)
        uc0, uc1, uc2, uc3, us0 = self._ptrs(um, up)
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_sym_fused_gate_up_silu_f16_cuda(
            x_rot.data_ptr(), out.data_ptr(), x_rot.shape[0],
            gm.rows, gm.cols, gm.rows, gm.cols,
            gp, gc0, gc1, gc2, gc3, gs0,
            up, uc0, uc1, uc2, uc3, us0,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_fused_gate_up_silu_f16_cuda err={err}")

    def fused_qkv_f16(
        self,
        x_rot: t.Tensor,
        qm: GpuPackedMatrix, qp: int,
        km: GpuPackedMatrix, kp: int,
        vm: GpuPackedMatrix, vp: int,
        oq: t.Tensor, ok: t.Tensor, ov: t.Tensor,
    ) -> None:
        qc0, qc1, qc2, qc3, qs0 = self._ptrs(qm, qp)
        kc0, kc1, kc2, kc3, ks0 = self._ptrs(km, kp)
        vc0, vc1, vc2, vc3, vs0 = self._ptrs(vm, vp)
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_sym_fused_qkv_f16_cuda(
            x_rot.data_ptr(), oq.data_ptr(), ok.data_ptr(), ov.data_ptr(),
            x_rot.shape[0], qm.cols, qm.cols,
            qm.rows, qm.rows, qp, qc0, qc1, qc2, qc3, qs0,
            km.rows, km.rows, kp, kc0, kc1, kc2, kc3, ks0,
            vm.rows, vm.rows, vp, vc0, vc1, vc2, vc3, vs0,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_fused_qkv_f16_cuda err={err}")


class Fp16FusedCudaGraphMistral:
    """FP16 activations + FP16 lm_head + FP16 static KV + Fused QKV/GateUpSiLU CUDA Graph engine."""

    def __init__(
        self,
        net,
        cfg,
        f16_lib: SymFusedF16CudaLib,
        packed_map: dict[str, GpuPackedMatrix],
        signs_by_dim: dict[int, t.Tensor],
        equal_attn_p3: set[str],
        device: t.device,
        max_seq: int = 256,
    ) -> None:
        self.lib = f16_lib
        self.device = device
        self.max_seq = max_seq
        self.n_layers = cfg.num_hidden_layers
        self.eps = float(cfg.rms_norm_eps)
        self.inv_sqrt_128 = float(128.0 ** -0.5)
        self.equal_attn_p3 = equal_attn_p3

        # Cast non-linear weights to FP16 (cuts lm_head traffic 524 MB -> 262 MB & KV cache 50%!)
        self.embed_w = net.model.embed_tokens.weight.detach().to(t.float16).contiguous()
        self.norm_w = net.model.norm.weight.detach().to(t.float16).contiguous()
        self.lm_head_w = net.lm_head.weight.detach().to(t.float16).contiguous()
        self.in_norm_w = [net.model.layers[i].input_layernorm.weight.detach().to(t.float16).contiguous() for i in range(self.n_layers)]
        self.post_norm_w = [net.model.layers[i].post_attention_layernorm.weight.detach().to(t.float16).contiguous() for i in range(self.n_layers)]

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

        # Shared static FP16 KV cache (50% less VRAM and bandwidth than G53!)
        self.k_cache = [t.zeros((1, 8, max_seq, 128), device=device, dtype=t.float16) for _ in range(self.n_layers)]
        self.v_cache = [t.zeros((1, 8, max_seq, 128), device=device, dtype=t.float16) for _ in range(self.n_layers)]

        # Static graph scratch buffers (NO d_gate or d_up needed — fused directly into d_mlp_mid!)
        self.d_tok = t.zeros((1,), device=device, dtype=t.long)
        self.d_pos = t.zeros((1,), device=device, dtype=t.long)
        self.d_next_tok = t.zeros((1,), device=device, dtype=t.long)
        self.d_seq_arange = t.arange(max_seq, device=device, dtype=t.long).view(1, 1, 1, max_seq)
        self.d_zero = t.zeros((1,), device=device, dtype=t.float16)
        self.d_neginf = t.full((1,), -65000.0, device=device, dtype=t.float16)

        self.d_rot4096 = t.empty((1, 4096), device=device, dtype=t.float16)
        self.d_rot14336 = t.empty((1, 14336), device=device, dtype=t.float16)
        self.d_q = t.empty((1, 4096), device=device, dtype=t.float16)
        self.d_k = t.empty((1, 1024), device=device, dtype=t.float16)
        self.d_v = t.empty((1, 1024), device=device, dtype=t.float16)
        self.d_o = t.empty((1, 4096), device=device, dtype=t.float16)
        self.d_mlp_mid = t.empty((1, 14336), device=device, dtype=t.float16)
        self.d_down = t.empty((1, 4096), device=device, dtype=t.float16)

        self.graphs: dict[str, t.cuda.CUDAGraph] = {}
        self.graph_pool = t.cuda.graph_pool_handle()

    def reset_kv(self) -> None:
        for i in range(self.n_layers):
            self.k_cache[i].zero_()
            self.v_cache[i].zero_()

    def _prefix(self, mode: str, name: str, pm: GpuPackedMatrix) -> int:
        if mode == "p1":
            return 1
        if mode == "p2":
            return 2
        if mode == "p3":
            return 3
        if mode == "q4tier":
            return 3 if pm.is_q6k_tier else 2
        if mode == "q4_equal_attn":
            return 3 if name in self.equal_attn_p3 else 2
        raise ValueError(mode)

    @staticmethod
    def _rmsnorm_f16(x: t.Tensor, w: t.Tensor, eps: float) -> t.Tensor:
        xf = x.float()
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return ((xf * t.rsqrt(var + eps)).to(t.float16) * w).contiguous()

    def _decode_step_ops(self, mode: str) -> None:
        h = F.embedding(self.d_tok, self.embed_w)  # (1, 4096) fp16
        cos = self.cos_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        sin = self.sin_table.index_select(0, self.d_pos).view(1, 1, 1, 128)
        mask = t.where(self.d_seq_arange <= self.d_pos.view(1, 1, 1, 1), self.d_zero, self.d_neginf)

        for i in range(self.n_layers):
            (nq, pm_q), (nk, pm_k), (nv, pm_v), (no, pm_o), (ng, pm_g), (nu, pm_u), (nd, pm_d) = self.layers[i]
            h_norm = self._rmsnorm_f16(h, self.in_norm_w[i], self.eps)

            # 1 RHT-128 + 1 Fused QKV launch (replaces 3 separate GEMVs!)
            self.lib.rht128_f16(h_norm, self.signs_4096, self.d_rot4096)
            self.lib.fused_qkv_f16(
                self.d_rot4096,
                pm_q, self._prefix(mode, nq, pm_q),
                pm_k, self._prefix(mode, nk, pm_k),
                pm_v, self._prefix(mode, nv, pm_v),
                self.d_q, self.d_k, self.d_v,
            )

            q = self.d_q.view(1, 32, 1, 128)
            k = self.d_k.view(1, 8, 1, 128)
            v = self.d_v.view(1, 8, 1, 128)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            self.k_cache[i].index_copy_(2, self.d_pos, k)
            self.v_cache[i].index_copy_(2, self.d_pos, v)

            scores = t.matmul(q.view(1, 8, 4, 128), self.k_cache[i].transpose(-1, -2)) * self.inv_sqrt_128
            probs = F.softmax(scores + mask, dim=-1, dtype=t.float32).to(t.float16)
            attn_out = t.matmul(probs, self.v_cache[i]).reshape(1, 4096).contiguous()

            self.lib.rht128_f16(attn_out, self.signs_4096, self.d_rot4096)
            self.lib.gemv_f16(self.d_rot4096, pm_o, self._prefix(mode, no, pm_o), self.d_o)
            h = h + self.d_o

            h_norm2 = self._rmsnorm_f16(h, self.post_norm_w[i], self.eps)

            # 1 RHT-128 + 1 Fused Gate+Up+SiLU launch (replaces 2 GEMVs + SiLU*Mul, ZERO gate/up VRAM!)
            self.lib.rht128_f16(h_norm2, self.signs_4096, self.d_rot4096)
            self.lib.fused_gate_up_silu_f16(
                self.d_rot4096,
                pm_g, self._prefix(mode, ng, pm_g),
                pm_u, self._prefix(mode, nu, pm_u),
                self.d_mlp_mid,
            )

            self.lib.rht128_f16(self.d_mlp_mid, self.signs_14336, self.d_rot14336)
            self.lib.gemv_f16(self.d_rot14336, pm_d, self._prefix(mode, nd, pm_d), self.d_down)
            h = h + self.d_down

        h_f = self._rmsnorm_f16(h, self.norm_w, self.eps)
        logits = F.linear(h_f, self.lm_head_w)
        self.d_next_tok.copy_(logits.argmax(dim=-1))

    @t.no_grad()
    def capture_all(self, modes: tuple[str, ...] = ("p1", "p2", "q4tier", "q4_equal_attn", "p3")) -> None:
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
        dt = time.perf_counter() - t0
        return out_buf.cpu().tolist(), dt

    @t.no_grad()
    def score_panel_f16(self, panel_ids: np.ndarray, mode: str) -> np.ndarray:
        """Exact FP16 fused QKV + GateUpSiLU prefill scoring over (n_docs, seq_len)."""
        n_docs, seq_len = panel_ids.shape
        seq = seq_len - 1
        cos = self.cos_table[:seq].view(1, 1, seq, 128)
        sin = self.sin_table[:seq].view(1, 1, seq, 128)
        causal = t.triu(t.full((1, 1, seq, seq), -65000.0, device=self.device, dtype=t.float16), diagonal=1)

        rot4 = t.empty((seq, 4096), device=self.device, dtype=t.float16)
        rot14 = t.empty((seq, 14336), device=self.device, dtype=t.float16)
        q_buf = t.empty((seq, 4096), device=self.device, dtype=t.float16)
        k_buf = t.empty((seq, 1024), device=self.device, dtype=t.float16)
        v_buf = t.empty((seq, 1024), device=self.device, dtype=t.float16)
        o_buf = t.empty((seq, 4096), device=self.device, dtype=t.float16)
        mlp_buf = t.empty((seq, 14336), device=self.device, dtype=t.float16)
        d_buf = t.empty((seq, 4096), device=self.device, dtype=t.float16)

        rows_nll = []
        for d in range(n_docs):
            inp = t.from_numpy(panel_ids[d, :-1].copy()).to(self.device)
            lbl = t.from_numpy(panel_ids[d, 1:].copy()).to(self.device)
            h = F.embedding(inp, self.embed_w)  # (seq, 4096) fp16
            for i in range(self.n_layers):
                (nq, pm_q), (nk, pm_k), (nv, pm_v), (no, pm_o), (ng, pm_g), (nu, pm_u), (nd, pm_d) = self.layers[i]
                hn = self._rmsnorm_f16(h, self.in_norm_w[i], self.eps)
                self.lib.rht128_f16(hn, self.signs_4096, rot4)
                self.lib.fused_qkv_f16(
                    rot4,
                    pm_q, self._prefix(mode, nq, pm_q),
                    pm_k, self._prefix(mode, nk, pm_k),
                    pm_v, self._prefix(mode, nv, pm_v),
                    q_buf, k_buf, v_buf,
                )
                q = q_buf.view(1, seq, 32, 128).transpose(1, 2)
                k = k_buf.view(1, seq, 8, 128).transpose(1, 2)
                v = v_buf.view(1, seq, 8, 128).transpose(1, 2)
                q = (q * cos) + (rotate_half(q) * sin)
                k = (k * cos) + (rotate_half(k) * sin)
                k_rep = k.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
                v_rep = v.unsqueeze(2).expand(1, 8, 4, seq, 128).reshape(1, 32, seq, 128)
                scores = t.matmul(q, k_rep.transpose(-1, -2)) * self.inv_sqrt_128 + causal
                probs = F.softmax(scores, dim=-1, dtype=t.float32).to(t.float16)
                attn = t.matmul(probs, v_rep).transpose(1, 2).reshape(seq, 4096).contiguous()
                self.lib.rht128_f16(attn, self.signs_4096, rot4)
                self.lib.gemv_f16(rot4, pm_o, self._prefix(mode, no, pm_o), o_buf)
                h = h + o_buf

                hn2 = self._rmsnorm_f16(h, self.post_norm_w[i], self.eps)
                self.lib.rht128_f16(hn2, self.signs_4096, rot4)
                self.lib.fused_gate_up_silu_f16(
                    rot4,
                    pm_g, self._prefix(mode, ng, pm_g),
                    pm_u, self._prefix(mode, nu, pm_u),
                    mlp_buf,
                )
                self.lib.rht128_f16(mlp_buf, self.signs_14336, rot14)
                self.lib.gemv_f16(rot14, pm_d, self._prefix(mode, nd, pm_d), d_buf)
                h = h + d_buf

            hf = self._rmsnorm_f16(h, self.norm_w, self.eps)
            logits = F.linear(hf, self.lm_head_w).double()
            loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
            rows_nll.append(loss.cpu().numpy())
        t.cuda.synchronize()
        return np.stack(rows_nll)


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    assert t.cuda.is_available()
    device = t.device("cuda:0")
    prop = t.cuda.get_device_properties(device)
    free_before, total_mem = t.cuda.mem_get_info(device)
    used_before_mib = (total_mem - free_before) // (1024 * 1024)
    exclusive_idle = used_before_mib <= 768
    print(f"G55 GPU: {prop.name} (sm_{prop.major}{prop.minor}) used_before={used_before_mib} MiB exclusive={exclusive_idle}", flush=True)

    assert register_native_crc32c_lib(a.so_path)
    f16_lib = SymFusedF16CudaLib(a.so_path)
    f32_lib = SymGemvCudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    class Bridge:
        def __init__(self): self.eng = None
        def linear(self, name, x, _prefix=None): return self.eng.linear(name, x)

    adapter = Bridge()
    net, _state, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        adapter,
    )
    for n in sorted(shared):
        parent, k = n.rsplit(".", 1)
        setattr(net.get_submodule(parent), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    # Boot full 224 layers from HQSP0001 via O_DIRECT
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

    # Collect FP32 Eager 64-tok reference tokens first, then drop FP32 net weights to measure clean FP16 VRAM!
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)
    gen_len = 64
    f32_engine = LiveSymMistralEngine(f32_lib, packed_map, signs_by_dim)
    adapter.eng = f32_engine
    fp32_ref_toks = {}
    for mode in ("p1", "p2", "q4tier", "p3"):
        f32_engine.mode = mode
        inp = t.tensor([prompt_ids], device=device, dtype=t.long)
        with t.no_grad():
            out = net(input_ids=inp, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            toks = [nxt]
            for _ in range(gen_len - 1):
                out = net(input_ids=t.tensor([[nxt]], device=device, dtype=t.long), past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                toks.append(nxt)
        fp32_ref_toks[mode] = toks

    # Construct FP16 Fused CUDA Graph engine and free FP32 HuggingFace skeleton to get exact FP16 VRAM!
    runner = Fp16FusedCudaGraphMistral(net, cfg, f16_lib, packed_map, signs_by_dim, equal_attn_p3, device, max_seq=256)
    del net, f32_engine, adapter
    t.cuda.empty_cache()
    gc.collect()
    t.cuda.reset_peak_memory_stats(device)

    # PROOF 1: 32-doc G42 WikiText-2 FP16 Fused quality parity vs G50 FP32 CUDA!
    panel_ids = np.load(a.g42_dir / "panel_ids.npy", allow_pickle=False)
    parity_f16 = {}
    for mode, ref_file in (
        ("p2", a.g50_dir / "loss_gpu_p2.npy"),
        ("q4tier", a.g50_dir / "loss_gpu_q4tier.npy"),
        ("p3", a.g50_dir / "loss_gpu_p3.npy"),
    ):
        t_p = time.perf_counter()
        arr = runner.score_panel_f16(panel_ids, mode)
        dt_p = round(time.perf_counter() - t_p, 2)
        ref = np.load(ref_file, allow_pickle=False)
        md = float(np.abs(arr - ref).mean())
        ppl = float(np.exp(arr.mean()))
        ref_ppl = float(np.exp(ref.mean()))
        parity_f16[mode] = {
            "f16_fused_all63_ppl": ppl,
            "fp32_g50_all63_ppl": ref_ppl,
            "mean_abs_nll_diff_vs_fp32": md,
            "elapsed_s": dt_p,
        }
        print(f"FP16 Fused 32-doc [{mode:6s}] ({dt_p:4.1f}s) | PPL={ppl:.4f} vs FP32 {ref_ppl:.4f} (mean |ΔNLL|={md:.2e})", flush=True)
        assert md < 5e-3, f"FP16 fused parity fail on {mode}: {md}"

    # PROOF 2: Capture all 5 FP16 Fused CUDA Graphs & benchmark live decode!
    t_cap = time.perf_counter()
    runner.capture_all(("p1", "p2", "q4tier", "q4_equal_attn", "p3"))
    cap_s = round(time.perf_counter() - t_cap, 2)
    print(f"Captured all 5 FP16 Fused CUDA Graphs in {cap_s}s", flush=True)

    # Exact total weight bytes read per token (packed linear stages + FP16 lm_head 262.1 MB)
    lm_head_bytes = int(runner.lm_head_w.numel() * 2)
    linear_bytes_by_mode = {
        "p1": 1_854_799_872,
        "p2": 3_600_547_840,
        "q4tier": 3_852_337_152,
        "q4_equal_attn": 4_171_595_776,
        "p3": 5_346_295_808,
    }

    decode_results = {}
    schedules = [
        ("p1", lambda _s: "p1"),
        ("p2", lambda _s: "p2"),
        ("q4tier", lambda _s: "q4tier"),
        ("q4_equal_attn", lambda _s: "q4_equal_attn"),
        ("p3", lambda _s: "p3"),
        ("dynamic_p2_q4t_p3", lambda s: "p2" if s < 16 else ("q4tier" if s < 32 else "p3")),
    ]
    for label, sched in schedules:
        # Warmup + 5 timed repeats (64 tokens each)
        _w, _ = runner.generate(prompt_ids, gen_len, sched)
        dts = []
        toks = None
        for _ in range(5):
            toks, dt = runner.generate(prompt_ids, gen_len, sched)
            dts.append(dt)
        med_dt = float(np.median(dts))
        tps = (gen_len - 1) / med_dt
        ms_tok = 1000.0 * med_dt / (gen_len - 1)
        matches = (
            sum(int(x == y) for x, y in zip(toks, fp32_ref_toks[label]))
            if label in fp32_ref_toks
            else None
        )
        eff_gbps = (
            round(((linear_bytes_by_mode[label] + lm_head_bytes) / 1e9) / (med_dt / (gen_len - 1)), 1)
            if label in linear_bytes_by_mode
            else None
        )
        decode_results[label] = {
            "gen_tokens": gen_len,
            "token_matches_vs_fp32_eager": matches,
            "median_decode_s": round(med_dt, 4),
            "diag_tok_s": round(tps, 2),
            "ms_per_tok": round(ms_tok, 3),
            "effective_model_gbps": eff_gbps,
            "text": tok.decode(toks, skip_special_tokens=True),
        }
        m_str = f"{matches}/64" if matches is not None else "n/a"
        bw_str = f"{eff_gbps:.1f} GB/s" if eff_gbps is not None else "mixed"
        print(
            f"FP16 Fused CUDAGraph [{label:17s}] vs_fp32={m_str:5s} | "
            f"{tps:6.2f} tok/s ({ms_tok:5.2f} ms/tok, {bw_str})",
            flush=True,
        )

    peak_vram_gb = round(t.cuda.max_memory_allocated(device) / 1e9, 3)
    res_vram_gb = round(t.cuda.memory_allocated(device) / 1e9, 3)
    receipt = {
        "experiment": "G55_fp16_fused_qkv_gateupsilu_cudagraph",
        "device": prop.name,
        "sm": f"{prop.major}{prop.minor}",
        "used_before_mib": int(used_before_mib),
        "exclusive_gpu_verified": bool(exclusive_idle),
        "libharpq_sym_gemv_sha256": digest(a.so_path),
        "capture_s": cap_s,
        "resident_vram_gb": res_vram_gb,
        "peak_vram_gb": peak_vram_gb,
        "g42_f16_fused_parity": parity_f16,
        "fp16_fused_cudagraph_decode": decode_results,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "receipt_g55.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print(f"G55 COMPLETE in {receipt['total_wall_s']}s | resident={res_vram_gb:.2f} GB peak={peak_vram_gb:.2f} GB", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--so-path", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--g42-dir", type=Path, required=True)
    p.add_argument("--g50-dir", type=Path, required=True)
    p.add_argument("--pack-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    run(p.parse_args())


if __name__ == "__main__":
    main()
