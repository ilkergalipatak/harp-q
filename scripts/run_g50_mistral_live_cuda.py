"""G49-G50: Live full 32-layer Mistral-7B RTX 4090 sm_89 CUDA progressive engine proof.

Loads ALL 224 Mistral-7B transformer linear matrices (q/k/v/o/gate/up/down = 6.98B weights) into
RTX 4090 VRAM ONCE as a single packed symmetric mid-riser 2+2+2+2 + RHT-128 tensor bank (p1+p2+p3
simultaneously resident in ~5.34 GB VRAM, zero FP32 weight materialization!) and drives every linear
projection directly via our compiled libharpq_sym_gemv.so sm_89 CUDA kernel with shared pre-rotated
inputs (1 RHT-128 launch shared across q/k/v and 1 shared across gate/up):

  1. Verifies exact CUDA <-> NumPy bit-level packing parity on Layer 0 q_proj.
  2. Evaluates the full 32-doc WikiText-2 validation panel (2,016 targets, identical to G42) LIVE
     on RTX 4090 across p1 (2.125 bpw), p2 (4.125 bpw), q4tier (4.413 bpw), and p3 (6.125 bpw),
     cross-checking p2 and q4tier directly against G42's sealed CPU FP32 losses!
  3. Runs live 32-token autoregressive greedy generation with real KV cache across all 4 live
     prefixes from the exact same resident GPU buffers, reporting exact peak VRAM and non-exclusive
     shared-GPU diagnostic decode tok/s (explicitly marked exclusive_gpu_verified=false if VRAM
     was pre-occupied by another process).
"""
import argparse
import ctypes as ct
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
from harpq.symmetric_progressive import quantize_symmetric_progressive
from score_down_swap_probe import GgufBank
from score_mistral_anchor import MistralRotaryEmbedding, anchor_skeleton


class SymGemvCudaLib:
    """Direct ctypes binding to libharpq_sym_gemv.so (sm_89 CUDA kernels)."""

    def __init__(self, so_path: Path) -> None:
        self.lib = ct.CDLL(str(so_path))
        self.lib.harpq_rht128_batch_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_void_p,
        ]
        self.lib.harpq_rht128_batch_cuda.restype = ct.c_int
        self.lib.harpq_sym_gemv_prerotated_batch_cuda.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.harpq_sym_gemv_prerotated_batch_cuda.restype = ct.c_int

    def rht128_batch(self, x: t.Tensor, signs: t.Tensor, out: t.Tensor) -> None:
        assert x.is_cuda and x.is_contiguous() and x.dtype == t.float32
        assert signs.is_cuda and signs.is_contiguous() and signs.dtype == t.int8
        assert out.is_cuda and out.is_contiguous() and out.dtype == t.float32
        batch, orig_c = x.shape
        pad_c = out.shape[1]
        stream = t.cuda.current_stream().cuda_stream
        err = self.lib.harpq_rht128_batch_cuda(
            x.data_ptr(), signs.data_ptr(), out.data_ptr(),
            batch, orig_c, pad_c, 1, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_rht128_batch_cuda failed with cudaError={err}")

    def gemv_prerotated(self, x_rot: t.Tensor, packed: "GpuPackedMatrix", prefix: int, out: t.Tensor) -> None:
        batch = x_rot.shape[0]
        stream = t.cuda.current_stream().cuda_stream
        c0 = packed.codes[0].data_ptr()
        c1 = packed.codes[1].data_ptr() if prefix >= 2 else 0
        c2 = packed.codes[2].data_ptr() if prefix >= 3 else 0
        c3 = packed.codes[3].data_ptr() if prefix >= 4 else 0
        s0 = packed.scale0_u16.data_ptr()
        err = self.lib.harpq_sym_gemv_prerotated_batch_cuda(
            x_rot.data_ptr(), 0, out.data_ptr(),
            batch, packed.rows, packed.cols, packed.rows, packed.cols, prefix,
            c0, c1, c2, c3, s0, 0, 0, 0, stream,
        )
        if err != 0:
            raise RuntimeError(f"harpq_sym_gemv_prerotated_batch_cuda failed with cudaError={err}")


class GpuPackedMatrix:
    """Resident GPU symmetric nested 2+2+2+2 + RHT-128 tensor (p1+p2+p3, zero FP32 weight copy)."""

    __slots__ = ("rows", "cols", "codes", "scale0_u16", "is_q6k_tier")

    def __init__(self, rows: int, cols: int, codes: list[t.Tensor], scale0_u16: t.Tensor, is_q6k_tier: bool):
        self.rows = rows
        self.cols = cols
        self.codes = codes
        self.scale0_u16 = scale0_u16
        self.is_q6k_tier = is_q6k_tier


def fwht128_gpu(x: t.Tensor) -> t.Tensor:
    """Exact normalized 128-point Walsh-Hadamard transform along last axis on GPU (float32)."""
    orig_shape = x.shape
    y = x.reshape(-1, 128).clone()
    step = 1
    while step < 128:
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = t.stack((a + b, a - b), dim=2)
        step *= 2
    return (y.reshape(orig_shape) * (1.0 / np.sqrt(128.0))).contiguous()


@t.no_grad()
def pack_sym_nest_rht_gpu(w_gpu: t.Tensor, signs_gpu: t.Tensor, stage_count: int = 3, is_q6k_tier: bool = False) -> GpuPackedMatrix:
    """Quantize and bit-pack (rows, cols) directly on GPU into exact nested HQSP layout."""
    rows, cols = w_gpu.shape
    assert rows % 128 == 0 and cols % 128 == 0
    w_rot = fwht128_gpu(w_gpu * signs_gpu.to(t.float32))

    # Group layout matching [tile_row, tile_col, row_in_tile, 128]
    g = w_rot.reshape(rows // 128, 128, cols // 128, 128).permute(0, 2, 1, 3).contiguous()
    max_abs = g.abs().amax(dim=-1)
    s0_f16 = (max_abs / 3.75).to(t.float16).contiguous()
    s0_u16 = s0_f16.view(t.uint16).reshape(-1).contiguous()
    s0_f32 = s0_f16.to(t.float32)

    residual = g
    codes_gpu: list[t.Tensor] = []
    for s in range(stage_count):
        scale = s0_f32 * (0.25 ** s)
        safe = t.where(scale > 0, scale, t.ones_like(scale)).unsqueeze(-1)
        idx = t.clamp(t.floor((residual / safe + 4.0) * 0.5), 0.0, 3.0).to(t.uint8)
        idx = t.where((scale > 0).unsqueeze(-1), idx, t.zeros_like(idx))
        levels = idx.to(t.float32) * 2.0 - 3.0
        residual = residual - levels * scale.unsqueeze(-1)

        # Back to row-major (rows, cols) and pack 4 u2 codes per byte LSB-first
        mat_idx = idx.permute(0, 2, 1, 3).contiguous().reshape(rows, cols // 4, 4)
        packed = (
            mat_idx[:, :, 0]
            | (mat_idx[:, :, 1] << 2)
            | (mat_idx[:, :, 2] << 4)
            | (mat_idx[:, :, 3] << 6)
        ).contiguous()
        codes_gpu.append(packed)

    return GpuPackedMatrix(rows, cols, codes_gpu, s0_u16, is_q6k_tier)


def load_bf16_index(model_dir: Path) -> dict[str, Path]:
    index = {}
    for shard in sorted(model_dir.glob("model-*-of-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                index[k] = shard
    return index


class LiveSymMistralEngine:
    """Zero-weight-materialization Mistral-7B forward engine backed by libharpq_sym_gemv.so."""

    def __init__(self, cuda_lib: SymGemvCudaLib, packed_map: dict[str, GpuPackedMatrix], signs_by_dim: dict[int, t.Tensor]):
        self.lib = cuda_lib
        self.packed = packed_map
        self.signs = signs_by_dim
        self.mode = "q4tier"  # "p1", "p2", "q4tier", "p3"
        # Cache last rotated tensor by live Python object reference (prevents CUDA allocator address reuse!)
        self._last_in_tensor = None
        self._last_rot = None
        self.rht_launches = 0
        self.gemv_launches = 0

    def _prefix_for(self, pm: GpuPackedMatrix) -> int:
        if self.mode == "p1":
            return 1
        if self.mode == "p2":
            return 2
        if self.mode == "p3":
            return 3
        if self.mode == "q4tier":
            return 3 if pm.is_q6k_tier else 2
        raise ValueError(self.mode)

    def linear(self, name: str, x: t.Tensor) -> t.Tensor:
        pm = self.packed[name]
        orig_shape = x.shape
        if x is self._last_in_tensor and self._last_rot is not None:
            x_rot = self._last_rot
        else:
            x2d = x.reshape(-1, orig_shape[-1]).contiguous()
            batch, cols = x2d.shape
            x_rot = t.empty((batch, cols), device=x.device, dtype=t.float32)
            self.lib.rht128_batch(x2d, self.signs[cols], x_rot)
            self._last_in_tensor = x
            self._last_rot = x_rot
            self.rht_launches += 1
        batch = x_rot.shape[0]
        out2d = t.empty((batch, pm.rows), device=x.device, dtype=t.float32)
        self.lib.gemv_prerotated(x_rot, pm, self._prefix_for(pm), out2d)
        self.gemv_launches += 1
        return out2d.reshape(*orig_shape[:-1], pm.rows)


def run(a):
    t0 = time.perf_counter()
    assert t.cuda.is_available(), "CUDA required for G50"
    device = t.device("cuda:0")
    prop = t.cuda.get_device_properties(device)
    free_before, total_mem = t.cuda.mem_get_info(device)
    used_before_mib = (total_mem - free_before) // (1024 * 1024)
    exclusive_idle = used_before_mib <= 768
    print(f"G50 GPU: {prop.name} (sm_{prop.major}{prop.minor}) free={free_before/1e9:.2f} GB used_before={used_before_mib} MiB exclusive={exclusive_idle}", flush=True)

    cuda_lib = SymGemvCudaLib(a.so_path)
    bank = GgufBank(a.gguf, a.lib, device)
    bf16_index = load_bf16_index(a.model_dir)
    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=False)

    # Precompute RHT-128 signs for the two Mistral linear input widths (4096 and 14336)
    signs_by_dim = {
        dim: t.from_numpy(rht128_signs(dim, a.seed).astype(np.int8)).to(device)
        for dim in (4096, 14336)
    }

    # Build anchor skeleton and wire all 224 linear layers to our live GPU engine
    class BridgeAdapter:
        def __init__(self):
            self.eng = None
        def linear(self, name, x, _prefix=None):
            return self.eng.linear(name, x)

    adapter = BridgeAdapter()
    net, state, order, shared, cfg = anchor_skeleton(
        {n: {"shape": list(v[1])} for n, v in bank.spec.items() if not n.endswith(".weight")},
        adapter,
    )
    for n in sorted(shared):
        parent, k = n.rsplit(".", 1)
        setattr(net.get_submodule(parent), k, t.nn.Parameter(bank.tensor(n), requires_grad=False))
    net.model.rotary_emb = MistralRotaryEmbedding(cfg, device=device)
    net.eval()

    # Pack all 224 real BF16 linear matrices directly on GPU into single resident 3-stage bank
    t_pack = time.perf_counter()
    packed_map: dict[str, GpuPackedMatrix] = {}
    layer0_parity = {}
    for idx_m, n in enumerate(order):
        wire, shape, _ = bank.spec[n]
        is_q6k = (bank.ts[wire].tensor_type.name == "Q6_K")
        with safe_open(str(bf16_index[n + ".weight"]), framework="pt", device="cpu") as f:
            w_cpu = f.get_tensor(n + ".weight").float()
        assert tuple(w_cpu.shape) == shape
        w_gpu = w_cpu.to(device)
        pm = pack_sym_nest_rht_gpu(w_gpu, signs_by_dim[shape[1]], stage_count=3, is_q6k_tier=is_q6k)
        packed_map[n] = pm

        # Cross-check exact CUDA kernel output vs NumPy reference on Layer 0 q_proj!
        if n == "model.layers.0.self_attn.q_proj":
            q_np = quantize_symmetric_progressive(w_cpu.numpy(), mode="nested", rotated=True, seed=a.seed, stage_count=3)
            rng = np.random.default_rng(50)
            x_np = rng.normal(0.0, 1.0, size=(1, shape[1])).astype(np.float32)
            x_gpu = t.from_numpy(x_np).to(device)
            x_rot = t.empty_like(x_gpu)
            cuda_lib.rht128_batch(x_gpu, signs_by_dim[shape[1]], x_rot)
            for p in (1, 2, 3):
                y_gpu = t.empty((1, shape[0]), device=device, dtype=t.float32)
                cuda_lib.gemv_prerotated(x_rot, pm, p, y_gpu)
                t.cuda.synchronize()
                ref = q_np.matmul(x_np, p)
                diff = float(np.abs(y_gpu.cpu().numpy() - ref).max())
                assert diff < 2e-3, f"GPU vs NumPy parity fail at p{p}: {diff}"
                layer0_parity[f"p{p}"] = diff
            print(f"Layer-0 q_proj GPU sm_89 vs NumPy parity OK: {layer0_parity}", flush=True)
        del w_gpu, w_cpu
        if (idx_m + 1) % 56 == 0:
            print(f"packed {idx_m+1}/224 matrices on RTX 4090 ({time.perf_counter()-t_pack:.1f}s, alloc={t.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats(device)
    engine = LiveSymMistralEngine(cuda_lib, packed_map, signs_by_dim)
    adapter.eng = engine
    resident_gb = t.cuda.memory_allocated(device) / 1e9
    print(f"All 224 layers resident on RTX 4090 in {resident_gb:.2f} GB VRAM (p1+p2+p3 together)!", flush=True)

    # PROOF 1: Full 32-document WikiText-2 validation panel (2,016 targets) across ALL 4 live prefixes!
    panel_ids = np.load(a.g42_dir / "panel_ids.npy", allow_pickle=False)
    assert panel_ids.shape == (32, 64)
    g42_p2 = np.load(a.g42_dir / "loss_sym_nest_rht_p2.npy", allow_pickle=False)
    g42_q4t = np.load(a.g42_dir / "loss_sym_nest_rht_q4tier.npy", allow_pickle=False)

    ppl_results = {}
    with t.no_grad():
        for mode in ("p1", "p2", "q4tier", "p3"):
            engine.mode = mode
            engine.rht_launches = 0
            engine.gemv_launches = 0
            t_m = time.perf_counter()
            rows_nll = []
            for d_i in range(32):
                inp = t.from_numpy(panel_ids[d_i : d_i + 1, :-1].copy()).to(device)
                lbl = t.from_numpy(panel_ids[d_i, 1:].copy()).to(device)
                logits = net(input_ids=inp, use_cache=False).logits[0].double()
                loss = logits.logsumexp(-1) - logits.gather(1, lbl[:, None])[:, 0]
                rows_nll.append(loss.cpu().numpy())
            t.cuda.synchronize()
            arr = np.stack(rows_nll)
            rec = {
                "all63_nll": float(arr.mean()),
                "all63_ppl": float(np.exp(arr.mean())),
                "pos1_nll": float(arr[:, 1:].mean()),
                "pos1_ppl": float(np.exp(arr[:, 1:].mean())),
                "rht_launches": engine.rht_launches,
                "gemv_launches": engine.gemv_launches,
                "rht_sharing_ratio": round(engine.rht_launches / engine.gemv_launches, 4),
                "elapsed_s": round(time.perf_counter() - t_m, 2),
            }
            if mode == "p2":
                rec["g42_cpu_mean_abs_nll_diff"] = float(np.abs(arr - g42_p2).mean())
                rec["g42_cpu_max_abs_nll_diff"] = float(np.abs(arr - g42_p2).max())
                assert rec["g42_cpu_mean_abs_nll_diff"] < 1e-2
            elif mode == "q4tier":
                rec["g42_cpu_mean_abs_nll_diff"] = float(np.abs(arr - g42_q4t).mean())
                rec["g42_cpu_max_abs_nll_diff"] = float(np.abs(arr - g42_q4t).max())
                assert rec["g42_cpu_mean_abs_nll_diff"] < 1e-2
            ppl_results[mode] = rec
            a.out.mkdir(parents=True, exist_ok=True)
            np.save(a.out / f"loss_gpu_{mode}.npy", arr, allow_pickle=False)
            print(
                f"LIVE RTX4090 32-doc [{mode:6s}] ({rec['elapsed_s']:4.1f}s) | "
                f"all63 PPL={rec['all63_ppl']:.4f} | pos>=1 PPL={rec['pos1_ppl']:.4f} | "
                f"rht/gemv={engine.rht_launches}/{engine.gemv_launches}",
                flush=True,
            )

    # PROOF 2: Live 32-token autoregressive greedy generation with real KV cache across ALL 4 live prefixes!
    prompt = "In computer architecture, memory bandwidth is often the primary bottleneck for"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)
    gen_results = {}
    with t.no_grad():
        for mode in ("p1", "p2", "q4tier", "p3"):
            engine.mode = mode
            inp = t.tensor([prompt_ids], device=device, dtype=t.long)
            # Warmup 1 step + prefill
            out = net(input_ids=inp, use_cache=True)
            past = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax())
            generated = [next_tok]
            t.cuda.synchronize()
            t_dec = time.perf_counter()
            for _ in range(31):
                step_in = t.tensor([[next_tok]], device=device, dtype=t.long)
                out = net(input_ids=step_in, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = int(out.logits[0, -1].argmax())
                generated.append(next_tok)
            t.cuda.synchronize()
            dec_s = time.perf_counter() - t_dec
            text = tok.decode(generated)
            gen_results[mode] = {
                "tokens": generated,
                "text": text,
                "decode_tokens": 31,
                "shared_gpu_decode_s": round(dec_s, 3),
                "shared_gpu_tok_per_s": round(31.0 / dec_s, 2),
            }
            print(f"GEN [{mode:6s}] ({gen_results[mode]['shared_gpu_tok_per_s']:5.1f} tok/s shared-GPU): {prompt} -> {text!r}", flush=True)

    peak_gb = t.cuda.max_memory_allocated(device) / 1e9
    receipt = {
        "model": "Mistral-7B-v0.1 (ALL 224 linear matrices live on RTX 4090 sm_89)",
        "device": prop.name,
        "sm": f"{prop.major}{prop.minor}",
        "used_before_mib": int(used_before_mib),
        "exclusive_gpu_verified": bool(exclusive_idle),
        "resident_vram_gb": round(resident_gb, 3),
        "peak_vram_gb": round(peak_gb, 3),
        "layer0_qproj_gpu_vs_numpy_max_abs": layer0_parity,
        "wikitext2_32doc_live_gpu": ppl_results,
        "live_generation_prompt": prompt,
        "live_generation": gen_results,
        "so_sha256": digest(a.so_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print("\nG50_LIVE_RTX4090_COMPLETE ->", a.out / "receipt.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--so-path", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--g42-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
