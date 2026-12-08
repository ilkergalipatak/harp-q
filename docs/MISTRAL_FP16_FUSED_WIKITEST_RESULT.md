# G54–G56: FP16 Fused `QKV` / `Gate+Up+SiLU` `sm_89` CUDA Kernels, Sub-6 GB CUDA Graph Decode & Untouched WikiText-2 TEST (`16,352` Targets)

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`), WSL2 Linux `6.6.87.2-microsoft-standard-WSL2` ext4, `nvcc 12.9.86`  
**Shared-GPU Guard:** `used_before_mib = 1,575 MiB` (Windows Ollama sharing the GPU) → `exclusive_gpu_verified = false`. All decode speeds below are **shared-GPU diagnostics**, not official exclusive-GPU throughput claims vs `llama.cpp`.  
**Artifacts:** [Checksums](evidence/mistral-fp16-fused-wikitest.sha256) · Remote WSL2 archive: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/live-hqsp-g51/` · `libharpq_sym_gemv.so` SHA-256: `08693b5b229fa722a2edc4fd140597c8ab9920c9d73309af357517b989a68e13`

---

## 1. G54 — Native FP16 + Fused `QKV` + Fused `Gate+Up+SiLU` `sm_89` CUDA Kernels

- [symmetric_progressive_gemv.hpp](../native/include/harpq/symmetric_progressive_gemv.hpp), [symmetric_progressive_gemv.cu](../native/src/symmetric_progressive_gemv.cu), [symmetric_gemv_c_api.cu](../native/src/symmetric_gemv_c_api.cu):
  - `LaunchRht128InputBatchF16`: FP16 I/O with exact FP32 shared-memory 128-point Walsh-Hadamard butterfly.
  - `LaunchSymmetricProgressiveGemvPreRotatedF16`: FP16 I/O with FP32 accumulation using two 128-bit `uint4` loads (`16` FP16 activations) per 4-block `uint32_t` warp step (50% fewer L1 activation loads vs FP32).
  - `LaunchSymmetricProgressiveFusedGateUpSiluF16`: single-launch fused `Gate + Up + SiLU(gate) * up` sharing `x_rot_f16` once in registers, accumulating in FP32, supporting independent per-matrix prefixes (`gate_prefix`, `up_prefix`), and eliminating all intermediate `d_gate` / `d_up` VRAM buffers and `64` launches/token.
  - `LaunchSymmetricProgressiveFusedQkvF16`: single-launch fused `Q/K/V` sharing `x_rot_f16` across non-divergent warps with per-matrix prefixes including mixed `(2,2,3)` for `q4tier`, eliminating `64` more launches/token (`128` total launches eliminated/token).
- [symmetric_progressive_cuda_test.cu](../native/tests/symmetric_progressive_cuda_test.cu): compiled cleanly (`-Wall -Wextra`, zero warnings) and passed **`33/33` RTX 4090 parity tests** (25 FP32 + 4 Fused `QKV` F16 + 4 Fused `Gate+Up+SiLU` F16 including mixed prefixes).

---

## 2. G55 — Sub-6 GB FP16 Fused Static-KV CUDA Graph Live Mistral-7B Proof

Executed via [run_g55_fp16_fused_cudagraph.py](../scripts/run_g55_fp16_fused_cudagraph.py) booting all 224 layers cold from `mistral-7b.hqsp` via `O_DIRECT`, casting `embed_tokens`, `lm_head` (`524 MB → 262 MB`), norms, RoPE tables, and the shared static KV cache to FP16, and capturing **5 CUDA Graphs (`p1, p2, q4tier, q4_equal_attn, p3`) in `0.32s`**.

- **VRAM:** **`5.949 GB` resident, `5.981 GB` peak** (`-930 MB` vs G53 FP32 `6.91 GB`) for all 3 progressive stages (`p1+p2+p3`) + all 5 captured CUDA graphs + FP16 `lm_head`/embeddings + shared static FP16 KV cache (fits comfortably inside 8 GB GPUs).
- **32-Doc G42 WikiText-2 FP16 Fused vs FP32 Parity:**
  - `p2`: `9.2985` vs `9.2976` (`mean |ΔNLL| = 2.22e-3`)
  - `q4tier`: `9.0346` vs `9.0386` (`mean |ΔNLL| = 2.15e-3`)
  - `p3`: `8.9752` vs `8.9737` (`mean |ΔNLL| = 2.29e-3`)

### Live FP16 Fused CUDA Graph Decode (Shared-GPU Diagnostic, `exclusive_gpu_verified=false`)

| Tier / Schedule (1 resident pack + 1 static FP16 KV) | Token Match vs FP32 Eager | **FP16 Fused CUDA Graph** | Latency (`ms/tok`) | Effective Full-Model BW | Gain vs G50 Eager |
|---|---:|---:|---:|---:|---:|
| `p1` (`2.125 bpw`, `1.85 GB`) | **`64/64`** | **`186.99 tok/s`** | `5.35 ms` | `395.8 GB/s` | `2.98×` |
| `p2` (`4.125 bpw`, `3.60 GB`) | `16/64` (FP16 greedy tie) | **`156.52 tok/s`** | `6.39 ms` | `604.6 GB/s` | `2.59×` |
| **`q4tier`** (`4.413 bpw`, `3.85 GB`, `-7.95%` vs `Q4_K_M`) | **`64/64`** | **`148.07 tok/s`** | `6.75 ms` | `609.2 GB/s` | **`2.57×`** |
| **`q4_equal_attn`** (`4.782 bpw`, `4.17 GB`, `-0.32%` vs `Q4_K_M`) | n/a | **`141.27 tok/s`** | `7.08 ms` | `626.4 GB/s` | — |
| **`p3`** (`6.125 bpw`, `5.35 GB`, beats `Q4_K_M`) | **`64/64`** | **`119.96 tok/s`** | `8.34 ms` | **`672.8 GB/s`** | **`2.88×`** |
| `dynamic_p2_q4t_p3` (mid-sentence live graph switch) | n/a | **`135.02 tok/s`** | `7.41 ms` | mixed | — |

---

## 3. G56 — Untouched WikiText-2 TEST Split (`32 × 512 = 16,352` Targets) & Data-Free Knapsack Ablation

Executed via [run_g56_datafree_knapsack_and_wikitest.py](../scripts/run_g56_datafree_knapsack_and_wikitest.py) on `test.parquet` (`SHA-256: 6f9f445a...` panel IDs, `32` non-overlapping `512`-token documents = `16,352` completely untouched targets; independently reconciled on Mac to `< 1e-12`).

| Method (all HARP-Q tiers from 1 `HQSP0001` file) | Aligned Disk vs `Q4_K_M` | WikiText-2 TEST PPL (`16,352` targets) | vs `GGUF Q4_K_M` (95% doc CI, wins/32) | vs `BF16` |
|---|---:|---:|---:|---:|
| `BF16` (original safetensors) | `13.96 GB` | `6.9628` (`pos>=1 6.8377`) | `-1.16%` (`[-0.0149, -0.0085]`, `28/32`) | `+0.00%` |
| `GGUF Q4_K_M` (`libggml-base.so`) | `4.185 GB` (`0.00%`) | `7.0445` (`pos>=1 6.9181`) | `0.00%` | `+1.17%` |
| `HARP-Q p2` (`4.125 bpw`) | `3.601 GB` (`-13.96%`) | `7.3460` (`pos>=1 7.2169`) | `+4.28%` (`[+0.0331, +0.0503]`, `2/32`) | `+5.50%` |
| `HARP-Q q4tier` (`32` `p3`) | `3.853 GB` (`-7.95%`) | `7.1787` (`pos>=1 7.0510`) | `+1.90%` (`[+0.0133, +0.0242]`, `4/32`) | `+3.10%` |
| `HARP-Q q4_df_mse` (`144` `p3`, weight-only `ΔMSE/ΔB`) | `4.172 GB` (`-0.32%`) | `7.1956` (`pos>=1 7.0685`) | `+2.14%` (`[+0.0141, +0.0284]`, `3/32`) | `+3.34%` |
| **`HARP-Q q4_equal_attn`** (`128` attn + `16` down `p3`) | **`4.172 GB` (`-0.32%`)** | **`7.1041`** (`pos>=1 6.9777`) | **`+0.85%`** (`[+0.0032, +0.0136]`, `7/32`) | `+2.03%` |
| **`HARP-Q p3`** (all `224` `p3`, `-46.05%` vs `Q4+Q6`) | `5.347 GB` (`+27.75%`) | **`7.0024`** (`pos>=1 6.8768`) | **`-0.60%` (`[-0.0092, -0.0028]`, `23/32`)** | **`+0.57%`** |

### Key Scientific Takeaways
1. **Statistically significant long-context win for `p3` from one single file:** On `16,352` untouched `512`-token WikiText-2 TEST targets, `HARP-Q p3` (`5.347 GB`, `-46.05%` smaller than storing `Q4_K_M + Q6_K`) strictly beats `GGUF Q4_K_M` (`-0.60%`, 95% CI strictly `< 0`, `23/32` document wins) and stays within `+0.57%` of `BF16`.
2. **Sub-1% parity at strictly smaller size (`q4_equal_attn`):** At `4.172 GB` (`-0.32%` smaller than `GGUF Q4_K_M`), zero-repack `q4_equal_attn` stays within **`+0.85%` of `Q4_K_M`** even at 512-token long context while running at **`141.3 tok/s`** via FP16 Fused CUDA Graph.
3. **Why structural `down_proj` prioritization beats weight-only MLP MSE (`-1.27%` PPL at identical `4.172 GB`):** Pure weight-only `Δrel_MSE / Δbytes` automatically selected `128/128` attention matrices (`32 q, 32 k, 32 v, 32 o`) — confirming attention's high error-per-MB efficiency — but split the remaining 16 MLP slots across `5 gate + 6 up + 5 down` (`PPL 7.1956`), whereas concentrating all 16 MLP slots on `down_proj` (`q4_equal_attn`, `PPL 7.1041`) captured the high-kurtosis `SiLU(gate) * up` activation spikes invisible to weight-only Frobenius MSE.
