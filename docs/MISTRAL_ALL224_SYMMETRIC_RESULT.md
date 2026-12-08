# G42–G43: Full ALL-224-Linear Mistral-7B Proof and Native C++17 / CUDA `sm_89` Symmetric RHT-128 GEMV

**Date:** 2026-12-08  
**Evidence ledger:** [evidence/mistral-all224-symmetric.sha256](evidence/mistral-all224-symmetric.sha256)

---

## 1. G42 — Full Mistral-7B ALL-224-Linear End-to-End Perplexity (`6.98B` Weights)

In G40 only the 64 MLP `gate_proj + up_proj` matrices varied. G42 quantizes **all 224 transformer linear matrices across all 32 layers** (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` = `6,979,321,856` weights = **96.4%** of Mistral-7B; only embeddings, 65 RMSNorms, and `lm_head` stay shared) through full bit-packing and unpacking from real BF16 weights on **32 untouched WikiText-2 validation articles** (`2,016` targets, `pos>=1`: `1,984` targets; `validation-00000-of-00001.parquet` SHA `204929b7...`, `panel_ids.npy` SHA `2ae2fa02...`, zero overlap with train/G30/G32/G33/G37/G40).

In `model.gguf` (`llama.cpp Q4_K_M`), 192 linear matrices use `Q4_K` (`4.500 bpw`) and 32 matrices (`v_proj` and `down_proj` across 16 layers) use `Q6_K` (`6.5625 bpw`), totaling `4,185,391,104 B` (`4.798 bpw`). Our single unified progressive codec (`sym_nest_rht`, data-free, **1 FP16 scale per 128-element group across all 4 stages**) uses `p2` (`4.125 bpw`) where `Q4_K_M` uses `Q4_K` and `p3` (`6.125 bpw`) where `Q4_K_M` uses `Q6_K` (`sym_nest_rht_q4tier`), making it **strictly smaller on every single one of the 224 matrices** (`3,850,371,072 B` = **`-335.0 MB` / `-8.00%` smaller than `Q4_K_M`**).

### 1.1 Independently Reconciled Results (`report_g42_mistral_all224.py`, `< 1e-12` exact match)

#### All-63 Targets per Document (`2,016` Targets)

| Arm (ALL 224 Linear Matrices) | bpw | Linear Bytes (MB) | Δ Bytes vs `Q4_K_M` | PPL | vs `full_bf16` | vs `full_q4km` (95% CI ΔNLL) | Doc Wins vs `Q4_K_M` |
|---|---:|---:|---:|---:|---:|---|---:|
| `full_bf16` | `16.000` | `13,958.6` | `+233.51%` | `8.9241` | `+0.00%` | `-1.16%` `[-0.0221, -0.0008]` | `20/32` |
| `full_q4km` (`llama.cpp Q4_K_M`) | `4.798` | `4,185.4` | `+0.00%` | `9.0286` | `+1.17%` | `+0.00%` (baseline) | — |
| **`sym_nest_rht_q4tier` (ours)** | **`4.413`** | **`3,850.4`** | **`-8.00%` (`-335.0 MB`)** | **`9.0386`** | **`+1.28%`** | **`+0.11%` `[-0.0167, +0.0189]`** | **`18/32`** |
| `sym_nest_rht_p2` (uniform `p2`) | `4.125` | `3,598.7` | `-14.02%` (`-586.7 MB`) | `9.2977` | `+4.19%` | `+2.98%` `[+0.0052, +0.0517]` | `8/32` |
| `sym_clip_rht_p2` (uniform `p2`) | `4.125` | `3,598.7` | `-14.02%` (`-586.7 MB`) | `9.4696` | `+6.11%` | `+4.88%` `[+0.0250, +0.0692]` | `8/32` |

#### Contextual Targets `pos>=1` (`1,984` Targets)

| Arm (ALL 224 Linear Matrices) | bpw | Linear Bytes (MB) | Δ Bytes vs `Q4_K_M` | PPL | vs `full_bf16` | vs `full_q4km` (95% CI ΔNLL) | Doc Wins vs `Q4_K_M` |
|---|---:|---:|---:|---:|---:|---|---:|
| `full_bf16` | `16.000` | `13,958.6` | `+233.51%` | `7.9032` | `+0.00%` | `-1.62%` `[-0.0250, -0.0071]` | `25/32` |
| `full_q4km` (`llama.cpp Q4_K_M`) | `4.798` | `4,185.4` | `+0.00%` | `8.0334` | `+1.65%` | `+0.00%` (baseline) | — |
| **`sym_nest_rht_q4tier` (ours)** | **`4.413`** | **`3,850.4`** | **`-8.00%` (`-335.0 MB`)** | **`8.1175`** | **`+2.71%`** | **`+1.05%` `[-0.0061, +0.0274]`** | **`16/32`** |
| `sym_nest_rht_p2` (uniform `p2`) | `4.125` | `3,598.7` | `-14.02%` (`-586.7 MB`) | `8.2415` | `+4.28%` | `+2.59%` `[+0.0043, +0.0457]` | `11/32` |
| `sym_clip_rht_p2` (uniform `p2`) | `4.125` | `3,598.7` | `-14.02%` (`-586.7 MB`) | `8.6105` | `+8.95%` | `+7.18%` `[+0.0472, +0.0912]` | `6/32` |

### 1.2 Key Takeaways from G42

1. **Statistical `Q4_K_M` parity across 100% of Mistral-7B transformer linear weights at `-8.00%` (`-335 MB`) smaller size:** `sym_nest_rht_q4tier` (`4.413 bpw`, data-free, single progressive `2+2+2+2` format) reaches `+0.11%` all-63 PPL (`18/32` doc wins, 95% CI `[-0.0167, +0.0189]`) and `+1.05%` `pos>=1` PPL (`16/32` wins, 95% CI `[-0.0061, +0.0274]`) vs `llama.cpp Q4_K_M` (`4.798 bpw`).
2. **Direct proof of progressive multi-precision payoff:** Adding just `251.7 MB` (`+0.288 bpw` average) of `p3` refinement packets on top of uniform `sym_nest_rht_p2` (`3,598.7 -> 3,850.4 MB`) slashes PPL from `9.2977 -> 9.0386` (`-2.79%`) using the **exact same single-scale nested tensor pack**.
3. **Why unclipped `sym_nest_rht` beats `sym_clip_rht` when Attention + `down_proj` are quantized:** Per-group clipping (`sym_clip_rht_p2`, `+4.88%` all-63 / `+7.18%` `pos>=1` vs `Q4_K_M`) damages extreme outlier weights in `down_proj` and `v_proj`; unclipped `sym_nest_rht` preserves full dynamic range AND enables clean progressive `p2 -> p3 -> p4` refinement.

---

## 2. G43 — Native C++17 & CUDA `sm_89` Implementation and Parity Audit

Implemented the native CPU reference and CUDA `sm_89` online RHT-128 + fused symmetric mid-riser `2+2+2+2` GEMV without materializing any FP32 weight matrix:

- **C++17 CPU reference (`HARPQ::native`):** [symmetric_progressive.hpp](../native/include/harpq/native/symmetric_progressive.hpp), [symmetric_progressive.cpp](../native/src/symmetric_progressive.cpp), [symmetric_progressive_test.cpp](../native/tests/symmetric_progressive_test.cpp).
- **CUDA `sm_89` fused kernel (`HARPQ::progressive_gemv`):** [symmetric_progressive_gemv.hpp](../native/include/harpq/symmetric_progressive_gemv.hpp), [symmetric_progressive_gemv.cu](../native/src/symmetric_progressive_gemv.cu), [symmetric_progressive_cuda_test.cu](../native/tests/symmetric_progressive_cuda_test.cu).
  - `Rht128InputKernel`: 7-stage shared-memory 128-point Walsh-Hadamard transform on the input vector once per layer/input.
  - `SymmetricProgressiveGemvKernel<0..4>`: 1 warp (`32` lanes) per output row, coalesced `float4` loads of `x_rot`, coalesced 32-byte loads of packed 2-bit codes, single FP16 scale load with in-register `0.25^k` scaling for nested stages `2..4` (zero extra global scale loads), and `__shfl_down_sync` warp reduction.
- **Verified parity across three toolchains and real RTX 4090 `sm_89` silicon:**
  - **Mac (Apple Silicon Clang, `-DHARPQ_ENABLE_CUDA=OFF`, `-Wall -Wextra -Wpedantic`):** `native.symmetric_progressive` **PASSED**, `native.symmetric_progressive_py_parity` **PASSED 20/20** Python↔C++ fixtures across `nested`, `clipped_nested`, `adaptive`, `rotated=False/True`, edge padding `130x150`, and `p1..p4`; `native.symmetric_progressive_cuda` explicitly skipped with return code 77.
  - **Linux/WSL2 (`g++ 13.3.0` + `nvcc 12.9.86 -arch=sm_89` inside `vllm/vllm-openai:v0.21.0-cu129-ubuntu2404`):**
    - Linux C++17 `harpq_symmetric_progressive_test` **PASSED** and `check_native_symmetric.py` **PASSED 20/20**.
    - Real RTX 4090 (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`, `sm_89`) `harpq_symmetric_progressive_cuda_test` **PASSED** (`25/25` cases across `p0..p4`, `rotated=False/True`, `nested`/`clipped_nested`, edge padding `130x150`, and `1024x4096` Mistral input width; max error `< 1e-3` FP32 vs C++ CPU reference).

> [!IMPORTANT]
> **Scope boundary:** G42 ran on deterministic FP32 CPU (`2,503 s`, 291 GGUF tensors audited) and G43's RTX 4090 run was strictly a `< 10 MiB`, `< 1 s` **correctness parity audit** on a shared GPU (Windows Ollama held `~15 GiB` VRAM). **No dedicated-GPU throughput or latency benchmark is reported here**; ABBA GPU timing against `llama.cpp Q4_K_M` waits for an idle exclusive RTX 4090 (`memory.used <= 768 MiB`, `util == 0%`).
