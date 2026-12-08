# G48–G50: User CLI, Pre-Rotated `sm_89` C ABI, and Live Full-32-Layer Mistral-7B RTX 4090 Generation

**Date:** 2026-12-08  
**Evidence ledger:** [evidence/mistral-live-cuda.sha256](evidence/mistral-live-cuda.sha256)

---

## 1. G48 — `HQSP0001` User CLI (`sym-pack`, `sym-inspect`, `sym-verify`)

Added three end-to-end user-facing commands to [cli.py](../src/harpq/cli.py) with full unit tests in [test_symmetric_cli.py](../tests/test_symmetric_cli.py) (`5/5` CLI tests pass):
- `harpq sym-pack --weights <file.npy> --output <dir> [--mode nested|clipped_nested|adaptive] [--stages 1..4]`
- `harpq sym-inspect <pack_dir>` (stage footprints, missing optional files, BF16 size comparison, index SHA-256)
- `harpq sym-verify <pack_dir> [--prefix 1..4] [--odirect] [--resilient]` (CRC32C, SHA-256, 4096B alignment, `parent_sha256` verification, and resilient base fallback).

---

## 2. G49 — Batch & Pre-Rotated `sm_89` CUDA C ABI (`libharpq_sym_gemv.so`)

Extended [symmetric_progressive_gemv.hpp](../native/include/harpq/symmetric_progressive_gemv.hpp) and [symmetric_progressive_gemv.cu](../native/src/symmetric_progressive_gemv.cu) with batch-capable `LaunchRht128InputBatch` and `LaunchSymmetricProgressiveGemvPreRotated`, plus a stable `extern "C"` shared library [symmetric_gemv_c_api.cu](../native/src/symmetric_gemv_c_api.cu) (`harpq_sym_gemv` in `native/cuda/CMakeLists.txt`).
- Sharing pre-rotated inputs across `q/k/v` (1 FWHT instead of 3) and `gate/up` (1 FWHT instead of 2) reduces RHT-128 launches to exactly **`4/7` (`4,096 / 7,168`, `-42.9%` fewer FWHT launches)**.
- Compiled on WSL2 with `nvcc 12.9.86 -arch=sm_89 --cudart static -shared -O3` (`libharpq_sym_gemv.so`, SHA `1709c4e5...`); `harpq_symmetric_progressive_cuda_test` passed `25/25` on RTX 4090.

---

## 3. G50 — Live Full-32-Layer Mistral-7B Execution on Real RTX 4090 (`6.98B` Linear Weights)

Executed [run_g50_mistral_live_cuda.py](../scripts/run_g50_mistral_live_cuda.py) live on RTX 4090 (`GPU-ed8618eb`, `sm_89`) with **all 224 transformer linear matrices** packed directly on GPU in `9.8 s` into one single resident 3-stage `sym_nest_rht` bank (**`6.394 GB` resident VRAM, `6.45 GB` peak VRAM** for `p1 + p2 + p3` simultaneously — zero FP32 weight materialization on GPU!).

- **Layer-0 `q_proj` GPU `sm_89` vs NumPy parity:** `p1: 5.72e-5`, `p2: 1.19e-3`, `p3: 7.06e-4`.

### 3.1 Complete 4-Stage Progressive Rate-Distortion Curve (Live RTX 4090, 32 WikiText-2 Docs, 2,016 Targets)

| Live Prefix (Single GPU Pack) | Active bpw | Active Weight Traffic | Live GPU All-63 PPL | vs `Q4_K_M` (`9.0286`) | vs `BF16` (`8.9241`) | Live GPU `pos>=1` PPL | GPU vs G42 CPU Mean `|ΔNLL|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p1` (base only) | `2.125` | `1.85 GB` | `952.4630` | degenerate (executes cleanly) | — | `929.3409` | — |
| `p2` (uniform 4-bit) | `4.125` | `3.60 GB` | `9.2976` | `+2.98%` (`8/32`) | `+4.19%` | `8.2414` | **`0.000207`** nat |
| **`q4tier`** (`p2` + 32× `p3`) | **`4.413`** | **`3.85 GB` (`-8.0%`)** | **`9.0386`** | **`+0.11%` (`18/32`, parity)** | **`+1.28%`** | **`8.1175`** | **`0.000362`** nat |
| **`p3`** (uniform 6-bit) | **`6.125`** | **`5.34 GB`** | **`8.9737`** | **`-0.61%` (`19/32`)** | **`+0.56%`** | **`8.0198`** (`-0.17%`) | — |

### 3.2 Live 32-Token Autoregressive Generation with KV Cache (Zero Weight Reload Across Modes)

Prompt: `"In computer architecture, memory bandwidth is often the primary bottleneck for"`

> [!WARNING]
> **Shared-GPU Diagnostic Scope (`exclusive_gpu_verified = false`):** Windows Ollama held `~15 GiB` on the host GPU; decode `tok/s` below are **eager-PyTorch shared-GPU diagnostics (no CUDA graphs, no fused attention), NOT an exclusive-GPU throughput claim against `llama.cpp`**.

| Live Mode | Active Weight Reads/Token | Shared-GPU Eager Decode | Generated 32-Token Continuation |
|---|---:|---:|---|
| `p1` (`2.125 bpw`) | `1.85 GB` | `62.7 tok/s` | `"you, the author of the world to you, that is, is, is..."` (finite, no crash; uniform 2-bit floor) |
| `p2` (`4.125 bpw`) | `3.60 GB` | `60.5 tok/s` | `"performance. The memory bandwidth is the amount of data that can be transferred from memory to the CPU in a given time. The more data that can be transferred"` |
| **`q4tier` (`4.413 bpw`)** | **`3.85 GB`** | **`57.6 tok/s`** | **`"performance. The memory bandwidth is the amount of data that can be transferred between the CPU and memory in a given time. The memory bandwidth is often measured"`** |
| **`p3` (`6.125 bpw`)** | **`5.34 GB`** | **`41.6 tok/s`** | **`"performance. The memory bandwidth is the amount of data that can be transferred between the CPU and memory in a given time. The memory bandwidth is often measured"`** (**32/32 tokens identical to `q4tier`!**) |
