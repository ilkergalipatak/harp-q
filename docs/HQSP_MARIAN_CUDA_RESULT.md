# G44–G47: HQSP0001 `O_DIRECT` Pack, Marian Encoder-Decoder Proof, and CUDA `sm_89` GEMV Benchmark

**Date:** 2026-12-08  
**ADR:** `D-062` in [DECISIONS.md](DECISIONS.md)  
**Evidence ledger:** [evidence/hqsp-marian-cuda.sha256](evidence/hqsp-marian-cuda.sha256)

---

## 1. G44–G45 — `HQSP0001` Aligned Pack Container & Real WSL2 ext4 `O_DIRECT` Proof

Implemented opt-in 4096-byte-aligned pack serialization and verified reading in [symmetric_pack.py](../src/harpq/symmetric_pack.py) (`4/4` unit tests in [test_symmetric_pack.py](../tests/test_symmetric_pack.py)) without modifying v1/v2 formats:
- **Layout:** `manifest.json`, `index.bin` (SHA-256 bound), `base.pack` (mandatory stage 0, carries sole FP16 scale in `nested` mode), and optional `refine-1.pack`, `refine-2.pack`, `refine-3.pack` (zero scale bytes in `nested` mode). Every packet is 4096-byte aligned with a 64-byte CRC32C-protected header, Castagnoli payload CRC32C, payload SHA-256, and cryptographic `parent_sha256` dependency binding.
- **G45 Real Linux ext4 `O_DIRECT` audit on Mistral-7B Layer 0 (`7` real BF16 linear matrices `q/k/v/o/gate/up/down` = `218,103,808` parameters; receipt SHA `008f8223...`):**
  - **28/28 real Linux `O_DIRECT` + `mmap` page-aligned `os.preadv` reads** reconstructed bit-for-bit identical weights at `p1, p2, p3, p4`.
  - **Real `O_DIRECT` → C++17 native `SymmetricLinearFused` parity:** `max_abs = 7.45e-7 .. 1.22e-6` on `q_proj` (`4096x4096`) and `5.29e-7 .. 8.20e-7` on `gate_proj` (`14336x4096`) across `p1..p4`.
  - **Exact on-disk aligned bytes (INCLUDING 4096B padding, 64B headers, `index.bin` + `manifest.json` = `16,693 B`):**
    - `GGUF Q4_K_M` Layer 0: `138,903,552 B`
    - **`HQSP0001` `q4tier` aligned disk + metadata:** **`128,270,645 B` (`-7.655%` smaller on ext4 disk than `GGUF Q4_K_M`)**
    - `p1` base-only: `57,962,496 B` | `p2` uniform: `112,517,120 B` | `p4` full 8-bit: `221,626,368 B`.
  - **5/5 real disk fault-injection tests passed:** missing `refine-2.pack` → clean `O_DIRECT` fallback to `p2`; 1-bit tamper in `refine-1.pack` → strict mode raised `ChecksumMismatchError` and resilient mode cleanly fell back to verified `p1`; missing `refine-1.pack` → standalone base `p1` executed cleanly; 1-bit tamper in mandatory `base.pack` → always raised `ChecksumMismatchError`.

---

## 2. G46 — Third Architecture Proof: Classic Encoder-Decoder (`MarianMT / opus-mt-en-de`)

Completes the **three-architecture triad** (Dense Mistral-7B G42 + MoE Granite-3.1 G41 + Encoder-Decoder MarianMT G46). Quantized **all 96 encoder + decoder linear layers** (`44,040,192` weights; every shape `512x512`, `2048x512`, `512x2048` — exact multiples of `128x128`) on **128 real WMT24++ English→German translation segments** (`15` documents, `en-de_DE.jsonl` SHA `5f9e4038...`; Mac reconciliation `< 1e-12` exact match):

| Arm (`96` Encoder+Decoder Linear Layers) | bpw | Size (MB) | Target PPL | vs `FP32` | vs `RTN4` | Corpus `chrF2` | Δ `chrF2` vs `RTN4` | Δ `chrF2` vs `legacy` | Exact FP32 Translations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32_ref` | `32.000` | `176.16` | `5.4835` | `+0.00%` | `-8.27%` | `50.44` | `+0.76` | `+3.13` | `100.0%` |
| `legacy_p2` (asymmetric HARP-Q) | `4.250` | `23.40` | `7.3458` | `+33.96%` | `+22.88%` | `47.31` | `-2.37` | `+0.00` | `1.6%` |
| `rtn4_plain` | `4.125` | `22.71` | `5.9781` | `+9.02%` | `+0.00%` | `49.68` | `+0.00` | `+2.37` | `6.2%` |
| `rtn4_rht128` | `4.125` | `22.71` | `5.8574` | `+6.82%` | `-2.02%` | `48.50` | `-1.18` | `+1.18` | `3.9%` |
| **`sym_nest_rht_p2` (ours)** | **`4.125`** | **`22.71`** | **`5.8577`** | **`+6.83%`** | **`-2.01%`** | **`49.93`** | **`+0.25`** | **`+2.61`** | **`6.2%`** |
| **`sym_clip_rht_p2` (ours)** | **`4.125`** | **`22.71`** | **`5.7711`** | **`+5.24%`** | **`-3.46%`** | `49.39` | `-0.29` | `+2.07` | `3.9%` |
| **`sym_nest_rht_p3` (ours)** | **`6.125`** | **`33.72`** | **`5.5108`** | **`+0.50%`** | **`-7.82%`** | **`50.28`** | **`+0.60`** | **`+2.96`** | **`36.7%`** |

- At `4.125 bpw`, `sym_nest_rht_p2` achieved the **highest 4-bit WMT24++ `chrF2` (`49.93`, `+0.25` vs `RTN4`, `+2.61` vs `legacy_p2`)** and `-2.01%` PPL vs `RTN4`; `sym_clip_rht_p2` achieved the **lowest 4-bit PPL (`5.7711`, `-3.46%` vs `RTN4`, `-21.4%` vs `legacy_p2`)**.
- Progressive `p2 -> p3` (`sym_nest_rht_p3`, `6.125 bpw`) reached **`+0.50%` vs FP32 PPL**, **`50.28` chrF2 (`-0.16` from FP32)**, and **`36.7%` byte-exact FP32 translations**.

---

## 3. G47 — CUDA `sm_89` ABBA Benchmark Harness (`symmetric_gemv_benchmark.cu`)

Built [symmetric_gemv_benchmark.cu](../native/benchmarks/symmetric_gemv_benchmark.cu) (ABBA-interleaved CUDA event timing comparing `LaunchSymmetricProgressiveGemv` — including online `Rht128InputKernel` — against legacy `LaunchProgressiveGemv`, with automatic `exclusive_gpu_verified` VRAM guard `used_before_mib <= 768`), wired into `native/cuda/CMakeLists.txt` and `native/CMakeLists.txt`, and compiled on WSL2 with `nvcc 12.9.86 -arch=sm_89` (binary SHA `90695a36...`).

> [!WARNING]
> **Shared-GPU Diagnostic Scope Only (`exclusive_gpu_verified = false`):** Windows Ollama held `~15 GiB` VRAM on all 4 RTX 4090 GPUs during G47. The numbers below on real Mistral-7B `14,336 x 4,096` MLP shape (`GPU-ed8618eb...`, RTX 4090 `sm_89`, `5` warmup, `30` iterations, `3` ABBA repeats) are **shared-GPU architectural diagnostics confirming memory-bandwidth saturation, NOT an official exclusive-GPU throughput claim**:

| Prefix (`14,336 x 4,096`, `rotated=true`, `nested=true`) | Weight Bytes | `Symmetric+RHT128` Median (μs) | Effective BW (GB/s) | Legacy `LaunchProgressiveGemv` Median (μs) | Legacy BW (GB/s) | Diagnostic Speedup vs Legacy |
|---|---:|---:|---:|---:|---:|---:|
| `p1` (`2.125 bpw`) | `15.60 MB` | `21.23 μs` | **`734.7 GB/s`** | `319.11 μs` | `48.9 GB/s` | **`15.03×`** |
| `p2` (`4.125 bpw`) | `30.28 MB` | `40.17 μs` | **`753.6 GB/s`** | `321.36 μs` | `97.1 GB/s` | **`8.00×`** |
| `p3` (`6.125 bpw`) | `44.96 MB` | `52.09 μs` | **`863.2 GB/s`** | `322.83 μs` | `144.9 GB/s` | **`6.20×`** |
| `p4` (`8.125 bpw`) | `59.64 MB` | `72.23 μs` | **`825.7 GB/s`** | `324.33 μs` | `192.4 GB/s` | **`4.49×`** |

Even including online `Rht128InputKernel`, `SymmetricProgressiveGemvKernel` reaches **`735–863 GB/s` (73–86% of RTX 4090's `1,008 GB/s` theoretical peak)**, proving the warp-per-row coalesced layout with zero extra nested scale loads is cleanly DRAM-bandwidth bound. Official exclusive-GPU ABBA timing against `llama.cpp Q4_K_M` waits only for an idle RTX 4090 (`memory.used <= 768 MiB`, `util == 0%`).
