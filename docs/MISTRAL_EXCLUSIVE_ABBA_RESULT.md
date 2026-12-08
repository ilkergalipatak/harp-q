# G59–G60: Official Exclusive-GPU ABBA Benchmark (`llama.cpp Q4_K_M` CUDA vs HARP-Q FP16 Fused CUDA Graph)

**Date:** 2026-12-08  
**Hardware:** Physical NVIDIA GeForce RTX 4090 GPU 3 (`GPU-afc17bac-b6f1-03b7-3698-6c140c065e22`, `sm_89`), WSL2 Linux `6.6.87.2-microsoft-standard-WSL2` ext4, `nvcc 12.9.86`  
**Exclusive-GPU Verification:** **PASSED (`host_nvidia_smi_exclusive_verified = true`, `all_rounds_pre_post_idle_verified = true`).** With explicit user approval, Ollama's resident `qwen4:35b-a3b` was cleanly unloaded via `[::1]:11434/api/generate` (`keep_alive = 0`, service left running). Across all **9/9** telemetry gates (`start`, `before/after A1, B1, B2, A2`), host `nvidia-smi` verified **`memory_used = 0 MiB`**, **`utilization = 0%`**, **`other_compute_apps = 0`**, and stable temperature **`30–33 °C`**.  
*(Note: Inside WSL2 WDDM containers, `cudaMemGetInfo()` reports a static `1,575 MiB` driver ceiling even on a `0 MiB` GPU; host `nvidia-smi` confirms true `0 MiB` physical exclusivity.)*  
**Artifacts:** [Checksums](evidence/mistral-exclusive-abba.sha256) · Script: [run_g60_exclusive_abba.py](../scripts/run_g60_exclusive_abba.py) · `libharpq_sym_gemv.so` SHA-256: `08693b5b229fa722a2edc4fd140597c8ab9920c9d73309af357517b989a68e13` · `llama-bench` (`4762ad7`, `-O3 -DNDEBUG`, `sm_89` CUDA) SHA-256: `8cb0f6b4...` · `model.gguf` SHA-256: `5eaf1188...`

---

## 1. G59 — Official Exclusive-GPU `sm_89` Microbenchmark (`14,336 × 4,096` + Online RHT-128)

`warmup = 30`, `iterations = 200`, `repeats = 7` on `0 MiB` idle RTX 4090 GPU 3 (single-matrix L2-resident; RTX 4090 has `72 MB` L2):

| Prefix | Weight Bytes | Exclusive Median (`p95`) | Effective GB/s | Speedup vs Legacy Progressive GEMV |
|---|---:|---:|---:|---:|
| `p1` (`2.125 bpw`) | `15.60 MB` | `23.844 us (25.332)` | `654.2 GB/s` | `12.10×` |
| `p2` (`4.125 bpw`) | `30.28 MB` | **`30.570 us (31.268)`** | **`990.4 GB/s`** | `9.50×` |
| `p3` (`6.125 bpw`) | `44.96 MB` | **`31.212 us (31.461)`** | `1,440.4 GB/s` (L2) | `9.36×` |
| `p4` (`8.125 bpw`) | `59.64 MB` | **`33.761 us (33.944)`** | `1,766.5 GB/s` (L2) | `8.72×` |

---

## 2. G60 — Official Exclusive-GPU Interleaved ABBA (`A1 → B1 → B2 → A2`, Mistral-7B-v0.1)

- **Protocol:** `A = llama.cpp llama-bench` (`-O3 -DNDEBUG`, `-ngl 99`, FP16 KV `-ctk f16 -ctv f16`, BOTH `-fa 0` and `-fa 1`), `B = HARP-Q FP16 Fused QKV/GateUpSiLU Static-KV CUDA Graph` (booted cold from `mistral-7b.hqsp` via real Linux `O_DIRECT`, isolated subprocess per round so GPU memory returns strictly to `0 MiB` between rounds). `5` repeats/round × `2` rounds = **`n = 10` pooled samples per cell**, at matched `batch = 1`, `depth = 16`, `tg = 64` and `tg = 128`.
- **Competitor (`llama.cpp Q4_K_M` CUDA `sm_89`, `4.185 GB` linear weights, `Q6_K` `lm_head`):**
  - `tg64_d16_fa0`: `A1 = 146.97`, `A2 = 147.51` → **`147.13 ± 0.62 tok/s`**
  - `tg64_d16_fa1` (**strongest llama.cpp baseline**): `A1 = 151.00`, `A2 = 150.34` → **`150.67 ± 1.08 tok/s`**
  - `tg128_d16_fa0`: `A1 = 147.08`, `A2 = 147.04` → **`147.06 ± 0.73 tok/s`**
  - `tg128_d16_fa1` (**strongest llama.cpp baseline**): `A1 = 150.98`, `A2 = 151.08` → **`151.07 ± 0.65 tok/s`**
  - Reference `pp512_fa1`: **`11,221.35 ± 43.05 tok/s`**

### Head-to-Head Pooled ABBA Decode Results (`n = 10` Samples Each, vs Fastest `llama.cpp Q4_K_M FA1`)

| Engine & Operating Point (all HARP-Q tiers live in 1 `HQSP0001` pack) | Linear Disk vs `Q4_K_M` | `tg = 64` (`d=16`) Median ± SD | vs `llama.cpp FA1` | `tg = 128` (`d=16`) Median ± SD | vs `llama.cpp FA1` | Quality Context |
|---|---:|---:|---:|---:|---:|---|
| **`llama.cpp Q4_K_M` (`-fa 1`, `Q6_K` `lm_head`)** | `4.185 GB` (`0.00%`) | **`150.67 ± 1.08 tok/s`** | `0.00%` | **`151.07 ± 0.65 tok/s`** | `0.00%` | G42 `9.0286` / WikiTest `7.0445` |
| `llama.cpp Q4_K_M` (`-fa 0`) | `4.185 GB` (`0.00%`) | `147.13 ± 0.62 tok/s` | `-2.35%` | `147.06 ± 0.73 tok/s` | `-2.65%` | identical weights |
| **HARP-Q `p1` (`p3_lmhead`)** | `1.855 GB` (`-55.7%`) | **`196.93 ± 0.02 tok/s`** | **`+30.70%`** | **`197.05 ± 0.04 tok/s`** | **`+30.43%`** | base-executable `D-005` floor |
| **HARP-Q `p2` (`p3_lmhead`)** | `3.601 GB` (`-13.96%`) | **`163.00 ± 0.03 tok/s`** | **`+8.19%`** | **`163.10 ± 0.04 tok/s`** | **`+7.96%`** | G42 `9.2985` |
| **HARP-Q `q4tier` (`fp16_lmhead`)** | `3.852 GB` (`-7.95%`) | **`151.40 ± 0.04 tok/s`** | **`+0.49%`** | **`151.47 ± 0.03 tok/s`** | **`+0.26%`** | G42 `9.0346` (standalone peak `5.98 GB` VRAM) |
| **HARP-Q `q4tier` (`p3_lmhead`)** | **`3.852 GB` (`-7.95%`)** | **`155.09 ± 0.05 tok/s`** | **`+2.93%`** | **`155.15 ± 0.03 tok/s`** | **`+2.70%`** | **G42 `9.0244` (beats `Q4_K_M 9.0286`!)** |
| **HARP-Q `q4_equal_attn` (`p3_lmhead`)** | `4.172 GB` (`-0.32%`) | `146.57 ± 0.01 tok/s` | `-2.72%` | `146.61 ± 0.01 tok/s` | `-2.95%` | G42 `8.9964` (`-0.36%`) / WikiTest `+0.85%` |
| **HARP-Q `p3` (`p3_lmhead`)** | `5.347 GB` (`-46%` vs `Q4+Q6`) | `124.39 ± 0.02 tok/s` | `-17.44%` | `124.43 ± 0.01 tok/s` | `-17.64%` | **WikiTest `7.0024` (`-0.60%`, `23/32` wins!)** |
| **HARP-Q `dynamic p2→q4t→p3` (`p3_lmhead`)** | live switch, 1 KV cache | `139.81 ± 0.01 tok/s` | `-7.20%` | `131.64 ± 0.01 tok/s` | `-12.86%` | mid-sentence graph switch (unavailable in GGUF) |

### Key Conclusions & Honest Caveats
1. **HARP-Q beats `llama.cpp Q4_K_M` CUDA (`-fa 1`) on exclusive RTX 4090 silicon:** At `q4tier` (`-7.95%` smaller than `Q4_K_M`), HARP-Q beats `llama.cpp Q4_K_M FA1` **even with unquantized FP16 `lm_head`** (`151.40 / 151.47` vs `150.67 / 151.07 tok/s`), and with matching progressive `p3` (`6.125 bpw`) `lm_head` reaches **`155.09 / 155.15 tok/s` (`+2.93% / +2.70%` faster than `llama.cpp FA1`, `+5.5%` faster than `FA0`, `±0.03–0.05 tok/s` near-zero jitter)** while simultaneously improving G42 32-doc PPL to **`9.0244`** (below `Q4_K_M 9.0286`).
2. **Scope honesty:** This ABBA win is for **batch-1 short-context (`depth = 16`, `tg = 64/128`) decode**. For long-context prefill (`pp = 512`), `llama.cpp` uses Tensor Core GEMM (`11,221 tok/s`), whereas HARP-Q's current kernel is GEMV/warp-row-oriented (`B = 1` decode optimized; Tensor Core `MMA` prefill kernel is future work). Also note that in the combined `run_g60_exclusive_abba.py` harness `net` stayed live across both variants (`7.08 / 6.82 GB` peak); standalone FP16 VRAM verified in G55 is `5.98 GB` (`~5.82 GB` with `p3_lmhead`).
