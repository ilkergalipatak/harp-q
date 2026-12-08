# G61–G63: Diverse Capability Tests, Multi-Architecture Expansion (Qwen2.5-3B & Qwen3-1.7B), and Upstream Colibri (`3f367b9`) Head-to-Head

**Date:** 2026-12-08  
**Hardware:** Exclusive idle NVIDIA GeForce RTX 4090 (`sm_89`, 24 GiB VRAM, `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8` / `GPU-afc17bac-b6f1-03b7-3698-6c140c065e22`; verified `0 MiB` used, `0%` util, `0` competing compute processes via host `nvidia-smi` before every run), AMD Ryzen Threadripper PRO 9955WX (16C/32T), Ubuntu 24.04 WSL2 ext4, CUDA 12.9 (`nvcc 12.9.86`).  
**Reconciliation:** Independently verified on macOS (`< 1e-12` NLL/PPL parity from raw `.npy` arrays, exact prediction count & McNemar exact two-sided `p`-values from raw per-question JSONs, median recomputation from raw `samples_ts`) via [`scripts/reconcile_g61_g63.py`](../scripts/reconcile_g61_g63.py) and sealed in [`docs/evidence/g61_g63_diverse_colibri.sha256`](evidence/g61_g63_diverse_colibri.sha256) (30 hashed artifacts).

---

## Executive Summary

Across **5 distinct Transformer architectures** now validated end-to-end on HARP-Q (Mistral-7B Dense, Granite-3.1-1B-A400M 1,536-Expert MoE, MarianMT Encoder-Decoder, **Qwen2.5-3B with native Q/K/V biases**, and **Qwen3-1.7B with per-head QK-Norm**) and a direct live comparison against **real compiled upstream `JustVugg/colibri` (`3f367b9`, v2.4.0, `CUDA=1 CUDA_ARCH=sm_89`)** and `llama.cpp` (`-O3 -DNDEBUG`, `-fa 1`, `-sm none -mg 0`):

1. **Mistral-7B Diverse Capability & Depth Scaling (G61):**
   - **Zero-Shot Reasoning (800 real questions: ARC-Easy 200, ARC-Challenge 200, BoolQ 200, HellaSwag 200):** From ONE resident `HQSP0001` pack, **`HARP-Q q4_equal_attn` (`-0.32%` smaller than `GGUF Q4_K_M`)** reached **`69.75%`** (`558/800`), matching/exceeding both `GGUF Q4_K_M` (`69.50%`, `556/800`, McNemar `p = 0.856`) and `BF16` (`69.50%`, `556/800`, `p = 0.845`); **`HARP-Q p3`** hit **`69.75%`** (`558/800`, **`99.25%` per-question decision agreement** with `BF16` — only `6/800` discordant pairs).
   - **Long-Context Passkey / Needle-in-a-Haystack Retrieval (`512`, `1024`, `2048`, `4096` tokens × 5 depths `{10%, 30%, 50%, 70%, 90%}` = 20 trials/tier):** **100.0% (`20/20`) exact 6-digit retrieval on EVERY tier** — including pure 4-bit **`HARP-Q p2` (`-14.3%` smaller than `Q4_K_M`)**, `q4tier`, `q4_equal_attn`, and `p3`, matching `BF16` and `GGUF Q4_K_M`.
   - **Exclusive-GPU Context-Depth Decode Scaling (`d = 16, 256, 512, 1024, 2048`; `tg = 64`):** **`HARP-Q q4tier` (`-7.95%` disk) beat `llama.cpp Q4_K_M FA1` at ALL 5/5 depths (`+3.02%` to `+4.68%`)**, and **`HARP-Q p2` beat it by `+8.21%` to `+9.90%`**, holding `145.53 tok/s` vs `140.13 tok/s` even at `d = 2048` inside `7.10 GB` peak VRAM.

2. **4th Live Architecture — `Qwen/Qwen2.5-3B` with Native CUDA FP16 `Q/K/V` Biases (G62):**
   - First live end-to-end validation of **`bias != nullptr`** inside `harpq_sym_gemv_prerotated_batch_f16_cuda` (`max_abs_bias = 11.625`, `kernel_vs_add_max_err = 7.81e-03`, exact FP16 rounding), 8:1 GQA (`16:2`), `151,936` vocab, and `RoPE theta = 1,000,000`.
   - All `252` linear matrices serialized in `5.7s` (`p2 = 1.433 GB / -74.2%`, `p3 = 2.127 GB / -61.7%` vs BF16), streamed cold via `756/756` real Linux `O_DIRECT` + SSE4.2 CRC32C reads (`peak VRAM = 4.34 GB`), with 1-bit tamper caught and gracefully degraded (`251×p3 + 1×p2`, `ΔPPL = -0.00282`).
   - **`HARP-Q p3`** reached WikiText-2 TEST (`16 × 512 = 8,176` targets) **`12.0773`** (`+0.61%` vs BF16 `12.0040`), **800-question Zero-Shot `65.38%`** (`523/800`, `+1.26pp` vs BF16 `64.12%`, `p = 0.0414`), and **Static-KV CUDA Graph decode `233.1` (`p1`) / `213.5` (`p2`) / `209.7` (`q4_equal_attn`) / `185.0` (`p3`) / `198.5` (`dynamic p2→p3`) `tok/s`**.

3. **5th Architecture (`Qwen/Qwen3-1.7B` with QK-Norm) & Direct Upstream `JustVugg/colibri` (`3f367b9`, CUDA `sm_89`) Head-to-Head (G63):**
   - **Exact Same-Model Triple Head-to-Head on `Qwen3-1.7B` (exclusive `0 MiB` RTX 4090):**
     - **Quality (WikiText-2 TEST `16 × 512 = 8,176` targets, identical token IDs):** `BF16 = 25.5047`, **`HARP-Q p3 = 26.0590 (+2.17%)`** — **strictly beating upstream `Colibri Q4_K_M` (`26.5705`, `+4.18%`) by `-1.93%` PPL**, and matching BF16 on 800-Q zero-shot reasoning (`60.00%` vs `60.13%`, `p = 1.00`).
     - **Honest Small-Model Finding:** On compact over-trained `Qwen3-1.7B` (`2048/6144`), symmetric uniform nested `g=128` at `p2` (`4.125 bpw`) degraded sharply (`37.36` PPL, `49.87%` zero-shot) compared to `Q4_K_M`'s asymmetric `g=32` super-blocks — whereas upgrading in-place to `p3` (`6.125 bpw`) from the **same `HQSP0001` file** immediately eliminated the gap and surpassed `Q4_K_M` PPL.
     - **Speed (`d=16`, exclusive RTX 4090 GPU 0):** `llama.cpp FA1` (`-sm none -mg 0`) = **`355.62 tok/s`** > **`HARP-Q p3_lmhead` (`p2 = 288.82`, `q4_equal_attn = 281.07`, `p3 = 261.95`, `dynamic = 275.03 tok/s`)** > **Upstream `Colibri c/qwen36` (`CUDA=1`) = `196.73 tok/s` e2e (`166.67` `step()` on `prompt.txt`, up to `208.3` pure-step on `ref.json`)**. On `Qwen3-1.7B`, `HARP-Q p3` is **`+33.1%` faster (e2e) / `+25.8%` faster (pure-step)** than Colibri while delivering lower PPL.
   - **Colibri Home-Turf Large-Model Suite (`qwen3:8b`, `qwen3-coder:30b` MoE, `qwen3.6:35b` MoE — Zero-Conversion GGUFs):**
     - `qwen3:8b` (`5.23 GB` dense): Colibri `CUDA=1` **`102.04`** pure / `77.73` e2e `tok/s` (`4.53 GB` VRAM) vs single-GPU `llama.cpp` **`140.84 tok/s`**.
     - `qwen3-coder:30b` (`18.56 GB`, `6,144` experts): Colibri `CUDA=1` placed all `6,144/6,144` experts in VRAM (`100.0%` hit rate) at **`116.28`** pure / `83.88` e2e `tok/s` vs single-GPU `llama.cpp` **`170.52 tok/s`**.
     - **`qwen3.6:35b` (`23.94 GB`, `10,240` experts across 40×256 MoE):** Colibri `CUDA=1` loaded and served all `10,240/10,240` experts (`100.0%` decode VRAM hit rate) cleanly at **`116.28`** pure / `88.7–96.3` e2e `tok/s`, whereas our Nov-2025 `llama-bench` binary failed to load `qwen35moe`.

---

## 1. G61: Mistral-7B Diverse Capability & Context-Depth Scaling

Script: [`scripts/run_g61_mistral_diverse_tests.py`](../scripts/run_g61_mistral_diverse_tests.py)

### 1A. Zero-Shot Reasoning Accuracy (800 Real Questions, `lm-eval` Protocol)

Evaluation splits (deterministic first 200 items each, SHA-256 recorded in `eval_data/manifest.json`): `allenai/ai2_arc` (`ARC-Easy` test `acc_norm`, `ARC-Challenge` test `acc_norm`), `google/boolq` (val `acc`), `Rowan/hellaswag` (val `acc_norm`). All 4 HARP-Q tiers run from ONE `O_DIRECT` resident `HQSP0001` pack (`5.35 GB`).

| Configuration | Disk vs `Q4_K_M` | ARC-Easy (200) | ARC-Chal (200) | BoolQ (200) | HellaSwag (200) | **Macro Avg (800)** | Correct / 800 | McNemar `p` vs BF16 | McNemar `p` vs `Q4_K_M` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` (unmodified) | `+234%` | 75.50% | 50.50% | 85.50% | 66.50% | **69.50%** | 556 / 800 | — | 1.000 |
| `GGUF Q4_K_M` | `0.00%` | 76.00% | 50.00% | 86.00% | 66.00% | **69.50%** | 556 / 800 | 1.000 | — |
| `HARP-Q p2` (`4.125 bpw`) | `-14.3%` | 75.50% | 44.00% | 84.50% | 66.50% | **67.63%** | 541 / 800 | 0.040 | 0.044 |
| `HARP-Q q4tier` (`4.413 bpw`) | **`-7.95%`** | 74.50% | 49.00% | 85.50% | 67.00% | **69.00%** | 552 / 800 | 0.618 | 0.618 |
| **`HARP-Q q4_equal_attn`** | **`-0.32%`** | **76.00%** | **50.00%** | **86.50%** | **66.50%** | **69.75%** | **558 / 800** | 0.845 | 0.856 |
| **`HARP-Q p3` (`6.125 bpw`)** | `+27.7%` (single file) | **76.00%** | **51.00%** | 85.50% | **66.50%** | **69.75%** | **558 / 800** | 0.688 (`6` disc.) | 0.824 |

### 1B. Long-Context 6-Digit Passkey Retrieval (`512..4096` Tokens × 5 Depths)

Deterministic 6-digit passkey hidden at depths `{10%, 30%, 50%, 70%, 90%}` across context lengths `{512, 1024, 2048, 4096}` (20 trials per configuration, greedy KV-cache decoding, exact first-6-digits match):

| Configuration | `512` tok | `1024` tok | `2048` tok | `4096` tok | **Total (20 trials)** |
|---|---:|---:|---:|---:|---:|
| `BF16` | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |
| `GGUF Q4_K_M` | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |
| `HARP-Q p2` (`-14.3%`) | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |
| `HARP-Q q4tier` (`-7.95%`) | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |
| `HARP-Q q4_equal_attn` (`-0.32%`) | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |
| `HARP-Q p3` | 5/5 | 5/5 | 5/5 | 5/5 | **20/20 (100.0%)** |

### 1C. Exclusive-GPU Context-Depth Decode Scaling (`d = 16..2048`, `tg = 64`)

Isolated subprocess runs on exclusive `0 MiB` RTX 4090, `n = 5` timed repeats after warmups; `llama-bench` with `-ngl 99 -ctk f16 -ctv f16 -fa 1` vs `HARP-Q` FP16 Fused Static-KV CUDA Graph (`p3_lmhead`, depth-bucketed `max_seq = d + 96`):

| Context Depth `d` | `llama.cpp Q4_K_M FA1` (tok/s) | `HARP-Q p2` (tok/s) | `HARP-Q q4tier` (tok/s) | `HARP-Q p3` (tok/s) | **`q4tier` vs `llama.cpp`** | **`p2` vs `llama.cpp`** | HARP-Q Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **16** | 151.17 | **164.21** | **156.15** | 125.10 | **`+3.29%`** | **`+8.63%`** | 6.80 GB |
| **256** | 149.79 | **162.34** | **154.58** | 124.12 | **`+3.20%`** | **`+8.38%`** | 6.84 GB |
| **512** | 148.64 | **160.85** | **153.13** | 123.19 | **`+3.02%`** | **`+8.21%`** | 6.91 GB |
| **1024** | 144.12 | **158.39** | **150.86** | 121.66 | **`+4.68%`** | **`+9.90%`** | 6.96 GB |
| **2048** | 140.13 | **152.45** | **145.53** | 118.19 | **`+3.85%`** | **`+8.79%`** | 7.10 GB |

---

## 2. G62: 4th Live Architecture — `Qwen/Qwen2.5-3B` (Native Q/K/V Biases)

Script: [`scripts/run_g62_qwen25_3b_live_cuda.py`](../scripts/run_g62_qwen25_3b_live_cuda.py)  
Architecture: `36` layers, `hidden = 2048`, `inter = 11008`, `16:2` GQA (`kv_dim = 256`), `vocab = 151,936` (tied), `RoPE theta = 1,000,000`, **non-zero `q_proj`/`k_proj`/`v_proj` biases** (`max_abs_bias = 11.625` on Layer 0 `q_proj`; native CUDA FP16 `bias != nullptr` kernel parity `7.81e-03`).

- **Pack & Cold `O_DIRECT` Streaming (`756/756` reads, `5.70s` build, `peak VRAM = 4.34 GB`):** BF16 linear `5.549 GB` → `p1 = 0.738 GB`, `p2 = 1.433 GB (-74.2%)`, `p3 = 2.127 GB (-61.7%)`.
- **1-Bit Tamper Fault Injection (`model.layers.0.self_attn.q_proj` stage 2):** Caught immediately (`CRC32C mismatch: got 627dbaf6, expected 0aa90508`), restored & verified, resilient fallback (`251×p3 + 1×p2`) PPL `12.0744` (`Δ = -0.00282`).

| Tier (ONE `HQSP0001` Pack) | Disk Size | WikiTest `16×512` PPL | Δ vs BF16 | ARC-E | ARC-C | BoolQ | Hella | **800-Q Macro** | Exclusive CUDA Graph (`tg64, d16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` (native) | 5.549 GB lin. | 12.0040 | — | 74.00% | 44.00% | 78.50% | 60.00% | **64.12%** (`513/800`) | — |
| `HARP-Q p1` (`2.125 bpw`) | 0.738 GB | 1.02M (D-005 zero-crash) | — | — | — | — | — | — | **233.07 tok/s** (`4.29 ms`) |
| `HARP-Q p2` (`4.125 bpw`) | 1.433 GB (`-74.2%`) | 13.8271 | `+15.19%` | 76.00% | 45.00% | 74.00% | 58.50% | **63.38%** (`p = 0.590`) | **213.54 tok/s** (`4.68 ms`) |
| `HARP-Q q4_equal_attn` | 1.519 GB (`-72.6%`) | 13.5998 | `+13.29%` | 73.50% | 45.00% | 80.00% | 57.50% | **64.00%** (`p = 1.000`) | **209.73 tok/s** (`4.77 ms`) |
| **`HARP-Q p3` (`6.125 bpw`)** | **2.127 GB (`-61.7%`)** | **12.0773** | **`+0.61%`** | **76.00%** | **45.50%** | **79.50%** | **60.50%** | **65.38%** (`523/800`, `p=0.041`) | **185.00 tok/s** (`5.41 ms`) |
| `HARP-Q dynamic (p2→p3)` | same pack | — | — | — | — | — | — | — | **198.45 tok/s** (`5.04 ms`) |

*Architectural Insight:* On Qwen2.5-3B, attention K/V projections are narrow (`256`) while SwiGLU MLPs are wide (`11,008`) with heavy outliers (`bias` up to `11.6`). Consequently, upgrading MLP projections (`q4_equal_attn → p3`, `+609 MB`) accounted for `87%` of the `p2 → p3` PPL recovery (`13.60 → 12.08`), whereas on Mistral-7B attention matrices dominated equal-byte gains.

---

## 3. G63: Real Upstream `JustVugg/colibri` (`3f367b9`, CUDA `sm_89`) Head-to-Head

Script: [`scripts/run_g63_colibri_vs_harpq.py`](../scripts/run_g63_colibri_vs_harpq.py)  
Upstream Colibri commit `3f367b9` (v2.4.0) compiled from source with `CUDA=1 CUDA_ARCH=sm_89` (`c/qwen36` SHA-256 recorded in `receipt_g63.json`). All engines benchmarked on exclusive `0 MiB` RTX 4090 GPU 0 (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`). Single-GPU `llama-bench` control verified with explicit `-sm none -mg 0` ([`llama_single_gpu_control.json`](../build/g61-g63/out_g63/llama_single_gpu_control.json)) after discovering that Docker `--gpus all` caused default multi-GPU PCIe splitting without `-sm none`.

### 3A. Exact Same-Model Triple Head-to-Head on `Qwen/Qwen3-1.7B` (5th Architecture: QK-Norm)

`28` layers, `hidden = 2048`, `inter = 6144`, `16:8` GQA, `head_dim = 128`, per-head `q_norm`/`k_norm`, `151,936` vocab, `196` linear matrices packed in `3.09s` (`588/588` `O_DIRECT` reads in `1.86s`, `p2 = 0.728 GB`, `p3 = 1.081 GB` vs `GGUF Q4_K_M = 1.107 GB`).

| Engine & Format | WikiTest `16×512` PPL | Δ vs BF16 | 800-Q Zero-Shot Macro | Exclusive GPU 0 Decode (`d=16`) |
|---|---:|---:|---:|---:|
| Native `BF16` | 25.5047 | — | **60.13%** (`481/800`) | — |
| `llama.cpp` (`Q4_K_M`, `-sm none -mg 0`, `-fa 1`) | — (same GGUF as Colibri) | — | — | **355.62 tok/s** (`tg64`) |
| **Upstream `Colibri c/qwen36` (`CUDA=1`, `Q4_K_M`)** | **26.5705** | `+4.18%` | — | **196.73 tok/s** e2e (`166.67` `step()` on `prompt.txt`, up to `208.3` pure-step on `ref.json`; `1.03 GB` VRAM) |
| `HARP-Q p2` (`4.125 bpw`, `p3_lmhead` / `fp16_lmhead`) | 37.3606 | `+46.49%` | 49.87% (`p < 1e-9`) | **288.82** / `259.08` tok/s |
| `HARP-Q q4_equal_attn` (`p3_lmhead` / `fp16_lmhead`) | 34.0937 | `+33.68%` | 50.12% (`p < 1e-9`) | **281.07** / `252.77` tok/s |
| **`HARP-Q p3` (`6.125 bpw`, `p3_lmhead` / `fp16_lmhead`)** | **26.0590** | **`+2.17%`** (**`-1.93%` vs Colibri `Q4_K_M`**) | **60.00%** (`480/800`, `p = 1.000`) | **261.95** / `237.44` tok/s |
| `HARP-Q dynamic (p2→p3)` (`p3_lmhead` / `fp16_lmhead`) | same `HQSP0001` pack | — | — | **275.03** / `247.83` tok/s |

### 3B. Colibri Home-Turf Large-Model Suite (Already-Installed 8B Dense, 30B MoE, 35B MoE GGUFs)

Direct zero-conversion execution on RTX 4090 GPU 0 (`COLI_CUDA=1 COLI_GPUS=0 CUDA_EXPERT_GB=auto Q36_KV=f16 N_NEW=128`, 3 repeats) vs single-GPU `llama-bench` (`-ngl 99 -sm none -mg 0 -fa 1`):

| Model (GGUF on Disk) | Params / Experts | **Colibri `c/qwen36` Pure Decode (`1000/step_ms`)** | Colibri E2E (`Speed:`) | Colibri VRAM Hit / RSS | Single-GPU `llama.cpp` (`-sm none -mg 0`) |
|---|---|---:|---:|---:|---:|
| `qwen3:8b` (`5.23 GB`) | 8.2B Dense | **102.04 tok/s** (`9.8 ms`) | 77.73 tok/s | `4.53 GB` VRAM / `1.23 GB` RSS | **140.84 tok/s** |
| `qwen3-coder:30b` (`18.56 GB`) | 30.5B-A3B (`6,144` experts) | **116.28 tok/s** (`8.6 ms`) | 83.88 tok/s | **100.0%** (`6,144/6,144` in VRAM) / `17.09 GB` RSS | **170.52 tok/s** |
| **`qwen3.6:35b` (`23.94 GB`)** | **35B-A3B (`10,240` experts)** | **116.28 tok/s** (`8.6 ms`) | **88.7–96.3 tok/s** | **100.0%** (`10,240/10,240` in VRAM) / `20.53 GB` RSS | Failed (Nov-2025 build lacks `qwen35moe`) |

---

## 4. Honest Architectural Comparison: HARP-Q vs Upstream Colibri (`3f367b9`) vs `llama.cpp`

| Dimension | **HARP-Q (`HQSP0001` + `sm_89` CUDA)** | **Colibri (`JustVugg/colibri` `3f367b9`)** | **`llama.cpp` (CUDA `sm_89`)** |
|---|---|---|---|
| **Core Design Goal** | **Single-file progressive precision (`2+2+2+2` bit-planes)** + live mid-sentence precision scaling + storage integrity | **Giant MoE deployment (30B–744B+)** across VRAM↔RAM↔NVMe tiers in pure C with zero conversion | General-purpose fastest static-quant inference across hardware & formats |
| **Bit-Plane Progressive Scaling** | **Yes** (`p1 → p2 → selective p3 → p3 → p4` from ONE file, zero re-read, KV preserved) | No (static quant blocks per file; tiering moves whole experts across VRAM/RAM/NVMe) | No (separate `.gguf` per quant level) |
| **Storage I/O & Integrity** | **4096B aligned `O_DIRECT` + SSE4.2 CRC32C (`8.2 GB/s`) + `parent_sha256` + graceful 1-bit tamper fallback** | Aligned 4 KiB expert slabs (`--mode copy`), async prefetch, LFRU heat tiering (no per-stage CRC32C tamper fallback) | `mmap` / buffered read |
| **Dense 7B Decode (`Mistral-7B`, `d=16..2048`)** | **`156.15→145.53 tok/s` (`q4tier`, beats `llama.cpp FA1` 5/5 depths!)** | Mistral-7B not in Colibri engine list (focuses on MoE/newer Qwen/GLM/DS) | `151.17→140.13 tok/s` (`Q4_K_M FA1`) |
| **Small Dense `Qwen3-1.7B` (`d=16`)** | **`261.95` (`p3`, better PPL `26.06`) / `288.82` (`p2`) tok/s** | `196.73` e2e / `166.7–208.3` step tok/s (`26.57` PPL) | **`355.62 tok/s`** |
| **Giant MoE (30B–35B+, 6k–10k experts)** | Prototype proven on `Granite 1,536` experts (`1.57 GB` VRAM); no VRAM↔RAM LFRU expert eviction tier yet | **Industry-leading** (`116.3 tok/s` on 30B & 35B MoE; scales to 400B–744B MoEs on consumer RAM/NVMe) | Fast when fitting in VRAM (`170.5 tok/s` on 30B MoE); slower on spill |
| **Known Limitation Identified Here** | Uniform symmetric `g=128` `p2` (`4.125 bpw`) loses accuracy on compact `<3B` models (`Qwen3-1.7B`: `+46.5%` PPL; `Qwen2.5-3B`: `+15.2%`); requires `p3` (`6.125 bpw`) or future finer `g=64`/asymmetric stage-0 (`HQSP0002`). Also lacks Tensor Core `pp512` prefill GEMM. | Slower than `llama.cpp` & `HARP-Q` CUDA Graph on small/medium VRAM-resident dense models (`197` vs `262–356` tok/s on 1.7B; `102` vs `141` tok/s on 8B); no progressive bit-plane precision scaling. | Requires separate multi-GB files for each precision; no live KV-preserving precision upgrade. |

**Research Synthesis:** HARP-Q and Colibri are **naturally complementary**. Colibri solves *horizontal* memory tiering (which experts live in VRAM vs RAM vs SSD), while HARP-Q solves *vertical* precision tiering (how many bit-planes of each matrix/expert are loaded and computed, verified by hardware CRC32C). Combining Colibri's LFRU hot-expert VRAM tier with HARP-Q's `HQSP0001` progressive bit-planes (cold experts kept at `p2` in RAM/NVMe, hot experts promoted to `p3` in VRAM with zero re-read of `p1+p2`) is a compelling next-generation unified architecture.
