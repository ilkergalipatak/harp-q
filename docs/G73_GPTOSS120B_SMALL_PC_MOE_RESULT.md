# G73 / S8 — Frontier `116.8B` MoE (`gpt-oss:120b`) on Small-PC Memory (`4.16 GB` VRAM + `0.242 GB` Host RAM, Zero Host-RAM Mirror)

- **Date:** 2026-12-09
- **Status:** **PASSED (`S8 · GEÇTİ`)** — Sealed on exclusive `0 MiB / 0%` RTX 4090 GPU 0 (`CUDA 12.9`, `sm_89`), bare WSL2 `/usr/bin/python3` (`3.14.4`, `numpy=False`, `torch=False`), reconciled on Mac via `scripts/reconcile_g73.py`.
- **Sealed SHA-256 Ledger:** [`docs/evidence/g73_gptoss120b_small_pc_moe.sha256`](evidence/g73_gptoss120b_small_pc_moe.sha256) (`9098a33f991fdfdd96576cf1abf050c5837378c9c0b2d15b6568eeaf79fb8e92`)
- **Architecture Decision Record:** `D-063` in [`docs/DECISIONS.md`](DECISIONS.md)
- **Implementation:** [`scripts/pack_gptoss_moe_gguf_to_hqsp.py`](../scripts/pack_gptoss_moe_gguf_to_hqsp.py), [`native/tools/harpq_run_gptoss.cu`](../native/tools/harpq_run_gptoss.cu), [`scripts/run_g73_gptoss120b_small_pc.py`](../scripts/run_g73_gptoss120b_small_pc.py), [`tests/test_gptoss_small_pc.py`](../tests/test_gptoss_small_pc.py)

---

## 1. Objective & Hardware Protocol

OpenAI's **`gpt-oss:120b`** (`116.8B` parameters, `36` layers × `128` experts = `4,608` experts, `top-4` active, `~234 GB` in BF16, `65.4 GB` in native `MXFP4+BF16` GGUF) is **`2.7×` larger than a 24 GB RTX 4090 even in 4-bit GGUF** and **`9.7×` larger in BF16**. Conventional local engines (`llama.cpp`, `Ollama`) require **`65+ GB` of Host System RAM** to hold offloaded experts.

G73 introduces **`HQGOE001`** and the pure C++17/CUDA standalone runtime **`harpq_run_gptoss`** (zero Python, zero PyTorch, zero cuBLAS, **zero Host-RAM weight mirror**), proving that a `116.8B` frontier model runs interactively inside **`4.15–19.64 GB` VRAM + `0.242 GB` Host RAM** directly from `4096B`-aligned Linux `O_DIRECT` + SSE4.2 CRC32C progressive bit-planes (`HQSP0002` `g=32` + zero-SMEM `RHT-32`, exact unpadded `2880 = 90 × 32`).

- **Hardware:** NVIDIA GeForce RTX 4090 (GPU 0, `24,564 MiB`), verified exclusively idle (`0 MiB used, 0% util`) prior to both `20B` and `120B` runs; WSL2 ext4 `/dev/sdf`; bare `/usr/bin/python3` `3.14.4` (`numpy=False`, `torch=False`).
- **Exact `gpt-oss` Architecture Fidelity:**
  - `MXFP4` (`GGML_TYPE_MXFP4`, `type=39`, `17 B / 32` weights: `E8M0` half-scale + `16 B` split low/high `E2M1` nibbles) verified bit-exact (`max_abs_err = 0.000e+00`) against `llama.cpp` `dequantize_row_mxfp4` + `ggml_e8m0_to_fp32_half`.
  - `HQSP0002` (`g=32`, `RHT-32`) verified bit-exact against `harpq.symmetric_progressive` (`scale_diffs = 0/1024`, `byte_diffs = (0, 0, 0)/8192`).
  - **FP32 residual stream (`d_hidden`, `attn_o`, MoE down accumulation):** prevents FP16 overflow where deep `gpt-oss` hidden norms exceed `33,000`.
  - Exact YaRN RoPE (`theta=150,000`, `factor=32`, `orig_ctx=4096`, `beta_fast=32`, `beta_slow=1`, `truncate=False`, `attention_factor = 1.34657359`, NEOX half-split), alternating even-layer Sliding Window (`128`) / odd-layer Full attention, learned per-head `attn_sinks` folded cleanly into Split-K FlashGQA-8 (`head_dim=64`) LSE reduction, post-Top-4 softmax router with bias, and clamped SwiGLU (`alpha=1.702`, `limit=7.0`, `(clamp(up, -7, 7) + 1) * min(gate, 7) * sigmoid(1.702 * min(gate, 7))`).
  - Demand-read `token_embd_f16.bin` (`8,192 B`/row = `2 × 4096 B` sectors) consumes **`0 MB` VRAM and `0 MB` Host RAM** for the `1.65 GB` (`201,088 × 2,880`) embedding table.

---

## 2. Pre-Verification on `gpt-oss:20b` (`21B`, `768` Experts) vs Official PyTorch FP32 GGUF

Before running `120B`, `gpt-oss:20b` (`13.79 GB` GGUF, packed in `97.12 s`) was audited directly against an independent PyTorch FP32 forward pass loaded from the exact same GGUF blob:

- **Exact Next-Token & NLL Parity (30-target scientific prose):**
  - `"The capital of France is"` → `' Paris'` (`id=12650`, `#1` logit `15.577` in PyTorch FP32, matched identically by `harpq_run_gptoss resident_p2` at **`202.50 tok/s`**, `4.93 ms/tok`).
  - **Teacher-forced NLL parity:** Official PyTorch FP32 GGUF `mean_nll = 3.79570` (`PPL = 44.5095`) vs `HARP-Q HQGOE001 resident_p2` **`mean_nll = 3.79307` (`PPL = 44.3923`)** — **`ΔNLL = -0.00263 nat` (`0.07%` relative difference!)**.
- **`20B` Small-PC Modes (`Host Peak RSS = 0.241–0.242 GB` across all 7 runs; `128`-target held-out prose PPL):**
  - `resident_p2` (`12.58 GB` VRAM): **`201.20 tok/s`**, `PPL = 58.9538` (`mean_nll = 4.0768`).
  - `resident_p1` (`8.13 GB` VRAM): **`221.30 tok/s`**, `PPL = 79.1981` (`mean_nll = 4.3720`).
  - `prog_p1_hot_p2` (`9.88 GB` VRAM, zero sync stalls): **`193.72 tok/s`** (`p99 = 5.57 ms`, `73.6%` hot `p2`).
  - `paged_p2` (`8.60 GB` VRAM): **`38.51 tok/s`** (`94.8%` hit, `0.070 GB/tok`); at `4.70 GB` VRAM: **`6.93 tok/s`** (`0.571 GB/tok`, 1-bit tamper PASS).
  - **`paged_prog_p1_p2` (`4.70 GB` VRAM, split LFRU `s0/s1`, Top-2 `p2` + cold tail `p1`):** **`9.56 tok/s` (`+38%`)**, **`0.388 GB/tok` (`-32%` SSD)**, **`PPL = 59.8842` (`+0.0157 nat` — recovers `94.7%` of the `p1 → p2` quality gap!)**.
  - `paged_p1` (`4.71 GB` VRAM): **`21.64 tok/s`** (`80.1%` hit, `0.149 GB/tok`).

---

## 3. Main Result: `gpt-oss:120b` (`116.8B` MoE, `65.4 GB` GGUF / `~234 GB` BF16) Across `4–20 GB` Small-PC Budgets

Packed on RTX 4090 in `477.43 s` (`67.54 GB` aligned ext4 pack: `trunk_gptoss.bin = 1.303 GB` [30 CRC32C sections], `token_embd_f16.bin = 1.647 GB` [demand-read, `0 MB` VRAM/RAM], `experts_s0.bin = 35.92 GB` [`4,608 × 7.795 MB`], `experts_s1.bin = 28.67 GB` [`4,608 × 6.222 MB`]).

Every single run below executed with **ZERO Host-RAM weight mirror (`Host Peak RSS = 0.241–0.242 GB`, `~968×` smaller than BF16)**, hardware SSE4.2 CRC32C verification on every `O_DIRECT` packet, and `100%` bit-exact parity across all 5 VRAM budgets (`p2: 5/5 bit-exact`, `p1: 5/5 bit-exact`):

| Consumer GPU Tier | Mode | Actual VRAM | Host RAM (VmHWM) | Combined PC Mem | vs `234 GB` BF16 | Cache Slots (`s0 / s1`) | Steady `tok/s` | `p50` (`ms`) | `p99` (`ms`) | VRAM Hit | `O_DIRECT` SSD | Held-out PPL (`128`t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4 GB` Laptop** | `paged_p2` (`4.5 bpw`) | **`4.16 GB`** | **`0.242 GB`** | **`4.40 GB`** | **`53.1×` smaller** | `101 / 0` | **`2.85`** | `333.9` | `514.6` | `18.3%` | `1.649 GB/tok` | `52.60` (`3.9628`) |
| **`4 GB` Laptop** | **`paged_prog_p1_p2`** | **`4.15 GB`** | **`0.241 GB`** | **`4.40 GB`** | **`53.2×` smaller** | `112 / 86` | **`3.59`** (`+26%`) | `267.4` | `392.7` | `19.7%` | **`1.229 GB/tok`** (`-25%`) | **`51.48`** (`3.9412`) |
| **`4 GB` Laptop** | `paged_p1` (`2.5 bpw`) | **`4.15 GB`** | **`0.241 GB`** | **`4.40 GB`** | **`53.2×` smaller** | `181 / 0` | **`5.06`** (`1.78×`) | `189.6` | `340.7` | `30.9%` | **`0.776 GB/tok`** (`-53%`) | `58.40` (`4.0673`) |
| **`8 GB` GPU** | `paged_p2` (`4.5 bpw`) | **`7.92 GB`** | **`0.242 GB`** | **`8.16 GB`** | **`28.7×` smaller** | `389 / 0` | **`4.05`** | `245.0` | `444.5` | `48.4%` | `1.041 GB/tok` | `52.60` |
| **`8 GB` GPU** | **`paged_prog_p1_p2`** | **`7.91 GB`** | **`0.242 GB`** | **`8.16 GB`** | **`28.7×` smaller** | `433 / 333` | **`5.31`** (`+31%`) | `183.8` | `323.0` | `48.8%` | **`0.753 GB/tok`** (`-28%`) | **`51.48`** |
| **`8 GB` GPU** | `paged_p1` (`2.5 bpw`) | **`7.91 GB`** | **`0.242 GB`** | **`8.16 GB`** | **`28.7×` smaller** | `699 / 0` | **`8.07`** (`1.99×`) | `115.5` | `265.8` | `62.6%` | **`0.420 GB/tok`** (`-60%`) | `58.40` |
| **`12 GB` GPU** | `paged_p2` (`4.5 bpw`) | **`11.82 GB`** | **`0.241 GB`** | **`12.06 GB`** | **`19.4×` smaller** | `688 / 0` | **`5.28`** | `185.0` | `374.5` | `63.8%` | `0.731 GB/tok` | `52.60` |
| **`12 GB` GPU** | **`paged_prog_p1_p2`** | **`11.82 GB`** | **`0.242 GB`** | **`12.06 GB`** | **`19.4×` smaller** | `767 / 589` | **`6.90`** (`+31%`) | `138.7` | `296.1` | `63.2%` | **`0.531 GB/tok`** (`-27%`) | **`51.48`** |
| **`12 GB` GPU** | `paged_p1` (`2.5 bpw`) | **`11.82 GB`** | **`0.241 GB`** | **`12.06 GB`** | **`19.4×` smaller** | `1,237 / 0` | **`12.69`** (`2.40×`) | `81.1` | `135.2` | `78.3%` | **`0.243 GB/tok`** (`-67%`) | `58.40` |
| **`16 GB` GPU** | `paged_p2` (`4.5 bpw`) | **`15.72 GB`** | **`0.242 GB`** | **`15.96 GB`** | **`14.7×` smaller** | `987 / 0` | **`7.43`** | `138.2` | `280.7` | `75.9%` | `0.486 GB/tok` | `52.60` (`3.9628`) |
| **`16 GB` GPU** | **`paged_prog_p1_p2`** | **`15.73 GB`** | **`0.242 GB`** | **`15.97 GB`** | **`14.7×` smaller** | `1,101 / 845` | **`9.20`** (`+24%`) | `107.8` | `222.3` | `75.6%` | **`0.347 GB/tok`** (`-29%`) | **`51.48`** (`3.9412`) |
| **`16 GB` GPU** | `paged_p1` (`2.5 bpw`) | **`15.73 GB`** | **`0.242 GB`** | **`15.97 GB`** | **`14.7×` smaller** | `1,776 / 0` | **`21.43`** (`2.88×`) | `47.1` | `81.5` | `90.2%` | **`0.110 GB/tok`** (`-77%`) | `58.40` (`4.0673`) |
| **`20 GB` GPU** | `paged_p2` (`4.5 bpw`) | **`19.62 GB`** | **`0.242 GB`** | **`19.87 GB`** | **`11.8×` smaller** | `1,286 / 0` | **`7.53`** | `127.8` | `254.3` | `79.7%` | `0.409 GB/tok` | `52.60` |
| **`20 GB` GPU** | **`paged_prog_p1_p2`** | **`19.63 GB`** | **`0.242 GB`** | **`19.87 GB`** | **`11.8×` smaller** | `1,434 / 1,101` | **`10.81`** (`+44%`) | `93.5` | `164.0` | `79.6%` | **`0.286 GB/tok`** (`-30%`) | **`51.48`** |
| **`20 GB` GPU** | `paged_p1` (`2.5 bpw`) | **`19.64 GB`** | **`0.242 GB`** | **`19.88 GB`** | **`11.8×` smaller** | `2,314 / 0` | **`33.36`** (`4.43×`) | `26.2` | `76.7` | **`93.9%`** | **`0.069 GB/tok`** (`-83%`) | `58.40` |

### Key Findings

1. **Progressive Bit-Plane Routing (`paged_prog_p1_p2`) Strictly Dominates Uniform `paged_p2` at Every Single VRAM Tier:**
   By allocating `62%` of the VRAM pool to base `s0` (`p1`) slots and `38%` to refinement `s1` (`p2`) slots—always guaranteeing `p2` for the Top-2 highest-weight experts while executing cold rank-3/4 tail experts at `p1` (`7.8 MB` instead of `14.0 MB`) and upgrading them to `p2` for free when already cached—HARP-Q delivers **`+24%` to `+44%` higher throughput** and **`25%–30%` less NVMe traffic** with **zero quality loss** (`mean_nll = 3.9412` vs `3.9628` for full `p2`, compared to `4.0673` for pure `p1`).
2. **True `4 GB` Small-PC Feasibility for a `116.8B` Frontier Model:**
   Inside **`4.15–4.16 GB` GPU VRAM + `0.242 GB` Host RAM (`4.40 GB` total PC memory — `53×` smaller than BF16, `14.9×` smaller than GGUF)**, `gpt-oss:120b` executes at **`2.85 tok/s` (`p2`) / `3.59 tok/s` (`prog_p1_p2`) / `5.06 tok/s` (`p1`)**, verifying `4,778–11,294` packets via hardware SSE4.2 CRC32C and catching a live 1-bit flip in `experts_s1.bin` with graceful fallback to `p1` (`zero_crash = true`).
3. **Live Warm `--serve-stdio` & OpenAI HTTP/SSE Serving (Zero Runtime Pip Dependencies):**
   Verified on bare `/usr/bin/python3` `3.14.4` (`numpy=False`, `torch=False`) at `--vram 12G` (`12.40 GB` VRAM + `0.242 GB` Host RAM):
   - English MoE systems prompt: `5.33 tok/s` (`64.5%` hit, `0.717 GB/tok`), coherent analysis → `final`.
   - Python `binary_search(arr, target)`: `4.94 tok/s` (`60.0%` hit, `0.807 GB/tok`), clean docstring & signature (including fixed `_` preservation in `gguf_tokenizer.py`).
   - Turkish quantization Q&A: `6.27 tok/s` (`71.5%` hit, `0.576 GB/tok`), coherent bilingual reasoning → Turkish `final`.
   - Live OpenAI `/v1/chat/completions` (`stream: true` SSE): `58` streamed chunks in `16.41 s`, `http_ok = true`.

---

## 4. Honest Boundaries & Limitations

- **TTFT on cold cache (`6.5–13.8 s` for a 41-token prompt):** Cold prefill touches many distinct experts across 36 layers before LFRU caches warm up; persistent warm sessions (`harpq serve` / `harpq chat`) retain the hot expert cache across turns.
- **RL-sharpened prose PPL magnitude (`51–58`):** `gpt-oss` is a Harmony-post-trained reasoning model whose exact official PyTorch FP32 GGUF PPL on raw scientific prose is `44.51` (`3.7957 nat`), matched within `0.0026 nat` by `HARP-Q HQGOE001`. This number must not be compared directly to pretrained base-LM WikiText PPLs (`5–9`).
- **Harmony channel text markers:** When `skip_special_tokens=True` strips `<|channel|>`/`<|message|>`/`<|end|>`, `gpt-oss`'s plain-text `analysis` and `final` labels remain inline; long answers require `max_tokens >= 160` to clear the reasoning trace into the `final` channel.
- **WSL2 VHDX vs bare NVMe:** All `O_DIRECT` numbers were measured on WSL2 virtualized ext4; bare-metal Linux Gen4/Gen5 NVMe is expected to improve miss-bound tiers further, while WSL2 figures are reported strictly as measured.
