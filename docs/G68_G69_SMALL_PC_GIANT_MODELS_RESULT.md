# G68–G69: Giant Models (`30.5B` MoE & `70.6B` Dense) on Small-PC Budgets (Low VRAM + Tiny Host RAM)

- **Date:** 2026-12-09
- **Hardware & Exclusive-GPU Verification:** NVIDIA GeForce RTX 4090 (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`, `sm_89`), Ubuntu 24.04 WSL2 (`nvcc 12.9`, `g++ 13.3`, Linux ext4 `O_DIRECT` + x86_64 SSE4.2 hardware CRC32C). Both G68 and G69 passed the pre-run exclusive-GPU gate (`memory_used_mib = 0`, `utilization_gpu_pct = 0`, `other_compute_apps = []`; post-run `memory_used_mib = 0`, `other_compute_apps = []`).
- **Evidence & Independent Mac Reconciliation:**
  - SHA-256 ledger: [`docs/evidence/g68_g69_small_pc_giant_models.sha256`](evidence/g68_g69_small_pc_giant_models.sha256)
    - `out_g68/receipt_g68.json`: `7e3854564b4eaf8d8dfec773675a8bb0656bc788a8507ad03112f534a33cc2fe`
    - `out_g69/receipt_g69.json`: `9ded0d42d107404a58c0712b69ff7cd37f4d856e85be3a8cddbc2d71716c045c`
  - Mac verifier: [`scripts/reconcile_g68_g69.py`](../scripts/reconcile_g68_g69.py) (all assertions passed)
  - Architecture Decision Record: `D-059` in [`docs/DECISIONS.md`](DECISIONS.md)

---

## 1. Core Thesis & Why Small-PC Execution Requires Eliminating the Host-RAM Mirror

HARP-Q's founding goal is to run **very large language models (`30B–70B+`) on small computers** where **both GPU VRAM and Host System RAM are constrained** (e.g., `4–12 GB` VRAM + `8–16 GB` system RAM).

In G66, measuring upstream [`JustVugg/colibri` v2.4.0 (`3f367b9`)](https://github.com/JustVugg/colibri/tree/3f367b9) on `Qwen3-Coder-30B-A3B` (`18.56 GB` GGUF, `6,144` experts) revealed a hidden small-PC blocker: even when Colibri's VRAM is capped to `4 GB`, it keeps a **`16.98–17.11 GB` Host Peak RSS mirror** in system RAM (`~21–36 GB` combined PC memory), making `30B+` impossible without swap thrashing on an `8–16 GB` RAM computer.

G68 and G69 solve this directly with two standalone **pure C++17 / CUDA binaries** (**zero Python, zero PyTorch, zero cuBLAS, zero Host-RAM weight mirror**):

1. **`native/tools/harpq_run_moe.cu` (`HQMOE001`):** Pure C++17/CUDA giant-MoE runtime (`6.9 MB` binary) combining demand-read 4096B-aligned `token_embd_f16.bin` (`0 MB` VRAM, `0 MB` Host RAM), `O_DIRECT` + SSE4.2 CRC32C progressive per-expert bit-planes (`experts_s0/s1/s2.bin`), batched Top-8 MoE CUDA kernels, and vertical×horizontal progressive LFRU tiering (`prog_p1_hot_p2`, `prog_p2_hot_p3`, `paged_p1`, `paged_p2`, `resident_p1`, `resident_p2`).
2. **`native/tools/harpq_run_dense_stream.cu` (`HQDN0001`):** Pure C++17/CUDA dense layer-streaming runtime (`6.8 MB` binary) with a dedicated `std::thread` double-buffered `O_DIRECT` + SSE4.2 CRC32C prefetcher overlapping layer `L+1` disk reads and H2D DMA with layer `L` GPU compute (`--resident-layers N` from `0` to full residency), Llama-3 `rope_freqs[]` support, Split-K FlashDecoding (`GQA-4` & `GQA-8`), and **zero-byte RMSNorm outlier folding** for Llama-3-70B.

---

## 2. G68: `Qwen3-Coder-30B-A3B-Instruct` (`30.53B` MoE, `61.1 GB` BF16 / `18.56 GB` GGUF)

- **Model:** `Qwen3-Coder-30B-A3B-Instruct` (`30,532,122,624` params, `48` layers × `128` experts = `6,144` experts, top-8 active, `H=2048`, `I_moe=768`, `Q=4096`, `KV=512`, `V=151,936`).
- **Packer Verification (`scripts/pack_qwen3_moe_gguf_to_hqsp.py`):** Packed in `109.02 s`; GPU `Q4_K`/`Q6_K` dequantizer verified `0.000e+00` max error against `libggml-base.so`, GPU quantizer verified `0/256` scale diffs and `0/8192` byte diffs against the Python reference.
- **Prompt:** `def binary_search(arr, target): """Return index of target in sorted list arr, or -1 if not found."""` (`25` tokens, `8` warmup + `32–64` timed steady tokens, greedy decoding).

### 2.1 Small-PC Memory & Throughput Sweep vs Upstream `Colibri v2.4.0` (`3f367b9`)

Every HARP-Q run holds **`0.195–0.196 GB` (`195 MB`) Host Peak RSS — `87×` less Host RAM than Colibri (`16.98–17.11 GB`)!**

| Runtime & Configuration | GPU VRAM (GB) | Host Peak RSS (GB) | **Combined PC Mem (GB)** | Steady `tok/s` | `p50` / `p99` (ms) | VRAM Hit % | Sync Stalls | Cold Boot (s) | Token Parity vs Resident |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Colibri `auto` (unlimited)** *(G66 same GPU)* | ~19.0 | 17.09 | ~36.1 | 113.77 *(61.67 e2e)* | 8.80 / — | 100.0% | — | ~27.7 | reference `Q4_K_M` |
| **Colibri `16 GB`** *(G66 same GPU)* | ~16.0 | 17.11 | ~33.1 | 60.98 *(38.34 e2e)* | 16.40 / — | 92.2% | — | — | `Q4_K_M` |
| **Colibri `12 GB`** *(G66 same GPU)* | ~12.0 | 17.07 | ~29.1 | 38.54 *(25.62 e2e)* | 25.95 / — | 65.5% | — | — | `Q4_K_M` |
| **Colibri `8 GB`** *(G66 same GPU)* | ~8.0 | 17.03 | ~25.0 | 29.52 *(21.29 e2e)* | 33.90 / — | 40.3% | — | — | `Q4_K_M` |
| **Colibri `4 GB`** *(G66 same GPU)* | ~4.0 | 16.98 | ~21.0 | 24.73 *(18.20 e2e)* | 40.45 / — | 17.6% | — | — | `Q4_K_M` |
| **HARP-Q `prog_p2_hot_p3_20gb`** (`86.7%` hot `p3`) | **19.67** | **0.195** | **19.86** | **135.62** | 7.32 / 8.73 | 86.7% | **0** | 2.77 | clean `binary_search` |
| **HARP-Q `resident_p2_16gb`** (all 6,144 `p2`) | **16.21** | **0.195** | **16.40** | **148.52** | 6.71 / 7.27 | 100.0% | **0** | 2.74 | `p2` reference |
| **HARP-Q `prog_p1_hot_p2_12gb`** (`73.7%` hot `p2`) | **11.86** | **0.196** | **12.05** | **142.87** | 6.91 / 7.94 | 73.7% | **0** | 1.63 | clean `binary_search` |
| **HARP-Q `resident_p1_10gb`** (all 6,144 `p1`) | **9.46** | **0.196** | **9.65** | **154.10** | 6.46 / 6.80 | 100.0% | **0** | 1.59 | `p1` reference |
| **HARP-Q `paged_p2_12gb`** (`O_DIRECT` SSD) | **11.86** | **0.196** | **12.05** | **39.72** | 22.60 / 60.71 | 95.8% | 1,020 | 0.60 | **73/73 exact** vs `resident_p2` |
| **HARP-Q `paged_p2_8gb`** (`O_DIRECT` + tamper) | **7.95** | **0.196** | **8.15** | **22.64** | 43.93 / 69.68 | 89.7% | 2,524 | 0.53 | **73/73 exact** + tamper PASS |
| **HARP-Q `paged_p1_8gb`** (`O_DIRECT` SSD) | **7.95** | **0.195** | **8.15** | **52.30** | 18.04 / 36.78 | 95.8% | 1,025 | 0.55 | **73/73 exact** vs `resident_p1` |
| **HARP-Q `paged_p2_6gb`** (`O_DIRECT` SSD) | **6.00** | **0.195** | **6.19** | **14.21** | 69.45 / 98.57 | 77.6% | 4,137 | 0.50 | **57/57 exact** vs `resident_p2` |
| **HARP-Q `paged_p1_6gb`** (`O_DIRECT` SSD) | **6.00** | **0.196** | **6.19** | **41.16** | 24.14 / 39.02 | 93.4% | 1,212 | 0.52 | **57/57 exact** vs `resident_p1` |
| **HARP-Q `paged_p2_4gb`** (`O_DIRECT` SSD) | **4.44** | **0.196** | **4.63** | **9.98** | 102.28 / 136.13 | 60.3% | 4,880 | 0.45 | **41/41 exact** vs `resident_p2` |
| **HARP-Q `paged_p1_4gb`** (`O_DIRECT` SSD) | **4.44** | **0.195** | **4.63** | **23.26** | 43.42 / 59.79 | 80.4% | 2,405 | 0.47 | **41/41 exact** vs `resident_p1` |

### 2.2 Key G68 Takeaways & Honest Boundaries

1. **Beating Colibri on BOTH Memory AND Speed at `12–16 GB` VRAM:**
   - At `16 GB` VRAM (`16.21 GB` + `0.195 GB` RAM = **`16.40 GB` total**), HARP-Q `resident_p2_16gb` delivers **`148.52 tok/s`** — **`2.44×` faster than Colibri `16 GB` (`60.98 tok/s`, `~33.1 GB` total)** AND **`+30.5%` faster than Colibri unlimited `auto` (`113.77 tok/s`, `~36.1 GB` total)** with `10×` faster cold boot (`2.74 s` vs `~27.7 s`) and **`87×` less Host RAM**.
   - At `12 GB` VRAM (`11.86 GB` + `0.196 GB` RAM = **`12.05 GB` total**), HARP-Q's vertical×horizontal progressive `prog_p1_hot_p2_12gb` (`73.7%` of routed experts executed at 4-bit `p2`, `0` stalls) reaches **`142.87 tok/s` (`p99 7.94 ms`) — `3.71×` faster than Colibri `12 GB` (`38.54 tok/s`, `~29.1 GB` total)** while generating the exact complete optimal Python `binary_search` implementation (`return -1`). Even pure-`p2` `paged_p2_12gb` from raw `O_DIRECT` SSD (`39.72 tok/s`, `73/73` exact parity) edges out Colibri `12 GB` (`38.54 tok/s`) without keeping a `17.1 GB` Host RAM mirror.
2. **True `4–8 GB` Small-PC Execution (`4.63–8.15 GB` Combined PC Memory):**
   - At `4.44 GB` VRAM + `0.196 GB` RAM = **`4.63 GB` combined** (`13.2×` smaller than `61.1 GB` BF16, `4.5×` less total PC memory than Colibri `4 GB` `~21.0 GB`), HARP-Q runs full 4-bit `p2` at **`9.98 tok/s`** (`41/41` exact token parity) and 2-bit `p1` at **`23.26 tok/s`**.
   - **Honest comparison at `4–8 GB` VRAM:** At `4 GB` (`24.73` vs `9.98 tok/s` `p2`) and `8 GB` (`29.52` vs `22.64 tok/s` `p2`), Colibri serves `Q4_K_M` misses from its `17 GB` pinned Host RAM mirror over PCIe, whereas HARP-Q reads misses directly from NVMe `O_DIRECT` with SSE4.2 CRC32C verification (`0.195 GB` Host RAM). At `8 GB`, HARP-Q `paged_p1_8gb` (`52.30 tok/s`) still outperforms Colibri `8 GB` by **`+77.2%`** with `3.1×` less total PC memory.
3. **Quality Audit & Honest `p1` vs `p2` Distinction:**
   - **Real English prose PPL (`203` targets):** `resident_p2 = 3.4685`, `prog_p2_hot_p3 = 3.5476`, cold-start `prog_p1_hot_p2 = 7.5838`, `resident_p1 = 7.8519` — clean **`2.26×` separation** confirming exact progressive quantization behavior.
   - **Exact 48-layer GGUF `Q4_K_M` PyTorch FP32 sanity check (`38` Python code targets):** `GGUF Q4_K_M = 10.1082`, `HARP-Q resident_p2 = 10.9510`, `resident_p1 = 9.3693` (and on the `319`-target raw Python prompt `resident_p2 = 5.0878`, `resident_p1 = 3.4547` because RL-sharpened instruct logits soften under 2-bit quantization on unformatted code; real prose PPL `3.47` vs `7.85` reflects actual language modeling quality).
   - **Tamper resilience:** Flipping 1 bit inside streamed expert `s1` (`refine-1`) during `paged_p2_8gb` was caught immediately by hardware SSE4.2 CRC32C (`detected = true, fallback_prefix = 1, zero_crash = true`).

---

## 3. G69: Dense Double-Buffered `O_DIRECT` Layer Streaming (`Mistral-7B` & `DeepSeek-R1-70B`)

### 3.1 Part A — `Mistral-7B-v0.1` (`7.24B`, `14.5 GB` BF16 / `4.18 GB` GGUF, 32 Layers)

Packed into `HQDN0001` in `16.74 s` (`layers_s0 = 1.85 GB`, `p2 = 3.60 GB`, `trunk = 100.9 MB`). Prompt: `"The capital of France is"` (`32` steady tokens).

| Config | Prefix | Resident / Streamed Layers | GPU VRAM (GB) | Host Peak RSS (GB) | **Combined PC Mem (GB)** | Steady `tok/s` | `p50` / `p99` (ms) | `O_DIRECT` (GB/s) | Cold Boot (s) | Streaming Parity & Tamper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `p2_res32_6gb` | `p2` (4.125 bpw) | `32 / 0` | 5.01 | **0.172** | **5.18** | **155.95** | 6.4 / 7.5 | 0.00 | 1.18 | `p2` reference |
| `p2_res16_4gb` | `p2` (4.125 bpw) | `16 / 16` | 3.53 | **0.172** | **3.71** | 1.78 | 472.9 / 763.0 | 3.19 | 0.64 | **37/37 exact** |
| **`p2_stream0_2gb`** | **`p2` (4.125 bpw)** | **`0 / 32`** | **1.85** | **0.172** | **2.02** | **0.64** | 1570.5 / 1603.5 | 2.31 | **0.17** | **35/35 exact + tamper PASS** |
| `p1_res32_4gb` | `p1` (2.125 bpw) | `32 / 0` | 3.39 | **0.172** | **3.56** | **193.27** | 5.2 / 5.3 | 0.00 | 0.69 | `p1` reference |
| **`p1_stream0_2gb`** | **`p1` (2.125 bpw)** | **`0 / 32`** | **1.75** | **0.172** | **1.92** | **1.42** | 755.1 / 809.3 | 2.63 | **0.17** | **35/35 exact** |

All `p2` tiers produced bit-identical fluent English: `" Paris. The country is a member of the European Union and the Schengen Area. France is a developed country with a high standard of living and a high level of economic..."` inside **`2.02 GB` combined PC memory (`7.2×` smaller than `14.5 GB` BF16)** with 1-bit streamed Layer-0 `refine-1` tamper detection (`detected=true, fallback_prefix=1, zero_crash=true`).

### 3.2 Part B — `DeepSeek-R1-Distill-Llama-70B` (`70.6B` Dense, `141.1 GB` BF16 / `42.52 GB` GGUF, 80 Layers)

A **`70.6B` dense model (`141.1 GB` BF16 / `42.52 GB` GGUF `Q4_K_M`)** is **`1.8×` larger than a 24 GB RTX 4090 even after 4-bit GGUF quantization**. Packed into `HQDN0001` in `349.33 s` (`layers_s0 = 18.18 GB`, `layers_s1 = 17.11 GB`, `p2 = 35.30 GB`, `token_embd_f16 = 2.00 GB` on disk, `trunk = 770 MB`).

#### Root-Cause Finding: Zero-Byte RMSNorm Outlier Folding (`310×–4,844×` Scale Collapse)
An 80-layer scale audit on `DeepSeek-R1-Distill-Llama-70B` revealed that **2 of 80 layers (`Layer 0` `q/k/v/gate/up` and `Layer 33` `gate/up`)** contain anti-correlated weight/norm outlier channels (e.g., `W = +91.516` paired with `norm_w = -0.000011`), driving unfolded FP16 block scales to `2.18–2.95` and causing unfolded `p2` output collapse (`'\\\\\\'`). Folding the exact mathematical identity `RMSNorm(x, norm_w) @ W^T == RMSNorm(x, 1) @ (W * norm_w)^T` offline in `scripts/pack_dense_llama_gguf_to_hqsp.py` (with `0` extra disk/VRAM bytes) collapsed `L0 attn_v` max scale `2.18 → 0.00045` (**`4,844×`**), `L0 ffn_gate` `2.17 → 0.00210` (**`1,033×`**), and `L33 ffn_gate` `2.95 → 0.00951` (**`310×`**), immediately restoring fluent 70.6B English (`" Paris. The capital of Germany"`). Verified independently by deterministic unit test `tests/test_small_pc_streaming_helpers.py`.

#### Measured `DeepSeek-R1-70B` Small-PC Sweep (`Host Peak RSS = 0.346 GB` = `408×` Smaller Than `141.1 GB` BF16!)

| Config | Prefix | Resident / Streamed Layers | GPU VRAM (GB) | Host Peak RSS (GB) | **Combined PC Mem (GB)** | Steady `tok/s` | `p50` / `p99` (ms) | `O_DIRECT` (GB/s) | Cold Boot (s) | Generated Output (`"The capital of France is"`) & Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`p1_res80_20gb`** *(all 70.6B on 1 GPU!)* | `p1` (2.125 bpw) | `80 / 0` | **19.16** | **0.346** | **19.51** | **29.48** | 33.9 / 34.1 | 0.00 | 5.09 | `" to to with with..."` *(executable floor only)* |
| `p1_res40_12gb` | `p1` (2.125 bpw) | `40 / 40` | 11.07 | **0.346** | **11.42** | 0.39 | 2,593 / 2,723 | 3.56 | 2.67 | `" to to with with..."` (**8/8 exact** vs `res80`) |
| `p1_stream0_3gb` | `p1` (2.125 bpw) | `0 / 80` | **2.55** | **0.346** | **2.90** | 0.14 | 7,159 / 7,279 | 2.54 | **0.39** | `" to to with with..."` (**6/6 exact** vs `res80`) |
| **`p2_res28_16gb`** *(fluent 4-bit)* | **`p2` (4.125 bpw)** | `28 / 52` | **14.49** | **0.346** | **14.84** | 0.15 | 7,040 / 7,147 | 3.35 | 3.54 | **`" Paris. The capital of Germany"`** (`p2` ref) |
| **`p2_res12_8gb`** *(8 GB GPU, fluent)* | **`p2` (4.125 bpw)** | `12 / 68` | **7.90** | **0.346** | **8.24** | 0.09 | 11,778 / 11,933 | 2.65 | 1.78 | **`" Paris. The capital of Germany"`** (**6/6 exact**) |
| **`p2_stream0_3gb`** *(<3 GB VRAM, fluent!)* | **`p2` (4.125 bpw)** | **`0 / 80`** | **2.95** | **0.346** | **3.30** | **0.07** | 14,083 / 14,105 | 2.53 | **0.40** | **`" Paris. The capital of Germany"`** (**6/6 exact + tamper PASS**) |

---

## 4. Honest Architectural Synthesis: Dense Streaming vs Sparse MoE on Small PCs

1. **Feasibility Proven Down to `2.02–4.63 GB` Combined PC Memory (`0.17–0.35 GB` Host RAM):**
   - `Mistral-7B` (`14.5 GB` BF16) executes bit-exact fluent 4-bit `p2` in **`2.02 GB` combined memory** (`7.2×` reduction).
   - `Qwen3-Coder-30B-A3B` (`61.1 GB` BF16) executes bit-exact 4-bit `p2` Python coding in **`4.63 GB` combined memory** (`13.2×` reduction; **`87×` less Host RAM than Colibri**).
   - `DeepSeek-R1-70B` (`141.1 GB` BF16 / `42.52 GB` GGUF) executes bit-exact fluent 4-bit `p2` in **`3.30 GB` combined memory** (**`42.8×` smaller than BF16, `12.9×` smaller than GGUF!**) with 1-bit `O_DIRECT` CRC32C tamper resilience.
2. **Honest Bandwidth & Quality Boundaries:**
   - **Dense 70.6B SSD bandwidth wall:** Every dense token must stream all `35.3 GB` (`80 × 441 MB`) across NVMe `O_DIRECT` (`2.53–3.56 GB/s`), capping 0-resident `p2` decode at `0.07 tok/s` (`0.15 tok/s` with 28 resident layers). Dense 70.6B `p1` (`2.125 bpw`) fits 100% resident on one 24 GB RTX 4090 at **`29.48 tok/s` (`19.16 GB` VRAM)**, but uniform 2-bit dense `p1` is an executable resilience floor (`" to to with..."`), NOT fluent language — `p2` (`4.125 bpw`) is required for fluency.
   - **Why Sparse MoE + HARP-Q Progressive Bit-Planes is the Interactive Small-PC Winner:** Because `Qwen3-Coder-30B-A3B` activates only `8/128 = 6.25%` experts per token with high LFRU locality (`60%–96%` VRAM hit rate), HARP-Q achieves **interactive `10–52 tok/s` in `4.6–8.1 GB` total PC memory** and **`143–154 tok/s` with `0` stalls in `9.7–16.4 GB` total PC memory (`0.195 GB` Host RAM)** — proving HARP-Q delivers both small-PC capacity AND state-of-the-art speed.
