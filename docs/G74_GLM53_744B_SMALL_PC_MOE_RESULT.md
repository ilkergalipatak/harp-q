# G74 — Frontier `744B` Absorbed-MLA MoE (`GLM-5.3`, `1.488 TB` BF16) on Consumer `16 / 24 GB` VRAM + `0.269 GB` Host RAM (Zero Host-RAM Mirror)

- **Date:** 2026-12-11
- **Status:** **PASSED (`G74 · GEÇTİ`)** — Sealed on exclusive `0 MiB / 0%` NVIDIA GeForce RTX 4090 GPU 0 (`sm_89`, `24,564 MiB`), native WSL2 ext4 `O_DIRECT` + SSE4.2 CRC32C, reconciled on Mac via [`scripts/reconcile_g74.py`](../scripts/reconcile_g74.py).
- **Sealed SHA-256 Ledger:** [`docs/evidence/g74_glm53_744b_small_pc_moe.sha256`](evidence/g74_glm53_744b_small_pc_moe.sha256) (`7bd8ef056f8cbfb9f168d2709cb53df146fdc87d167937528e9778b1426f7030`)
- **Architecture Decision Record:** `D-064` in [`docs/DECISIONS.md`](DECISIONS.md)
- **Implementation:** [`scripts/pack_glm5_moe_gguf_to_hqsp.py`](../scripts/pack_glm5_moe_gguf_to_hqsp.py), [`native/tools/harpq_run_glm5.cu`](../native/tools/harpq_run_glm5.cu), [`scripts/verify_glm5_parity.py`](../scripts/verify_glm5_parity.py), [`tests/test_glm5_small_pc.py`](../tests/test_glm5_small_pc.py)

---

## 1. Objective & Hardware Protocol

Zhipu's **`GLM-5.3`** (`744B` total parameters, `40B` active, `78` layers = `3` dense + `75` MoE × (`1` shared + `256` routed experts) = **`19,200` routed experts**, Top-8 sigmoid + `exp_probs_b` routing with `routed_scale = 2.5`, Multi-Head Latent Attention `64` heads, `q_lora=2048`, `kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `v_head=256`, `154,880` vocab, no MTP head) occupies **`1,488 GB` in BF16** (`62×` larger than a 24 GB GPU) and **`365.31 GB`** across 9 shards in `unsloth/GLM-5.3-GGUF` (`UD-IQ4_XS`).

Conventional CPU/SSD offloaders mirror hundreds of gigabytes into Host System RAM. G74 proves that HARP-Q's **`HQGLM001`** format and pure C++17/CUDA standalone runtime **`harpq_run_glm5`** (`6.9 MB` binary, zero Python, zero PyTorch, zero cuBLAS, **zero Host-RAM weight mirror**) execute the full `744B` model inside **strictly `< 16 GB` VRAM (`15.49 GB`) and `24 GB` VRAM (`23.24 GB`)** while holding Linux `VmHWM` Host Peak RSS flat at **`0.269–0.270 GB`** (**`5,530×` smaller than `1.488 TB` BF16**, **`1,355×` smaller than `365.3 GB` GGUF**).

- **Exclusive GPU 0 Verification (`nvidia_smi_pre.csv` / `nvidia_smi_post.csv`):**
  - Pre-check: `GPU 0 (GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8) NVIDIA GeForce RTX 4090: 0 MiB / 24564 MiB, 0 % util, 46 °C`.
  - Post-check: `0 MiB / 24564 MiB, 1 % util, 49 °C`.
- **Full `744B` Pack (`HQGLM001` on WSL2 ext4, `pack_seconds = 2,652.53 s` = `44.2 min`):**
  - `trunk_glm5.bin`: `10.17 GB` (`10,166,050,816 B`, `1,166` CRC32C-verified sections covering 78 MLA blocks, 3 dense MLPs, 75 shared experts, routers, norms, and `lm_head`).
  - `token_embd_f16.bin`: `1.90 GB` (`1,903,165,440 B`, exact `12,288 B`/row = `3 × 4096 B` demand-read via `O_DIRECT` → **`0 MB` VRAM & `0 MB` Host RAM**).
  - `experts_s0.bin`: `192.60 GB` (`19,200 × 10.031 MB` aligned base `p1` packets).
  - `experts_s1.bin`: `181.27 GB` (`19,200 × 9.441 MB` aligned refine-1 `p2` packets).
  - Compressed absorbed-MLA KV cache (`[78, 2048, 576]` FP16): **`184 MB`** total VRAM for all 78 layers at 2,048 context.
  - `verify_model_pack` (`native_sse42` CRC32C): `verified = true`, `1,166` trunk sections + `66` sampled packets, `0` errors, `0` warnings.

---

## 2. Pre-Gate Mathematical Parity Verification (`scripts/verify_glm5_parity.py`)

Before running the full 9-shard `744B` model, `HQGLM001` and `harpq_run_glm5` passed strict mathematical parity on RTX 4090:

- **Absorbed-MLA NumPy Reference vs Official HuggingFace (`transformers 5.8.1` `GlmMoeDsaForCausalLM`, `eager`):** `max_abs_err = 2.345e-05`.
- **CUDA `harpq_run_glm5 resident_p2` vs FP32 Reference (`NORM-RoPE=1` & `NEOX-RoPE=0`):** `cos_sim = 0.998352`, `rmse = 0.01570`, exact top-1 match (`184 == 184`).
- **Paged Exactness, Determinism & Tamper Resilience:** `paged_p2` (forced 1 MB expert pool, 15 evictions) matched `resident_p2` to **`0.000e+00` bit-exact**; `5/5` repeated runs matched **`0.000e+00` bit-exact**; `--serve-stdio` JSONL matched CLI decode `5/5` tokens; 1-bit CRC32C tamper injection aborted/fell back cleanly on both `paged_p2` and `paged_prog_p1_p2`.
- **GPU Packer Self-Test on Full 744B Run:** `scale_diffs = 0/256, stage_byte_diffs = [0, 0, 0, 0]`.

---

## 3. Main Live Result: `GLM-5.3 (744B)` Across `<16 GB`, `16 GB`, and `24 GB` VRAM

Across all 9 timed runs on exclusive RTX 4090 GPU 0 (`15.49–23.24 GB` VRAM), Host Peak RSS remained locked at **`0.269–0.270 GB`** (`0` Host-RAM weight mirroring), **`p2` achieved `3/3` (`100%`) bit-exact token parity** across all three VRAM tiers (`15.5 GB == 16.2 GB == 23.2 GB`), **`p1` achieved `3/3` (`100%`) bit-exact parity**, and all 4 live 1-bit CRC32C tamper injections (`paged_p2` and `paged_prog_p1_p2` at both `15.5 GB` and `16.2 GB`) were caught cleanly with graceful fallback to `p1` (`zero_crash = true`):

| GPU Tier (Expert Pool) | Mode | Actual VRAM | Host RSS (`VmHWM`) | Combined PC Mem | vs `1,488 GB` BF16 | Slots (`s0 / s1`) | Steady `tok/s` | `p50` / `p99` (`ms`) | VRAM Hit | `O_DIRECT` SSD | BOS PPL (`64`t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strict `<16 GB` (`3.25 GB`)** | `paged_p2` (`4.125 bpw`) | **`15.50 GB`** | **`0.269 GB`** | **`15.76 GB`** | **`94.4×` smaller** | `179 / 0` | **`0.469`** | `2149.7 / 2239.5` | `9.9%` | `10.522 GB/tok` | `121.79` (`4.8023`) |
| **Strict `<16 GB` (`3.25 GB`)** | **`paged_prog_p1_p2`** | **`15.49 GB`** | **`0.270 GB`** | **`15.76 GB`** | **`94.4×` smaller** | `215 / 140` | **`0.627`** (`+33.7%`) | `1537.1 / 1800.4` | `11.1%` | **`7.636 GB/tok`** (`-27.4%`) | **`108.14`** (`4.6834`) |
| **Strict `<16 GB` (`3.25 GB`)** | `paged_p1` (`2.125 bpw`) | **`15.50 GB`** | **`0.270 GB`** | **`15.77 GB`** | **`94.4×` smaller** | `348 / 0` | **`0.883`** (`1.88×`) | `1118.2 / 1327.0` | `14.8%` | **`5.127 GB/tok`** (`-51.3%`) | `186.31` (`5.2274`) |
| **`16 GB` (`4.00 GB`)** | `paged_p2` | `16.24 GB` | `0.270 GB` | `16.51 GB` | `90.1×` smaller | `220 / 0` | `0.484` | `2085.3 / 2208.3` | `12.1%` | `10.272 GB/tok` | `121.79` |
| **`16 GB` (`4.00 GB`)** | **`paged_prog_p1_p2`** | `16.24 GB` | `0.269 GB` | `16.51 GB` | `90.1×` smaller | `265 / 172` | **`0.647`** (`+33.7%`) | `1514.3 / 1719.9` | `13.4%` | **`7.369 GB/tok`** (`-28.3%`) | **`108.14`** |
| **`16 GB` (`4.00 GB`)** | `paged_p1` | `16.25 GB` | `0.269 GB` | `16.52 GB` | `90.1×` smaller | `428 / 0` | **`0.917`** (`1.90×`) | `1074.6 / 1240.0` | `17.7%` | **`4.952 GB/tok`** (`-51.8%`) | `186.31` |
| **`24 GB` (`11.00 GB`)** | `paged_p2` | **`23.24 GB`** | **`0.269 GB`** | **`23.51 GB`** | **`63.3×` smaller** | `606 / 0` | **`0.580`** | `1708.1 / 1931.8` | `28.6%` | `8.340 GB/tok` | `121.79` (`4.8023`) |
| **`24 GB` (`11.00 GB`)** | **`paged_prog_p1_p2`** | **`23.24 GB`** | **`0.270 GB`** | **`23.51 GB`** | **`63.3×` smaller** | `730 / 475` | **`0.782`** (`+34.8%`) | `1266.5 / 1434.0` | `28.9%` | **`5.924 GB/tok`** (`-29.0%`) | **`108.14`** (`4.6834`) |
| **`24 GB` (`11.00 GB`)** | `paged_p1` | **`23.24 GB`** | **`0.269 GB`** | **`23.51 GB`** | **`63.3×` smaller** | `1,177 / 0` | **`1.143`** (`1.97×`) | `881.8 / 1012.9` | `36.6%` | **`3.816 GB/tok`** (`-54.2%`) | `186.31` (`5.2274`) |

### Decoded Live `744B` Outputs & Warm `--serve-stdio` Verification (`15.49 GB` VRAM + `0.270 GB` Host RAM)

- **Systems reasoning prompt (inside `<think>`, exact 16-token greedy continuation):**
  - `paged_p2` (`15.5 GB`, `16.2 GB`, and `23.2 GB` — **bit-exact identical**): `"Mixture of Experts: sparse activation — only a few experts active per token, so total parameters"`
  - `paged_prog_p1_p2` (`23.2 GB`): `"MoE: sparse activation — only a few experts active per token, so compute/memory per token"`
  - `paged_prog_p1_p2` (`15.5 GB`): `"Explain MoE sparsity: only a few experts activated per token, so only active parameters"`
  - `paged_p1` (`15.5 GB`, `16.2 GB`, and `23.2 GB` — **bit-exact identical**): `"**Mixture-of-Experts (MoE)** with a quick, concise explanation of how it"`
- **Live Persistent `--serve-stdio` JSONL (`15.49 GB` VRAM + `0.270 GB` Host RAM, `3.80 s` cold trunk boot, direct `</think>` answers):**
  - **English (`en_direct`):** `"What is the capital of France? Answer in one short sentence."` → **`"The capital of France is Paris."`** (`finish_reason = stop`, `0.506 tok/s`, `hit = 5.71%`).
  - **Turkish (`tr_direct`, exact UTF-8):** `"Turkiyenin baskenti neresidir? Tek kisa cumle ile cevapla."` → **`"Türkiye'nin başkenti Ankara'dır."`** (`finish_reason = stop`, `0.571 tok/s`, `hit = 10.11%`).

---

## 4. Key Takeaways & Honest Boundaries

1. **Progressive Split-Pool Routing (`paged_prog_p1_p2`) Strictly Dominates Uniform `paged_p2` Even at `744B` Scale:**
   Keeping Top-4 routed experts at `4.125 bpw` (`p2`) and cold rank-5..8 tail experts at `2.125 bpw` (`p1`) improves steady throughput by **`+33.7%` to `+34.8%`** (`0.469 → 0.627 tok/s` under `16 GB`; `0.580 → 0.782 tok/s` at `24 GB`), cuts NVMe `O_DIRECT` traffic by **`27.4%` to `29.0%`**, and lowers held-out BOS-prefixed prose PPL (`108.14` vs `121.79` for `p2`, `186.31` for `p1`).
2. **True `< 16 GB` Combined PC Memory for a `744B` Model (`94.4×` Smaller Than BF16):**
   Total combined memory (`15.49 GB` VRAM + `0.270 GB` Host RAM = **`15.76 GB`**) eliminates the `400+ GB` Host-RAM mirror required by conventional offloaders while verifying `6,087–17,292` `O_DIRECT` packets per run via hardware SSE4.2 CRC32C.
3. **Honest Storage & Architectural Boundaries:**
   - **NVMe I/O ceiling & cold TTFT:** Because `GLM-5.3` activates `600` experts/token (`75` MoE layers × Top-8), cold 40-token prefill takes `43.7–88.7 s` (`45.4–58.3 s` for 27–35 token direct turns) and steady decode over WSL2 VHDX (~`5.0 GB/s` sustained across 8 `O_DIRECT` threads) sits at `0.47–1.14 tok/s`. Bare-metal PCIe Gen5 NVMe (`12–14 GB/s`) or multi-NVMe RAID0 scales steady decode proportionally.
   - **Instruct/reasoning prose PPL magnitude (`108–186`):** Raw non-chat prose starting from `[gMASK]<sop>` yields high absolute PPL on an RL-sharpened reasoning model (un-BOS'd: `130.07 / 120.16 / 271.44`; BOS-prefixed: `121.79 / 108.14 / 186.31`); relative ordering across `paged_prog_p1_p2 < paged_p2 < paged_p1` is consistent in both evaluations.
   - **v1 scope exclusions:** `HQGLM001` omits the optional Multi-Token Prediction head (`blk.78.*`) and DSA lightning indexer (`*.indexer.*`), matching Colibri's no-MTP baseline scope.
