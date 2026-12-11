# G75 — GLM-5.3 (744B) Batched MoE Prefill, Native `blk.78` MTP Sidecar (`HQMTP001`), and 4× RTX 4090 Full Layer-Pipeline

## Executive Summary

Building directly on the sealed `G74` `HQGLM001` baseline (`385.94 GB` pack, `15.49 GB` VRAM + `0.270 GB` Host RAM), **`G75`** delivers three orthogonal throughput and latency breakthroughs on the real **`744B` `unsloth/GLM-5.3-GGUF` (`UD-IQ4_XS`)** model while maintaining **ZERO Host-RAM weight mirroring (`0.267–0.555 GB` Host Peak RSS — `2,680×–5,570×` smaller than `1,488 GB` BF16!)**:

1. **`G75-A` — Layer-by-Layer Batched MoE Prefill (`step_batch`, `--batch-prefill`):**
   - Groups all `B × top_k` routed activations per layer by unique `expert_id` and streams each unique expert from NVMe (`O_DIRECT` + SSE4.2 CRC32C) **once** for the entire prompt chunk.
   - On strict **`<16 GB` single GPU (`15.75–15.77 GB` VRAM, `0.267 GB` Host RAM)** for the 40-token benchmark prompt:
     - `paged_p2`: TTFT **`88.71 s → 31.72 s` (`2.80×` faster)**, prefill SSD `150.52 GB` (vs `~420 GB` sequential).
     - `paged_prog_p1_p2`: TTFT **`66.85 s → 26.47 s` (`2.53×` faster)**, prefill SSD `120.69 GB`.
     - `paged_p1`: TTFT **`43.62 s → 18.60 s` (`2.35×` faster)**, prefill SSD `76.79 GB`.

2. **`G75-C` — 4× RTX 4090 Full Layer-Pipeline (`DevStageCtx`, `--peer-gpus 1,2,3`):**
   - Shards both the `10.17 GB` trunk (MLA + KV cache + routers + shared experts) and all `75` MoE layers contiguously across all 4 GPUs (`4` pipeline handoffs of `24 KB` per token, `~72–75 GB` combined L1 local expert VRAM, **`0.518 GB` Host RAM**).
   - Eliminates both WDDM weight-shuttling (`0.290 tok/s`) and per-layer WDDM GPU ping-pong (`128` switches/tok → `4` switches/tok):
     - `paged_p2` (`3,997` L1 slots): **`0.728 tok/s`** (`L1 = 68.6%`, `O_DIRECT = 3.665 GB/tok` = `3.05×` less SSD than `<16 GB`).
     - `paged_prog_p1_p2` (`4,812 s0 / 3,132 s1` L1 slots): **`0.918 tok/s`** (`L1 = 69.5%`, `O_DIRECT = 2.364 GB/tok` = `3.49×` less SSD).
     - `paged_p1` (`7,763` L1 slots): **`1.566–1.595 tok/s`** (`L1 = 84.2%`, `O_DIRECT = 0.951 GB/tok` = **`11.7×` less SSD than `<16 GB` `p2`**).
   - **1-GPU `<16 GB` vs 4-GPU Full Layer-Pipeline parity:** `19 / 19` tokens **100% bit-exact** (`vram15_batch_p2` vs `pipe4x_p2_prose`).

3. **`G75-B` — Native GLM-5.3 `blk.78.*` MTP NextN Sidecar (`HQMTP001`) + Lossless Self-Speculative Decoding (`--mtp-k 1..2`):**
   - Unlike Colibri's `"the same engine, no MTP head"` GLM-5.3 deployment, `scripts/pack_glm5_mtp_sidecar.py` additively packs Shard 9's native `blk.78.*` MTP NextN layer (`175.25 MB` trunk with 19 CRC32C sections + `256` routed experts: `2.57 GB` `s0` + `2.42 GB` `s1`) in **`27.0 s`** on RTX 4090 without touching the `385.94 GB` base pack.
   - Verified `eh` (`[enorm(emb), hnorm(h)]`) fusion order (`45.5–72.2%` real top-1 greedy match over `154,880` vocab vs `0.0%` for `he`), with **`35 / 35` tokens 100% bit-exact** on `paged_p2` code completion (`72.2%` acceptance, `1.68 tok/pass`, `p50: 1586.4 → 1503.0 ms`)!
   - On high-L1-hit (`80–84%`) 4× RTX 4090 Full Layer-Pipeline `paged_p1`, `--mtp-k 1 --mtp-mode resident_p1` (`2.57 GB` MTP VRAM, `5 ms/tok` draft cost) achieves **net lossless end-to-end speedup on BOTH workloads**:
     - **Prose (40t):** `1.566 → 1.768 tok/s` (**`+12.9%`**, `p50: 638.7 → 542.4 ms`, `acc = 40.9%`, `1.39 t/p`).
     - **Code (40t):** `1.595 → 1.790 tok/s` (**`+12.2%`**, `p50: 618.0 → 511.7 ms`, `acc = 55.0%`, `1.52 t/p`, **`3.82×` faster than `<16 GB` `paged_p2` `0.469 tok/s`**).
   - Also verified strictly inside **`<16 GB` single GPU (`15.66 GB` VRAM + `0.306 GB` Host RAM)** via `--mtp-mode paged_p1 --mtp-vram-mb 512`.

---

## Hardware & Measurement Conditions

- **Host:** 4× NVIDIA GeForce RTX 4090 (`24,564 MiB` each), WSL2 Ubuntu 24.04 (`ext4` VHDX on NVMe), CUDA 12.9 (`sm_89`), pure C++17/CUDA `harpq_run_glm5` (`--cudart static`, SSE4.2 CRC32C, `O_DIRECT`, 8 I/O threads).
- **Pre-run `nvidia-smi`:** GPU 0 `0 MiB / 0%`, GPU 1 `897 MiB / 8%` (Windows display), GPU 2 `0 MiB / 0%`, GPU 3 `45 MiB / 0%`.
- **Reconciled Evidence Receipt SHA-256:** `docs/evidence/g75_glm53_744b_mtp_pipe_speedup.sha256` via `scripts/reconcile_g75.py`.

---

## Sealed Live 744B Results Table

| Run | GPUs | GPU0 VRAM (+Peer) | Host RSS | TTFT (40t) | Steady tok/s | p50 (ms) | L1 Hit | SSD (GB/tok) | MTP (`k`, acc, t/p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vram15_batch_p2` (Prose) | 1 | `15.75 GB` (`+0`) | `0.267 GB` | **`31.72 s`** (`2.80×` vs G74) | `0.442` | `2300.1` | `4.3%` | `11.18` | off |
| `vram15_batch_prog` (Prose) | 1 | `15.77 GB` (`+0`) | `0.267 GB` | **`26.47 s`** (`2.53×` vs G74) | `0.586` | `1734.0` | `5.7%` | `8.25` | off |
| `vram15_batch_p1` (Prose) | 1 | `15.76 GB` (`+0`) | `0.268 GB` | **`18.60 s`** (`2.35×` vs G74) | `0.893` | `1093.2` | `16.2%` | `5.04` | off |
| `vram15_p1_mtp1_code` (Code) | 1 | **`15.66 GB`** (`+0`) | `0.306 GB` | `19.50 s` | `0.612` | `1233.4` | `0.7%` | `7.36` | `k=1, 36.4%, 1.33` |
| `pipe4x_p2_prose` (Prose) | 4 | `22.10 GB` (`+61.84`) | `0.519 GB` | `33.51 s` | **`0.728`** | `1376.0` | `68.6%` | `3.67` | off |
| `pipe4x_prog_prose` (Prose) | 4 | `22.10 GB` (`+61.84`) | `0.519 GB` | `27.73 s` | **`0.918`** | `1159.8` | `69.5%` | `2.36` | off |
| `pipe4x_p1_prose` (Prose) | 4 | `22.10 GB` (`+61.87`) | `0.518 GB` | `19.39 s` | **`1.566`** | `638.7` | `84.2%` | **`0.95`** | off |
| `pipe4x_p1_mtp1_prose` (Prose) | 4 | `21.31 GB` (`+62.20`) | `0.555 GB` | `19.57 s` | **`1.768 (+12.9%)`** | **`542.4`** | `82.1%` | `1.26` | `k=1, 40.9%, 1.39` |
| `pipe4x_p1_k0_code` (Code) | 4 | `22.10 GB` (`+61.87`) | `0.518 GB` | `19.84 s` | `1.595` | `618.0` | `84.2%` | **`0.95`** | off |
| `pipe4x_p1_mtp1_code` (Code) | 4 | `21.31 GB` (`+62.20`) | `0.555 GB` | `20.01 s` | **`1.790 (+12.2%)`** | **`511.7`** | `80.4%` | `1.29` | `k=1, 55.0%, 1.52` |
| `pipe4x_p1_mtp2_code` (Code) | 4 | `21.31 GB` (`+62.20`) | `0.555 GB` | `19.78 s` | `1.475` | `677.7` | `79.9%` | `1.68` | `k=2, 36.1%, 1.68` |
| `pipe4x_prog_k0_code` (Code) | 4 | `22.10 GB` (`+61.84`) | `0.518 GB` | `27.88 s` | `0.829` | `1169.4` | `66.4%` | `2.65` | off |
| `pipe4x_prog_mtp1_code` (Code) | 4 | `21.30 GB` (`+62.18`) | `0.555 GB` | `27.93 s` | `0.757` | **`1099.5`** | `60.9%` | `3.42` | `k=1, 63.2%, 1.60` |
| `pipe4x_p2_k0_code` (Code) | 4 | `22.10 GB` (`+61.84`) | `0.519 GB` | `33.10 s` | `0.614` | `1586.4` | `64.5%` | `4.14` | off |
| `pipe4x_p2_mtp1_code` (Code) | 4 | `21.30 GB` (`+62.18`) | `0.555 GB` | `33.61 s` | `0.609` | **`1503.0`** | `62.3%` | `4.63` | **`k=1, 72.2%, 1.68`** |

---

## Architectural Lessons & Systems Laws Quantified in `G75`

### 1. Multi-GPU Evolution on WDDM/WSL2 (Same 4× RTX 4090 Hardware, `paged_p2` Prose)
| Multi-GPU Strategy | Inter-GPU Traffic / tok | GPU Switches / tok | L1/L2 Hit | `cmp` (ms/tok) | Steady `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Passive Peer L2 Weight-Shuttling (`cudaMemcpyPeerAsync`) | `~12.8 GB` | `~660` | `56.1%` | `~2,000 ms` | `0.290` |
| Per-Layer Activation-Shipping MoE Sharding | `2.25 MB` | `128` | `64.0%` | `748 ms` | `0.409` |
| **Full Layer-Pipeline (`DevStageCtx`, Trunk + MLA + KV + MoE sharded)** | **`0.096 MB`** | **`4`** | **`68.6%`** | **`344 ms`** | **`0.728` (`2.51×` faster)** |

### 2. The SSD-Paged MoE Speculative Break-Even Law
Unlike dense models (where verifying `B = K + 1` tokens costs `1.0×` weight reads), a 256-expert (`top_k = 8`) MoE activates `U(B) > U(1)` unique experts per layer across `B` consecutive tokens (`U(2)/U(1) ≈ 1.75–1.80`). Thus speculative decoding under NVMe paging delivers net throughput speedup if and only if the combined compute amortization plus NVMe queue-depth scaling (`QD = 4–8` vs `QD = 1.4`) outweighs the unique-expert miss expansion `(1 - H_L1) * U(K+1) / U(1)`:
- **Low L1 Hit (`<16 GB` single GPU, `H_L1 < 16%`):** SSD I/O accounts for `>90%` of token time and `U(2)/U(1) ≈ 1.78 > 1.50` tok/pass → `--mtp-k 0` wins on throughput, while `--batch-prefill` (`B = 40`, `U(40)/U(1) ≈ 14.4` for `40` tokens = `2.78×` fewer reads/token!) gives `2.35×–2.80×` TTFT speedup.
- **High L1 Hit (`4× RTX 4090` Full Layer-Pipeline `paged_p1`, `H_L1 = 80–84%`):** Compute + pipeline latency reaches `~50%` of token time (`318 ms cmp` vs `309 ms pg`), so `--mtp-k 1` cuts per-token compute by `1.4×–1.5×` and lifts NVMe QD → **`+12.2%–+12.9%` net end-to-end speedup (`1.768–1.790 tok/s`)**, while `k = 2` crosses back over the `U(3)/U(1)` miss ceiling (`1.475 tok/s`).
- **4-bit `paged_p2` Code (`H_L1 = 62–65%`):** Native `blk.78` reaches **`72.2%` greedy acceptance (`1.68 tok/pass`, `35/35` bit-exact parity)** and improves `p50` latency (`1586.4 → 1503.0 ms`), right at the SSD break-even point (`0.609` vs `0.614 tok/s`).
