# G57–G58: Second Live RTX 4090 Architecture — Full 24-Layer Granite-3.1 MoE (`1,536` Experts) `HQSP0001` `O_DIRECT` + `sm_89` CUDA Proof & Mistral `q4_equal_down_vk` Ablation

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`), WSL2 Linux `6.6.87.2-microsoft-standard-WSL2` ext4, `nvcc 12.9.86`  
**Shared-GPU Guard:** `used_before_mib = 1,575 MiB` (Windows Ollama sharing the GPU, `0%` background util) → `exclusive_gpu_verified = false`. All timings are **shared-GPU diagnostics**, not exclusive-GPU throughput claims.  
**Artifacts:** [Checksums](evidence/granite-moe-live-cuda-g57-g58.sha256) · Remote WSL2 archive: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/live-hqsp-g51/` · `libharpq_sym_gemv.so` SHA-256: `08693b5b229fa722a2edc4fd140597c8ab9920c9d73309af357517b989a68e13`

---

## 1. G57 — Mistral-7B `q4_equal_down_vk` (`-1.13%` Smaller than `GGUF Q4_K_M`, Zero Repack)

Tested the 100% layer-uniform structural allocation `q4_equal_down_vk` (all `32 down_proj + 32 v_proj + 32 k_proj = 96` matrices at `p3`, remaining `128` at `p2`; aligned disk `4,138.2 MB` = **`-1.127%` smaller than `GGUF Q4_K_M` `4,185.4 MB`**) from the existing `mistral-7b.hqsp` pack across all 3 sealed Mistral-7B panels (independently reconciled on Mac `< 1e-12`):

| Panel | `GGUF Q4_K_M` (`4.185 GB`) | `q4_equal_down_vk` (`4.138 GB`, `-1.13%`) | `q4_equal_attn` (`4.172 GB`, `-0.32%`) | `HARP-Q p3` (`5.347 GB`) |
|---|---:|---:|---:|---:|
| `G42` (`32×64 = 2,016` targets) | `9.0286` | **`9.0063`** (`-0.25%`, `16/32` wins) | **`8.9964`** (`-0.36%`, `17/32` wins) | **`8.9737`** (`-0.61%`, `19/32` wins) |
| `WikiVal` (`16×512 = 8,176` targets) | `5.5935` | `5.6780` (`+1.51%`) | **`5.6516`** (`+1.04%`) | **`5.5816`** (`-0.21%`, `11/16` wins) |
| `WikiTest` (`32×512 = 16,352` targets) | `7.0445` | `7.1084` (`+0.91%`, `8/32` wins) | **`7.1041`** (`+0.85%`, `7/32` wins) | **`7.0024`** (`-0.60%`, `23/32` wins) |

**Decision:** Keep **`q4_equal_attn`** (`128` attention + `16` `Q6_K` `down_proj` = `4.172 GB`, `-0.32%` vs `Q4_K_M`) as the canonical strictly-smaller equal-byte Mistral-7B operating point — it dominates `q4_equal_down_vk`, `q4tier`, and `q4_df_mse` across all three panels.

---

## 2. G58 — Second Live RTX 4090 Architecture: Full 24-Layer Granite-3.1-1B-A400M MoE (`1,536` Real Experts)

Executed via [run_g58_granite_moe_live_cuda.py](../scripts/run_g58_granite_moe_live_cuda.py) across **ALL `24` MoE layers × `32` experts × `{input_linear (1024×1024), output_linear (1024×512)}`** = **`1,536` individually addressable 4096B-aligned matrices (`1.21B` expert weights = `92.4%` of model parameters)**.

### Single-File `HQSP0001` Disk Pack (`granite-moe.hqsp/`, built in `2.37s`)
- `base.pack` (`p1`): `327.2 MB`
- `base.pack + refine-1.pack` (`p2`): `635.4 MB` (**`-73.6%` vs `2,415.9 MB` BF16**)
- `base + refine-1 + refine-2` (`p3`): `943.7 MB` (**`-60.8%` vs `2,415.9 MB` BF16**)

### Cold-Boot `4,608/4,608` Real Linux `O_DIRECT` Streaming into RTX 4090 VRAM (Zero Weight Materialization)
BF16 GPU reference matched G41 CPU (`all63 PPL = 12.1172`, `pos>=1 = 10.9150`, `mean |ΔNLL| = 5.92e-6`). Every progressive stage below verified `used_odirect = True`, SSE4.2 CRC32C, SHA-256, and cryptographic `parent_sha256` chaining with **zero re-read of earlier stages** (`peak VRAM = 1.57 GB` for all 3 stages resident simultaneously!):

| Streaming Step | `O_DIRECT` Reads | Delta Read (`s`) | Resident VRAM | Live `all63 PPL` | Live `pos>=1 PPL` | Top-8 Router vs BF16 | G41 CPU `mean \|ΔNLL\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16` ref (GPU) | — | — | — | `12.1172` | `10.9150` | `100.00%` | `5.92e-6` |
| `A_boot_p1` (`base.pack`) | `1,536` | `327.2 MB` (`1.29s`) | `0.90 GB` | `176.1645` (finite) | `163.3736` | `78.48%` | — |
| `B_upgrade_p2` (`+refine-1`) | `1,536` | `+308.3 MB` (`1.17s`) | `1.21 GB` | `14.3701` | `11.8435` | **`95.57%`** | **`6.94e-4`** |
| `C_upgrade_half_p3` (L0..L11 only) | `768` | **`+154.1 MB`** (`0.60s`) | `1.36 GB` | `13.9460` | **`11.2026`** (`69.0%` gain) | **`98.02%`** | — |
| `D_upgrade_full_p3` (L12..L23) | `768` | `+154.1 MB` (`0.59s`) | `1.51 GB` | `13.0433` | **`10.9151` (`+0.001%` vs BF16!)** | **`98.61%`** | **`1.69e-3`** |

- **Single-Expert `O_DIRECT` Bit-Flip Resilience (`1/1,536`):** Flipping 1 bit in `layers.0.experts.0.in` stage 2 inside `refine-2.pack` immediately triggered hardware SSE4.2 `ChecksumMismatchError`. Resilient fallback degraded ONLY that 1 expert (`1/1,536`) to `p2` while `1,535/1,536` stayed at `p3`: zero crash, `pos>=1 PPL = 10.9099` (`Δ = -0.00519`), exact pack bit restoration verified by SHA-256.
- **Live 64-Token Sparse MoE KV-Cache Generation:** Verified exact sparse dispatch (**`active_experts/tok = 25.0%` = exact `8/32`** — `75%` cold experts skipped with zero CUDA launches!) across `p1`, `p2`, `p3`, and live mid-generation `dynamic_p2_to_p3` (`32/32` exact first-half match with `p2`, shared-GPU eager PyTorch diagnostic `34.5–38.0 tok/s`).
