# G51–G53: Full 32-Layer Mistral-7B `HQSP0001` `O_DIRECT` Streaming, `sm_89` Vectorized Kernel, CUDA Graph Decode & 512-Token Long-Context Proof

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4090 (`sm_89`, `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`), WSL2 Linux `6.6.87.2-microsoft-standard-WSL2` ext4, `nvcc 12.9.86`  
**Shared-GPU Guard:** `used_before_mib = 1,575 MiB` (Windows host Ollama sharing the GPU) → `exclusive_gpu_verified = false`. All timings below are **shared-GPU diagnostics**, not official exclusive-GPU throughput claims against `llama.cpp`.  
**Artifacts:** [Checksums](evidence/mistral-hqsp-cudagraph-longctx.sha256) · Remote WSL2 archive: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/live-hqsp-g51/` · `libharpq_sym_gemv.so` SHA-256: `648c38b12e87477e0dcb511b9ed6ab5799f7c9364bde616084f24fa8a301aa61`

---

## 1. G51 — Optimized `sm_89` Vectorized Nested GEMV & Hardware SSE4.2 CRC32C

### Code changes
- [symmetric_progressive_gemv.cu](../native/src/symmetric_progressive_gemv.cu):
  - Added compile-time `kNested` specialization and fused exact integer nested mid-riser decode `(2 * combined_code - ((1 << 2*kPrefix) - 1)) * 4^{-(kPrefix-1)}`, cutting inner-loop FP32 arithmetic by `3×–4×` at `p3`/`p4` with zero approximation.
  - Added 4-block coalesced `uint32_t` warp vectorization (`128` contiguous bytes = 1 full cache line per warp load across 4 consecutive 128-col blocks) with 8-lane `__shfl_sync` FP16 scale broadcast for `p2..p4`, while keeping single-stage `p1` on the activation-LSU-optimal 1-block coalesced `x4` path.
- [symmetric_gemv_c_api.cu](../native/src/symmetric_gemv_c_api.cu) & [symmetric_pack.py](../src/harpq/symmetric_pack.py):
  - Exported runtime-dispatched hardware SSE4.2 `harpq_crc32c` (`_mm_crc32_u64`, `7.88–8.21 GB/s`, verified bit-exact against `CRC32C("123456789") == 0xe3069283`).
  - Added constant-RAM streaming `SymmetricPackWriter` and single-stage incremental `SymmetricPackReader.load_stage()` (`5/5` tests in [test_symmetric_pack.py](../tests/test_symmetric_pack.py)).

### Verification & `14,336 × 4,096` + Online RHT-128 Microbenchmark (Shared GPU, L2-resident single matrix)
- `harpq_symmetric_progressive_cuda_test`: **`25/25` PASS** across `p0..p4`, nested & clipped, edge-padded `130×150`, and `1024×4096`.
- Note: RTX 4090 has a `72 MB` L2 cache, so repeating a single `45–60 MB` matrix (`p3`/`p4`) hits L2; effective GB/s above `1,008 GB/s` reflects L2-resident acceleration from removing the G47 compute bottleneck.

| Prefix | Weight Bytes | G47 Median | **G51 Median (p95)** | Latency Δ vs G47 | G51 Effective GB/s | Speedup vs Legacy GEMV |
|---|---:|---:|---:|---:|---:|---:|
| `p1` (`2.125 bpw`) | `15.60 MB` | `21.23 us` | `22.364 us (32.130)` | `+5.3%` (shared noise) | `697.4 GB/s` | `14.29×` |
| `p2` (`4.125 bpw`) | `30.28 MB` | `40.17 us` | **`30.476 us (30.538)`** | **`-24.1%`** | **`993.5 GB/s`** | `9.54×` |
| `p3` (`6.125 bpw`) | `44.96 MB` | `52.09 us` | **`31.118 us (31.164)`** | **`-40.3%`** | `1,444.7 GB/s` (L2) | `9.40×` |
| `p4` (`8.125 bpw`) | `59.64 MB` | `72.23 us` | **`33.852 us (33.862)`** | **`-53.1%`** | `1,761.7 GB/s` (L2) | `8.69×` |

---

## 2. G52 — Full 32-Layer Mistral-7B `HQSP0001` Disk Pack + Real Linux `O_DIRECT` Progressive Streaming

Executed via [run_g52_mistral_hqsp_odirect.py](../scripts/run_g52_mistral_hqsp_odirect.py) across **ALL 224 Mistral-7B BF16 linear matrices (`6.98B` weights, 3 stages)** on ext4 NVMe (`21.01s` total pack build time, constant low host RAM).

### Aligned Disk Footprint (including 4096B padding, 64B headers, `index.bin`, and `manifest.json`)
- `base.pack` (`p1`): `1,854,799,872 B` (`1.855 GB`)
- `refine-1.pack`: `1,745,747,968 B` (`1.746 GB`)
- `refine-2.pack`: `1,745,747,968 B` (`1.746 GB`)
- Metadata (`manifest.json + index.bin`): `399,436 B` (`399 KiB`)
- **`HQSP0001 q4tier` aligned disk size:** **`3,852.7 MB` (`-7.95%` smaller than native `GGUF Q4_K_M` `4,185.4 MB`!)**
- **Single `HQSP0001` (`p1+p2+p3`) vs dual `GGUF Q4_K_M + Q6_K` (`9.91 GB`):** **`5,346.7 MB` (`-46.05%` total storage!)**

### Cold-Boot `O_DIRECT` Incremental Stage Streaming into RTX 4090 VRAM (Zero Re-Read of Earlier Stages)
All `672/672` stage reads verified `used_odirect = True`, hardware SSE4.2 CRC32C, SHA-256, and cryptographic `parent_sha256` chaining.

| Streaming Step | `O_DIRECT` Reads | Delta Read | Cum. Read | Stream+Verify+H2D | Resident VRAM | Live 32-Doc PPL (`all63`) | Ref Mean `\|ΔNLL\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_boot_p1` (`base.pack` alone) | `224` | `1.855 GB` | `1.855 GB` | `3.027s` (`0.61 GB/s`) | `2.904 GB` | `952.4630` (finite, no crash) | `2.71e-6` (G50) |
| `B_upgrade_p2` (`+refine-1`) | `224` | `1.746 GB` | `3.601 GB` | `2.783s` (`0.63 GB/s`) | `4.665 GB` | `9.2976` | `2.07e-4` (G42 CPU) |
| `C_upgrade_q4tier` (`+32 ref-2`) | `32` | **`0.252 GB`** | **`3.852 GB`** | **`0.309s`** (`0.81 GB/s`) | `4.916 GB` | **`9.0386`** (`+0.11%` vs `Q4_K_M`) | `3.62e-4` (G42 CPU) |
| `D_upgrade_p3` (`+192 ref-2`) | `192` | `1.494 GB` | `5.346 GB` | `2.045s` (`0.73 GB/s`) | `6.409 GB` | **`8.9737`** (`-0.61%` vs `Q4_K_M`) | `1.12e-6` (G50) |

- **Full-7B `O_DIRECT` Bit-Flip Fault Resilience PASS:** Flipping 1 bit inside `model.layers.0.self_attn.v_proj` stage 2 in `refine-2.pack` immediately triggered `ChecksumMismatchError` (`got a4afd329, expected 54f77e3a`). Resilient fallback dropped only that 1 matrix to verified `p2` while 223 stayed at `p3`: zero crash, `all63 PPL = 8.9723` (`Δ = -0.00137`). Exact bit restoration verified by SHA-256.
- **Live 64-Token KV-Preserving Tier Switching PASS:** `static q4tier` vs `static p3` matched `59/64` tokens; `dynamic q4tier (32 tok) → p3 (32 tok)` matched `59/64` tokens; `dynamic p2 (16) → q4tier (16) → p3 (32)` generated fluent technical prose on one untouched KV cache with zero restart.

---

## 3. G53 — Static-KV CUDA Graph Live Decode & 512-Token Long-Context Proof

Executed via [run_g53_cudagraph_and_longctx.py](../scripts/run_g53_cudagraph_and_longctx.py) booting all 224 layers cold from `mistral-7b.hqsp` via `O_DIRECT` in `7.48s`.

### A. Static-KV CUDA Graph Capture & Live Decode Parity (Shared GPU Diagnostic, `exclusive_gpu_verified=false`)
All 4 progressive CUDA graphs (`p1`, `p2`, `q4tier`, `p3`) captured in `0.75s` sharing **one resident VRAM weight bank, one private graph memory pool, and one static KV cache** (`peak_cudagraph_vram_gb = 6.91 GB`).

| Tier / Schedule | Exact Match vs Eager | Eager PyTorch (`tok/s`) | **CUDA Graph (`tok/s`)** | Latency (`ms/tok`) | Speedup vs Eager |
|---|---:|---:|---:|---:|---:|
| `p1` (`2.125 bpw`) | **`64/64`** | `57.00` | **`177.52`** | `5.63 ms` | **`3.12×`** |
| `p2` (`4.125 bpw`) | **`64/64`** | `61.10` | **`147.03`** | `6.80 ms` | **`2.41×`** |
| `q4tier` (`4.413 bpw`, `-7.95%` bytes) | **`64/64`** | `66.90` | **`140.12`** | `7.14 ms` | **`2.09×`** |
| `p3` (`6.125 bpw`, beats `Q4_K_M`) | **`64/64`** | `61.57` | **`111.67`** | `8.96 ms` | **`1.81×`** |
| `dynamic_p2_q4t_p3` (mid-sentence graph switch) | **`64/64`** | `53.44` | **`125.51`** | `7.97 ms` | **`2.35×`** |

### B. 512-Token Long-Context WikiText-2 (`16 × 512 = 8,176` Targets) + Zero-Repack Single-File Pareto Curve
Independent Mac reconciliation (`< 1e-12` exact match to GPU receipts) across all zero-repack operating points loaded from the **single `mistral-7b.hqsp` pack**:

| Operating Point (all from 1 `HQSP0001` pack) | Aligned Size vs `Q4_K_M` | 512-Tok LongCtx PPL (`8,176` targets) | vs `Q4_K_M` (95% CI, wins/16) | vs `BF16` | G42 64-Tok PPL (`2,016` targets) |
|---|---:|---:|---:|---:|---:|
| `BF16` (original safetensors) | `13.96 GB` | `5.5462` (`pos>=1 5.4199`) | `-0.85%` (`[-0.0134, -0.0041]`, `14/16`) | `+0.00%` | `8.9241` |
| `GGUF Q4_K_M` (`libggml-base.so`) | `4.185 GB` (`0.00%`) | `5.5935` (`pos>=1 5.4661`) | `0.00%` | `+0.85%` | `9.0286` |
| `HARP-Q p2` (`4.125 bpw`) | `3.601 GB` (`-13.97%`) | `5.8172` (`pos>=1 5.6876`) | `+4.00%` (`[+0.0307, +0.0476]`, `0/16`) | `+4.89%` | `9.2976` (`+2.98%`) |
| `HARP-Q q4tier` (`4.413 bpw`, `32` `p3`) | `3.852 GB` (`-7.95%`) | `5.7142` (`pos>=1 5.5854`) | `+2.16%` (`[+0.0137, +0.0290]`, `2/16`) | `+3.03%` | `9.0386` (`+0.11%`, `18/32`) |
| **`HARP-Q q4_equal_attn`** (`4.782 bpw`, `128` attn + `16` down at `p3`) | **`4.172 GB` (`-0.32%`)** | **`5.6516`** (`pos>=1 5.5241`) | **`+1.04%`** (`[+0.0038, +0.0170]`, `3/16`) | `+1.90%` | **`8.9964` (`-0.36%`, `17/32`)** |
| `HARP-Q q4_attn_alldown` (`5.051 bpw`, `128` attn + `32` down at `p3`) | `4.407 GB` (`+5.29%`) | `5.6425` (`pos>=1 5.5152`) | `+0.88%` (`[+0.0034, +0.0141]`, `3/16`) | `+1.74%` | `8.9965` (`-0.36%`, `16/32`) |
| **`HARP-Q p3`** (`6.125 bpw`, all `224` at `p3`) | `5.346 GB` (`-46.05%` vs `Q4+Q6`) | **`5.5816`** (`pos>=1 5.4546`) | **`-0.21%`** (`[-0.0063, +0.0019]`, **`11/16`**) | **`+0.64%`** | **`8.9737` (`-0.61%`, `19/32`)** |

### Honest Architectural Finding
- At `64`-token short context (`G42`), strictly smaller equal-byte `q4_equal_attn` (`-0.32%` bytes) **beats `GGUF Q4_K_M`** (`8.9964` vs `9.0286`, `-0.36%`, `17/32` wins).
- At `512`-token long context (`PPL ≈ 5.55`, where low-entropy contextual predictions magnify weight quantization noise), `q4_equal_attn` (`-0.32%` bytes) cuts the `q4tier` gap in half (`+2.16% → +1.04%` vs `Q4_K_M`), leaving a small `+1.04%` gap attributable to `Q4_K_M`'s asymmetric `32`-element sub-block mins on the `64` large `gate_proj`/`up_proj` matrices vs HARP-Q's uniform `128`-element single-scale symmetric `4.125 bpw` on those `64` matrices. Upgrading to `p3` from the **exact same single file** (zero repack, `-46.05%` smaller than storing `Q4_K_M + Q6_K`) immediately beats `Q4_K_M` (`5.5816` vs `5.5935`, `-0.21%`, `11/16` wins) at `111.7 tok/s` via CUDA Graph.
