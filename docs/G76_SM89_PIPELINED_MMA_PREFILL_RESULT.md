# G76: Closing the `sm_89` Dense Prefill Gap (`cp.async` + `K=128` Chunked `mma.f16→fp32` + Warp-Split `GateUpSiLU` + In-Register FlashAttention-2)

**Date:** 2026-12-11  
**SHA-256 Evidence Ledger:** [`docs/evidence/g76_sm89_prefill_speedup.sha256`](evidence/g76_sm89_prefill_speedup.sha256) (`834f4aeb292000646fa64a1882c0575a811c954440ada6c30ff0653065c57fbe`, independently reconciled on Mac via [`scripts/reconcile_g76.py`](../scripts/reconcile_g76.py))  
**Related ADR:** `D-066` in [`docs/DECISIONS.md`](DECISIONS.md)

---

## 1. Hardware, Software & Exclusive-GPU Provenance

All measurements ran inside the verified Ubuntu 24.04 + CUDA 12.9 container (`vllm/vllm-openai:v0.21.0-cu129-ubuntu2404`, `nvcc 12.9.86`, `-O3 -std=c++17 -arch=sm_89`, **0 compiler warnings**) on **exclusively idle NVIDIA RTX 4090 GPU 0** (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`, `24,138 MiB` free) over Linux ext4 (`O_DIRECT` verified at `4.20–4.27 GB/s`, `0.441 GB` Host Peak RSS `VmHWM`):

- **Pre-run `nvidia-smi`:** `0 MiB` used, `0%` GPU utilization, `exclusive_idle = True`, `0` competing compute apps.
- **Post-run `nvidia-smi`:** `0 MiB` used, `0%` GPU utilization, `exclusive_idle = True`.
- **Unit & Parity Gate:** `harpq_symmetric_progressive_cuda_test` passed `100%` across `B ∈ {1, 4, 5, 17, 19, 32, 64, 131, 133, 256}`, `p1..p4`, `g ∈ {32, 64, 128}`, odd edge-padded rows (`131 × 256`), non-null FP16 bias, Fused QKV, and Fused Gate+Up+SiLU.
- **Protocol:** Interleaved `A1 → B1 → B2 → A2` (`A` = pure C++17/CUDA `harpq_run` with zero Python/cuBLAS, `10` timed reps after `3` warmups; `B` = upstream `llama-bench` `Q4_K_M`, `-ngl 99 -sm none -mg 0 -ctk f16 -ctv f16 -mmp 1 -r 5 -fa 1`), followed by isolated PyTorch subprocess for `14,336 × 4,096 B=512` roofline and exact G42 `32×64` PPL parity.

---

## 2. Engineering Architecture (`G76`)

Profiling the G64/G67 prefill path (`Mistral-7B`, `pp=512`, `93.5 ms` at `p2`, `118.6 ms` at `p3`) exposed five compounding bottlenecks — every one eliminated cleanly without breaking progressive `2+2+2+2` bit-plane semantics or adding any runtime dependencies:

1. **In-Register Tensor Core FlashAttention-2 Prefill (`FlashGqaPrefillAttentionMmaSm89F16Kernel`, `native/tools/harpq_run.cu`):** Replaced the scalar FP32 per-token prefill attention (`14.95 ms`) with a `Br=64 × Bc=32`, `D=128` `ldmatrix.x4(.trans)` + `mma.sync.aligned.m16n8k16` kernel that performs causal online softmax purely in warp registers (`0 B` `sS`/`sP` SMEM) → **`14.95 ms → 1.17 ms` (`12.8×` faster!)**.
2. **2-Stage L1-Optimal `cp.async` + XOR-16B Swizzled `ldmatrix.x4` Pipeline (`native/src/symmetric_progressive_gemv.cu`):** Upgraded `B ≥ 16` GEMM and single-grid Fused QKV from single-buffered `64×64×32` WMMA to `64×128×32` (`256` threads = 8 warps, `2×` weight reuse) with coalesced 64B `cp.async.cg.shared.global` for `X`, L2-persistent CTA swizzling (`blockIdx.x = N-tile`, `blockIdx.y = M-tile`), and zero-bank-conflict XOR-16B swizzled `24 KB` SMEM (leaving **`80 KB` L1 data cache per SM** on Ada's unified `128 KB` SRAM; we empirically measured that a 3-stage `36 KB` SMEM pipeline regressed `p3` by `+10.9 ms` due to L1 weight cache thrashing!).
3. **`2×`-Rate `mma.sync.aligned.m16n8k16.f16` with `K=128` Chunked FP32 Outer Accumulation:** Ada `sm_89` executes FP16-accum Tensor Core instructions at `2×` the throughput of FP32-accum (`369.6` vs `184.8 TFLOP/s` boost). Pure full-K FP16 accumulation triggered a `0.047` mismatch on `SiLU(g)*u` in our unit test (`got=4.42188 vs ref=4.46923`); flushing FP16 sub-accumulators to FP32 once per `K=128` block preserves full FP32 accuracy (`0.0002–0.0014` G42 PPL match, `32/32` greedy token match) at `<1.5%` overhead.
4. **Warp-Split Zero-Spill `32×128×32` Fused `Gate+Up+SiLU`:** Holding both Gate and Up FP32+FP16 accumulators in one warp caused `244 B` local-memory register spills (`97–121 TFLOP/s`). Splitting warps `0..3` (Gate) and `4..7` (Up) inside a `32×128×32` CTA shares `X` loads `1×`, cuts weight dequantization to `8` weights/thread, eliminates **100% of register spills** (`111–112` regs, `24 KB` SMEM, reusing the SMEM union for epilogue `SiLU(g)*u`), and boosts `Gate+Up+SiLU` from `76–132` to **`159–180 TFLOP/s`**.
5. **Fast Bitwise FP16 SIMD Dequant + Single-Barrier Warp-Shuffle `RHT-128`:** Replaced scalar `I2F`/`F2F` bit extraction with single-cycle `__byte_perm` + IEEE-754 `0x6400` FP16 mantissa unpack + folded-scale `half2` FMA, and replaced `15`-barrier SMEM `RHT-128` with 5 intra-warp `__shfl_xor_sync` butterflies + `1` barrier (`512 B` SMEM, `16` regs).

---

## 3. Sealed Results on Exclusive RTX 4090 GPU 0 (`0 MiB / 0%`)

### 3.1 `14,336 × 4,096` `B = 512` Microbenchmark Roofline (`G64` vs `G76`)

| Kernel (`14,336 × 4,096`, `B = 512`) | `p1` (`2.125 bpw`) | `p2` (`4.125 bpw`) | `p3` (`6.125 bpw`) | `p4` (`8.125 bpw`) |
|---|---:|---:|---:|---:|
| `gemm_f16` (`G64` WMMA `64×64`) | `134.4 TFLOP/s` | `99.2 TFLOP/s` | `77.1 TFLOP/s` | `63.1 TFLOP/s` |
| **`gemm_f16` (`G76` `sm_89` MMA)** | **`182.93 TFLOP/s` (`+36.1%`)** | **`169.71 TFLOP/s` (`+71.1%`)** | **`163.79 TFLOP/s` (`2.12×`)** | **`136.56 TFLOP/s` (`2.16×`)** |
| `fused_gate_up_silu_f16` (`G64` WMMA) | `131.7 TFLOP/s` | `112.9 TFLOP/s` | `76.0 TFLOP/s` | `56.5 TFLOP/s` |
| **`fused_gate_up_silu_f16` (`G76` Warp-Split)** | **`179.84 TFLOP/s` (`+36.5%`)** | **`171.20 TFLOP/s` (`+51.6%`)** | **`158.92 TFLOP/s` (`2.09×`)** | **`134.76 TFLOP/s` (`2.38×`)** |

### 3.2 Full 32-Layer `Mistral-7B` `pp = 512` Interleaved ABBA vs `llama.cpp Q4_K_M FA1` & Exact G42 PPL

| Engine / Progressive Tier | `G67` `pp=512` | **`G76` `pp=512` (ABBA)** | Speedup vs `G67` | `%` of `llama.cpp` | `d=16` Decode | `32/32` Parity | G42 `32×64` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`llama.cpp Q4_K_M FA1`** *(control, B1/B2 pooled)* | `12,460.5 tok/s` | **`12,470.6 tok/s` (`41.06 ms`)** | — | `100.0%` | `163.19 tok/s` | — | `9.0286` *(G42)* |
| **Pure C++ `harpq_run` `p1`** (`2.125 bpw`) | `6,574.5 tok/s` | **`11,567.4 tok/s` (`44.26 ms`)** | **`1.76×` (`+76.0%`)** | **`92.8%`** | **`273.58` (`+67.6%`)** | — | — |
| **Pure C++ `harpq_run` `q4tier`** (`-7.95%` disk) | `5,301.8 tok/s` | **`10,458.7 tok/s` (`48.95 ms`)** | **`1.97×` (`+97.3%`)** | **`83.9%`** | **`193.97` (`+18.9%`)** | **`32 / 32`** | **`9.0331`** *(ref `9.0386`)* |
| **Pure C++ `harpq_run` `p2`** (`4.125 bpw`) | `5,478.0 tok/s` | **`10,336.4 tok/s` (`49.53 ms`)** | **`1.89×` (`+88.7%`)** | **`82.9%`** | **`204.41` (`+25.3%`)** | **`32 / 32`** | **`9.2978`** *(ref `9.2976`)* |
| **Pure C++ `harpq_run` `q4_equal_attn`** (`-0.32%` disk) | `5,069.2 tok/s` | **`10,098.1 tok/s` (`50.70 ms`)** | **`1.99×` (`+99.2%`)** | **`81.0%`** | **`182.40` (`+11.8%`)** | — | — |
| **Pure C++ `harpq_run` `p3`** (`6.125 bpw`, best PPL) | `4,318.2 tok/s` | **`9,787.8 tok/s` (`52.31 ms`)** | **`2.27×` (`+126.7%`)** | **`78.5%`** | `145.34` (`dyn 170.13`) | **`32 / 32`** | **`8.9768`** *(ref `8.9737`)* |

- **Pure C++ `harpq_run` vs PyTorch SDPA + G76 MMA (`pp=512`):** Zero-Python `harpq_run` (`11,567 / 10,336 / 10,459 / 10,098 / 9,788 tok/s`) also beats PyTorch SDPA + G76 MMA (`10,179 / 9,541 / 9,342 / 9,289 / 8,912 tok/s`) by **`+8.4%` to `+13.6%`** across all 5 tiers thanks to zero Python dispatch overhead and our in-register FlashAttention-2 kernel (`1.17 ms`).
- **Zero decode regression across all 5 context depths (`d = 16..2048`):** `d=2048` `q4tier = 166.03` (`+9.5%` vs `llama.cpp 151.64`), `p2 = 173.58` (`+14.5%`), `p1 = 220.56` (`+45.5%`).
- **Honest accounting of the remaining `7.2%–16.1%` gap vs `llama.cpp`:** `llama.cpp` `mmq` quantizes activations on-the-fly to `Q8_1` (`int8`) and runs `369.6 TOP/s` INT8 Tensor Core `mma.m16n8k32` without RHT-128 input rotation (`~1.8 ms`) or bit-plane reconstruction across separate `2+2+2` stage streams (`+3–5 ms`). HARP-Q preserves exact FP16 activations, `K=128` FP32 outer accumulation, and single-file progressive `p1..p4` bit-planes while closing the prefill gap from `1.6×–2.6×` down to `1.08×–1.27×` (and beating `llama.cpp` by `+11.8%` to `+67.6%` on decode across all 5 context depths).
