# G38–G39: RHT-128 Rotation and Symmetric Mid-Riser Progressive `2+2+2+2` on Real Mistral-7B BF16 Weights

**Date:** 2026-12-08  
**Scope:** 12 complete uncropped `14,336 x 4,096` real Mistral-7B BF16 MLP matrices (`704,643,072` parameters; layers `0, 1, 7, 13, 20, 31` × `gate_proj, up_proj`) evaluated on strictly disjoint held-out BF16 teacher activations (`x_cal = [:1024]`, `x_eval = [1024:]`, archive SHA-256 `f235e341...`).  
**Modules & unit tests:** [hadamard_rotation.py](../src/harpq/hadamard_rotation.py) (`4/4` tests), [symmetric_progressive.py](../src/harpq/symmetric_progressive.py) (`5/5` tests).  
**Evidence ledger:** [evidence/mistral-rht128-symmetric.sha256](evidence/mistral-rht128-symmetric.sha256)

## Executive Summary

1. **G38 (RHT-128 on legacy asymmetric `{-2,-1,0,+1}` HARP-Q, zero extra weight bytes):**
   - Applying an exact orthonormal 128-point Randomized Walsh-Hadamard Transform (`Q = H_128 / sqrt(128) @ diag(signs)`, aligned to HARP-Q's `128 x 128` tile width) to `harpq_plain` improved held-out output relative MSE on **12/12 matrices at every prefix**: `p1` **-10.73%**, `p2` **-9.77%**, `p3` **-2.87%**, `p4` **-4.07%**.
   - On static group-128 `RTN4`, RHT-128 also won **12/12** matrices (**-6.60%**).
   - **Root bottleneck uncovered:** Even with RHT-128 and diagonal activation calibration (`rht128_cal`), legacy HARP-Q `p2` (`4.250 bpw`, `0.009561`) still suffered **1.434× higher output MSE than `RTN4+RHT128`** (`4.125 bpw`, `0.006665`) and was flat/worse (`+0.82%`, `5/12`) vs unrotated `harpq_cal` (`0.009497`). The root cause is HARP-Q's legacy **asymmetric `{-2, -1, 0, +1}` 2-bit alphabet**, which mismatches zero-mean symmetric Gaussianized weights and wastes dynamic range and per-stage scale overhead.
2. **G39 (Opt-in Symmetric Mid-Riser Progressive `2+2+2+2` `{-3, -1, +1, +3}` + RHT-128, strictly fewer bytes than legacy HARP-Q, zero calibration data):**
   - Replacing `{-2,-1,0,+1}` with the symmetric mid-riser 2-bit alphabet `{-3, -1, +1, +3}` and exact nested scaling `s_k = s_1 / 4^(k-1)` produces exact `4 / 16 / 64 / 256` uniform symmetric levels across stages `p1..p4` while remaining 100% progressive (`128 x 128` tiles, standalone 2-bit base `p1`, zero extra code bits, **1 FP16 scale instead of 2 at `p2` = exact `4.125 bpw` matching `RTN4`**).
   - Across all **12/12 real Mistral-7B matrices** (data-free, zero activation calibration):
     - **`p1` (`2.125 bpw`):** `sym_clipped + RHT-128` cuts output relMSE by **-21.17%** vs legacy plain and **-35.17%** vs legacy calibrated (`0.110115 -> 0.072382`, `12/12` wins).
     - **`p2` (`4.125 bpw`, `917,504 B/matrix` smaller than legacy HARP-Q, identical bytes to `RTN4`):**
       - `sym_nested` (no rotation, no clipping): `0.006233` (**-12.76% vs `RTN4`**, `12/12` wins).
       - `sym_nested + RHT-128` (1 FP16 scale across all 4 stages): `0.005810` (**-39.48% vs legacy cal**, **-18.60% vs `RTN4`**, **-12.85% vs `RTN4+RHT`**, `12/12` wins).
       - `sym_clipped + RHT-128` (optimal per-group clipping, 1 FP16 scale for `p1+p2`): **`0.004958`** (**-78.06% vs legacy plain**, **-48.07% vs legacy cal**, **-30.12% vs `RTN4`**, **-25.18% vs `RTN4+RHT`**, `12/12` wins).
     - **`p3` (`6.125 bpw` nested, `1.835 MB/matrix` smaller than legacy `6.375 bpw`):** `sym_nested + RHT-128` reaches `0.000372` (**-91.93%** vs legacy cal `0.004638`, `12/12` wins).
     - **`p4` (`8.125 bpw` nested, `2.753 MB/matrix` smaller than legacy `8.500 bpw`):** `sym_nested + RHT-128` reaches `0.000023` (**-97.00%**, **33.6× lower error** vs legacy cal `0.000773`, `12/12` wins).

> [!NOTE]
> G38–G39 measure **component-level held-out projection output relMSE** on real BF16 weights and real teacher activations (CPU FP32, not GPU timing). Full 32-layer end-to-end Mistral-7B perplexity is tested separately in G40. Legacy `harpq.quantization` and v1/v2 pack formats are unchanged; both modules are strictly opt-in.

---

## 1. Exact Payload Byte Accounting per `14,336 x 4,096` Matrix (`58,720,256` Weights)

| Prefix | Legacy HARP-Q (4× FP16 scales) | `sym_nested` (1× FP16 scale) | `sym_clipped` (1 scale `p1+p2`, adaptive `p3,p4`) | Static `RTN4` (group-128 FP16) |
|---|---:|---:|---:|---:|
| `p1` (2-bit) | `15,597,568 B` (`2.125 bpw`) | `15,597,568 B` (`2.125 bpw`) | `15,597,568 B` (`2.125 bpw`) | — |
| `p2` (4-bit) | `31,195,136 B` (`4.250 bpw`) | **`30,277,632 B` (`4.125 bpw`)** | **`30,277,632 B` (`4.125 bpw`)** | `30,277,632 B` (`4.125 bpw`) |
| `p3` (6-bit) | `46,792,704 B` (`6.375 bpw`) | **`44,957,696 B` (`6.125 bpw`)** | `45,875,200 B` (`6.250 bpw`) | — |
| `p4` (8-bit) | `62,390,272 B` (`8.500 bpw`) | **`59,637,760 B` (`8.125 bpw`)** | `61,472,768 B` (`8.375 bpw`) | — |

---

## 2. Aggregate Held-Out Output Relative MSE (Mean Across 12 Matrices)

| Prefix | `legacy_plain` | `legacy_cal` | `rht_plain` | `rht_cal` | `sym_nested` | `sym_nested+RHT` | `sym_clipped+RHT` | `RTN4` / `RTN4+RHT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1` | `0.088659` | `0.110115` | `0.080200` | `0.105919` | `0.105794` | `0.093880` | **`0.072382`** | — |
| `p2` | `0.022130` | `0.009497` | `0.020129` | `0.009561` | `0.006233` | `0.005810` | **`0.004958`** | `0.007145` / `0.006665` |
| `p3` | `0.007240` | `0.004638` | `0.007050` | `0.004769` | `0.000400` | **`0.000372`** | `0.001958` | — |
| `p4` | `0.001156` | `0.000773` | `0.001114` | `0.000738` | `0.000025` | **`0.000023`** | `0.000122` | — |

---

## 3. Per-Matrix Held-Out Output Relative MSE (12/12 Real Mistral-7B Matrices)

| Layer/Role | `p1` leg_cal | `p1` sym_clip+RHT | `p2` leg_cal | `p2` RTN4 | `p2` RTN4+RHT | `p2` sym_nest+RHT | `p2` sym_clip+RHT | `p4` leg_cal | `p4` sym_nest+RHT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L00 gate_proj` | `0.07685` | `0.04480` | `0.00646` | `0.00447` | `0.00407` | `0.00356` | `0.00309` | `0.000487` | `0.000014` |
| `L00 up_proj` | `0.10487` | `0.06778` | `0.00906` | `0.00669` | `0.00622` | `0.00542` | `0.00465` | `0.000726` | `0.000022` |
| `L01 gate_proj` | `0.07992` | `0.04817` | `0.00664` | `0.00470` | `0.00439` | `0.00381` | `0.00330` | `0.000510` | `0.000015` |
| `L01 up_proj` | `0.13373` | `0.08617` | `0.01157` | `0.00847` | `0.00796` | `0.00694` | `0.00590` | `0.000916` | `0.000028` |
| `L07 gate_proj` | `0.09732` | `0.06367` | `0.00850` | `0.00628` | `0.00585` | `0.00509` | `0.00438` | `0.000678` | `0.000020` |
| `L07 up_proj` | `0.17642` | `0.11876` | `0.01573` | `0.01187` | `0.01100` | `0.00960` | `0.00809` | `0.001273` | `0.000038` |
| `L13 gate_proj` | `0.09982` | `0.06381` | `0.00849` | `0.00659` | `0.00587` | `0.00512` | `0.00439` | `0.000695` | `0.000020` |
| `L13 up_proj` | `0.17334` | `0.11858` | `0.01530` | `0.01202` | `0.01101` | `0.00959` | `0.00809` | `0.001287` | `0.000038` |
| `L20 gate_proj` | `0.07364` | `0.04818` | `0.00604` | `0.00462` | `0.00439` | `0.00382` | `0.00331` | `0.000499` | `0.000015` |
| `L20 up_proj` | `0.16732` | `0.11782` | `0.01452` | `0.01143` | `0.01096` | `0.00955` | `0.00806` | `0.001251` | `0.000038` |
| `L31 gate_proj` | `0.08981` | `0.06121` | `0.00753` | `0.00584` | `0.00561` | `0.00490` | `0.00419` | `0.000644` | `0.000020` |
| `L31 up_proj` | `0.04832` | `0.02962` | `0.00413` | `0.00277` | `0.00265` | `0.00230` | `0.00206` | `0.000307` | `0.000009` |

## 4. Tradeoff Between `sym_nested+RHT` and `sym_clipped+RHT`

- **`sym_clipped + RHT-128`** dominates at **low bitwidths (`p1` 2-bit and `p2` 4-bit)** because per-group clipping reduces Gaussian quantization error by an extra ~15% (`0.005810 -> 0.004958`), beating `RTN4+RHT` by **-25.18%**. Because clipped outliers leave a larger residual in `r2`, `p3/p4` error (`0.001958 / 0.000122`) is still 2.4×–6.3× better than legacy HARP-Q (`0.004638 / 0.000773`), though larger than unclipped `sym_nested`.
- **`sym_nested + RHT-128`** uses only **1 FP16 scale across all 4 stages**, still beats `RTN4+RHT` by **-12.85%** at `p2` (`4.125 bpw`), and delivers exact binary-tree 4× contraction through `p3` (`-91.93%`) and `p4` (`-97.00%`, **33.6×** lower MSE than legacy HARP-Q at `2.75 MB/matrix` smaller size).
- **Runtime note:** Online inference with RHT-128 applies one `O(N log 128)` Walsh-Hadamard transform to the input activation vector `x` (shared across `gate_proj` and `up_proj`, negligible FLOPs vs a `14,336 x 4,096` GEMV) and requires no inverse transform on weights. Native CUDA FWHT + mid-riser fused GEMV kernels remain Linux/NVIDIA phase work and were not timed here.
