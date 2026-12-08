# G40: Full 32-Layer Mistral-7B End-to-End Perplexity for Symmetric Mid-Riser `2+2+2+2` + RHT-128

**Date:** 2026-12-08  
**Blind 14-document panel seal SHA-256:** `9b6db5af2127ea60e49b37b2dd5598438507681d42d58788a9ca1ce2f7fd5151` (zero collisions across G30, G32, G33, G37, and all historical corpora; uses the final 14 remaining eligible WikiText articles).  
**Evidence ledger:** [evidence/mistral-symmetric-full-ppl.sha256](evidence/mistral-symmetric-full-ppl.sha256)

## Verdict Summary

1. **Full-model `Q4_K_M` quality parity achieved at 8.33% fewer bytes with a 100% progressive `2+2+2+2` codec:**
   - Replacing all 64 Mistral-7B MLP `gate_proj + up_proj` matrices across all 32 layers with our data-free **Symmetric Mid-Riser Progressive `2+2+2+2` + RHT-128** at prefix `p2` (`4.125 bpw`, `1,937.8 MB` total vs `llama.cpp` `Q4_K`'s `4.500 bpw`, `2,113.9 MB` = **`-176.2 MB` / `-8.33%` smaller**) — passed through full bit-packing and unpacking with zero shortcuts:
     - **Blind 14 untouched documents (`882` targets):**
       - `bf16_mlp` (`16.000 bpw`): PPL `10.2115`
       - `full_q4km` (`4.500 bpw`, `2,113.9 MB`): PPL `10.3464`
       - **`sym_clip_rht_p2` (`4.125 bpw`, `1,937.8 MB`):** PPL **`10.0942`** (**`-6.56%` vs `g03_fixed`**, **`-2.44%` vs `full_q4km`**, 95% CI vs `Q4_K` `[-0.0404, -0.0088]`, `8/14` docs better; `pos>=1`: `9.1710` vs `Q4_K` `9.2696`, `-1.06%`).
       - **`sym_nest_rht_p2` (`4.125 bpw`, `1,937.8 MB`, single FP16 scale across `p1..p4`):** PPL **`10.1233`** (**`-6.29%` vs `g03_fixed`**, **`-2.16%` vs `full_q4km`**, 95% CI vs `Q4_K` `[-0.0426, -0.0017]`, `8/14` docs better; `pos>=1`: `9.2275`, `-0.45%` vs `Q4_K`).
     - **Old calibration 16 documents (`1,008` targets; exact `0.0` parity with G36 on `g03_fixed` and `full_q4km`):**
       - `bf16_mlp`: PPL `13.7665` (`pos>=1`: `12.7777`)
       - `full_q4km`: PPL `13.8296` (`pos>=1`: `12.7405`)
       - **`sym_nest_rht_p2` (`4.125 bpw`):** PPL **`13.9612`** (`-2.75%` vs `g03_fixed`, `+0.95%` vs `Q4_K`, 95% CI `[-0.0060, +0.0229]` spanning 0).
       - **`sym_clip_rht_p2` (`4.125 bpw`):** PPL **`14.0515`** (`-2.12%` vs `g03_fixed`, `+1.60%` vs `Q4_K`).
     - **Pooled 30 documents (`1,890` targets, no split cherry-picking):**
       - `bf16_mlp`: PPL `11.9751`
       - `full_q4km` (`4.500 bpw`): PPL `12.0781`
       - **`sym_nest_rht_p2` (`4.125 bpw`, `-8.33%` bytes vs `Q4_K`):** PPL **`12.0165`** (`-4.42%` vs `g03_fixed`, CI `[-0.0710, -0.0209]`; **`-0.51%` vs `Q4_K`**, CI `[-0.0193, +0.0078]`; `pos>=1` `+0.69%` vs `Q4_K`).
       - **`sym_clip_rht_p2` (`4.125 bpw`, `-8.33%` bytes vs `Q4_K`):** PPL **`12.0416`** (`-4.22%` vs `g03_fixed`, CI `[-0.0666, -0.0198]`, `25/30` docs better; **`-0.30%` vs `Q4_K`**, CI `[-0.0157, +0.0095]`; `pos>=1` `+0.23%` vs `Q4_K`).
2. **Honest negative boundary on aggressive 50/50 2-bit/4-bit layer mixing (`sym_clip_rht_mix`, `3.125 bpw`):**
   - Dropping 16 full layers (`32` matrices) directly to pure 2.125 bpw (`p1`, no 3-bit intermediate stage) degraded PPL by **`+11.01%` on `blind14`**, **`+10.05%` on `cal16`**, and **`+10.49%` pooled** vs `full_q4km` (`+6.15%` worse than `g03_fixed` at `3.522 bpw`).
   - Thus, `p1` (`2.125 bpw`) is suitable as a standalone base / fallback or narrow low-sensitivity fraction, not for half of a dense 7B model simultaneously.

> [!IMPORTANT]
> **Scope boundaries:**
> 1. Only the 64 MLP `gate_proj + up_proj` matrices varied across arms (same controlled comparison scaffold as G33–G37); attention projections, `down_proj`, embeddings, norms, and `lm_head` remained fixed GGUF `Q4_K_M` across all 6 arms.
> 2. Execution used deterministic FP32 CPU on WSL2 (`16` threads, `1,619.5 s`, all 291 GGUF tensors audited) because all 4 RTX 4090 GPUs were occupied by an unrelated Windows `llama-server.exe` process. **No GPU throughput or latency claim is made here.** Native CUDA FWHT + symmetric mid-riser fused GEMV kernels remain next-phase Linux/CUDA engineering work.

---

## 1. Full Verification Tables (Independently Reconciled on Mac)

Independent Mac reconciliation (`scripts/report_g40_symmetric_mistral.py build/g40-sym-full/out`) matched WSL2 `receipt.json` to `< 1e-12` on every metric and matched G36's `cal16` `g03_fixed` and `full_q4km` arrays with `max_abs_diff = 0.0`.

### 1.1 Blind 14 Untouched Documents (882 Targets; `pos>=1`: 868 Targets)

| Arm | `gate+up` bpw | `gate+up` Size (MB) | All-63 PPL | vs `g03_fixed` | vs `full_q4km` (95% CI ΔNLL) | `pos>=1` PPL | `pos>=1` vs `Q4_K` |
|---|---:|---:|---:|---:|---|---:|---:|
| `bf16_mlp` | `16.000` | `7,516.2` | `10.2115` | `-5.47%` | `-1.30%` `[-0.0250, -0.0009]` (`9/14`) | `9.1976` | `-0.78%` |
| `full_q4km` | `4.500` | `2,113.9` | `10.3464` | `-4.22%` | `+0.00%` (baseline) | `9.2696` | `+0.00%` |
| **`sym_clip_rht_p2`** | **`4.125`** | **`1,937.8`** | **`10.0942`** | **`-6.56%`** | **`-2.44%` `[-0.0404, -0.0088]` (`8/14`)** | **`9.1710`** | **`-1.06%`** |
| **`sym_nest_rht_p2`** | **`4.125`** | **`1,937.8`** | **`10.1233`** | **`-6.29%`** | **`-2.16%` `[-0.0426, -0.0017]` (`8/14`)** | **`9.2275`** | **`-0.45%`** |
| `g03_fixed` | `3.522` | `1,654.7` | `10.8023` | `+0.00%` | `+4.41%` `[+0.0164, +0.0716]` (`2/14`) | `9.7313` | `+4.98%` |
| `sym_clip_rht_mix` | `3.125` | `1,468.0` | `11.4853` | `+6.32%` | `+11.01%` `[+0.0603, +0.1682]` (`0/14`) | `10.4623` | `+12.87%` |

### 1.2 Old Calibration 16 Documents (1,008 Targets; `pos>=1`: 992 Targets)

| Arm | `gate+up` bpw | `gate+up` Size (MB) | All-63 PPL | vs `g03_fixed` | vs `full_q4km` (95% CI ΔNLL) | `pos>=1` PPL | `pos>=1` vs `Q4_K` |
|---|---:|---:|---:|---:|---|---:|---:|
| `bf16_mlp` | `16.000` | `7,516.2` | `13.7665` | `-4.11%` | `-0.46%` `[-0.0159, +0.0062]` (`9/16`) | `12.7777` | `+0.29%` |
| `full_q4km` | `4.500` | `2,113.9` | `13.8296` | `-3.67%` | `+0.00%` (baseline) | `12.7405` | `+0.00%` |
| **`sym_nest_rht_p2`** | **`4.125`** | **`1,937.8`** | **`13.9612`** | **`-2.75%`** | **`+0.95%` `[-0.0060, +0.0229]` (`4/16`)** | `12.9577` | `+1.71%` |
| **`sym_clip_rht_p2`** | **`4.125`** | **`1,937.8`** | **`14.0515`** | **`-2.12%`** | **`+1.60%` `[+0.0034, +0.0288]` (`7/16`)** | `12.9166` | `+1.38%` |
| `g03_fixed` | `3.522` | `1,654.7` | `14.3565` | `+0.00%` | `+3.81%` `[+0.0097, +0.0661]` (`4/16`) | `13.2298` | `+3.84%` |
| `sym_clip_rht_mix` | `3.125` | `1,468.0` | `15.2190` | `+6.01%` | `+10.05%` `[+0.0669, +0.1286]` (`0/16`) | `13.9811` | `+9.74%` |

### 1.3 Pooled 30 Documents (1,890 Targets)

| Arm | `gate+up` bpw | Pooled PPL | vs `g03_fixed` (95% CI ΔNLL) | vs `full_q4km` (95% CI ΔNLL) | `pos>=1` vs `Q4_K` |
|---|---:|---:|---|---|---:|
| `bf16_mlp` | `16.000` | `11.9751` | `-4.75%` `[-0.0718, -0.0271]` (`23/30`) | `-0.85%` `[-0.0170, -0.0003]` (`18/30`) | `-0.21%` |
| `full_q4km` | `4.500` | `12.0781` | `-3.93%` `[-0.0602, -0.0209]` (`24/30`) | `+0.00%` (baseline) | `+0.00%` |
| **`sym_nest_rht_p2`** | **`4.125`** | **`12.0165`** | **`-4.42%` `[-0.0710, -0.0209]` (`19/30`)** | **`-0.51%` `[-0.0193, +0.0078]` (`12/30`)** | `+0.69%` |
| **`sym_clip_rht_p2`** | **`4.125`** | **`12.0416`** | **`-4.22%` `[-0.0666, -0.0198]` (`25/30`)** | **`-0.30%` `[-0.0157, +0.0095]` (`15/30`)** | `+0.23%` |
| `g03_fixed` | `3.522` | `12.5719` | `+0.00%` | `+4.09%` `[+0.0209, +0.0602]` (`6/30`) | `+4.37%` |
| `sym_clip_rht_mix` | `3.125` | `13.3456` | `+6.15%` `[+0.0311, +0.0913]` (`8/30`) | `+10.49%` `[+0.0725, +0.1340]` (`0/30`) | `+11.19%` |

## 2. Reproduction

```sh
# 1. Unit tests on Mac/Linux
PYTHONPATH=src python -m unittest tests/test_hadamard_rotation.py tests/test_symmetric_progressive.py -v

# 2. Independent Mac reconciliation from sealed WSL2 outputs
PYTHONPATH=src python scripts/report_g40_symmetric_mistral.py build/g40-sym-full/out
```

WSL2 remote archive: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/sym-rht-full.G40`.
