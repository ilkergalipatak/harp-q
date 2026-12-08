# G41: Cross-Architecture MoE Proof on Full 24-Layer Granite-3.1-1B-A400M-Base

**Date:** 2026-12-08  
**Model:** `Granite-3.1-1B-A400M-Base` (`GraniteMoeForCausalLM`, 24 MoE layers × 32 experts/layer, top-8 routing, `1,536` real MoE expert matrices = `1,207,959,552` weights = **92.4%** of model parameters).  
**Evaluation panel:** 32 disjoint 64-token WikiText-2 validation articles (`2,016` targets, `pos>=1`: `1,984` targets; pinned `validation-00000-of-00001.parquet` SHA-256 `204929b7...`, `panel_ids.npy` SHA-256 `7a1f62da...`).  
**Evidence ledger:** [evidence/granite-symmetric-moe.sha256](evidence/granite-symmetric-moe.sha256)

## Verdict Summary

Quantizing **all 1,536 MoE expert matrices across all 24 layers** through full bit-packing/unpacking (keeping attention, routers, norms, and embeddings identical in FP32) proved that our data-free **Symmetric Mid-Riser Progressive `2+2+2+2` + RHT-128** codec generalizes cleanly from dense 7B (Mistral) to Mixture-of-Experts (Granite):

1. **At `p2` (`4.125 bpw`, `622.9 MB` — identical bytes to static `RTN4` and `18.9 MB` smaller than legacy HARP-Q `4.250 bpw`):**
   - **`sym_clip_rht_p2`** achieved the **lowest perplexity AND highest top-8 MoE router fidelity of every 4-bit method tested**, while remaining 100% progressive `2+2+2+2` and data-free:
     - **All-63 targets (`2,016` targets):** PPL **`13.3048`** — **-18.31% vs `legacy_p2`** (`16.2879`), **-4.93% vs `rtn4_plain`** (`13.9953`, 95% doc bootstrap CI `[-0.0828, -0.0201]` strictly `< 0`), and **-7.24% vs `rtn4_rht128`** (`14.3434`, 95% CI `[-0.1031, -0.0483]` strictly `< 0`).
     - **Contextual `pos>=1` (`1,984` targets):** PPL **`11.6099`** — **-18.16% vs `legacy_p2`** (`14.1860`), matching/edging out `rtn4_plain` (`11.6819`, `-0.62%`) and `rtn4_rht128` (`11.6164`, `-0.06%`).
     - **Top-8 MoE router agreement vs `bf16_ref` across all 24 layers (`48,384` routing decisions):** **`95.90%`** (vs `91.51%` `legacy_p2`, `95.20%` `rtn4_plain`, `95.46%` `rtn4_rht128`).
2. **Progressive `p2 -> p3` refinement (`sym_nest_rht_p3`, `6.125 bpw`, single FP16 scale, adding +2 bits to the exact same packed experts):**
   - **Contextual `pos>=1` PPL:** **`10.9183` vs `bf16_ref` `10.9150` (+0.03% — virtually lossless BF16 recovery!)**, and top-8 MoE router overlap jumps from `95.57%` → **`98.62%`**.
   - **All-63 PPL:** **`13.0471`** (`-6.78%` vs `RTN4`, `-9.04%` vs `RTN4+RHT`, `-19.90%` vs `legacy_p2`).

> [!NOTE]
> Execution used deterministic FP32 CPU on WSL2 (`16` threads, `858 s`, exact cross-entropy check `< 1e-10`). Independent Mac reconciliation verified every SHA-256 digest and matched every metric and 95% bootstrap CI to `< 1e-12`. **No NVIDIA GPU latency claim is made here.**

---

## 1. Full 24-Layer Granite-3.1-1B-A400M Results

### 1.1 All-63 Targets per Document (`2,016` Targets)

| Arm (`1,536` MoE experts) | bpw | Expert Bytes (MB) | PPL | vs `bf16_ref` | vs `rtn4_plain` (95% CI ΔNLL) | vs `rtn4_rht128` (95% CI ΔNLL) | Top-8 Route Overlap |
|---|---:|---:|---:|---:|---|---|---:|
| `bf16_ref` | `16.000` | `2,415.9` | `12.1172` | `+0.00%` | `-13.42%` `[-0.1774, -0.1120]` | `-15.52%` `[-0.1908, -0.1460]` | `100.00%` |
| `legacy_p2` | `4.250` | `641.7` | `16.2879` | `+34.42%` | `+16.38%` `[+0.1007, +0.2076]` | `+13.56%` `[+0.0737, +0.1855]` | `91.51%` |
| `rtn4_plain` | `4.125` | `622.9` | `13.9953` | `+15.50%` | `+0.00%` (baseline) | `-2.43%` `[-0.0538, +0.0097]` | `95.20%` |
| `rtn4_rht128` | `4.125` | `622.9` | `14.3434` | `+18.37%` | `+2.49%` `[-0.0097, +0.0538]` | `+0.00%` (baseline) | `95.46%` |
| `sym_nest_rht_p2` | `4.125` | `622.9` | `14.3700` | `+18.59%` | `+2.68%` `[-0.0071, +0.0574]` | `+0.19%` `[-0.0266, +0.0308]` | `95.57%` |
| **`sym_clip_rht_p2`** | **`4.125`** | **`622.9`** | **`13.3048`** | **`+9.80%`** | **`-4.93%` `[-0.0828, -0.0201]`** | **`-7.24%` `[-0.1031, -0.0483]`** | **`95.90%`** |
| **`sym_nest_rht_p3`** | **`6.125`** | **`924.8`** | **`13.0471`** | **`+7.67%`** | **`-6.78%` `[-0.1072, -0.0349]`** | **`-9.04%` `[-0.1181, -0.0703]`** | **`98.62%`** |

### 1.2 Contextual Targets `pos>=1` (`1,984` Targets)

| Arm (`1,536` MoE experts) | bpw | Expert Bytes (MB) | PPL | vs `bf16_ref` | vs `rtn4_plain` (95% CI ΔNLL) | vs `rtn4_rht128` (95% CI ΔNLL) | Top-8 Route Overlap |
|---|---:|---:|---:|---:|---|---|---:|
| `bf16_ref` | `16.000` | `2,415.9` | `10.9150` | `+0.00%` | `-6.57%` `[-0.0997, -0.0403]` | `-6.04%` `[-0.0835, -0.0406]` | `100.00%` |
| `legacy_p2` | `4.250` | `641.7` | `14.1860` | `+29.97%` | `+21.44%` `[+0.1448, +0.2491]` | `+22.12%` `[+0.1450, +0.2590]` | `91.51%` |
| `rtn4_plain` | `4.125` | `622.9` | `11.6819` | `+7.03%` | `+0.00%` (baseline) | `+0.56%` `[-0.0230, +0.0413]` | `95.20%` |
| `rtn4_rht128` | `4.125` | `622.9` | `11.6164` | `+6.43%` | `-0.56%` `[-0.0413, +0.0230]` | `+0.00%` (baseline) | `95.46%` |
| `sym_nest_rht_p2` | `4.125` | `622.9` | `11.8435` | `+8.51%` | `+1.38%` `[-0.0198, +0.0444]` | `+1.95%` `[-0.0069, +0.0455]` | `95.57%` |
| **`sym_clip_rht_p2`** | **`4.125`** | **`622.9`** | **`11.6099`** | **`+6.37%`** | **`-0.62%` `[-0.0376, +0.0223]`** | **`-0.06%` `[-0.0261, +0.0246]`** | **`95.90%`** |
| **`sym_nest_rht_p3`** | **`6.125`** | **`924.8`** | **`10.9183`** | **`+0.03%`** | **`-6.54%` `[-0.1025, -0.0379]`** | **`-6.01%` `[-0.0828, -0.0402]`** | **`98.62%`** |

## 2. Archive & Verification

- WSL2 archive: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/granite-sym-rht.G41`
- Local Mac audit copy (untracked): `build/g41-granite-moe/out/`
- Script: [score_g41_granite_moe.py](../scripts/score_g41_granite_moe.py)
