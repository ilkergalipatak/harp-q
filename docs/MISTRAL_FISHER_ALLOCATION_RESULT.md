# G36–G37: Sensitivity-Weighted Static Budget Allocation on Full Mistral-7B

**Date:** 2026-12-08  
**Protocol:** [MISTRAL_FISHER_ALLOCATION_PROTOCOL.md](MISTRAL_FISHER_ALLOCATION_PROTOCOL.md)  
**Frozen rule SHA-256:** `7d4ce72921b6d03b3868d3221478bfa10b7e11f226250eb8f032413b3f1b1b7b`  
**Blind 32-document panel seal SHA-256:** `62f043d5b7384b9381c8819ebb1b51219ee080b62f8bd780ad68899b6d2be97b`  
**Evidence ledger:** [evidence/mistral-fisher-allocation.sha256](evidence/mistral-fisher-allocation.sha256)

## Verdict Summary

1. **G36 (old calibration screen, 16 documents, 1,008 targets, cap `<= 229,462,016 B`):**
   - Replacing G03's raw-SSE fixed allocation (`84E+133O`, PPL `14.3565`) with exact two-price knapsack over calibration-only loss-sensitivity scores (`opt_fisher`, `8E+201O`, `-98,304 B`, `-8` optional reads) reduced calibration PPL by **-1.74%** (`14.3565 -> 14.1068`, `ΔNLL = -0.01755`), recovering **47.0%** of the gap to full `Q4_K_M` (`13.8296`).
   - `opt_gnorm_down` (`2E+206O`, `-512,000 B`, `-9` optional reads) reduced calibration PPL by **-1.55%** (`14.3565 -> 14.1334`, `ΔNLL = -0.01566`).
   - Ablations proved both components were needed: shifting budget even→odd using raw SSE alone (`opt_odd_raw_ctrl`, `0E+208O`) gave only `-0.28%` PPL, and applying Fisher scores under G03's locked `84E+133O` split (`prot_fisher`) gave only `-0.53%` PPL. Relative-SSE normalization (`prot_down_rel`, `opt_down_rel`) degraded PPL by `+4.75%` and `+3.35%`.
2. **G37 (strictly disjoint 32-document blind panel, 2,016 targets, zero collisions, zero tuning):**
   - **Preregistered primary gate (all 63 targets/doc, paired 95% document bootstrap upper bound `< 0`):** **NOT PASSED (NO)** for both candidates.
     - `opt_fisher` (`8E+201O`, `229,363,712 B`): PPL `10.7619 -> 10.6772` (**`-0.79%`**), `ΔNLL = -0.00791`, 95% CI `[-0.02261, +0.00632]` (**crosses 0**), both 16-doc halves negative `[-0.0099, -0.0059]`, `19/32` documents improved, `+2.89%` above `full_q4km`.
     - `opt_gnorm_down` (`2E+206O`, `228,950,016 B`): PPL `10.7619 -> 10.6598` (**`-0.95%`**), `ΔNLL = -0.00953`, 95% CI `[-0.02485, +0.00526]` (**crosses 0**), both 16-doc halves negative `[-0.0138, -0.0053]`, `17/32` documents improved, `+2.72%` above `full_q4km`.
     - `full_q4km` external ceiling: PPL `10.3774` (`-3.57%` vs `g03_fixed`), `ΔNLL = -0.03638`, 95% CI `[-0.05468, -0.01971]`, `25/32` documents improved.
   - **Post-hoc diagnostic (`pos==0` cold-start anomaly vs `pos>=1` contextual targets; NOT a replacement for the preregistered gate):**
     - WikiText windows in G30/G32/G33/G37 are encoded with `add_special_tokens=False` (no BOS `<s>` token). At `pos==0` (single-token un-BOS'd cold start, mean NLL `9.08–9.50`), **even the full `Q4_K_M` ceiling scores `+0.23425` nats worse than `g03_fixed`** (`9.3099` vs `9.0756`, `2/32` wins), and `opt_fisher` / `opt_gnorm_down` score `+0.42054` / `+0.37280` nats worse (`1/32` wins), because `g03_fixed`'s 2-bit early layers produce flatter, higher-entropy cold-start logits.
     - Across the remaining **1,984 contextual targets (`pos>=1`)**, both candidates show strictly negative paired 95% document bootstrap intervals at lower bytes and fewer optional reads:
       - `opt_fisher`: PPL `9.6596 -> 9.5176` (`-1.47%`), `ΔNLL = -0.01482`, 95% CI `[-0.02967, -0.00063]`, halves `[-0.01634, -0.01329]`, `20/32` wins (recovers **36.4%** of the contextual gap to `full_q4km`).
       - `opt_gnorm_down`: PPL `9.6596 -> 9.5092` (`-1.56%`), `ΔNLL = -0.01570`, 95% CI `[-0.03114, -0.00081]`, halves `[-0.01943, -0.01197]`, `20/32` wins (recovers **38.5%** of the contextual gap to `full_q4km`).
3. **Architectural takeaway:** Reversing G33's `+1.29%` regression into a `-0.79% / -0.95%` full-window (`-1.47% / -1.56%` contextual) improvement at lower marginal bytes confirms that G03 misallocated bytes by ignoring layer-depth sensitivity. However, **even after globally optimal sensitivity reallocation, a `+2.54%` to `+2.89%` PPL gap to `full_q4km` remains**. Closing that gap requires improving the progressive quantizer representation itself (tested next in G38 via RHT-128 Hadamard tile rotation), not only rearranging existing unrotated 2+2-bit packets.

---

## 1. Execution Environment and Integrity Audit

- **Host:** Windows/WSL2 (`DESKTOP-8E2NU30`, AMD Threadripper PRO 9955WX, PyTorch `2.7.1+cu126`, deterministic FP32 CPU `--device cpu --threads 16`, `torch.use_deterministic_algorithms(True)`). All four RTX 4090 GPUs were occupied by an unrelated Windows `llama-server.exe` process and were left untouched.
- **Scope boundary:** CPU FP32 runs are exact mathematical quality evaluations only and **must not** be interpreted as NVIDIA latency or throughput measurements.
- **Cross-device parity (G36 vs sealed G34 RTX 4090 GPU 0):** `max_abs = 4.08e-4` nat (`< 1e-3` tolerance), `max_ce_diff <= 1.36e-14` across all G36 and G37 arms, and bit-exact `torch.equal` agreement on all 16 even-layer `Q4_K` reconstructions against native `libggml-base.so`. All 291 Mistral-7B GGUF tensors were audited (`tensors_audited == 291`).
- **Independent Mac reconciliation:** Downloading G37's `out/` arrays to Mac and running `scripts/report_blind_allocations.py build/g37-blind-alloc/out` reproduced WSL2's `decision.json` **byte-for-byte** (`5dfd2550f2e37f8266e08c4bd69a3180ebf6a8b70fd74cbcb13e1e464f72edec`).
- **Blind panel integrity (`freeze_g37_blind_panel.py`):** Verified and excluded G30 (`c18190a0...`), G32 (`08f28c52...`), and G33 (`d933625d...`) seals (`available_after_previous == 46`), drew 32 untouched WikiText articles (`2,048` tokens, `2,016` targets), and verified `collisions == 0` against `wiki_test`, `wiki_validation`, `shakespeare.txt`, all 64 historical screen windows, and all other training articles.

---

## 2. G36 Old-Calibration 9-Arm Screen (16 Docs, 1,008 Targets)

Inputs pinned exclusively to `block-fit-inputs.i64` (`3cc4bb62...`) and G35 sensitivity vectors (`grad_second_448.npy` `73ffa3f4...`, `grad_norm_down_448.npy` `2e41d048...`). Runtime: `463.87 s`.

| Arm | Even+Odd | Marginal Bytes | Mean NLL | PPL | ΔNLL vs `g03_fixed` | Rel PPL vs `g03` | vs `full_q4km` | Better Docs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `g03_fixed` | `84E+133O` | `229,462,016` | `2.66421` | `14.3565` | `+0.00000` | `+0.00%` | `+3.81%` | — |
| `opt_fisher` | `8E+201O` | `229,363,712` | `2.64666` | `14.1068` | `-0.01755` | `-1.74%` | `+2.00%` | `10/16` |
| `opt_gnorm_down` | `2E+206O` | `228,950,016` | `2.64854` | `14.1334` | `-0.01566` | `-1.55%` | `+2.20%` | `9/16` |
| `prot_fisher` | `84E+133O` | `229,462,016` | `2.65893` | `14.2809` | `-0.00528` | `-0.53%` | `+3.26%` | `9/16` |
| `prot_gnorm_down` | `84E+133O` | `229,462,016` | `2.66381` | `14.3509` | `-0.00039` | `-0.04%` | `+3.77%` | `8/16` |
| `opt_odd_raw_ctrl` | `0E+208O` | `229,179,392` | `2.66141` | `14.3165` | `-0.00280` | `-0.28%` | `+3.52%` | `9/16` |
| `prot_down_rel` | `84E+133O` | `229,462,016` | `2.71058` | `15.0380` | `+0.04637` | `+4.75%` | `+8.74%` | `6/16` |
| `opt_down_rel` | `0E+208O` | `229,179,392` | `2.69712` | `14.8370` | `+0.03292` | `+3.35%` | `+7.28%` | `5/16` |
| `full_q4km` | `FULL_Q4` | — | `2.62681` | `13.8296` | `-0.03739` | `-3.67%` | `+0.00%` | `12/16` |

---

## 3. G37 Blind 32-Document Evaluation (2,016 Targets)

Frozen masks promoted from G36 with zero refit. Runtime: `273.91 s`.

### 3.1 Preregistered Primary Outcome (All 63 Targets/Document, 2,016 Targets)

| Arm | Even+Odd | Marginal Bytes (Δ vs G03) | Mean NLL | PPL | ΔNLL vs `g03` | Rel PPL | 95% Doc Bootstrap CI (ΔNLL) | Two 16-doc Halves | Better Docs | Prereg Gate | vs `full_q4km` |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|
| `g03_fixed` | `84E+133O` | `229,462,016` (`0`) | `2.37601` | `10.7619` | `+0.00000` | `+0.00%` | — | — | — | BASE | `+3.71%` |
| `opt_fisher` | `8E+201O` | `229,363,712` (`-98,304`) | `2.36811` | `10.6772` | `-0.00791` | `-0.79%` | `[-0.02261, +0.00632]` | `[-0.0099, -0.0059]` | `19/32` | **NO** | `+2.89%` |
| `opt_gnorm_down` | `2E+206O` | `228,950,016` (`-512,000`) | `2.36648` | `10.6598` | `-0.00953` | `-0.95%` | `[-0.02485, +0.00526]` | `[-0.0138, -0.0053]` | `17/32` | **NO** | `+2.72%` |
| `full_q4km` | `FULL_Q4` | — | `2.33963` | `10.3774` | `-0.03638` | `-3.57%` | `[-0.05468, -0.01971]` | `[-0.0492, -0.0236]` | `25/32` | YES (ceiling) | `+0.00%` |

### 3.2 Post-Hoc Position Breakdown (`pos==0` vs `pos>=1`)

> [!NOTE]
> The split below was inspected **after** unsealing G37 to explain why both halves were negative while the 95% CI crossed zero. It does **not** alter the preregistered primary verdict above (`NO`).

| Arm | `pos==0` Mean NLL (`32` targets) | `pos==0` ΔNLL vs `g03` (`wins`) | `pos>=1` PPL (`1,984` targets) | `pos>=1` ΔNLL vs `g03` | `pos>=1` Rel PPL | `pos>=1` 95% Doc CI (ΔNLL) | `pos>=1` Halves | `pos>=1` Wins | `pos>=1` vs `Q4_K_M` |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `g03_fixed` | `9.0756` | `+0.00000` | `9.6596` | `+0.00000` | `+0.00%` | — | — | — | `+4.16%` |
| `opt_fisher` | `9.4962` | `+0.42054` (`1/32`) | `9.5176` | `-0.01482` | `-1.47%` | `[-0.02967, -0.00063]` | `[-0.01634, -0.01329]` | `20/32` | `+2.63%` |
| `opt_gnorm_down` | `9.4484` | `+0.37280` (`1/32`) | `9.5092` | `-0.01570` | `-1.56%` | `[-0.03114, -0.00081]` | `[-0.01943, -0.01197]` | `20/32` | `+2.54%` |
| `full_q4km` | `9.3099` | `+0.23425` (`2/32`) | `9.2739` | `-0.04075` | `-3.99%` | `[-0.05950, -0.02366]` | `[-0.05312, -0.02838]` | `25/32` | `+0.00%` |

### 3.3 Structural Shift in Allocated Packets (`g03_fixed` → `opt_fisher` / `opt_gnorm_down`)

- **`g03_fixed`** spent `84` upgrades on late even layers (`L20, L22, L24, L26, L28, L30 = 14/14 each`) and left early odd layers (`L03, L05, L07, L09, L11`) completely at `0/14` (2-bit base).
- **`opt_fisher`** freed `76` late even upgrades (`L20..L28 = 0`, `L30 = 3`), placed `5` targeted early even upgrades (`L00=2, L02=1, L04=1, L14=1`), and rescued early odd layers (`L01=14, L03=14, L05=14, L07=14, L09=14, L11=11`), cutting optional reads `217 -> 209` and marginal bytes by `98,304 B`.
- **`opt_gnorm_down`** freed `82` late even upgrades (`L20..L30 = 0`), kept only `L00=1, L14=1`, and upgraded `206/224` odd groups (`L01, L03, L05, L07, L09 = 14/14`, `L11=9`), cutting optional reads `217 -> 208` and marginal bytes by `512,000 B`.

---

## 4. Reproduction

```sh
# 1. Unit tests on Mac/Linux
PYTHONPATH=src python -m unittest tests/test_sensitivity_allocation.py -v

# 2. Independent Mac reconciliation from sealed WSL2 outputs
PYTHONPATH=src python scripts/report_blind_allocations.py build/g37-blind-alloc/out
```

WSL2 remote archives remain intact at:
- G36: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/alloc-screen.G36`
- G37: `/home/ps-a/harpq-wsl-preflight.LPsJWC/protected-rate.ssFVOD/blind-alloc.G37`
