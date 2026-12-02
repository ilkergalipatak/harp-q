# Tile-conditional vector assignment without propagating errors

**Separate candidate**, registered after the no-propagation arm of the
[feedback study](MISTRAL_V4_VECTOR_FEEDBACK.md) looked favorable. That
study failed its nominated arm. No new method is declared successful on its
exploratory controls. Confirm on **all 96 other physical stripes** in
each layer: 1,610,612,736 distinct up weights. Same known 32 fit histories,
not independent new text. Two-way cross-fit first/last 16 windows, one
model and encoder recipe, no feedback at either stage, no tuning.

For each of the 32 input tiles compute 128×128 uncentered fit covariance,
add 0.1 times the whole-layer mean input variance (uncentered second
moment) to the diagonal. For each 4-vector, measure error in the Schur
metric conditional on the remaining coordinates of **that tile**; choose
the nearest original V4 word at its fixed original FP16 scale. W4
encodes BF16 minus its actually emitted W2. Same codebook, parents, size,
alignments and quotas; rebind each new child to its *new* parent digest.
No statistics, BF16 or fitting at inference. Compare real unpaid W2 and
paid W4 output errors using actual per-channel squared gates as before.

Require equal-layer W2 SSE ≤0.95 and paid W4 ≤1.02 separately on **both
halves and the whole holdout** in **both** directions, and ≥24/32 W2 layers
better on each whole holdout. Require checks of real emitted words against
direct CPU Schur elimination, unchanged baseline and packet prices.
Only then fit all 32 histories, encode all 112 stripes per layer and test
the single unscaled candidate on A against original V4 and matched Q4_K_M.
For A require ≥1% lower PPL vs V4, better on both halves and one-sided
paired window-bootstrap upper NLL <0. External gate separately: upper
relative PPL ≤+1% vs Q4. Only an internal pass warrants development C.
Also report parent-only/paid-endpoint-only counterfactuals on A, never
mixing the raw frames of different banks. No timing from quality runs.

## Local confirmation passes, full-model language gate fails

Mistral-7B-v0.1 on WSL2/ext4 VHD, one physical RTX 4090 GPU 0, driver
610.88, PyTorch 2.7.1+cu126, FP64 assignment, FP32 language, TF32 off,
distinct 4 GiB no-swap scopes. These were layer-major offline runs. On all
96 remaining stripes, 32/32 layers improved unpaid W2 in **both** directions.
Forward held W2/W4 ratios 0.92558/0.90341; reverse 0.92575/0.89756.
Worst eight-window half: W2 0.93025, W4 0.90761. Independently checked 768
actual emitted indices. Local improvement justified bank conversion.

The complete bank encoded 1,879,048,192 up weights, unchanged 543,162,368
parent + 513,802,240 child bytes; all 64 overlay files rehashed, all scored
children decoded against their new parent. Verified 384 further indices,
and unchanged stock predictions at fit and A. Entire language graph still
buys 422,051,840 optional logical B/token, **not a physical read measurement**.

| A, 64 histories × 48 suffix positions | PPL ↓ | vs stock | Paired one-sided upper |
|---|---:|---:|---:|
| Original V4 | 12.02804 | — | — |
| New unpaid W2 only, old complete paid W4 (diagnostic) | 12.05850 | +0.253% | +0.839% |
| Old unpaid W2, new complete paid W4 (diagnostic) | 12.05950 | +0.261% | +0.604% |
| New W2 plus its own W4 | 12.08181 | +0.447% | +1.096% |
| External Q4_K_M | 11.68322 | — | — |

The complete candidate lost on both halves (+0.254%/+0.640%), 32/64
window wins, +3.412% vs Q4 (upper +5.015%). No internal/external pass, no
C, live clocks or deployment. These repeated observations make squared
up-projection error an insufficient **promotion criterion**, not a useless
engineering diagnostic. The [next experiment](MISTRAL_V4_LANGUAGE_MAP.md)
uses actual next-token loss for offline selection rather than retuning the
local loss. Fit/A numeric audits independently replayed on Mac, all decisions
and HARP values identical, external PPL differs by one last bit.

Reproduce in fresh WSL output dirs: `schur-verify`; audit with
`scripts/audit_schur.py RECEIPT TABLE_PAGE`; only on pass run `schur-bank`,
audit with `--bank`; `schur-screen ROOT D CATALOG_SHA`; replay using
`scripts/audit_unpaid_full.py D PANEL_A Q4_A REUSE screen --schur-table
TABLE_PAGE --raw` (omit `--raw` for a portable archive).
[Ledger](evidence/mistral-v4-schur-assignment.sha256); private archive SHA-256
`b7231da5b0c6ecb62d855213afbda9a1d3fac35921f25ba7acd4959efee2c5b9`.
