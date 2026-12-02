# Can cross-layer progressive purchases protect a sensitive down projection?

Exploratory calibration A, specified after the sensitivity and offline-map
studies but before running these arms. A motivated the layer choice; no
independent claim on A. All normal paths use original V4 up/down and
their own cheap two-pass route. Existing WSL assets only, no downloads
or panel E. Compared with (20;60,12,0) at every layer:

- Primary, deep transfer: layer 1 buys 44 instead of 12 W6 down groups,
  still within its 60 W4 groups. Each of layers 24–31 buys 8 instead of
  12 W6 groups. Same total paid leaves, same number of requested groups.
- Isolate recipient-only (32 extra leaves) and donor-only (32 fewer).
- Secondary, wide transfer: layer 1 buys 92 instead of 60 W4 down
  groups, donors buy 56 instead of 60. W6 counts unchanged; equal total.
- Privileged endpoint diagnostic: original BF16-stored down weights at
  layer 1, other layers unchanged. Not matched price, not deployable.

At 3,072 suffix targets compare **only** the primary for progression:
≥1% lower pooled PPL than frozen V4, lower in both halves, paired
one-sided window-bootstrap upper NLL <0. External +1% upper PPL margin
vs matched Q4 assessed separately. Report all controls including both
unfunded interventions and their NLL interaction. Distinguish exact
logical authenticated extents from real guest read/latency measurements.
If the primary fails, do not mine alternative donor/recipient quotas on A.

### Result: transferring 32 leaves did not improve language quality

Mistral-7B-v0.1, existing WSL2 GPU 0 weights, 64 histories × 48 scored
positions. Same 64 input IDs and byte-identical base logits as the earlier
role crossover. Lower PPL is better. Costs below are **optional logical
bytes per position over 32 layers**, not guest/device SSD or H2D counters.

| Intervention | Optional bytes | PPL | vs base |
|---|---:|---:|---:|
| Base V4 | 422,051,840 | 12.02804 | — |
| Recipient only, add 32 deep leaves | 426,639,360 | 12.02620 | −0.0154% |
| Donors only, remove 32 deep leaves | 417,464,320 | 12.03682 | +0.0730% |
| Primary: transfer the deep leaves | 422,051,840 | 12.03212 | +0.0339% |
| Secondary: transfer shallow leaves | 422,051,840 | 12.04609 | +0.1501% |
| Original BF16 down at layer 1 only | not comparable | 12.17633 | +1.2328% |
| External Q4_K_M | not comparable | 11.68322 | — |

Each priced row had 2,560 logical requests, auditing ranks and nested
contiguous extents at the recorded position in each layer. The primary
had +0.0609% / +0.0069% in the two halves, upper +0.1657% vs V4, 31/64
wins; interaction −0.000237 NLL. Its external Q4 gap was +2.9863%,
upper +4.5033%. Neither gate passed. Replacing *only* this projection
with its original weights (FP32 computation) made both halves worse
(+1.311% / +1.155%); that is not a full-BF16 baseline or a test of
intrinsic BF16 quality. This supports investigating whether errors in
the quantized upstream representation are partly compensated, not a
claim that compensation has already been established. Keep V4, no E
or new quotas on A, and no throughput or memory-saving inference.

### Reproduce with existing evidence

On WSL let `d` be `mistral-refinement-regret-v1`, `panel` the existing
`mistral-conditional-up-v1/panel` and `fit` the existing
`mistral-w4-activation-v1/panel/fit.npy`. From the checkout:

```sh
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1
python scripts/audit_down_geometry.py "$d/down-errors-screen" "$d/roles-screen"
python scripts/audit_down_sensitivity.py "$d" "$d/roles-screen" "$panel" --full
python scripts/audit_block_codec_fit.py "$d" "$d" "$fit" "$panel" --cal
python scripts/audit_down_transfer.py "$d" "$d" "$panel"
```

See the [hash ledger](evidence/mistral-down-geometry-sensitivity.sha256).
