# Can two calibrated channel gains pay for a missing residual group?

Development experiment registered before fit. Reuse Mistral-7B-v0.1,
the [sealed learned bands](MISTRAL_LEARNED_BANDS.md), panels and GPU 0.
No new download or publication data. Retain the unmodified cheap router
and exact selected W4-up/T8-down endpoints. Compare 7 vs 8 bands/layer.

Fit on 32 × 64 calibration inputs only, traversing the fully refined
quantized graph (teacher = the reachable endpoint, not BF16). For each
layer use the W4 gate and G2 up to select seven coactive groups. On
**unselected** activations fit one up gain per channel, least-squares
to gated W4 up with ridge 0.1 toward one. On these gain-adjusted
inputs fit one down-column gain by matrix-free preconditioned conjugate
gradient (six iterations) to match the T8 high-endpoint projected
unselected activations; same diagonal ridge. Clamp to [0.5,2] and
round to FP16 **before use**, including when fitting down. Zeros keep
unit gain. No labels, panel-specific adjustments or retuning.

Controls: repeated old eight; plain seven; explicitly stored identity
gains at seven; up only, down only (the same fitted tables as joint),
both at seven. Each arm evaluates its own causal history. Score both
64-window panels vs their own frozen llama.cpp Q4. Primary internal
gate: joint seven beats both plain seven and incumbent eight on **both**
panels (one-sided 95% paired NLL upper <0). External dev upper relative
PPL ≤+1%; 4 GiB warm guest read ≤430,000,000 B. Trace actual selected
extents and keep the full model oracle, physical FFN witness and
storage-only time distinct. Do not assume scalar corrections buy accuracy.

## Result: improves seven, not a reliable win over eight

| Matched Mistral-7B-v0.1 path | Development PPL ↓ | Second panel PPL ↓ |
|---|---:|---:|
| External Q4_K_M | 11.9734 | 13.3127 |
| Incumbent eight (no gains) | 13.6105 | 14.7692 |
| Seven, no gains | 13.7308 | 14.8781 |
| Seven, explicit unit multiplies | 13.7308 | 14.8781 |
| Seven, fitted up only | 13.5533 | 14.7529 |
| Seven, fitted down only | 13.7221 | 14.8063 |
| Seven, both tables | **13.5753** | **14.7247** |

The frozen eight control reproduces prior predictions; explicit unit
multiplies reproduce the unadjusted seven logits and routes. The identity
control initially constructed FP16 ones in the scorer. Two additional
workers then loaded 32 actual serialized unit pages (no fitted pages
mounted) and reproduced plain-seven predictions and routes on both
panels. Joint gains beat plain seven (upper
relative PPL −0.43% / −0.40%), but not incumbent eight (upper **+0.37%
/ +0.42%**). Against Q4 the upper limits are +16.00% / +13.28%.
On fit inputs, mean per-layer relative squared unselected contribution
error fell 0.1782 → 0.1699; all 32 layers improved. This does not override
the whole-model result.

All 32 physical 61,440 B pages were loaded once (1,966,080 B cold).
Independent fixed-input GPU FFN replay matched the batched reference
at all 32 layers (maximum relative L2 1.33e−6); 224 requested joint
extents, 128,450,560 B. With layer 0's gain and children missing, the
operator used unit gains and G2. Layer 17 had valid gains but children
from another layer: it used the gain-adjusted G2 base. Independent CPU
replays passed for both. Frozen warm route sweeps, eight token IDs,
forward/reverse, one warm-up per worker, eight direct readers:

| Host cap | Actual guest B/token | Calls/token | Mean / p95, read only |
|---|---:|---:|---:|
| 4 GiB | 428,081,152 | 368 | 59.15 / 59.32 ms |
| 2 GiB | 2,211,250,176 | 1,286 | 298.53 / 299.42 ms |

Single RTX 4090, WSL2 6.6.87.2/ext4, driver 610.88, torch 2.7.1+cu126,
Transformers 4.51.3. Same disjoint fit/development/second inputs as the
learned study: score batch 64 × context 64, 3,072 suffix targets per
panel. No swap; 2/4 GiB are host limits, not the physical VRAM size.
No end-to-end latency measured. No new assets or change to production.

Reproduce on the prepared WSL host: put this source in a fresh
`STUDY/src`, then `bash scripts/run_seven_gains_wsl.sh PHASE ROOT STUDY
[PIN]` for fit, score/gate (gain catalog SHA), physical/faults and
io-1..4 (score SHA). Run `scripts/build_unit_gains.py STUDY/unit` and
unit-score/unit-gate (unit catalog SHA) for the file-backed control.
[Receipt pins](evidence/mistral-seven-gains.sha256).
Portable replay on WSL or Mac, no weights:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/audit_seven_gains.py \
  "$STUDY" "$LEARNED" "$B1" "$W4" "$EXTERNAL_HISTORY" "$FFN_FLOOR"
```
