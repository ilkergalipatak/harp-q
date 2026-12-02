# Does fitting unpaid W2 scales improve Mistral language at the original packet price?

Registered after the [32-row held-out preflight](MISTRAL_V4_UNPAID_SCALE.md),
before the full fit or language evaluation. Use all 32 historical fit windows
(2,048 positions, disjoint from A/C); 32 layers, 14,336 up rows per layer.
Use the unchanged baseline carrier, top-20 gate mask, BF16 row targets, squared
SiLU weighting, FP64 ridge 0.1 and ±12.5% multiplicative cap. Freeze W2 indices
and serialize only rounded FP16 scales in existing fields. Preserve the old paid
W4 endpoint as closely as possible: approximate its difference from the new
parent, retaining either the old or newly encoded W4 **whole group** according
to lower squared endpoint error (old wins ties). Rebind every child to its own
authenticated parent. Other projections, precision quotas and frame sizes fixed.

Four arms on A: original, new W2 with original complete paid W4 endpoint
(diagnostic), original W2 with new complete paid W4 endpoint (diagnostic),
and the correctly bound new parent+child (the only candidate). No mismatched
parent/child decode in the diagnostics. Fixed selection rule: 20 up W4,
60 down W4 including 12 W6; down reranks on each arm's actual outputs.
Internal promotion requires ≥1% lower pooled suffix perplexity than original,
improvement in both halves and paired one-sided 95% upper NLL below zero.
External margin: corresponding upper relative PPL ≤+1% vs Q4_K_M. Only an
internal pass opens a C replication. Serving needs separate physical I/O,
memory and decode-clock evidence. No new data, model or panel E.

## Result: the local scale fit did not translate to lower language loss

WSL2 physical RTX 4090 GPU 0, existing Mistral-7B-v0.1, separate 4 GiB
zero-swap scopes, FP32 layer-major language evaluation, TF32 off. No latency
measurement. Fits changed 29,128,509 existing scales; W2 indices were frozen.
The W4 encoder retained the new residual in 14,369,805 groups and reused the
old one elsewhere. Rebasing reduced pooled paid endpoint weight SSE from
136.385 to 96.553 vs blindly keeping the old residual, but did not restore
the original paid endpoint exactly. All 32 independent CPU scale regressions
and 64 sampled CPU prefix decodes passed; all 64 candidate files rehashed.
Original/overlay up bytes: 543,162,368 parent + 513,802,240 child each.
Unchanged planned optional traffic: 422,051,840 B/position, not SSD telemetry.

| A, 3,072 suffix targets | PPL ↓ | vs original | One-sided paired upper |
|---|---:|---:|---:|
| Original HARP-Q | 12.02804 | — | — |
| New unpaid W2 only; original complete paid W4 (diagnostic) | 12.01788 | −0.085% | +0.266% |
| Original unpaid W2; new complete paid W4 (diagnostic) | 12.07544 | +0.394% | +0.724% |
| New W2 and its own W4 | 12.05802 | +0.249% | +0.702% |
| Matched external Q4_K_M | 11.68322 | — | — |

Deployable candidate: halves −0.360% / +0.862%, 28/64 window wins, +3.208%
vs Q4 (upper +4.578%). Neither gate passed; even exactly preserving the
original paid endpoint did not rescue the scale-only approach. No C, panel E,
live run or family promotion. Reproduce with `unpaid-bank`, `unpaid-screen`
(supply catalog SHA), then `scripts/audit_unpaid_full.py D PANEL_A Q4_A
REUSE_EVIDENCE screen --raw`. [Ledger](evidence/mistral-v4-unpaid-full.sha256);
private portable archive SHA-256
`70d0373d3fb15af63b8feb1b372cbad88c5f8eb9bef2ee95bf3c761bf9d830d1`.
Mac replay differed only in the last floating-point bit of three values.
