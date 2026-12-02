# Predict the missing bit, keeping the existing learned lane map

Prospective mechanism screen. The frozen HQLAN001 middle payload contains
the high three native bits of each weight, plus the true low bit on the
learned two of each 32 input channels. On the remaining 30 channels the
incumbent uses a constant 0.5 for the missing bit. Leave every selected
channel, packet byte, and exact terminal digit alone; change only the
decoder for the unknown bit. No use of the rejected global map.

One FP16 table per layer and role: eight retained codes h=q>>1 by
four local-density bins. For each native subgroup of 32, sum its 32
retained h; upper bin starts at 96, 112, or 128. Learn the mean low
bit on unprotected columns, weighted by native affine step squared,
using only even 128-row stripes. Empty bins fall back to a code-only
fit, then 0.5. Construct a matched code-only predictor in the same
way. Fit and freeze both before scoring odd stripes. Primary contextual
tables occupy 4,096 B; price one additional aligned metadata page above
the incumbent 8,192 B catalog; total middle bill ≤1,673,914,919 B.

On GPU 0 use **only odd output stripes and the second 1,024 input
positions**, all 32 layers, gate/up separately. Compute actual signed
projection SSE against native Q4. Independently compare direct
dequantized projections on the first odd stripe for each role/layer.
Require ≥5% pooled reduction vs frozen 0.5 in each role, strictly lower
pooled error vs code-only in each role and wins vs both in ≥24/32 layers
per role. The code-only arm is an explanatory control, not a second
candidate. A miss stops this method without a language rerun. A pass
merely admits a physically verified calibration experiment, not a claim
about independent text, wall-clock performance or a different model.

## Outcome on WSL2, physical RTX 4090 GPU 0

The physically reopened 12,288 B catalog contained 10,925 meaningful
bytes, including its two SHA bindings, the existing catalog content and
the 4,096 B contextual table. The embedded catalog recovered the exact
8,192 B incumbent identity after restoring its padding. Intermediate bill:
**1,673,912,320 B**, 2,599 B below the old cap. The code-only 1,024 B
table was a separate comparison file, not a required runtime input.

| Held output projection SSE (lower is better) | Gate | Up |
|---|---:|---:|
| Original midpoint on unknown digits | 778,069.77 | 615,323.84 |
| Fit by retained code only | 769,380.93 | 608,100.34 |
| Fit by retained code and subgroup sum | 765,437.36 | 605,082.55 |

Context reduced SSE by **1.624% / 1.664%** vs midpoint and **0.513% /
0.496%** vs code only. It beat both in 31/32 layers for each role. All
192 independent direct FP32 checks passed (maximum relative discrepancy
4.10e−6). **Below the 5% gate.** Do not install the table in the
protected-lane runtime, rerun language panels, or interpret these as
language gains. No new bank, model, shard or text download.

Reproduce in a fresh directory with the prior activation/GGUF/selector
environment and 4 GiB/no-swap scope: run `scripts/screen_middle_parity.py
fit`, then `project`. Intermediate file identities are deterministic;
scope names are not. Original private directory under the incumbent
study: `mid-parity.l7xl9g`. Same GPU, toolchain, and deterministic FP32
settings as [the protected-lane study](MISTRAL_PROTECTED_LANES.md);
this was untimed. [Receipt identities](evidence/mistral-middle-parity.sha256).
