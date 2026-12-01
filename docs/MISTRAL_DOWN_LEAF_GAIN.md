# Select down refinements by estimated output-error reduction

Pre-score calibration protocol. Use the previously pinned qswap fit
(32 WikiText train windows, 65 IDs each), disjoint in source intervals
from qgroup fit and PROMPT_DEV. Do not mount external texts, WMT or
reserved evaluation data. One WSL2 RTX 4090 (GPU 0), 4 GiB host/no swap.

Hold upstream computation and quotas at the preceding Mistral center
policy: original W6 gates, attention W8, 59 up bands and 112 of 224 down
bands, existing MC1 down prefixes. At conversion time, before mounting
any tokens, compute one signed FP32 coefficient per input channel:

    c[j] = sum_i ((BF16[i,j] - lower[i,j])² - (BF16[i,j] - upper[i,j])²)

Use FP64 sums, then round once to FP32. A leaf's score on the live gated
MLP input x is the sum of x[j]² c[j] over its 64 channels. This is a
diagonal approximation: it omits cross-channel error products and can
be wrong. Keep stable descending score, ties by low physical band ID.
The control uses the same table footprint with unit coefficients and
must recover the existing unweighted selection. Both numerical runs
load the sealed 32 × 14,336 × 4 = 1,835,008-byte table once. Charge that
extra resident capacity versus an unmodified deployment; no free memory
or matched physical timing claim. No runtime BF16 or tail reads for
ranking. BF16 reference weights seen by the diagnostic are counted separately.

Mechanism: on the **same energy-control hidden states** at all 32 layers,
compare the final MLP/down outputs of both masks to a direct projection
using the original BF16 down weights (FP32 arithmetic), not to the full
MC1 approximation. Record SSE per window and phase, actual set turnover,
and exact FP64 row witnesses. Language: a second, independent full-model
forward uses the weighted mask live and reports paired per-target NLL.
No gold or counterfactual activation is substituted into either trajectory.
Primary phase: targets 17–64; first 16 descriptive. Bootstrap 32 whole
windows, 10,000 draws, PCG64 620480. Advance only if **both** one-sided
95% upper bounds show improvement on suffix: pooled matched-input SSE
ratio <1 and paired mean ΔNLL <0 against energy. No other quota, selector
fit, unseen external score or timing on failure. Even a pass requires a
separate numerical replication and physical read/budget qualification.

## Post-primary attribution protocol (before scoring crossed policies)

On the control trajectory, layer 31 accounts for 43.92% of suffix energy
SSE but 90.88% of its reduction. Does the language result also come from
this last layer? This is a diagnosis motivated by the disclosed primary,
not a new model selection test. Keep the same fit and 59/112 quotas;
never advance a hybrid based on this comparison. Cross only the down
selector at layer 31 with the selector at layers 0–30. Two new full
forwards, reusing the original energy/energy and gain/gain score records.
Check every upstream ordered route against the natural donor, including
layer 31's up route. On the energy history check the final gain route
against the already recorded shadow. For each whole window report the
early and final NLL contributions averaged over both settings of the
other factor, their interaction, and the directly paired difference of
contributions. Sum in NLL, not relative PPL. Paired two-sided descriptive
95% intervals, 10,000 whole-window draws PCG64 seed 620481. This
cannot reverse the original calibration decision.

## Primary result: output distortion improved, suffix language did not

On GPU 0 all 32 conversion layers passed independent CPU column checks.
The old pre-intervention engine then reproduced all 2,048 control NLLs and
64 ranked route records exactly in a separate process. Each full-panel
forward used 224 projections and 5,880,938,496 logical stage bytes.
The control additionally used 3,758,096,384 BF16 tensor bytes to compute
matched-input references. This is a numerical experiment, not a serving
clock or an observation of per-token physical SSD bytes.

| Gain vs energy | First 16 (descriptive) | Last 48 (primary) |
|---|---:|---:|
| Paired relative PPL, point / one-sided 95% upper | −0.105% / −0.025% | +0.054% / +0.131% |
| Local BF16 output SSE ratio, point / one-sided 95% upper | 0.998767 / 0.999201 | 0.997654 / 0.998004 |
| Windows with lower language loss | 22/32 | 14/32 |
| Windows with lower local SSE | 24/32 | 31/32 |

Suffix PPL: 14.73604 → 14.74395. The local criterion passed but the
language criterion failed. The positive point estimate is not proof of
population-level harm. All 32 layers individually had lower aggregate
suffix SSE on the matched control inputs (not 32 independent trials).
The table changed 94,647 of 5,505,024 requested down bands on those
inputs: **1.72%**, about 1.93 of 112 per layer and position. Local SSE
summed over the suffix fell from 2,791.770 to 2,785.221.

The coefficient sidecar requires an
additional 1,835,008 resident bytes relative to the unmodified energy
policy, in addition to the usual layout and selection metadata. No new
physical paging, latency, unseen data, or external-engine quality claim.
The 67-document reserve was not opened.

## Cross result and decision

Both crossed forwards matched all 63 fixed donor route records (including
the last up projection). The gain decision on the energy path also matched
the previously saved terminal shadow exactly. Suffix contributions in
milli-nats/target, positive meaning worse:

| Contribution to gain minus energy | Mean | Paired descriptive 95% interval |
|---|---:|---:|
| Layers 0–30 | +0.549 | [−0.338, +1.475] |
| Layer 31 | −0.012 | [−0.273, +0.265] |
| Early minus last | +0.561 | [−0.388, +1.560] |
| Interaction | −0.030 | [−0.199, +0.142] |

Layer 31 dominated the **local SSE reduction**, not the measured language
effect. Its language effect was unresolved, as was the direct contrast
of early and final contributions. Do not promote a last-layer hybrid.
Neither run supports a speed claim. Mac regenerated both complete WSL
reports byte-for-byte from the raw target, layer and route records.

Stop adjusting down masks on qswap fit. Before designing a more costly
selector, establish whether the down projection itself offers language
headroom: compare the current center trajectory to restoring the original
BF16 down projections with upstream packet selections fixed. This is an
unpriced diagnostic, not an upper bound for language quality. Use only
the previously sealed qleaf train fit (32 × 65 IDs, SHA-256
`ecfd0bd514679797fa962a609bce5a8f0471caa54c418d73f7dae3a77d47ac7d`).
Input-only preflight: closest starting positions to qswap fit, qgroup fit
and PROMPT_DEV were respectively 1,190, 870 and 170 tokens; no 65-token
interval overlaps. It is not an independent publication holdout.

### Reproduce

Root on WSL: `deployment32-v1/mlp-down-gain-v1`.
[Source, sidecar, raw and checked hashes](evidence/mistral-down-leaf-gain.sha256).
GPU 0 RTX 4090, Windows driver 610.88, torch 2.7.1+cu126, CUDA 12.6.
Use the preceding leaf trade's deterministic settings: TF32 off, cuBLAS
`:4096:8`, eight OMP/MKL threads, offline environment, attached
4 GiB/no-swap WSL scopes with writable private temp. Converter mounts
only the model, MC1 pack and CRC library; numerical workers additionally
see the original pack, layout, qswap fit IDs, exclusion seals and sidecar.
Check exact arguments with `build_down_leaf_gain.py --help` and
`score_down_leaf_gain.py --help`. No warm-up or latency endpoint.

On either machine use `audit_down_leaf_gain.py ROOT/runs ENERGY_SHA GAIN_SHA`
and `audit_down_gain_cross.py ROOT ENERGY_LAST_GAIN_SHA GAIN_LAST_ENERGY_SHA`.
The legacy check uses the pinned pre-intervention Trade engine with
`replay_down_gain_control.py`; it compares rather than injects saved
control values. Rerunning the completed scores is unnecessary.
