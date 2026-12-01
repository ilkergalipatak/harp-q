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
