# Same total residual bytes, different allocation across layers

Prospective **development** screen after closing the within-layer pair
selector. Reuse only the 2 × 8 frozen windows and authenticated raw
expert outputs from [the fixed-pair experiment](GRANITE_REFINEMENT_HEADROOM.md).
No new GPU inference, data or router changes for this screen. Its outcome
cannot reopen or overwrite that negative pair-selection result.

For each scored position and each of 24 layers evaluate q=0…8:
first q routed experts use W8, the other routed experts W6. Reuse the
same live normalized input, routes, BF16 gate and BF16 comparison output.
Same FP64 sum-of-squared-error objective. Require q=2 to reproduce the
previous native-pair error at every position (within FP64 roundoff).
Also report q=0, q=8, and the largest layer's share of baseline error.
All-W8 is a comparator, not a mathematical lower bound.

Exactly 48 full input+output suffixes per token across all 24 layers;
every routed expert still has its W6 parent. **Offline oracle:** solve
the exact budget-constrained allocation separately for every token.
**Online candidate:** fit one fixed 24-entry integer quota map by minimizing
summed layer errors on the opposite panel with the same exact budget.
It uses current router order only, no future layers' gates, BF16 target,
or counterfactual at deployment. Use dynamic programming even if marginal
benefits are nonmonotone or negative. For exact equal totals prefer the
lexicographically smaller layer-order quota vector. Report both fitted
maps, oracle/candidate reductions vs uniform q=2, fraction of attainable
gap closed, and per-window signed differences. No alternative fitting
metric, subset or quota is promoted on these data.

Advance to full development PPL only if on **both** panels oracle reduces
error by >=10%, the fixed candidate captures >=25% of that gap and improves
>=6/8 windows. On failure close this allocation for this configuration.
Any passing result is a conditional surrogate, not language quality.
At zero cache, each suffix is the same size across layers; actual
nonzero-cache traffic, caps and latency need physical requalification.

## Result: stable placement but little headroom on the registered objective

Every q=2 observation matched the prior local squared error. Both fits
independently chose the same 24-layer quotas:
`6,1,0,0,0,1,1,1,0,0,0,0,0,0,0,1,2,3,4,4,5,5,6,8` (sum 48).
The fixed map reduced aggregate squared error by **0.512% / 0.731%**
on A/B, winning 8/8 windows on each. It recovered **88.78% / 90.95%**
of the available known-input gap; but even the token-aware offline oracle
reduced error by only **0.577% / 0.804%**, not the registered 10%.
Close this candidate; do not infer PPL or serving speed.

| Panel | All W6 | Uniform 48 | Fixed 48 | Oracle 48 | All W8 | Last block share of uniform error |
|---|---:|---:|---:|---:|---:|---:|
| A | 15,135,393 | 277,042 | 275,622 | 275,442 | 275,300 | 95.66% |
| B | 13,617,974 | 208,344 | 206,820 | 206,668 | 206,501 | 96.55% |

All figures are unnormalized sums of fixed-input local squared error,
not final language loss. A single late block dominates this statistic.
Cross-machine decision/fit replay matched exactly from the 24×9 curves.
WSL `refine-headroom.BTtTiL/quota-v1`. [Hashes](evidence/granite-layer-quota.sha256).
