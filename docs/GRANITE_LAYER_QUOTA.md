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
