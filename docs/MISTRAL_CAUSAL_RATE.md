# Dense Mistral: can a layer-causal buyer use the cross-layer headroom?

Freeze before running this buyer. On the already-used 1,024-position development
slice only; keep the G03 first-half fit means, original two stage tariffs, 448 groups
and 229,462,016-byte limit. The noncausal oracle has 10.04%/10.87% local SSE headroom
in the two halves, but sees future true errors. The buyer may not. At each layer:
estimate current upgrade gain from the already-paid low-product energy using exactly
G03's calibrated estimator. Give all later layers their **fit mean true gains only**.
Solve the exact remaining two-price knapsack; purchase only this layer's selected
groups, deduct actual bytes, and discard the tentative future plan. Ties deterministic.
Never borrow from another token. No target loss, future activation, or new fit.

On the same authenticated hidden-state replay compare with the fixed fit optimum and
global true-error bound, not just with uniform W6. Require ≥5% lower unpaid-product
SSE in each held half, non-worsening even and odd layers, and every token within cap.
Freeze masks before the scoring process opens held errors. Report actual unused budget.
A pass is not PPL: the signals come from the frozen source trajectory; actual chosen
prefixes change later activations and pay for reconstruction/selection. On failure
do not retune this rule or spend a language panel. No change to production defaults.
