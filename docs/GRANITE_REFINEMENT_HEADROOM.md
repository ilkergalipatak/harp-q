# Granite: is there quality headroom at the same two residual reads?

Development protocol, not a result. The [current selector](GRANITE_RTN_MIXED.md)
missed the 1% BF16 upper PPL bound on B. The seven-pair service result
does not change that. Do not open a held-out dataset for the old policy.

Use only the two existing 64-window training panels, their first 8 windows
in manifest order, all 64 scored input positions and all 24 layers. Capture
the **current dynamic model's own** normalized MoE inputs, ordered eight
experts and coefficients. Match these routes and token histories to its
sealed development witnesses before comparing selectors. No new model,
no router replacement, no different byte budget, no latency inference.

1. At the exact same input and fixed eight weights from the router,
   evaluate each selected expert's entire input/activation/output path
   at BF16, packed W6 and packed W8. Sum each expert's already gate-weighted
   contribution in FP64 for this numerical diagnostic. Use the same order
   for every arm. Let `r = mix_W6 - mix_BF16` and
   `d[e] = gate[e] * (expert_W8[e] - expert_W6[e])`.
2. For each of the 28 unordered pairs, compute the squared norm of
   `r + d[i] + d[j]`. This captures cancellation between experts.
   Oracle = minimum, tie by increasing expert IDs; current choice =
   native gate top two. The oracle sees all W8 candidates and BF16:
   **offline lower bound only**, never pass it to a serving worker.
3. For a deployable proxy, fit a fixed 24×32 table on the **opposite**
   panel only: mean reduction in per-expert unweighted squared local
   output error from W6 to W8 (against BF16), by layer and expert.
   Unseen experts fall back to that layer's count-weighted mean; preserve
   signed values. Rank only the eight routed experts by gate² times that
   fitted reduction, tie by increasing ID. No same-position W8 probe,
   extra read, extra H2D, look-ahead or BF16 input in the online selector.
4. Report each panel separately: total squared error for native, proxy
   and oracle, disagreement rate, per-window signed error differences,
   and fraction of the native-to-oracle gap closed (undefined at zero gap).
   Ratios are of summed errors, not a mean of per-token ratios. Continue
   to a full development PPL test only if oracle error is at least 10%
   below native on each panel, the proxy recovers at least 25% of the
   attainable gain on both, and it improves at least 6/8 windows on each.
   Retain negative results and don't select another set of windows.

Local mixture error is not perplexity. Even a passing proxy needs its
own full autoregressive numerical/quality checks and two-budget *physical*
packet/cache/latency tests: a different pair of experts can change realized
bytes under the same two-suffix quota. All 28 counterfactuals may be built
in development RAM; that is not the proposed deployment footprint.
