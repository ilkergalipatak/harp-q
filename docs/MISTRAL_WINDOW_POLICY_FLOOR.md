# Can choosing an existing placement policy once per request rescue external quality?

This is a feasibility check on an **already examined** cohort, not a new
holdout, a trained selector or a hardware trial. Before computing the
row-wise minimum, freeze the two candidates: the audited calibrated fixed
eight-page bands and the existing dynamic eight-page bands, same packed
precision and count. No token-wise or layer-wise switching. Keep exactly
the registered [64 windows per source](MISTRAL_PHYSICAL_COHORT.md), 32
strata, target positions, external llama.cpp Q4_K_M scores, seed, 10,000
stratified-pair bootstrap draws and one-sided 95% endpoint as before.

Give an impossible oracle the lower of the two full-window NLLs **after**
seeing all 64 targets in each window. Score that minimum, each fixed
policy alone, the number of times each is strictly best, and the margin
at the upper endpoint against Q4. For any causal chooser of one of these
two whole-window paths, the oracle loss is pointwise no greater, hence
its paired bootstrap upper endpoint is also no greater. If each physical
arm is within ±0.0001 nat/target of its archived dense loss in every
window, the oracle's endpoint minus 0.0001 is a lower bound on the
physical chooser's endpoint. Above ln(1.01) on either source rules out
this restricted approach on the joint cohort. Otherwise the bound is
inconclusive, **not** evidence of a successful causal policy.

No new corpus, shard, forward, speed measurement or deployment policy.
Keep the existing negative external decision and the independent
[autonomous rank diagnostic](MISTRAL_FREE16_REPLICATION.md) intact.
