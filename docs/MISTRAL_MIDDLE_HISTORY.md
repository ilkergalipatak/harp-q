# Where does the remaining 217-group model-quality difference enter?

Register before producing counterfactual language outputs. Keep the actual
217-group table and the old 64 development histories; no training or new
text. The earlier all-middle KV crossover is not evidence for this
different table. On the same 32-layer causal quality graph and with
identical GEMM partitions, cross **early** input positions 0–17 and **late**
positions 22–23 between L (217 groups) and H (all hybrid upgrades). Keep
positions 18–21 high in every arm. LHL is the published development
schedule; HHH is the frozen high hybrid endpoint, not external Q4_K_M.
LHH and HHL are interventions, not latency competitors. Price their extra
low-window purchases rather than giving a free high prefix.

Separate processes on GPU 0 after the equal-disk request. Require LHL
to reproduce all prior 576 losses bitwise; HHH must match the independent
fixed-high reference within 0.004 NLL per target. Changing only future
precision must not change earlier losses. Rebuild paired effects vs native
Q4_K_M and retain the existing +1% one-sided external margin. Descriptive
mechanism endpoints (per-history paired mean NLL, two-sided whole-history
95% bootstrap, seed 620741, no multiplicity correction):

- At positions 18–21 compare LHH with HHH: all current weights are the
  same high endpoint, only preceding causal history can transfer differences.
- At 22, compare HHL−HHH and LHL−LHH: same entire preceding history
  within each pair, only the current precision changes. Report the
  difference of these effects. Separately at 23, the switch affects both
  the current position and its immediately preceding position.
- Over all nine targets decompose LHL−external into HHH−external
  (the hybrid endpoint), LHH−HHH, HHL−HHH and the early×late interaction.
  Do this in additive mean log loss, not by adding PPL percentages.

This identifies sources of error on this development cohort, not proof
of superiority, independent generalization or a reason to open another
model. Do not retrospectively pick a fourth quality threshold.
