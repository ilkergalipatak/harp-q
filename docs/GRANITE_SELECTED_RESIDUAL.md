# Whole-expert Granite residual, equal-byte development screen

Frozen before calibration or mixed-arm scores. Use existing HQRA0001;
W6 is the base for this experiment, not a change to the executable W2
format. Apply stage four (W8) to **both matrices** of exactly two of the
eight active experts, independently at every layer and position. No KV
paging, expert cache, test-set fitting or new assets.

- Dynamic: first two of the native router's ordered top eight, including
  its deterministic tie behavior. Do not change expert IDs or coefficients.
- Static priority: among the same current eight, select the two with the
  highest fixed layer-specific counts of being in the top two, breaking
  count ties by smaller expert ID. Fit counts only on the second, disjoint
  training panel (seed 620416, 64 × 64 positions) using ordinary W6. Freeze
  counts and per-position calibration routes before scoring.
- Evaluate on the original training panel (seed 620415; 4,096 targets),
  under deterministic GPU reductions. Controls: existing deterministic
  BF16, all W6 and all W8. Require the new all-W6 path to reproduce sealed
  target losses, top-1 and router sets. Check all-W8 against an independent
  ordinary all-W8 control. Preserve selection and applied-depth evidence.
- Paired bootstrap: 16 adjacent four-window blocks, 5,000 draws, seed
  620414. Promote to a fresh held-out quality panel only if dynamic's
  upper one-sided 95% PPL ratio is <1 vs both calibrated static and W6,
  and <=1.01 vs BF16. Report all comparisons even on failure. No alternative
  quota or selector may be picked on this panel and described as confirmation.
- Independently run the two previous greedy prompts on GPU 0 with stripped
  shared core + packed experts **or** an independent dense oracle. Each arm
  consumes only its own history. Require exact logits, generated IDs,
  ordered routes and actual per-expert depths on both policies. Audit each
  selected expert's stage-dependent framed file and unpadded H2D bytes;
  report actual direct-read traffic separately from dense quality estimates.
  No speed claim is made by this screen.

### Independent numerical-replay lane

The earlier interval-group experiment used nondeterministic expert
reductions and came close to the 1% margin. Independently of the two-of-eight
result, rerun its **same six original arms** on the identical group training
panel, with deterministic CUDA reductions throughout. Two separate processes
per arm; require byte-identical target losses, argmaxes and routes at every
position. No refit, new model, new threshold, or choosing between repeats.
Keep the old result. Reuse its rule: prefer W6, then W8, only if group32's
upper PPL ratio is <=1.01 vs BF16 **and** <1 vs group128 at the same depth.
This is a numerical replication, not extra independent data. Only a passing
deterministic screen can trigger the previously specified new 256-window
confirmation. No direct-I/O or speed claim for interval group32.
