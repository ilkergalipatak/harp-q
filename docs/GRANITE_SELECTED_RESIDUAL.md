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

## First result: where the optional stage goes matters

GPU 0 RTX 4090, driver 610.88, torch 2.7.1+cu126, WSL2/ext4,
deterministic expert reductions; 6 GiB host cap, no swap or network.
All 4,096 development targets were included. PPL is lower-is-better.

| Expert placement | PPL | Upper one-sided 95% PPL gap to BF16 |
| --- | ---: | ---: |
| BF16 | 20.7721 | reference |
| All W6 | 21.6310 | +5.70% |
| Two W8, calibrated static priority | 21.6958 | +6.19% |
| Two W8, current gate priority | **21.3485** | **+4.12%** |
| All W8 | 21.2911 | +3.81% |

Dynamic vs equal-budget static: PPL **−1.60%**, upper −0.96%,
45/64 window wins. Vs all W6: −1.31%, upper −0.69%, 42/64 wins.
Relative to all W8 the dynamic policy was +0.27% (upper +0.64%);
this secondary comparison does not substitute for the BF16 criterion.
Even all W8 under this codec missed that criterion. **No promotion or
new held-out panel.** On the dynamic route history, the two priority
rules would refine the same pair in only 16,093/98,304 layer-token
positions (one common expert in 52,683, neither in 29,528).

Each policy independently matched its own numerical oracle on 688,128
greedy logits, all eight generated tokens across two prompts, and every
expert/depth in 5,376 matrix requests. Both read exactly **273 MiB of
framed expert packets** per step and sent **238.5 MiB of compact expert
codes/scales** to GPU, excluding shared weights and token activations.
The physical checks are 14 single-token forwards per policy, not all
4,096 quality targets. W6/W8 controls on the development panel also
matched the independent ordinary dense kernels. No disk-speed conclusion.

Archive: `progressive-1/selected-residual-v1`. Replay with
`scripts/audit_granite_selected.py ROOT PIN...` in its declared ORDER.
Fit SHA-256 `bf78062edb767e0b9f810369a02e3ae39fb1d0ea33dbdc1a4341e5839f2a7f44`;
audit `2675835b3f5c2ea397ae7b0f84d395e248e2f949d66e89bec015a7845f80086e`.
Independent Mac replay matched reported PPLs, primary upper ratios,
physical traffic and the nonpromotion decision. No model/codec default changed.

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

**Outcome:** All six arms had identical loss, argmax and sorted routes in
both isolated runs. Group32 interval W8 PPL was 22.1303 vs BF16 21.9652
(+0.752%, upper +1.114%); vs group128 interval W8 its upper ratio was
1.00341, not below one. Group32 W6 upper gap vs BF16 +4.08%. Neither
qualified. Historical results were retained; the 256 fresh test windows
were not opened. Archive `progressive-1/group-deterministic-v1/audit.json`,
`9aab1c11dea76a30132d9f7375edb49c07ecaedf4c44790fbc6ab17062eb9fe4`.
Mac replay matched all PPLs, upper ratios to BF16 and nonpromotion.

**Next diagnostic, frozen before its results:** test a conventional
nonprogressive signed RTN8 code at group32 on **both existing training
panels**, before designing another residual format. It is not the same
as interval W8 or the stored HQRA0001 W8. Same expert-only weight scope,
BF16 shared model, GPU 0, deterministic reductions. Since the preceding
interval candidate failed, no test split is mounted here. For each panel
repeat RTN8 twice independently, demand exact score/route/prediction
agreement and compare paired PPL to the sealed deterministic BF16 for
that panel. Require upper <=1.01 on **both**, not the better panel alone,
before treating an RTN8-equivalent progressive endpoint as promising.
The result is specific to this quantizer; not a universal accuracy bound.
No new quality claim for HARP-Q from an ordinary RTN8 control.
