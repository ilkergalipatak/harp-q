# What does adaptive page selection buy on the same MC1 weights?

The [mixed-position systems experiment](MISTRAL_MC1_TWO_READY.md) changes
when a mandatory packet is fetched. A static selector could share that
packet too. It does not test a quality advantage of adaptive precision.
This protocol isolates page selection; it does not retune the quantizer
or relax the latency gate.

## Frozen comparison

Use the same [down-only MC1 pack](MISTRAL_DOWN_CELLS.md), complete
Mistral-7B, shared weights, certified W4 base and designated down depths
in both arms. Every up projection receives the same **59 eight-page
bands** (472 pages per layer/position) in number, not necessarily in
identity. `micro` selects them from the current activation.
`staticmicro` uses the existing per-layer training calibration vote;
fix its IDs before scoring, never derive them from a held-out activation.
No new weights, external text, fit or parameter sweep.

1. Replay the two *existing* MC1 development arms (64 WikiText-train
   windows of 64 targets; prior experiment compared quantizers within
   selector). Report paired dynamic-minus-fixed NLL, PPL change,
   window wins, one-sided 95% upper bound using 10,000 paired window
   draws (seed 620472). This is descriptive. Do not select, retune or
   omit the fixed arm based on its development result.
2. Score the missing fixed MC1 arm on **all** 512 WikiText and 512
   Shakespeare windows from the sealed external study. Reproduce MC1
   dynamic chunk zero per source and score fixed chunk zero twice to
   check identity; bind every chunk's inputs and original calibration,
   ordered fixed selection and all 32 requested down depths. Reuse the
   verified dynamic and Q4_K_M references for all windows. These are
   already studied texts, not a new holdout. Never pool the two sources.
3. Within each source, group the 512 paired window means into the
   original 32 contiguous strata of 16. Resample 32 strata 10,000 times,
   seed 620474. Claim incremental quality over the calibrated fixed
   control only if the one-sided 95% **upper log-PPL ratio of
   dynamic/fixed is below zero on both sources**, and dynamic still
   passes the registered +1% margin vs Q4 on each. Report fixed vs Q4
   against the same margin, absolute PPLs, bounds, window/stratum wins
   and failures regardless of direction. No quality conclusion from
   the small scheduling pair.
4. Do not price static as forced reload. In a later *physical* ablation
   its unchanged page set may retain the verified bundle in the existing
   compressed scratch; invalidate on layer or parent-chain change.
   Compare both placements at the same two cgroup/allocator limits,
   disclose any extra stored index/weight files, and price real misses,
   submitted H2D, memory and clocks separately. Until measured, the
   two quality arms' equal page quota does **not** mean equal I/O.

## Existing development scores, re-audited

Same MC1 weights and 4,096 targets: PPL was **18.0697 dynamic vs
18.2406 fixed**. Paired mean dynamic-minus-fixed NLL was −0.009412
nat/token, or −0.937% PPL; the one-sided upper bound was −0.437%.
39 windows improved, none tied, 25 worsened. Both arms executed 224
projections and selected 472 pages per layer/position. This is a
within-pack contrast, not two trained models and not a new GPU run.
Mac and WSL reproduced the same JSON from `down-cell-dev-v1/cells/result.json`
using `scripts/audit_mc1_selector_development.py DOWN`.
[Evidence](evidence/mistral-down-cells.sha256). The existing external
study scored only the dynamic MC1 arm: the comparative result over
both 512-window panels remains **open**.
