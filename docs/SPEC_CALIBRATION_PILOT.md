# C1 — Diagnose and improve nominal 4-bit quality

Date: 2026-11-03. User explicitly approved diagnosis, calibration improvement and RTX 4090 retest.
This extends P0; it does not authorize replacing defaults, changing codecs/kernels, or publishing.

## Contract and predeclared comparisons

Keep TinyLlama/model/data revisions and the optional Linux environment from P0. Reuse immutable
assets and old v2 packs read-only; use a NEW experiment directory. Download only the missing
WikiText train parquet at the same revision, no credentials or additional dependencies.

- Calibration: first four disjoint 512-token windows of WikiText train (2048 tokens). Collect
  FP16 teacher inputs at every projection; input-channel second moments over all tokens and
  64 evenly spaced input rows/window for diagnostic output error. No test/validation fitting.
- Diagnosis: all 154 matrices, original/prefix1–4/RTN4 weight error and signed bias;
  normalized true output error on collected teacher inputs; contrast with the diagonal proxy.
  Teacher-input local errors do not include accumulated hidden-state drift. Category-only
  replacement PPL on validation distinguishes attention/MLP contributions without claiming
  additive causality. Calibration statistics are not a full Hessian/GPTQ implementation.
- Candidate: opt-in `quantize_calibrated(weights, input_second_moment=None)` returning the
  EXISTING four-stage object. Jointly fit first two int2 code arrays and nonnegative FP16 scales
  using `0.05 * E(prefix1) + E(prefix2)`; eight alternating assignment/scale steps, greedy and
  4:1 scale-ratio initializations. Retain the old per-group candidate unless stored-scale
  objective AND prefix2 weighted error do not worsen. Refit stages3/4 on the remaining residual.
  Finite/nonnegative scale, deterministic ties, prefix dependencies, tile128/group128 preserved.
  Input moments normalized with a 1% mean-energy floor; `None` is the unweighted joint ablation.
- Main comparison: FP16, legacy p2, RTN4, joint-unweighted p2, joint-diagonal p2. Also run all
  four prefixes of joint-diagonal to expose base/high-prefix regressions. No favorable-prefix
  omission. No hyperparameter sweep or validation-based switching between candidates this slice.
- Evaluation: validation windows0–7 (4096 targets); fresh test windows8–15 (4096 targets,
  disjoint from P0 windows0–7). All use 513 tokens/window, same next-token convention as P0.
  Do not compare numeric PPL across different subsets as if paired. No refitting after held-out
  results. A subsequent algorithm revision requires a new recorded experiment/data policy.
- Improvement gate: joint-diagonal p2 PPL <=0.95× legacy p2 on BOTH splits, same encoded
  payload/physical pack size; high prefix4 <=1.05× FP16 and every prefix finite. This is a pilot
  research gate, NOT proof of superiority to calibrated GPTQ/AWQ, novelty or Q1 readiness.
  Also report comparison to RTN4 and the unweighted ablation even if unfavorable.

## Implementation and proof

No default changes to `quantization.py`, P0 runner, format or native code. New pure NumPy module
`src/harpq/calibration.py`, unittest `tests/test_calibration.py`, isolated scripts for collection,
diagnosis/preparation/evaluation. Reuse P0 model loading, quality/timing and v2 reader/writer.
Fail on invalid shapes, nonfinite/negative statistics and overflow; no silent lower-precision retry.
Examples follow existing style: `candidate = quantize_calibrated(weights, input_second_moment=m2)`.

Tests before code: independent exhaustive code assignment, deterministic bytes, zero/edge input,
weighted objective guard vs legacy, invalid moments, all-prefix reference matmul/roundtrip.
Then Mac/Linux full CPU suite, explicit CUDA model gate, actual frozen-checkpoint runs. Native
CUDA correctness on candidate payloads is desirable via existing probes, not a new kernel.
Measurements remain dense reconstruction: identical actual FP16 GPU weights, no offload claims.
Model/data/calibration/token/source hashes and all results/failures stay in the evidence directory.
No model weights, activations or packs in Git; no push/merge; preserve AGENTS.md and congress prose.

Commands (from clean isolated checkout, with the locked pilot interpreter):

```sh
make test smoke golden-check PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python scripts/check_model_pilot.py
```

Runner commands and verified result paths are recorded in HANDOFF as each slice completes.
No calendar deadline or guaranteed quality gain. If the candidate fails, retain it as an opt-in
experiment (or reject it explicitly), record the cause/evidence and do not relax the threshold.

## Research grounding

[GPTQ](https://arxiv.org/abs/2210.17323) motivates second-order output-aware fitting;
[AWQ](https://arxiv.org/abs/2306.00978) motivates activation-sensitive channels. This bounded
candidate is neither algorithm: it uses diagonal input energy and a two-stage alternating fit,
not full inverse-Hessian error propagation, activation scaling transforms or a novelty claim.
