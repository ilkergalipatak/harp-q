# B1 — Calibrated W4 baseline and broader quality evidence

Date: 2026-11-03. Status: **COMPLETED — valid evidence, frozen quality triage FAILS.**
All20 conditions and independent audits are complete; results: `W4_BASELINE_PILOT.md`.
The approved experiment contract below is preserved; thresholds were not changed after scoring.
The user explicitly approved this scope and requested starting GPTQ/RTN comparisons on RTX4090.
C1 is complete; this is a new experiment contract, not permission to tune its observed subset.
No new GPU quality result is claimed by approval alone. The additional MoE question requests
feasibility analysis, not a change to this dense experiment or a new model download.

## Objective and scope

Determine whether the unchanged C1 diagonal-joint fitter remains close to a calibrated W4
baseline on more held-out text and repeated calibration samples. Separate a quantization-grid
control from second-order fitting before attributing the remaining gap to Hessian information.
This is one quality-evidence capability, not a new quantizer, deployment backend or paper result.

Use the same frozen TinyLlama-1.1B assets and WikiText revision as C1:

- Model: `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`, revision
  `59f6f375b26bde864a6ca194a9a3044570490064`.
- Data: `Salesforce/wikitext`, `wikitext-2-raw-v1`, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Existing 154 projections only; embeddings, LM head and norms remain FP16 in every condition.
- Freeze `quantization.py` and `calibration.py`, including C1 coefficient0.05, eight rounds,
  two initializations and moment floor0.01. No coefficient/codebook/Hessian compensation sweep.
- Native kernel, v2 format, scheduler, default CLI, dependencies and congress prose stay unchanged.

## Data policy — approved frozen settings

Tokenization stays C1's double-newline joining, no added special tokens. Record original file,
tokenizer and selected-position hashes, not just a seed. All indices below are zero-based.

| Purpose | Selection | Size |
|---|---|---:|
| Calibration | Train split, 128 disjoint 512-token blocks per seed | 65,536 tokens/seed |
| Validation evaluation | Disjoint 513-token windows8–71 | 32,768 targets |
| Test evaluation | Disjoint 513-token windows16–79 | 32,768 targets |

Calibration seeds: `20261103`, `20261104`, `20261105`. For each seed use NumPy PCG64 to choose
128 distinct train-block IDs without replacement from `[4, floor(train_tokens/512))`, then sort
the chosen IDs for execution. Blocks0–3 used by C1 are excluded. Seed sets may overlap; record
the overlaps and do not describe them as disjoint populations. Stop if the data is too short.

For each seed, HARP-Q and GPTQ receive exactly the same tokens/order. HARP-Q uses FP16 teacher
input second moments over all calibration tokens; GPTQ uses its own sequentially quantized
inputs as prescribed by that algorithm. These are intrinsic method differences, not identical
hidden activations. Optional local diagnostics keep at most256 evenly spaced teacher rows per
projection across the whole calibration sequence; do not retain every activation.

C1 validation0–7 and P0/C1 test0–15 are excluded from primary B1 evaluation. New windows are
unseen positions in the SAME corpus, not a new domain or a document-deduplication guarantee.
Freeze selection before scoring; finish all artifacts before revealing held-out results.
No fitting, seed selection, stopping-rule changes or damping tuning based on evaluation values.

## Baseline provenance and numerical contract

Use the authors' [GPTQ repository](https://github.com/IST-DASLab/gptq), pinned to
`2d65066eeb06a5c9ff5184d8cebdf33662c67faf` (HEAD verified by `git ls-remote` on this date).
Keep its `gptq.py` and `quant.py` unchanged in an external, clean checkout; record file SHA-256s
and retain the [Apache-2.0 license](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/LICENSE).
Do not silently substitute a reimplementation, a prequantized checkpoint or another GPTQ fork.

Configuration: 4 bits, group128, per-channel parameters, asymmetric quantizer (`sym=False`),
MSE grid search disabled, blocksize128, damping0.01, activation ordering ON, static groups ON,
true-sequential within each Transformer block ON. Preserve upstream FP32 grid calculations and
the final cast to model FP16; do not round its scales to FP16 merely to imitate HARP-Q.
Group order follows the reference Llama integration: Q/K/V, O, gate/up, down. Every projection
must be accounted for; no silent skipped layer, CPU fallback, damping retry or precision upgrade.

Source-grounded details:

- [GPTQ core](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py)
  supplies second-order fitting, damping, activation ordering and static grouping.
- [Quantizer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py)
  supplies the affine grid and its precision. The optional CUDA extension there is for a
  different, 3-bit execution path; it is NOT this W4 dense-reconstruction baseline.
- [Llama integration](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py)
  supplies sequential grouping. Its historical model wrapper is not assumed compatible with
  Transformers4.51.3; a narrow adapter must pass layer-forward parity before quantization.

Do not run upstream download/evaluation/setup scripts. The adapter may handle current attention
masks, rotary position embeddings and model loading, but cannot alter quantization math.
Use a dedicated capture exception, not a broad `except ValueError` that masks model errors;
restore hooks/modules/cache settings in `finally`. Tiny-Llama CUDA compatibility gates now pass:
exact unquantized block/logit replay, upstream-core agreement, grid checks and exception cleanup.
Each full GPTQ preparation also requires exact unquantized TRAIN-window replay before fitting.

## Conditions and endpoints

Five seed-independent controls: FP16, legacy HARP-Q p2, C1 diagonal p2 from its frozen2048-token
calibration, existing symmetric RTN4, and upstream-grid RTN4. The last applies upstream's
asymmetric FP32 group128 grid without Hessian fitting, act-order or sequential compensation.
C1 is a historical small-calibration anchor, not an equal-budget competitor.

For each of three seeds: new-calibration HARP-Q prefixes1–4 and GPTQ4. Total **20 conditions**,
all evaluated on both splits. No best-seed selection or omitted bad prefix. Main comparisons:

1. HARP-Q p2 versus same-seed GPTQ4 at equal calibration token/context budget.
2. GPTQ4 versus upstream-grid RTN4; this helps distinguish grid effects but is not a complete
   factorial causal analysis of ordering, compensation and activation distribution.
3. New-calibration HARP-Q versus C1 and legacy anchors; report calibration variance separately.

Report per-window NLL sums/counts, token-weighted PPL, paired NLL deltas, all seed results and
their range. Do not average window PPLs. Three calibration seeds are not three independent test
corpora; do not claim statistical significance or generalization from their spread.

Engineering triage gate: on BOTH splits and for ALL three seeds, HARP-Q p2 PPL must
be <=1.05× each of same-seed GPTQ4, existing RTN4 and upstream-grid RTN4; HARP-Q p4 must be
<=1.05× FP16. All prefixes must execute finitely and all source/data/format checks must pass.
This5% tolerance is a declared research prioritization rule, not statistical non-inferiority,
a superiority result or a guarantee of useful 2-bit quality. A failing baseline integration
invalidates the comparison; it cannot be counted as a HARP-Q win. Preserve every failure.

## Memory, latency and resource boundaries

All model evaluation still uses reconstructed dense FP16 tensors. Record real parameter bytes,
CUDA allocated/reserved peaks and process RSS; native/SSD/H2D performance remains unmeasured.
Use fresh processes, batch1, eager attention, TF32 OFF, deterministic mode, runtime seed20261101,
eight CPU threads. Optional diagnostic timing is fixed: prompt128 from the first B1 validation
window, 32 greedy outputs, one warm-up and three measured requests, only after preparation ends.

HARP-Q writes real v2 packs and verifies physical/logical sizes at all prefixes against the old
geometry. Report full metadata size separately. GPTQ/grid-RTN artifacts may store dense FP16
reconstructions for quality replay; these are NOT compressed deployment checkpoints. Physical
W4 storage is `null` until actually serialized. Any ideal bit estimate must expose scale/zero/
padding assumptions and cannot be compared with HARP-Q physical bytes as if equivalent.
No compressed-memory, kernel-speed or matched-byte Pareto claim in B1.

Three complete HARP-Q refits are intended; C1 took about17 CPU minutes per candidate, not an
inference timing. No promised duration for GPTQ or the broader run. One calibration/GPU workload
at a time, no paid compute, new model/corpus download or all-night automatic parameter search.
Stop/report OOM, numerical failure or incompatible baseline; do not silently shrink sample counts.

## Existing stack, files and commands

Reuse the locked Linux venv read-only: Python3.12.3, torch2.7.1+cu126, transformers4.51.3,
numpy2.3.5; full lock `requirements/pilot-linux.lock`. System nvcc is12.0.140, not wheel CUDA12.6.
Preflight: RTX4090, driver580.178.04, no compute process, `pip check` clean. Mac's existing174
tests, smoke and goldens pass. No upstream code was installed or executed in this proposal turn.

Planned ownership: pure protocol/aggregation helpers under `src/harpq/`, deterministic tests
under `tests/`, optional Linux adapter/runners under `scripts/`, report under `docs/`. Reuse P0
quality/generation helpers; do not modify historical runners to relabel their4096-target results.
Keep NumPy-only imports usable without torch on Mac. Existing style/example:

```python
candidate = quantize_calibrated(weights, input_second_moment=train_stats['m2'])
```

Existing executable verification commands (preparation/evaluation commands and measured status:
`W4_BASELINE_PILOT.md`; the frozen contract below is unchanged by implementation):

```sh
# Original Mac, repository root
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
# Linux, clean isolated source checkout
make test smoke golden-check PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m pip check
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python scripts/check_model_pilot.py
git ls-remote https://github.com/IST-DASLab/gptq.git HEAD
```

## Testing, completion and approvals

Test-first gates must cover selection boundaries/disjoint positions, deterministic seed replay,
paired hashes and target counts, aggregate arithmetic, missing-condition rejection, upstream grid
rounding/zero groups, wrapper-vs-direct upstream core on small matrices, complete projection
coverage, unexpected-exception propagation, hook cleanup and unquantized layer-forward parity.
Existing all-prefix NumPy/codec/native compatibility gates remain required for HARP-Q artifacts.
Run CPU tests on both hosts and explicit CUDA gates on RTX4090; no hidden skips or MPS evidence.

Completion means all20 conditions retained or an explicit invalid/incomplete experiment report;
independent evidence verification, source/asset/config hashes, repeatable commands and HANDOFF
updated. A poor quality outcome is valid evidence, not grounds to change the gate after scoring.

- Always: new isolated output root, immutable P0/C1 assets, integrity checks, truthful backend
  labels, bounded diagnostic samples, default preservation and source attribution.
- Ask first: environment/dependency changes, source/math substitutions, a new format, further
  seeds/sweeps/models/corpora, default promotion or publication.
- Never: commit weights/secrets/packs/full activations, alter user AGENTS.md or congress prose,
  overwrite historical evidence, page active KV to SSD, push/merge without authorization.

Approval received for the20-condition/three-seed scope, data allocation, original GPTQ reference
and5% gate, with an explicit request to start. Execute the bounded slices in `tasks/plan.md` and
`tasks/todo.md`; do not insert repeated scope-approval pauses for the same work. New authority
is still required for changes listed under Ask first. MoE remains explanatory/future work.
