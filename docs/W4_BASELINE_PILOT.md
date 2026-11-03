# B1 W4 baseline pilot

Date: 2026-11-03. Frozen contract: `SPEC_W4_BASELINE_PILOT.md`.
Status: **complete, valid experiment; the predeclared quality triage gate FAILS.**
All20 RTX4090 conditions, both32,768-target splits and three calibration samples are retained.
Independent Linux/Mac arithmetic agrees; original payload hashes were reverified on Linux.
This is a negative result for the current low-bit representation, not an integration failure.

## Measured decision

HARP-Q p2 remains **9.52–9.86% / 11.51–11.87%** worse in PPL than same-seed GPTQ4
on validation/test, exceeding the frozen5% tolerance in every seed/split. It also misses the
grid-RTN gate, although it is within5% of symmetric RTN. HARP-Q p4 is within1.17% of FP16
on both splits; p1 executes finitely but its language-model quality is unusable.

Exactly12 of24 individual quality checks pass; the all-checks acceptance rule therefore fails.
No retry, threshold change, discarded prefix or best-seed selection was used.

| Declared comparison | Validation PPL excess, three-seed range | Test PPL excess, three-seed range | Checks passing |
|---|---:|---:|---:|
| HARP-Q p2 / same-seed GPTQ4 | +9.5203–9.8575% | +11.5084–11.8668% | 0/6 |
| HARP-Q p2 / symmetric RTN4 | +1.6529–1.7658% | +2.5475–2.7316% | 6/6 |
| HARP-Q p2 / grid RTN4 | +5.1627–5.2795% | +6.4299–6.6209% | 0/6 |
| HARP-Q p4 / FP16 | +0.9437–1.1681% | +0.9384–1.1521% | 6/6 |

All20 measured PPL values (lower is better; rounded here, full precision retained in raw JSON):

| Condition | Calibration seed | Validation | Test |
|---|---:|---:|---:|
| FP16 | — | 8.901924 | 10.391868 |
| Legacy HARP-Q p2 | — | 14.884979 | 18.401697 |
| C1 HARP-Q p2,2048-token anchor | — | 10.086448 | 11.946152 |
| Symmetric RTN4 | — | 9.879862 | 11.621244 |
| Grid RTN4 | — | 9.550124 | 11.197322 |
| HARP-Q p1 | 20261103 | 55305.435643 | 52448.614120 |
| HARP-Q p2 | 20261103 | 10.054319 | 11.917300 |
| HARP-Q p3 | 20261103 | 9.441330 | 11.057853 |
| HARP-Q p4 | 20261103 | 8.985935 | 10.489381 |
| GPTQ4 | 20261103 | 9.152146 | 10.653119 |
| HARP-Q p1 | 20261104 | 56049.177639 | 53149.739345 |
| HARP-Q p2 | 20261104 | 10.043170 | 11.921784 |
| HARP-Q p3 | 20261104 | 9.439367 | 11.070546 |
| HARP-Q p4 | 20261104 | 9.005903 | 10.511597 |
| GPTQ4 | 20261104 | 9.163660 | 10.691374 |
| HARP-Q p1 | 20261105 | 55103.583508 | 52237.767846 |
| HARP-Q p2 | 20261105 | 10.052868 | 11.938685 |
| HARP-Q p3 | 20261105 | 9.446047 | 11.061738 |
| HARP-Q p4 | 20261105 | 9.003698 | 10.506826 |
| GPTQ4 | 20261105 | 9.179001 | 10.701402 |

Paired mean NLL deltas, candidate minus reference, in nats/target; ranges are across the three
calibration samples, not confidence intervals. The summary retains every paired window delta.

| Comparison | Validation | Test |
|---|---:|---:|
| HARP-Q p2 − same-seed GPTQ4 | +0.090940 to +0.094014 | +0.108930 to +0.112138 |
| HARP-Q p2 − grid RTN4 | +0.050339 to +0.051448 | +0.062316 to +0.064109 |
| HARP-Q p2 − symmetric RTN4 | +0.016394 to +0.017504 | +0.025156 to +0.026949 |
| HARP-Q p2 − C1 p2 | −0.004300 to −0.003190 | −0.002418 to −0.000625 |
| GPTQ4 − grid RTN4 | −0.042566 to −0.039636 | −0.049822 to −0.045300 |
| HARP-Q p4 − FP16 | +0.009393 to +0.011613 | +0.009340 to +0.011456 |

Compared with C1, increasing calibration from2048 to65,536 tokens yields only0.319–0.429%
validation and0.063–0.242% test PPL reductions here. This is evidence that the tested larger
calibration budget does not close the gap, not proof that data can never help. The improvement
over the uncalibrated legacy p2 is still substantial:32.45–32.53% / 35.12–35.24% lower PPL.
GPTQ4 improves over the grid-only control by3.89–4.17% / 4.43–4.86%; the experiment does not
attribute that entire difference exclusively to off-diagonal Hessian information.

Research decision: preserve the runtime and opt-in calibrated reference, but do not promote
this quantizer or spend the next slice scaling it unchanged to7B/MoE. A separate, approved
representation follow-on should test useful base/p2 objectives and/or second-order compensation
using train-only diagnostics and a newly frozen held-out protocol. B1's evaluated positions are
now seen data. The5% rule is engineering prioritization, not statistical non-inferiority,
novelty, publication readiness or a claim that the broader HARP-Q idea is impossible.

## Actual storage and diagnostic runtime measurements

The three new HARP-Q candidates have identical aligned packet bytes at every prefix. Full
shared metadata differs slightly:6,083,161–6,083,229 bytes. The unquantized FP16 parameter
payload is262,328,320 bytes; it is added below for accounting, not claimed to be a serialized
whole-model deployment file with all container overhead included.

| Prefix | Selected physical pack bytes | Logical packet bytes | Packs + full metadata + remaining FP16 parameter payload, range |
|---|---:|---:|---:|
| p1, nominal2-bit | 268,894,208 | 257,421,472 | 537,305,689–537,305,757 |
| p2, nominal4-bit | 537,788,416 | 514,842,944 | 806,199,897–806,199,965 |
| p3, nominal6-bit | 806,682,624 | 772,264,416 | 1,075,094,105–1,075,094,173 |
| p4, nominal8-bit | 1,075,576,832 | 1,029,685,888 | 1,343,988,313–1,343,988,381 |

All conditions reconstruct2,200,096,768 FP16 parameter bytes (2.049000GiB) for GPU execution.
Measured CUDA peaks are identical across all20: quality allocated/reserved
2,416,330,752 / 2,541,748,224 bytes (2.250383 / 2.367188GiB); generation allocated/reserved
2,267,600,896 / 2,361,393,152 bytes (2.111868 / 2.199219GiB).
Process RSS high-water range is7,244,197,888–7,245,815,808 bytes (6.746685–6.748192GiB),
including CPU preparation/loading; allocator counters do not represent whole-system GPU usage.

Across20 conditions, diagnostic TTFT medians span12.922–13.189ms, ITL medians12.202–12.472ms
and ITL p95 values12.290–12.750ms. Raw three-request timings are retained. These dense-FP16
controls establish neither compressed memory reduction nor kernel/offload speedup. Physical
GPTQ/RTN W4 deployment bytes and SSD/H2D bytes/token remain unmeasured, explicitly null.

## Scope and fixed data

This is a quality comparison of the unchanged C1 diagonal-joint fitter, original GPTQ and two
RTN controls, not a new quantizer or a compressed/offloaded model benchmark.

- TinyLlama-1.1B: `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`,
  revision `59f6f375b26bde864a6ca194a9a3044570490064`.
- WikiText2 raw: `Salesforce/wikitext`, `wikitext-2-raw-v1`,
  revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Quantize all154 projection matrices (22 blocks × seven projections). Embeddings, LM head
  and norms remain FP16 in every condition. No skipped layer or precision fallback.
- Three train calibration seeds:20261103/04/05, each128×512 =65,536 tokens. HARP-Q and GPTQ
  use identical token IDs/order per seed. Teacher moments cover every token; diagnostic
  activation rows are capped at256 per projection over the entire sequence.
- Calibration block overlaps:03–04 =6;03–05 =3;04–05 =5. These are repeated calibration samples,
  not independent corpora. HARP-Q teacher inputs and GPTQ sequentially quantized inputs differ
  as prescribed by the methods; matching tokens does not imply matching hidden activations.
- Evaluation:64 disjoint513-token windows per split, hence32,768 next-token targets each.
  Validation windows8–71 and test16–79 exclude P0/C1 evaluated positions. These are new
  positions in the same corpus, not a new domain or a document-deduplication guarantee.
- All candidates were completed, fully decoded/hashed and frozen before the first held-out
  model score. No candidate, seed, threshold or fitting coefficient changed after scoring.

The20 conditions are FP16, legacy HARP-Q p2, the frozen2048-token C1 p2 anchor, symmetric RTN4,
upstream-grid RTN4, and three seeds × (HARP-Q p1/p2/p3/p4 + GPTQ4). Nominal prefixes mean
2/4/6/8 weight-code bits, excluding scales, padding, shared metadata and unquantized parameters.
C1 is a historical small-calibration anchor, not an equal-budget calibrated competitor.

## Baseline and numerical contract

Original GPTQ checkout: `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`, Apache-2.0.
The original `gptq.py` and `quant.py` are unchanged and SHA-256 pinned in
`src/harpq/w4_protocol.py`; upstream attribution/links are in the frozen specification.
Configuration:4 bits, group128, per-channel, asymmetric, MSE search OFF, blocksize128,
damping0.01, activation ordering ON, static groups ON, true-sequential QKV/O/gate-up/down.
Grid calculations stay FP32 and reconstructed weights are cast to FP16.

A narrow modern-Llama adapter supplies actual captured attention/RoPE kwargs without changing
upstream quantization math. Every full GPTQ preparation first passes exact unquantized TRAIN
logit replay and records154×65,536-token coverage. Its optional3-bit CUDA-extension warning does
not indicate a CPU fallback: B1 uses CUDA PyTorch for fitting and dense model evaluation.

Grid RTN uses the same upstream asymmetric FP32 grid without Hessian fitting, activation
ordering or sequential compensation. Symmetric RTN uses the original group128/FP16-scale
control. GPTQ versus grid RTN is informative, but does not isolate a single causal factor:
compensation, ordering and propagated activation distributions change together.

## Environment and execution boundaries

Linux root: `/home/ilkergalipatak/harpq-w4-baseline.jd5fYi`.
RTX4090 (24GiB), driver580.178.04; AMD Ryzen9 7950X; Ubuntu/Linux6.11.0-28-generic;
Samsung980PRO2TB/ext4. Full passive provenance is `hardware.json`.
Python3.12.3, torch2.7.1+cu126, transformers4.51.3, numpy2.3.5; locked environment
`requirements/pilot-linux.lock`, reused read-only from
`/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv`.
Torch wheel CUDA12.6 is distinct from system nvcc12.0.140. `pip check` passes.

All20 conditions use separate processes, one at a time: batch1, eager attention, FP16,
TF32 OFF, deterministic mode, eight CPU threads, runtime seed20261101.
Model inference reconstructs dense FP16 weights. It does NOT use the compressed native HARP-Q
runtime, GPU/RAM packet caches, SSD paging or a packed GPTQ kernel. No native speedup,
compressed-VRAM saving, SSD bytes/token, H2D bytes/token or matched-memory Pareto claim follows.

Diagnostic generation is prompt128 from the first B1 validation window,32 greedy outputs,
one warm-up plus three measured requests, no EOS early termination. TTFT/ITL cover synchronized
forward+argmax only; loading, tokenization and finite checks are excluded. Requests use different
model-generated text across conditions and run in fixed order. This small diagnostic is not a
randomized throughput benchmark. Transfers of the final evidence archive wait until GPU
measurements finish; occasional small process/log inspections occur during the run.

HARP-Q has actual v2 packs: full shared metadata is counted even for a short selected prefix.
All154 matrices and all four prefixes are checked against their inventory and P0 physical/logical
packet budgets. GPTQ/grid-RTN replay files contain dense FP16 tensors; physical W4 deployment
storage remains `null`, not an ideal-bit estimate mislabelled as a real file.

## Verification and failure handling

- Mac and Linux:201 CPU tests, smoke and both golden checks pass on analysis source `e353cbe`.
- CUDA adapter/core/grid/cleanup proofs, bounded teacher-statistics proof and dense-artifact
  replay proof pass. Unexpected exceptions propagate; failed hooks are removed.
- CUDA evaluator proof covers all20 dispatches, all progressive installed weights, unchanged
  shared embedding weights, complete artifact barrier and a NumPy next-token NLL oracle.
- Three native q/down proofs cover24 matrix-prefix checks, max absolute error9.5367431640625e-7.
  They reuse the existing explicitly CUDA-ON/GCC12/SM89 binary; this is numerical compatibility,
  not a new full native CTest run.
- All serialized prefixes are finite and FP16-representable before model scoring; CRC/SHA and
  dense tensor shape/dtype/hash checks reject incomplete/corrupted artifacts.
- The independent summary recomputes token-weighted PPL from64 raw NLL sums/counts, paired
  window NLL differences, all24 declared quality gates, latency medians/p95 and byte accounting.
  It rejects missing/duplicate conditions, changed protocol/payloads, common-but-wrong model
  identity, incorrect backends/counts and nondeterministic repeated generation.
- Deliberate gate all→any and calibration-pair comparison mutations are caught. Restored
  sources pass the suite using a fresh bytecode cache. Mutation failures are preserved as tests
  of the checker, not failed model measurements.
- No silent sample reduction, damping retry, seed selection, new download/dependency, fitter
  modification, default promotion or native/format change. P0/C1 evidence is preserved.

## Provenance and reproduction

Source snapshots inside the Linux root:

| Directory | Commit | Role |
|---|---|---|
| `repo/` | `aba5e6d` | Protocol/token selection |
| `preparation/` | `7c38a54` | Teacher collection and unchanged C1 preparation |
| `baseline/` | `eb45414` | Dense original-GPTQ/grid adapter |
| `verified/` | `250883a` | Direct-core and native preparation proof |
| `freeze/` | `b8d43ca` | Complete pre-scoring artifact verification |
| `evaluation/` | `04ed989` | Every real-model measurement |
| `analysis/` | `18440de` | Initial independent summary |
| `analysis-audit/` | `e353cbe` | Final protocol-bound independent audit |

Per-preparation inventories retain exact full source revisions: collection/HARP-Q seed03 uses
7c38a54; collection/HARP-Q seeds04/05 and all three GPTQ fits use250883a. The unchanged fitter
is shared across these snapshots. Measurement revision04ed989 is identical in all20 results.
Native probe/CMake hashes are retained in each native proof.

SHA-256:

- Protocol: `1830ca4afa473049cb0701eb9256f5f80db973d7999c4c3a153721d902444ea2`.
- Token archive: `8947ab08015daa5df0645c7550ccbff6a7d882842a105420d0a19459c4718f46`.
- Frozen artifact set: `ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034`.

The following commands document the run; existing output directories intentionally cause errors.
For a new authorized replication, use a new isolated output root, never overwrite this evidence.

```sh
export PYTHONPATH=src
PILOT_PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PILOT_OLD=/home/ilkergalipatak/harpq-model-pilot.XXprIs
PILOT_C1=/home/ilkergalipatak/harpq-calibration.kDmHUl
PILOT_B1=/home/ilkergalipatak/harpq-w4-baseline.jd5fYi
PILOT_SHA=ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034

make test smoke golden-check PYTHON="$PILOT_PY"
"$PILOT_PY" scripts/check_w4_adapter.py --upstream "$PILOT_B1/gptq"
"$PILOT_PY" scripts/check_w4_inputs.py
"$PILOT_PY" scripts/check_w4_baseline.py
"$PILOT_PY" scripts/check_w4_evaluation.py
```

Per-seed preparation (repeat only for a fresh approved root, for all three fixed seeds):

```sh
PILOT_SEED=20261103
"$PILOT_PY" -u scripts/w4_inputs.py --protocol "$PILOT_B1/protocol" \
  --old "$PILOT_OLD" --c1 "$PILOT_C1" --seed "$PILOT_SEED" \
  --output "$PILOT_B1/collection-$PILOT_SEED"
"$PILOT_PY" -u scripts/prepare_calibration.py --assets "$PILOT_OLD/assets" \
  --collection "$PILOT_B1/collection-$PILOT_SEED" --legacy-prepared "$PILOT_OLD/prepared" \
  --method diagonal --output "$PILOT_B1/harpq-$PILOT_SEED"
"$PILOT_PY" -u scripts/prepare_w4_baseline.py --protocol "$PILOT_B1/protocol" \
  --old "$PILOT_OLD" --c1 "$PILOT_C1" --upstream "$PILOT_B1/gptq" \
  --method gptq4 --seed "$PILOT_SEED" --output "$PILOT_B1/gptq4-$PILOT_SEED"
```

Grid control uses `--method grid_rtn4` without a seed. Native proof command and explicit CMake
requirements are in `scripts/check_calibrated_native.py` and `CALIBRATION_PILOT.md`.
After all preparations/native proofs, freeze all artifacts before any held-out scoring:

```sh
"$PILOT_PY" -u scripts/freeze_w4_artifacts.py --root "$PILOT_B1" \
  --old "$PILOT_OLD" --c1 "$PILOT_C1" --output "$PILOT_B1/artifact-set.json"
# Record the actual new hash for a replication; this run's frozen hash is PILOT_SHA above.
for PILOT_CONDITION in fp16 legacy2 c1diag2 rtn4 grid_rtn4 \
  harpq1_20261103 harpq2_20261103 harpq3_20261103 harpq4_20261103 gptq4_20261103 \
  harpq1_20261104 harpq2_20261104 harpq3_20261104 harpq4_20261104 gptq4_20261104 \
  harpq1_20261105 harpq2_20261105 harpq3_20261105 harpq4_20261105 gptq4_20261105
do
  "$PILOT_PY" -u scripts/evaluate_w4.py --artifacts "$PILOT_B1/artifact-set.json" \
    --artifact-sha256 "$PILOT_SHA" --condition "$PILOT_CONDITION" \
    --output "$PILOT_B1/result-$PILOT_CONDITION" || exit 1
done
"$PILOT_PY" scripts/summarize_w4.py --results "$PILOT_B1" \
  --artifacts "$PILOT_B1/artifact-set.json" --artifact-sha256 "$PILOT_SHA" \
  --verify-payloads --output "$PILOT_B1/summary-audit-linux.json"
```

The final small mirror preserves `protocol/protocol.json` next to `artifact-set.json`.
Mac can recompute numerical summaries without `--verify-payloads`; that mode explicitly reports
`artifact_payloads_reverified:false`, since original weights/packs remain on Linux.
The start archive `build/w4-start-evidence.7faQHw/` is historical, not the final results archive.

Completed evidence: Mac `build/w4-final-evidence.btIha1/`, Linux B1 root `evidence-complete/`.
All104 manifest-listed files pass SHA-256 on both hosts. The initial and audited Linux summaries
are byte-identical; the Mac summary matches every numeric/provenance/raw-hash field, with only
the explicitly different payload-verification flag. No active GPU job remains.

- Linux-only initial archive `w4-final-linux-evidence.tar.gz` SHA-256:
  `1c505da0092f52f8bc246d7c09a41d22a9f81c37dd8fdf838b2f492d9d06f262`.
- Complete cross-host archive `w4-final-evidence.tar.gz` (Mac `build/`) SHA-256:
  `f54160753fffb961300983835d02b2879cb5911a9608b5295ac80602c2a69c34`.
- Audited Linux summary SHA-256:
  `757610157caf800f02bab18dd843de5ab65fcf7cd6d8091fd21728e05c0a44dd`.

The small archive contains provenance, original baseline source/license, inventories, raw
results and proof logs; model weights, packs, full activations and original token arrays remain
outside it and Git. GNU tar ignored Mac provenance extended headers during recovery; file
content hashes still pass. Final source recovery is separate as `w4-complete-checkpoint.bundle`
and Linux `recovery-complete/`; measured checkouts remain frozen. User AGENTS.md and the
concept-only congress document are untouched; no push/merge was performed.

MoE feasibility remains separate in `MOE_FEASIBILITY.md`; this approved run is dense TinyLlama.
