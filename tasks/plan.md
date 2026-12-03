# HARP-Q implementation plans

Current cross-family research and release plan: [Turkish project journal, S1–S8](../docs/PROJE_GUNLUGU.md).
The dated record there distinguishes rejected selectors from upcoming mechanism tests.
First three decisions after the Colibri review: [single-expert range witness](../docs/GRANITE_STRIPE_WITNESS.md) passed,
[Granite equal-byte comparison](../docs/GRANITE_STRIPE_ROUTE_RESULTS.md) rejected this stripe selector, and
[the dense cross-layer buyer](../docs/MISTRAL_CAUSAL_RATE_RESULTS.md) improved pooled error but failed the parity gate.
Next slice: [preregistered protected buyer and document draw](../docs/MISTRAL_PROTECTED_RATE_PROTOCOL.md).
The [source and teacher preflight](../docs/MISTRAL_PROTECTED_RATE_PREFLIGHT.md) leaves 94 train articles. Complete
the old-validation collision check, freeze document IDs, then run the local gate; only after it passes open paired
full-model language scoring and then two-budget timing. No reserved cross-family text yet.
For that live comparison, keep physical optional bytes separate from group counts:
[G28](../docs/MISTRAL_DECODE_CODEC.md) shows that G27's faster literal transport exceeds
the frozen optional byte price by 2,179,072 B/step. It is not an equal-price control.
[G29](../docs/MISTRAL_PRICED_WIRE.md) qualifies a mixed bank at the original marginal price; it does not change the mandatory duplicate check or authorize opening reserved panels.

## Physical Mistral quality cohort (2026-12-01)

Continue the existing cross-family evidence plan: freeze a source-stratified
draw and paired Q4 endpoint; use sealed dense scores to check the joint
gate's feasibility; execute only the registered two-budget first slice
and audit raw GPU choices, loss and bytes. [Protocol](../docs/MISTRAL_PHYSICAL_COHORT.md).
The full 2.27 TB expansion is separate. No change to the external latency gate.

## Dense Mistral decision before cross-family replication (2026-11-29)

Use the [frozen representation screen](../docs/DENSE_GRAM_SCREEN.md) before
building a new set of 224 packets. Order: pin both original shards → check
group rounding and unchanged W2/byte layout → screen layer-0 Q/K/V on GPU 0
→ only surviving candidates enter untouched end-to-end NLL evaluation against
balanced HARP, static GPTQ/RTN and llama.cpp Q4_K_M. If that succeeds, compare
real SSD→RAM→GPU execution at **both** existing hard RAM/VRAM envelopes.
Then test transfer to a separately pinned classic dense Transformer base
and a modern trained MoE with the same control discipline. These are separate
model families, not substitutes for the dense Mistral decision. Include a
distinct GPU/storage setup before claiming transferable systems performance.
Do not keep retrying a failed policy on the same test set. A negative verdict is evidence.
See the [prospective external-control decisions](../docs/CROSS_FAMILY_DECISION.md);
passing an intermediate screen never substitutes for these end-to-end gates.

## Streamed TinyLlama (approved)

Verify pinned inputs; combine v2 packets without decoding and extract only shared weights.
Validate the borrowed PyTorch stream on the RTX; replace all 154 meta projections. Freeze the
independent dense oracle, generate four tokens without teacher forcing in each streaming case,
then compare all logits and separately audit copy traffic. Contract: docs/SPEC_STREAMED_TINYLLAMA.md.

## Mistral-7B: frozen large-model pilot

Two pinned shards, layer-0 parity before shard 2, streamed 32-layer decode and
one-matrix dense oracle. Keep active KV on GPU; never substitute dense weights
on the measured path. Separate correctness and traffic processes. Evidence,
cache-size interpretation and reproduction: [/docs/MISTRAL_STREAMING_PILOT.md](../docs/MISTRAL_STREAMING_PILOT.md).
No Mixtral checkpoint or MoE execution in this pilot.

## Device projection: approved contract and implementation plan

2026-11-03. Module: `device-projection`. The user's “onaylıyorum” approves
`docs/SPEC_DEVICE_PROJECTION.md`. On2026-11-04 the user explicitly approved this plan and
DP0–DP8 together and requested RTX4090 execution. **DP0–DP8 / checkpoint D complete.**
Current results, verified commands and measured scope: `docs/DEVICE_PROJECTION.md`.
Earlier completed plans remain below.

### Outcome and scope

Add synchronous `RunDeviceProjection` to the existing v2 cached streaming runtime. Borrow
FP32 device input/bias/output, keep activations on GPU, return metadata only. Weights still
arrive through SSD → registered RAM → GPU under explicit cache budgets. Preserve host `Run`,
the four progressive prefixes, whole-stage rollback, integrity and cache decisions.
This is the native operator needed by `streamed-tinyllama`, not that model adapter itself.

No new quantizer, format, library, libtorch binding, environment upgrade, model download,
full-model/PPL run, performance target or push/merge is included. C2's negative result and
B1's quality limitations remain unchanged. Active KV is never sent to SSD.

### Implementation order and decisions

`DP0 baseline → DP1 shared execution → DP2 GPU finite checks → checkpoint A →
DP3 device-view boundary → DP4 zero-cache device execution → checkpoint B →
DP5 cache/failure parity → DP6 traffic/lifetime proof → checkpoint C →
DP7 frozen real matrices → DP8 evidence/handoff → checkpoint D`.

Work is sequential; no agents or concurrent GPU jobs. Each task is a tested, separately
reviewable increment. Once this plan/task list is approved, checkpoints are evidence gates
and progress reports, not repeated requests for the same scope approval. Stop for a failed
correctness gate or a required scope/environment change; never weaken the approved contract.

- **One weight executor:** extract the current stage/cache/I/O loop behind a private, narrow
  projection-I/O boundary. The host implementation keeps its current transfers, accumulation
  order and error semantics. Device execution supplies initialization, finite-check and
  publication operations; it does not copy the cache/reader/policy implementation. Pure
  extraction is a separate commit from device behavior. Avoid a general backend framework.
- **CUDA-only public boundary:** reuse `ProgressiveGemvIoDeviceView`. Keep the public session
  header CUDA-independent; a narrow private access helper reaches the existing session state.
  Validate shape, prefix, arithmetic, alignment, overlap, memory type and device before cache
  mutation. Truthful allocation length/dtype/lifetime remains the caller's obligation.
- **Explicit execution ordering:** record producer/seed dependencies before consumer waits;
  perform GPU finite checks, complete each stage transaction, verify touched pack identities,
  then publish D2D and wait before return. Do not hide races with `cudaDeviceSynchronize`.
  Preserve fail-stop teardown for unrecoverable CUDA errors; failed outputs are unusable.
- **Bounded status/workspace:** combine input/bias validation into one GPU status check and
  reuse a four-byte flag for computed chunks. No host activation array or second device input
  copy. Workspace ceiling is `(2 * rows + 128) * sizeof(float) + sizeof(uint32_t)`; borrowed
  input/bias/output, weight slots, metadata and allocator overhead are reported separately.
- **Independent proof:** test-side CUDA wrappers observe pointer ranges, transfer directions,
  bytes, allocation and consumer lifetimes. Self-reported zero counters alone cannot pass.
  Deliberately remove a wait or add a row D2H in disposable test builds; both must be caught,
  restored and followed by a passing run. No corrupt pointer/context-crash testing.

### Acceptance coverage and stopping point

The approved spec is normative; these task assignments do not replace its acceptance gates.
DP4 proves all prefixes against NumPy (`atol=rtol=2e-4`) and bit-exact old native output.
DP5 adds `(G,R)=(0,0),(2C,0),(0,2C),(2C,2C)`, cold/warm/pressure/clear and host/device
interleaving, with working sets that force eviction/dependency bypass. It retains optional
fallback versus hard-failure/poison distinctions. DP6 proves a two-projection GPU chain,
zero activation H2D/D2H inside each operator, scalar-only status, readiness and memory bounds.

DP7 reuses frozen B1 seed20261103 q_proj/down_proj packs and the first stored teacher row:
two matrices × four prefixes × zero/mixed cache = **16 required checks**. Verify B1 catalog
SHA-256 `ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034` and referenced
payloads before running. No refit, teacher collection or model forward. Dense decoding is
an oracle outside the measured operator only. Missing/duplicate results fail closed.

DP8 reports actual native correctness, traffic and workspace evidence with its limits.
Completion does not establish full-model quality, TTFT, token throughput, overlap or total
process VRAM savings. The next module still needs its own contract; no automatic expansion.

### Environment, reproducibility and commands

DP0 creates a fresh Linux root using
`mktemp -d /home/ilkergalipatak/harpq-device-projection.XXXXXX`. Transfer clean, hashed source
bundles into separate snapshots there; do not edit measured C2/B1 directories. Record each
snapshot commit, binary/fixture/CMake hashes and actual hardware/driver/toolkit/filesystem.
Use the existing pilot venv. Native module 1 does not depend on PyTorch; nvcc12.0 and the
torch cu126 wheel must not be conflated or silently upgraded. Binding compatibility is later.

Run the complete Mac/Linux baseline/build commands in `docs/SPEC_DEVICE_PROJECTION.md`.
Linux CPU/profile gates precede new CUDA implementation. Configure evidence with CUDA and
io_uring explicitly ON, architecture89 and G++12; Mac native checks use CUDA/io_uring OFF.
In Linux evidence, inspect CTest results as well as exit code: a skipped required GPU or
direct-I/O test is failure, even if CTest itself succeeds. A multi-GPU-only subtest may skip
with its explicit one-device reason. Mac reports unsupported CUDA tests explicitly.

The three native targets below and the DP7 real-evidence script/checker are implemented.

```sh
# DP2; DP3; DP4–DP6 respectively, after their targets exist
ctest --test-dir build/device-projection-cuda --output-on-failure -R '^native.device_finite$'
ctest --test-dir build/device-projection-cuda --output-on-failure -R '^native.device_projection.boundary$'
ctest --test-dir build/device-projection-cuda --output-on-failure -R '^native.device_projection$'
# DP7: NumPy-only validation of complete, attributable evidence
PYTHONPATH=src /home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m unittest discover -s tests -p 'test_device_projection_evidence.py' -v
```

The new `scripts/check_native_device_projection.py --probe PATH` drives synthetic fixtures;
`scripts/check_device_projection_real.py --artifacts CATALOG --artifact-sha256 HASH
--probe PATH --cmake-cache PATH --output NEW_DIRECTORY` drives DP7. Resolve catalog paths
from existing HANDOFF/B1 evidence and record absolute reproduction commands when run; never
guess artifact locations or overwrite outputs. Raw arrays/packs stay Linux-side outside Git;
only small logs/JSON summaries and hashes may be copied for independent Mac review.

### Risks and controls

- Shared-loop extraction could alter existing host failure/counter behavior: freeze baseline
  fixtures and compare before/after results, then run old CTest before accepting DP1.
- Implicit allocator/default-stream synchronization could conceal races: use nonblocking
  streams, delayed producers/seeds/publication, lifetime ledger and wait-removal mutation.
- Cache or status counters could understate transfers: independently classify actual copies
  inside operator entry/exit; fixture uploads/readbacks are separately disclosed.
- New CUDA/driver/I/O incompatibility could block proof: retain logs and stop the affected
  gate; no CPU substitution, dependency installation or automatic system repair.

No contract choice or plan/task approval remains open.
Task acceptance, verification and likely files are in `tasks/todo.md`; if a slice grows beyond
roughly five implementation files or changes scope, split it before coding. Preserve the
user's unrelated AGENTS.md changes and the concept-only congress document.

## C2: bounded representation diagnostic — completed, quality gate FAIL

The user's “Tamam devam et” approves the scope in
`docs/SPEC_REPRESENTATION_DIAGNOSTIC.md`. The subsequent “Tamam devam et” approves this
implementation plan and tasks C2.0–C2.8 together. All approved tasks are now complete;
the fixed local quality gate FAILS for all three candidates. No automatic retry/sweep follows.
All earlier completed plans below remain historical. Task state lives in `tasks/todo.md`.

Final checkpoint: C2.0–C2.8 complete, all21 A05 parity checks,84 frozen pairs/63 references,
RTX4090 teacher collection and all231 local metric rows. Mac/Linux233 tests/smoke/goldens
and three CUDA hook tests pass. Independent arithmetic agrees; S10 passes both mean gates
but fails per-matrix protection, A10/S05 also fail. Full results/limits and the next separate
device-tensor/native streaming boundary: `docs/REPRESENTATION_DIAGNOSTIC.md`. Frozen identities
and recovery paths are in HANDOFF. The rest of this C2 plan is the executed frozen design.

### Purpose and stopping point

The project still targets **on-demand SSD → bounded RAM → bounded GPU execution**, not a
whole-model loader or a stand-alone quantizer. C2 answers a limited prerequisite: whether
the code grid and prefix objective explain enough local p1/p2 error to justify further work.
It ends after all 21 matrices × four conditions × two prefixes have been reported, whether
the frozen gate passes or fails. No extra seeds, grid search, full-Hessian work, PPL run,
7B/MoE download, v3 format or native runtime change follows automatically.

The teacher used here is the existing dense FP16 model. This is intentionally a quality
diagnostic, **not evidence that real-model SSD streaming has been implemented**. The next
systems scope remains a device-tensor boundary and real-model native streaming integration,
with explicit ownership/streams/events and VRAM/RAM budgets. C2's report must identify which
quality/prefix constraints that work must preserve; it must not silently replace it with
another open-ended quantizer study. An unsuccessful C2 is a retained result and decision
point, not permission to continue searching until a favorable result appears.

### Dependency order and review checkpoints

`C2.0 preflight → C2.1 numeric parity → C2.2 artifact isolation → checkpoint A →
C2.3 frozen protocol → C2.4 complete preparation → checkpoint B →
C2.5 teacher proof/collection → C2.6 local scoring → C2.7 independent decision →
checkpoint C → C2.8 evidence/handoff`.

Work is sequential: shared experiment files and the GPU must not be modified by concurrent
jobs. No agents are needed. Once this plan/task list is approved, execute its bounded tasks
without asking again at every checkpoint. Each checkpoint is an evidence gate and progress
report, not new scope approval. Stop for failed correctness/provenance gates or new authority;
a valid negative quality result is not a reason to retry or change the thresholds.

### Implementation boundaries

- New NumPy-only `representation_diagnostic.py` owns a private diagnostic pair type and
  grid-aware math. It is NOT `ProgressiveQuantizedMatrix`, has no native/pack conversion,
  and is not exported from the public package API. Every artifact carries schema
  `harpq-representation-diagnostic-v1`, condition/grid identity and `diagnostic_only=true`.
- Preserve `calibration.py`, `quantization.py`, v1/v2 codecs, native sources and all B1
  defaults. Reuse existing geometry helpers, legacy initializer and `projection_errors`.
  The small parameterized solver is deliberately isolated rather than refactoring the
  established fitter. Its duplication risk is controlled by exact A05 differential tests
  and real-matrix comparisons; future divergence fails the experiment, not the oracle.
- A05/A10 keep legacy fallback codes/scales. S05/S10 use the same legacy initial scales,
  but sequential nearest-level first/residual codes on their own grid for the fallback.
  S nearest-level ties use even indices in ascending `[-1.5,-.5,.5,1.5]`; zero scales use
  normalized zero. Pair assignment visits first-stage levels in ascending order, uses
  nearest second-stage levels, and updates on strict improvement only. The asymmetric
  path retains the exact old `np.rint` arithmetic/ties for A05 parity.
- Both grids use two starts and eight assignment/scale updates, the same FP16 rounding,
  nonnegative scales (zero allowed), moment normalization and p2-protected acceptance.
  Lambda reaches assignment, scale solve and acceptance. Record fit-objective/p2 traces
  independently of probe metrics; don't add iterations or relax acceptance after scoring.
- Decode diagnostic prefixes with the reference FP32 accumulation order, then measure
  with the existing FP64 `projection_errors`. Check A05 code, scale and decoded arrays
  bit-for-bit before any probe evaluation. Baselines retain their B1 FP16 replay values;
  report that numeric boundary explicitly, not as a packed-kernel comparison.
- `representation_artifacts.py` validates geometry, IDs, finite FP16 scales, array dtypes,
  exact coverage and hashes. Use NPZ with `allow_pickle=False`, JSON metadata and exclusive
  creation; no v2 manifest/index/pack output. Reuse `snapshot_files`/`verify_files` for
  explicit path-safe file lists, never reinterpret the B1 condition plan as C2.
- `representation_protocol.py` freezes only blocks 0/10/21 × seven projections and four
  conditions from the spec. Reuse `diagnostic_rows` for the 256 global sample positions.
  Reproduce existing train tokenization; exclude all three B1 calibration sets plus
  blocks 0–3, then use PCG64 seed20261106 for 64 sorted, distinct 512-token blocks.
  No validation/test scoring, fit selection or probe-dependent preparation.

### Data preparation and measurement barrier

Use the existing B1 artifact catalog with expected SHA-256
`ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034`.
Verify source/model/token/data identities and all reused payloads, including seed20261103
teacher moments and the stored A05 packs. Model weights and artifacts stay outside Git.
No new environment, dependency, download or upstream GPTQ execution is needed.

One CPU preparation process handles one selected matrix/candidate at a time and writes all
84 candidate pairs. Original FP16 weights may be loaded through the existing model helper
on CPU; bound working memory to those weights plus one matrix's fit workspace. Do not hold
all candidate matrices or full activation histories in RAM. The 512-group fitter chunk
bound is preserved. Hash original weights, moments and result arrays per matrix.

Read the existing grid-RTN4/GPTQ4 FP16 matrix files by verified inventory; do not install or
recalibrate a full baseline model. **B1 symmetric RTN4 has no saved dense checkpoint**: it
was generated by `model_pilot.rtn4` on original weights, then cast into FP16 parameters.
Recreate exactly that deterministic operation once for the selected matrices and freeze
its outputs before scoring. This is not a new calibrated baseline or new RTN search.

Freeze protocol/tokens, all 84 candidates, all 63 local W4 reference matrices and original
weight/moment identities in a completion catalog before collecting/scoring probe inputs.
The collector/evaluator require its externally supplied hash and verify it before and after
use. Partial/mutated catalogs never produce an aggregate decision. Outputs use new paths;
failed partial runs are retained as failed, not silently resumed with mixed source revisions.

The new teacher collector attaches hooks only to the selected 21 projections, visits the
64 windows once with batch1/context512, and keeps exactly 256 evenly spaced rows per matrix.
Prove input shape/order, count32768, hook removal on success/failure and unchanged model
parameters with a tiny CUDA test before the real collection. Reuse the existing deterministic
CUDA runtime setup; CPU/MPS fallback is forbidden. No GPU speed benchmark is involved.

Scoring produces **168 candidate rows** and **63 W4-reference rows** on the same 256 teacher
inputs per projection. Use NumPy FP64 local metrics on Linux; label that backend separately
from CUDA teacher collection. Record weight/signed errors, full/diagonal output errors,
per-group code-pair/unique-sum counts, scale ratios and endpoint use. Define zero denominator
cases as unavailable, never infinity/NaN silently converted to zero. These are local metrics,
not full-model logits, PPL or latency/memory results.

Independent summary checks every matrix/condition/prefix identity, hashes and metric
arithmetic. Recompute ratios/geometric means from raw energies; require G1<=.90, G2<=.95
and every per-matrix ratio<=1.05 for each candidate versus A05. Undefined denominators or
missing/duplicate rows block the aggregate gate. Report every candidate and both prefixes;
W4 baselines are references, not equal-bit p1 competitors. A valid zero candidate error
with positive denominators gives ratio zero and geometric mean zero, not a log failure.

### Commands and source hygiene

Existing validation commands (run from repository root; capture stdout/stderr to new logs):

```sh
# Mac: existing NumPy gates; no NVIDIA performance inference
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
# Linux: isolated clean source checkout, before any CUDA collection
make test smoke golden-check PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python -m pip check
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

CLI contract: all commands below are implemented and validated. Evaluator and summary also
require externally pinned `--probe-sha256`; summary requires `--results-sha256`. These bind
completed stages rather than trusting mutable paths. Recorded successful hashes/commands
are in the report; do not rerun into existing output directories.

```sh
# Reproduction only, in the corresponding clean Linux source checkout.
# mktemp creates a NEW output root; resolve/record it before running later commands.
C2_RUN=$(mktemp -d /home/ilkergalipatak/harpq-representation.XXXXXX)
C2_PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
C2_B1=/home/ilkergalipatak/harpq-w4-baseline.jd5fYi
C2_B1_HASH=ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034
PYTHONPATH=src "$C2_PYTHON" scripts/prepare_representation.py \
  --artifacts "$C2_B1/artifact-set.json" --artifact-sha256 "$C2_B1_HASH" --output "$C2_RUN/prepared"
# Use the preparation catalog hash printed above; fail if it is absent or not 64 hex digits.
read -r C2_PREPARED_HASH
PYTHONPATH=src "$C2_PYTHON" scripts/check_representation_cuda.py
PYTHONPATH=src "$C2_PYTHON" scripts/collect_representation_probe.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" --output "$C2_RUN/probe"
# Use the collection hash printed above.
read -r C2_PROBE_HASH
PYTHONPATH=src "$C2_PYTHON" scripts/evaluate_representation.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" \
  --probe "$C2_RUN/probe/collection.json" --probe-sha256 "$C2_PROBE_HASH" --output "$C2_RUN/results"
# Use the results hash printed above.
read -r C2_RESULTS_HASH
PYTHONPATH=src "$C2_PYTHON" scripts/summarize_representation.py \
  --prepared "$C2_RUN/prepared/catalog.json" --prepared-sha256 "$C2_PREPARED_HASH" \
  --probe "$C2_RUN/probe/collection.json" --probe-sha256 "$C2_PROBE_HASH" \
  --results "$C2_RUN/results" --results-sha256 "$C2_RESULTS_HASH" \
  --verify-payloads --output "$C2_RUN/summary-linux.json"
```

`prepare_representation.py` resolves `old/assets/model` and
`c1/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet` using the verified B1
catalog's `old`/`c1` roots, then verifies file hashes against the original records. Missing
local data is a failure, not permission to download. Each downstream result binds the collection JSON
hash and all sample payload hashes. Mirror only small evidence to Mac, with an explicitly
metadata-only independent summary when large arrays are absent; Linux rehashes the payloads.
Before measured work, commit scoped code and transfer a verified source bundle to a fresh
Linux checkout; the user's dirty AGENTS.md must never be included or temporarily reverted.
No push/merge, no modification of earlier measured checkouts, no reuse of output directories.

### Risks and controls

- Solver parameterization could change A05: exact synthetic and all21 real-matrix parity
  gates stop preparation before probe; do not fix it by weakening equality tolerances.
- Local gains may not transfer to model quality: fixed local engineering thresholds only;
  no useful-base/PPL/novelty claim, no automatic deployment even for a passing S grid.
- No zero level in S: test zero scales, sign-only groups, padding and rank deficiency;
  do not import the old residual monotonicity guarantee.
- Probe leakage/incomplete evidence: freeze all candidates before collection and require
  complete231-row evidence, nonoverlap and exact counts; retain every negative result.
- Scope drift away from streaming: stop at C2.8; report the concrete native integration
  boundary still missing. A new representation/format or full-model experiment requires
  its own decision, not a covert addition to this diagnostic.

## Completed: B1 approved calibrated W4 comparison

Outcome: all20 conditions and independent Linux/Mac checks complete; the predeclared quality
gate fails (12/24 checks pass). P2 remains9.52–11.87% worse than paired GPTQ4 across both
splits/all seeds, while p4 stays within1.17% of FP16. Evidence: `docs/W4_BASELINE_PILOT.md`.
The sequence below records the completed implementation, not an active GPU job. No automatic
quantizer redesign, default promotion,7B/MoE download or native-model integration follows.
Propose the representation-quality follow-on separately with a new held-out protocol.

User approved `docs/SPEC_W4_BASELINE_PILOT.md` and explicitly requested starting RTX4090 work.
Execute this narrow sequence under that authority; no additional scope/plan approval pause.
The MoE question is read-only feasibility analysis, not an additional implementation or download.

Dependency order: isolated preflight/upstream pin → deterministic protocol/token collection →
reference GPTQ adapter proof → frozen HARP-Q/GPTQ/grid artifacts → all20 held-out evaluations →
independent gate/limitations/report/handoff. Shared data/GPU work is sequential; no agents needed.
One calibration workload at a time; code/docs may be prepared while an approved run progresses.

The highest risk is the old GPTQ Llama wrapper versus Transformers4.51.3. Keep upstream math
unchanged, use observed layer kwargs for attention/RoPE, and prove unquantized forward parity
and direct-core agreement before full-model fitting. Keep exceptions narrow and cleanup exact.
No held-out scoring before all candidate artifacts are complete; no silent numerical retries.
The new pure protocol module is NumPy-only; optional torch integration belongs in scripts.
Existing model helpers and C1 fitter are reused unchanged, not copied into another framework.

Checkpoints: (A) protocol CPU tests + tiny CUDA adapter gates; (B) complete artifact/hash/size
inventory for three seeds; (C) all20 results + independent pairing/NLL/budget checks. Invalid
baseline integration blocks comparative claims, while an unfavorable valid result is retained.

## Completed: C1 low-bit diagnosis and calibration

User approved continuing with cause analysis, calibration improvement and RTX 4090 retest.
Contract: `docs/SPEC_CALIBRATION_PILOT.md`. Sequential slices: isolated preflight and training
statistics → tested joint-fit reference → layer diagnostics and candidate packs → held-out GPU
comparisons → review/evidence/handoff. Preserve all completed plans and historical outputs.
No default, native API, scheduler, format, dependency or congress-document changes.
The user's implementation request supplies approval to execute this bounded follow-on; report
failed gates, do not add repeated approval pauses for the same work. No agents are needed.

Outcome: C1 passes its frozen improvement/high-prefix/equal-packet gates. Retain opt-in because
RTN4 still has better quality and p1 is not useful. See `docs/CALIBRATION_PILOT.md` for all eight
conditions, the unweighted ablation, limitations and evidence. No new calibration sweep/default
promotion is implied. Next protocol needs broader separate evaluation and strong calibrated W4
before native full-model/constrained-memory evidence. The C1 evaluation subsets are now seen.

## Completed: real-model P0 quality-control pilot

Six conditions completed; see `docs/REAL_MODEL_PILOT.md`. P2 PPL is +69.85% versus FP16,
exceeding the predeclared +20% triage gate; P4 is +1.73% and passes +5%. Preserve these results.
The next gate is representation diagnosis/calibration, then 7B and native constrained-memory
integration. The sequence below documents this completed P0 slice, not full-project completion.

Approved by the user's request to update the plan and start the RTX 4090 pilot.
Sequential scope: P0 contract → P1 isolated environment/assets → P2 tested metric/storage
helpers → P3 dense reconstruction runner → P4 actual GPU measurements → P5 evidence/handoff.
Detailed protocol: `docs/SPEC_REAL_MODEL_PILOT.md`; task state: `tasks/todo.md`.
This starts with TinyLlama-1.1B as an integration/quality pilot, then 7B and native compressed
execution require their own validated implementation slices. No new CUDA/kernel/cache policy,
format change, MoE, driver changes, paid compute, push or merge in this slice. Existing source
and historical measurements are retained. User AGENTS.md changes and the concept-only congress
document are excluded. The prior experiment's no-model-download limit applied to that completed
experiment; the new request authorizes bounded public model/data downloads in an isolated folder.

Use the existing NumPy quantizer unchanged, serialize one matrix at a time with v2, verify and
reassemble each prefix, then copy its decoded FP16 weights into the same pretrained architecture.
Do not build a speculative generic model-serving framework. Fresh processes isolate each
condition's GPU allocator. Tests cover next-token alignment, token-weighted NLL, finite failures,
prefix byte accounting including padding/metadata, serialization roundtrip and an RTN control.
Run all CPU tests on both machines before real GPU evidence; no native runtime is modified.
New dependencies live outside the original venv and are fully pinned before measurements.

Primary risk: quality may fail before systems work matters. Report that failure rather than
changing the corpus, dropping a prefix or adding calibration mid-pilot. Timings on reconstructed
weights are diagnostic controls only; compressed/offloaded Pareto claims remain blocked.

### Next implementation gates after the pilot

- The current `CachedChunkSession::Run` accepts host `std::vector<float>` activations; do not
  wrap it layer-by-layer and call the resulting CPU/GPU round-trips an optimized model runtime.
  Specify a device-tensor boundary with ownership, CUDA stream/event and rollback semantics
  before a PyTorch C++/CUDA adapter. Preserve the current host API as a correctness oracle.
- Decode GEMV and prefill GEMM need separate contracts and comparisons. First demonstrate
  full-model logits/prefix parity; only then measure compressed execution and packet traffic.
- Account for KV, device workspaces, base/residual cache and allocator/context headroom when
  enforcing two VRAM budgets. Constrain/report ordinary and pinned RAM separately. A smaller
  theoretical weight file or allocator reservation alone is not a constrained-memory experiment.
- Freeze 7B assets, calibration/evaluation splits, strong baseline implementation/revision and
  matched-byte comparisons before redesign. Second hardware should vary a meaningful bottleneck
  (VRAM, PCIe or storage), not simply repeat on another identical unconstrained GPU.

## Completed: bounded borrowed-payload validation experiment

Scope `docs/SPEC_BORROWED_VALIDATION.md` is approved by "Onaylıyorum devam et".
This implementation sequence and the V0–V8 task list were approved by "Uygula" and executed.
The primary endpoint improved, but both full blocks failed the no-regression gate; the candidate
was rejected/reverted in `1f4c725`. Final delivery passes 158 Python tests on each host and 22/22
CUDA CTests, plus owning smoke. Evidence/recovery is in HOST_BASELINE/HANDOFF; task state is in
`tasks/todo.md`. The sequence below describes the historical experiment, not pending runtime work.

### Dependency order

`V0 isolated baseline → V1 private validator/proof → checkpoint A → V2a build gate → V2b cached integration
→ V3 runtime provenance/fault proof → checkpoint B → V4 strict oracle adaptation
→ V5 paired runner/smoke → checkpoint C → V6 restored full functional gates
→ V7 paired measurements/retain-or-reject → checkpoint D → V8 evidence/handoff`.

Work is sequential: the parser, cached callers and evidence schema share contracts. No agents,
concurrent edits or unrelated optimization. Task state lives only in `tasks/todo.md`. After plan
approval, each behavior change starts with failing deterministic tests, passes its focused gate,
then receives a scoped local commit. Checkpoints require recorded evidence before advancing;
they do not authorize scope expansion. Report progress and stop for failed/unavailable gates or
new authority, rather than repeatedly asking approval for the same bounded work.

### Implementation choices

- Keep the public owning `DecodeStagePayload` body/signature unchanged as the control. Add a
  private metadata-only validator in `stage_codec.cpp` with a declaration under `native/src/`.
  Reuse existing scalar endian/overflow/half conversion helpers where appropriate, but test
  independently expected outcomes as well as differential equivalence. No SIMD/bit shortcuts.
- The returned value contains validated counts/offsets, never a borrowed pointer. Check every
  scale, preserve error order/messages and negative zero, and reject null nonempty input before
  dereference. The success path uses no dynamic allocation; failure exception allocation is allowed.
- Add private `HARPQ_ENABLE_BORROWED_VALIDATION=OFF`. ON switches only cached RAM-hit/SSD-miss
  validation; serial v2, v1 and GPU hits are unchanged. Keep CRC before RAM codec validation,
  code geometry before publication/admission, optional stage rollback and fatal poisoning.
  Copy to pinned/RAM storage directly from the existing live owner; do not move owners or joins.
- Report the variant through a private out-of-line accessor compiled with the cached runtime,
  not merely a benchmark compile macro. Both the CPU stub and CUDA build must link consistently.
  Benchmark artifacts distinguish the compiled cached variant from the serial path, which always
  uses the allocating decoder. Public headers/ABI and existing data formats do not change.
- Keep scratch accounting exact: successful borrowed cached validation has no dynamic validation
  scratch; allocating cached/serial paths retain their positive bounded high-water expectation.
  GPU hits retain session high-water history. Required staging reservations/copy counters remain.
  Use an explicit expected variant in validation; never replace the old positive bound with a
  blanket nonnegative check. Legacy K9/diagnostic defaults remain allocating and reject a mismatch.
- Build a separate paired runner using K9 fixtures, independent output/policy oracle and diagnostic
  evidence conventions. Do not relabel diagnostic OFF/ON results as validation evidence. Require
  exact trial pairing, variant provenance, build flags and hashes before calculating any ratio.

### Verification and commands

Full Mac/Linux CPU and explicit CUDA/io_uring-ON configure/build/CTest commands are in the spec.
Use the existing locked interpreters, GCC/G++ 12 and architecture 89. Mac CMake is currently absent:
if still unavailable, report that and use direct Clang ASan/UBSan for the portable validator,
not a fictional Mac CTest pass. Record current host/profile before CUDA implementation; preserve
the primary Linux checkout and previous measured directories in a fresh isolated checkout.

The following commands reproduce the experiment at **historical source `9d384fd`**. Current HEAD
retains the research runner but rejects the removed candidate's ON configuration:

```sh
ctest --test-dir build/validation-cpu -R '^native.borrowed_validation$' --output-on-failure
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  -m unittest discover -s tests -p 'test_validation_benchmark.py' -v
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  scripts/benchmark_validation.py --control-build build/validation-control \
  --candidate-build build/validation-candidate --scratch "$PWD/build/cache-scratch" \
  --output build/cache-evidence/validation-smoke --smoke
```

The full run uses the same command without `--smoke`, with a fresh output directory
`build/cache-evidence/validation-sweep`. Smoke covers three shapes, prefixes 1 and 4, seven modes,
all three traces, one fresh-process trial and one warm-up/one measured call per condition/variant:
126 trials / 252 calls per variant. Full coverage is all four prefixes, five paired trials and
two warm-ups/three measured calls: 1260 trials / 6300 calls per variant. Reject existing output
directories rather than overwriting evidence. Keep all generated fixtures/logs/results ignored.

Checkpoint A: decoder equivalence, exhaustive FP16 outcomes, allocation proof and host bounds
tests pass before cached integration. B: both variants preserve owners, rollback/poisoning, source
and memory counters on RTX 4090. C: variant-aware runner rejects bad/missing/mispaired data and
smoke passes. D: restored full tests and paired evidence pass, with an explicit retain/reject result.

### Measurement decision and risks

Diagnostics OFF for timing. Alternate variant order per trial; rotate modes; check every output,
including warm-up calls. Initialization/SHA, Clear, destruction and subprocess time remain separate.
The primary endpoint and thresholds are fixed in the approved spec: wide `257x32769`, prefix 4,
repeat A, RAM32; paired median control/candidate >=1.05 and faster in all five trial medians;
no other condition's paired median candidate/control >1.05. No selective exclusions/reruns.
One identical full confirmation block is allowed for ambiguous timing; retain both blocks and
require the same gates. Failure/unproven benefit means reject/revert this candidate, recording why.
Even a retained candidate remains opt-in; default activation requires separate approval.

| Risk | Required mitigation |
| --- | --- |
| Two decoders share the same bug | Independent half-bit classification, malformed expected errors, Python goldens |
| A late bad scale/length bypasses validation | Exhaustive/truncation cases, odd alignment, missing-check mutants |
| Original byte owner expires before copying | Scoped call-site diff plus existing held-lease/consumer/failure tests |
| Zero scratch weakens legacy evidence checks | Explicit variant plus serial exception; wrong-variant/zero-peak tests |
| Runtime and benchmark disagree about build mode | Out-of-line runtime provenance, CMake gate and binary/source hashes |
| Restored source leaves mutant executable | Extraction-time mtimes/forced rebuild and affected-object build log |
| Allocation removal is not the actual bottleneck | Fixed total-Run endpoint; reject neutral/worse result without retuning |

No new dependencies, public API, kernel, format, scheduler, cache budget, overlap, model download,
driver/tool repair, push or main merge. Preserve the unrelated AGENTS.md edit and concept-only
congress document. No outstanding design choice beyond approval of this implementation sequence.

## Completed: bounded cache latency diagnostics

`docs/SPEC_CACHE_DIAGNOSTICS.md` is approved for implementation by "uygula". Execute sequentially:
D0 baseline/profile → D1 bounded fake-clock collector → D2 private serial/cache instrumentation
→ D3 checked OFF/ON runner → D4 paired Linux measurements → D5 evidence/recovery.
Each code increment starts with failing tests, passes focused checks, then is committed. Internal
checkpoints D1/D3 require verified gates before advancing; the user has requested implementation
of this diagnostic scope, not repeated approval of the same work. No agents or concurrent edits.

Use a private compile-time-OFF header, fixed counters and RAII scopes. Preserve object lifetimes;
change phase labels rather than moving payload ownership into new scopes. A per-call root outlives
all existing local owners and closes on exceptions. The benchmark attaches a bounded collector;
normal runtime builds compile out hooks. Reuse K9 fixtures/oracle and public Run calls. JSON is
formatted after timing. Raw data remains ignored. Default budget, kernels and synchronization stay.

Risks: nested double accounting (fake clock); exception leaks (RAII/unwind tests); missing hits
(exact source counts); overhead (paired OFF/ON, warn above 5%); attribution ambiguity (honest
combined host intervals, especially compute+H2D wait); changed lifetime (scoped diff and GPU gates).
No CPU/MPS performance extrapolation, tool repair, model download, push or main merge.
Task state is in `tasks/todo.md`; previous plans below are preserved.

D0–D5 complete: `ffdeb2f` collector, `259f9fe` runtime proof, `1f9ccf1` matched runner. 152 Python
tests on both hosts; explicit CUDA-ON with diagnostics OFF/ON each passes 22/22 CTests; CPU-OFF 10 passes/
12 explained skips. Full paired sweep 1260 trials / 6300 calls, final smoke 84 / 168; all validated.
Here "diagnostic OFF" still has CUDA explicitly ON. Four mutants are rejected/restored, including
a stale-mutant-object detection after an mtime-preserving source transfer. Findings/limits and
complete recovery are in HOST_BASELINE/HANDOFF. Any optimization is a separate scope.

## Completed: bounded persistent weight cache

Specification: `docs/SPEC_WEIGHT_CACHE.md`, scope approved by the user ("tamam uygula"); D-033.
Status: **implementation sequence and task list approved by the user ("devam et")**.
K0–K2 are implemented and cross-host verified (`14c059a`); checkpoint A is approved ("devam et").
K3 is verified on RTX 4090 (`d60cd25`); K4 ownership/lifecycle is verified (`ebb8a5a`).
Checkpoint B is approved ("devam et"). K5 zero-retention execution is verified (`91298c5`);
K6 GPU retention is verified (`b5b3aee`, implementation `2b79022`). Checkpoint C is approved by
the explicit K7 request. K7 ordinary-RAM retention is implemented (`dad32e1`, proof `651f05f`);
cross-host results are in HANDOFF. K8 proof and the v2 stage-initialization ordering repair are
verified (`0e03e8b`): 20 CUDA CTests, 282 cache cases / 2454 calls, 140 Python tests, host sanitizers.
Checkpoint D is approved by the explicit RTX 4090 K9 comparison request. K9 is complete
(`25d5f11`): 1260 full trials / 6300 calls and 42 smoke trials pass; 147 Python tests and 20 CUDA
CTests pass. K10 records results and verified cross-host recovery. The subsequent "devam et"
accepts checkpoint E delivery. The subsequently approved diagnostic scope is completed above;
no optimization/model scope is implied by that delivery.
Earlier completed work remains below; all task state lives in
`tasks/todo.md`, not a second checklist here.

### Dependency order

`K0 isolated Linux/profile gate → K1 Python policy oracle → K2 native policy/replay → checkpoint A
→ K3 verified-RAM transfer bridge → K4 session ownership → checkpoint B
→ K5 zero-retention streaming → K6 GPU retention → checkpoint C
→ K7 ordinary-RAM retention → K8 adversarial/lifetime proof → checkpoint D
→ K9 matched measurements → K10 evidence/handoff → checkpoint E`.

K1 may be developed on Mac while Linux access is unavailable, but K0 must pass before K2's
cross-host verification and before any K3 CUDA work. Work is sequential; no sub-agents or concurrent
edits are required. Each task adds a tested path, not a generic cache framework. At checkpoints,
record test results and present the completed group for review before expanding scope.

### Architecture and implementation decisions

- Python models deterministic retention decisions and expected counters independently. C++ owns
  runtime cache state, payloads, I/O and orchestration; CUDA kernels remain unchanged. Do not invoke
  Python in the runtime hot path or bind this work to the existing scheduler simulator.
- A portable C++ policy operates on packet keys, validated byte sizes and residency/lease state.
  It proposes admission/victim sets before mutation; payload owners establish completion and then
  apply the decision. No CUDA handles or filesystem dependencies enter the policy oracle.
- Use fixed slot tables bounded by `G/C` and `R/C`. Store descriptor references/indices scoped to
  the owned reader, not an ever-growing duplicate map of every request. Deterministic linear victim
  selection is acceptable for this baseline; report its cost before considering an index structure.
- Keep the existing direct/allocating transfer APIs unchanged. Add a narrow pooled path from
  verified `CudaReadySlotLease` with RAM provenance, zero disk bytes and retry-safe errors. Verify
  H2D recycling separately from consumer completion before composing the cache.
- The session owns one registered slot and a separate one-slot streaming pool. A nonzero GPU
  retention budget creates its own pool; zero creates no retention pool. Resident entries retain
  completed transfer owners, not raw pointers. Release a victim's consumer before slot reuse.
- Ordinary-RAM slots keep logical serialized bytes in full-capacity storage. Copy through the
  registered slot on a RAM hit, revalidate CRC/codec, and use the same pooled transfer boundary.
  No D2H demotion or implicit inclusive-cache requirement is added.
- Keep `RunChunkedContainerGemv` as a control. Add an opt-in session implementation that preserves
  the stage transaction and existing kernel invocation. Share already-private helpers; do not
  introduce a broad serial-runtime refactor alongside cache behavior.
- Implement allocation/preflight guards and file identity checking from the first session path.
  Later tasks expand fault coverage, not basic safety. A thrown CUDA/arithmetic/integrity failure
  poisons the session as specified; invalid arguments before work leave it usable.
- Per-call counters are deltas of cumulative counters; memory is a snapshot/high-water value,
  not a counter to subtract. GPU-hit transfer observations are never counted twice. Checkpoint
  gates distinguish reserved payload, validation scratch, vectors and excluded process overhead.

### Verification and delivery

Use the commands in `SPEC_WEIGHT_CACHE.md` and focused commands in `tasks/todo.md`. K0–K8 policy/
session gates and K9 measurement targets exist. Every behavior change starts with a failing
deterministic test, then a minimal implementation, relevant regressions and a scoped local commit.
No publishing, merge, driver repair or primary-checkout reset is authorized.

K0 creates an isolated Linux checkout from a verified bundle containing the approved scope/plan
and current source. The old `validated-chunk-capacity.bundle` ends at `409ad2a`; it does not include
the cache specification. Verify the new transfer's commit and source hashes instead of silently
using that baseline bundle or uncommitted overlays. Preserve all historical benchmark workspaces.
Update HANDOFF before moving work and after each checkpoint.

Mac runs Python and CPU-native policy checks. Linux reruns CPU tests, then explicit CUDA/io_uring
ON with G++ 12 and architecture 89. CUDA/O_DIRECT tests unavailable on Mac report a reason; the
NVIDIA evidence gate allows no silent skips. If local CMake is absent, report that limit and use
the established direct Clang sanitizer check for new portable code; do not pretend it is CTest.

Performance compares old per-call serial, persistent zero-retention and cached modes with identical
weights/input traces. Fix 256 KiB packets, use the approved <=64 MiB per-tier experiment ceiling,
and separate session creation/SHA time from calls. Tests verify zero SSD/H2D for fitting warm GPU
cache and zero SSD for fitting RAM-only cache before any latency comparison. No success percentage
is assumed. Report thrashing/regressions and preserve open W4/fio/H2D/model-quality gates.

### Risks and mitigation

| Risk | Required proof |
| --- | --- |
| Retained GPU transfer keeps the sole host slot busy | One host slot loads multiple resident GPU entries; explicit H2D recycle |
| Eviction races an outstanding consumer | Held-lease refusal, owned-stream completion and premature-release mutant |
| Failed admission breaks prefix closure | Plan-before-mutate, protected ancestors, suffix eviction and exact replay |
| Warm cache hides changed/corrupt files | Identity checks on every source, post-call checks and poisoned-session tests |
| Optional failure leaks candidate output | Fail after earlier hits, compare whole-stage prefix with serial/NumPy |
| Budget appears correct while allocation grows | Reserved-slot counters plus failure/unwind bounds, not logical byte counts |
| Cache speed confused with persistent allocation savings | Separate zero-retention session control and initialization timings |
| Policy scan/slot waste overwhelms useful reuse | Report actual occupancy, miss traffic and per-call latency; no hidden tuning |

No new product choice is needed within the approved scope. A format/dependency/policy change,
real-model download, larger benchmark or automatic budget sizing still requires separate approval.
Plan/task approval is recorded. K0–K2: 139 Python tests on Mac/Linux, 18 CUDA-ON CTests,
29 policy traces / 3563 events, Mac ASan/UBSan and Linux policy UBSan pass. CPU-OFF has eight
passes/ten explained skips. Dependency and slot-accounting mutants fail; 112 source checksums
match. The policy models payload reservations but does not allocate/cache real weights yet.
After checkpoint A approval, K3 adds the verified-RAM pooled transfer bridge: all 18 CUDA CTests
and focused host UBSan pass; SSD-accounting, capacity and early-release mutants fail as expected.
K4 owns the reader and exact fixed storage; at that milestone Run threw explicitly. All 19 CUDA
CTests pass, plus focused host UBSan, actual CUDA allocation/registration accounting and three K4
mutants. CPU-OFF: eight pass/eleven explained skips, including the verified rejecting session stub.
Following checkpoint B approval, K5 real-file Run passes 41 cases / 213 calls, all 20 CUDA CTests,
focused host UBSan and five mutation checks. CPU-OFF: eight pass/twelve explained skips. All 118
source hashes match; at K5 nonzero retention Run still rejected. K6 now passes 84 session cases /
739 calls, exact native/Python residency and traffic accounting, actual CUDA H2D counts, protected
lease/queued-consumer tests and five rejected mutants. Full CUDA remains 20/20, no skips; focused
host UBSan and CPU gates pass. RAM Run remains gated. Full evidence/recovery paths are in HANDOFF.

## Completed: bounded v2 chunk execution

Specification: `docs/SPEC_CHUNKED_CONTAINER.md`, approved by the user; decision D-032.
Status: plan/task list approved by the user ("Onaylıyorum, bu sırayla uygulamaya başla.").
C1–C9 are implemented and cross-host verified. Source `f369244` adds matched-capacity measurement:
195 full trials and 15 smoke trials pass; 122 Python tests and all 17 CUDA-ON CTests pass.
Default packet capacity and runtime are unchanged. Results and remaining limits are in HANDOFF
and HOST_BASELINE; a further runtime/cache change needs its own scoped specification.
The completed work below is retained as history. Tasks are tracked only in `tasks/todo.md`.

### Execution order and checkpoints

`C1 lossless chunks → C2 transactional CPU oracle → C3 real v2 files → checkpoint A →
C4 shared native byte safety → C5 native v2 reader → checkpoint B → C6 serial GPU execution →
C7 failure/memory proof → checkpoint C → C8 matched measurements → C9 handoff`.

Each task is a small independently verified change. C1/C2 exercise the highest semantic risks
before I/O integration: row-major code extraction versus tile-major scales, column partitioning,
and discarding work after an optional failure. C3 makes that same path file-backed. C4 is a
separate no-behavior-change refactor so v1 regressions cannot hide inside new-format support.
C5 adds real native decoding before C6 adds GPU execution. Keep all new entry points opt-in.

At each checkpoint run the accumulated gates, record results and present the checkpoint for
review before expanding into the next group. Do not repeatedly run unchanged-code tests merely
for reassurance. Save each verified increment as a scoped local commit; no push/merge is implied.
Work is sequential: shared codecs, readers and ownership contracts are not delegated concurrently.

### Implementation boundaries

- Python is the offline packer and independent oracle, not the GPU runtime. C++ owns parsing,
  direct reads and orchestration; the existing CUDA GEMV consumes local chunk geometry.
- Reuse the 20-byte stage payload; do not change v1 packet IDs, default writer, prefix rules or
  numerical tolerance. Add a separately documented v2 catalog/index interpretation.
- C2 defines committed versus candidate output and accounting independently of CUDA. C6 must
  preserve that contract using two output vectors and bounded row scratch, without aliasing
  kernel bias/output or treating the existing per-stage SerialGemv as a per-chunk prefix counter.
- Keep native JSON/file/hash primitives private. Refactor only the helpers needed by both readers;
  public v1 interfaces remain untouched. Do not create a generic storage framework.
- Reuse explicit buffer caps and retained-inode/checksum checks. Distinguish missing optional
  coverage, runtime payload failure, corrupt present packs and unsupported direct I/O.
- No new dependencies, CI migration, real-model download, cache, overlap or active-KV paging.

### Verification environment

Use the full commands in `docs/SPEC_CHUNKED_CONTAINER.md`; focused commands are attached to tasks.
For Python commands select `HARPQ_PYTHON` as shown in `tasks/todo.md`. C1–C8 targets exist and pass;
C8 results describe synthetic serial execution, not full-model or production acceptance evidence.

The C4 profile/CPU gate and C4–C7 native tests ran in the isolated
`/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/repo`; recovery paths are recorded in HANDOFF.
Use CUDA OFF for CPU gates and CUDA/io_uring ON, g++-12, sm_89, Release for NVIDIA evidence. Keep
the primary Linux checkout and unrelated AGENTS.md edit untouched. Mac native checks use direct
Clang ASan/UBSan if CMake remains unavailable. Host UBSan is not CUDA memcheck; its known launcher
failure stays explicitly open unless genuinely fixed in a separately authorized diagnostic.

### Risks and mitigations

| Risk | Verification/mitigation |
| --- | --- |
| Wrong scale/code subregion | Exact bitwise reassembly before any performance work |
| Reordered FP32 sums | All-prefix NumPy comparisons and cancellation-heavy fixtures; never loosen tolerance silently |
| Partial-stage leakage | Independent CPU transaction oracle, late-failure tests and commit-barrier mutant |
| Hidden whole-stage allocation | Per-owner allocation accounting with matrices larger than the cap |
| More records exhaust metadata limits | Checked catalog/count/extent arithmetic and explicit resource rejection |
| Shared-reader refactor weakens v1 | Separate commit; existing 47 v1 contract cases and sanitizers |
| Small chunks/tails inflate reads | Matched 64/256/1024 KiB runs including tails and failed work |
| Benchmark conflates startup and runtime | Separate hash bytes/time, execution counters, warm-up and repeated ranges |

No product choice beyond plan/task approval is outstanding. If measured numerical behavior needs
a different accumulation contract or a scope change, stop and report evidence rather than weakening
the agreed gate. Publishing and system changes still require separate authority.

## Completed: bounded device-pool implementation

Implement the user-approved `docs/SPEC_DEVICE_POOL.md`. Work is sequential: pool ownership and
bridge admission → lifetime/failure proof → matched transfer measurement. Preserve the allocating
API as control; pooled consumers use an owned stream. No model/cache/overlap claims.

1. Establish isolated Linux CPU/profile gate, then add capacity/admission tests and the smallest
   pool-to-bridge implementation. Validate before expanding.
2. Add controlled pending-consumer, move/facade lifetime and fault-injection tests; prove that
   deleting the consumer wait breaks verification. Complete CPU/CUDA/UBSan gates.
3. Add a pooled mode to the existing transfer runner with deterministic validation tests; compare
   identical workloads with integrity enabled. Record evidence and update handoff, then checkpoint.

Tasks and acceptance checks are tracked in `tasks/todo.md`. Test in
`/home/ilkergalipatak/harpq-pool.s0G7oL/repo`; leave primary Linux checkout unchanged.
Risks: premature reuse (owned stream + blocking release), error-path lifetime (RAII + death tests),
timing attribution (same sweep/settings, no compute overlap), unavailable sanitizer (explicit report).
The user requested implementation of the approved spec; no further product choice is outstanding.

## Next slice: streamed stage computation

Connect real direct reads and pooled H2D to the existing GEMV in a private integration harness.
Use one reusable destination and serial residual accumulation on its owned consumer stream;
two output buffers avoid undocumented input/output aliasing. Enforce contiguous committed stages.
Validate NumPy golden results, optional fallback, required failures, backpressure, and facade
lifetimes. No format/public API change, full-model claim, overlap or throughput claim.
Run in the isolated `/home/ilkergalipatak/harpq-stream.mSjdNy/repo` after hardware/CPU gates.

Completed as code checkpoint `5399b18`: both fixture geometries, every prefix, failure policies,
retry/lifetime checks, full gates and two controlled mutations verified. See HANDOFF for evidence
and the next native descriptor-reader boundary. The original Mac user edit in AGENTS.md is untouched.

## Native v1 container boundary

Implement the existing FORMAT v1 contract: bounded POSIX reader, mandatory SHA-256, exact index
metadata, progressive geometry/dependency validation and retained regular-file descriptors.
Keep the old serial integration baseline and connect real Python-written containers to it.
New parsing dependencies are vendored, pinned, private and header-only; no configure-time network.
Threat boundary: container-controlled JSON, paths and extents must not cause out-of-root reads,
unbounded metadata allocations, integer overflow or premature GPU access. Immutable files remain
a runtime precondition; SHA verifies integrity, not publisher authenticity.
Linux verification runs in `/home/ilkergalipatak/harpq-container.CnHfk1/repo` after CPU/profile gate.

Completed as `aede20c`: public C++ reader and synchronous container GEMV API, 47 CPU/GPU contract
cases, all 15 CUDA-ON tests, Mac ASan/UBSan and Linux host UBSan. Three weakened-reader mutants
were rejected. Preserve this serial baseline; next specify bounded chunking and compatibility
before introducing a live cache or real-model adapter. See HANDOFF for recovery and limitations.
