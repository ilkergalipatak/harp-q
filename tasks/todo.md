# HARP-Q tasks

Current execution queue and acceptance criteria: [single live checklist, S1–S8](../docs/PROJE_GUNLUGU.md).
Use the journal for new outcomes; do not treat the historical checkboxes below as new admissions.
- [x] S1: exact W8 stripe ranges, local fallback and independent expert output on GPU 0; see journal G06.
- [x] S2: equal useful/file/H2D suffix bytes on Granite layer 0; whole-expert control won both panels. S3 closed for this selector (G07).
- [x] S4 diagnostic: exact Mistral budget ceiling, layer-causal buyer, and frozen-count audit (G08–G10). Buyer failed the preregistered parity gate.
- [x] S4 next policy: preregister the single 84/133 family-protected rule, source exclusions and stop conditions (G11).
- [x] Build and replay the causal parity rule and the old calibration capsule. Recover same-source article exclusions and verify the old BF16 teacher on WSL GPU 0 (32/32, G12–G14).
- [x] Reprice mandatory and optional reads separately on all 28 real G27 passes (G28). Do not pass off the literal transport timing as an equal-marginal-byte result.
- [x] G29: mixed mandatory/optional transport passed two new paired decode comparisons at exactly 229,462,016 optional B/step. Total warm bytes are +5.32%, not equal. It does not admit fresh quality panels.
- [ ] Check for duplicates against the SHA-pinned historical validation copy. No new panel IDs before this last check. Then freeze 16 IDs and run the new local screen: both halves ≥5% lower error, neither parity worse, exact budgets. No tuning on G09.
- [ ] Only on a pass: verify the live dense graph's language loss against native Q4_K_M and benchmark on two budgets before admitting new cross-family publication panels.

## Cross-family evidence gates

- [x] Freeze two 64-window physical draws; verify against sealed IDs and
  compare the conditional feasibility bound against Q4 without redrawing.
- [x] Run the fixed 16-scope slice on WSL GPU 0 and independently replay
  full-vocabulary losses, page receipts, budget equality and total traffic.

- [x] Recheck dense Mistral's matched external baseline and the archive-only
  upper bound for choosing between the two existing per-window MLP policies.
- [x] Rehydrate Mistral on WSL: both SHA-256-pinned checkpoint shards; no other model download.
- [x] Compare one frozen group-covariance W4 rounding rule on real Q/K/V:
  both MSE screens pass, exact index-size condition fails; CPU replay and
  static RTN contrast completed. Do not promote; [evidence](../docs/DENSE_GRAM_SCREEN.md).
- [ ] Test a separate progressively decodable W4 representation anchored to
  the static reference before another expensive dense Mistral candidate.
- [ ] Separate full-model quality confirmation on unseen text: NLL vs production
  W4 and calibrated controls, no packed-dense parity substituted for original quality.
- [ ] Confirm on the real constrained runtime: two budgets, matched workload,
  cold/warm latency, p50/p95, useful and physical reads, H2D and observed peaks.
- [ ] After the Mistral decision: independently validate a classic dense model
  and a trained modern MoE, including full outputs, expert demand and a second
  hardware configuration. No positive claim from partial blocks only.

## Streamed Mistral-7B (RTX 4090)

- [x] [Two frozen 32-token requests](../docs/AUTH32.md) at 2 GiB host
  across three opening policies in both orders; audit all logits, compare
  conditional original choices and quantify remaining fixed-cache byte savings.
- [x] Run existing Q4_K_M and Q6_K on the same two prompt IDs at the same
  host/device limits; [all reached 32; both controls won](../docs/GGUF_RESPONSE32.md).
- [ ] Test history-based draft verification on the native packet path:
  reject stale KV tails, measure real traversals/bytes and compare all greedy
  decisions against serial on both prompts. No deployment or speed claim from replay alone.
- [x] Compare live W4/W6 vs fixed W4 under the same ceiling on fresh text,
  with opposite-order native timings and original, all-W6, Q4_K_M and Q6_K
  quality controls. [Quality gain vs W4; no Pareto win](../docs/READ_BUDGET_QUALITY.md).
- [x] Test early vs late K/V residual placement at **equal actual bytes**.
  [Calibration passed; independent confirmation missed the consistency gate](../docs/KV_SHIFT.md).
- [x] Count adjacent already-needed in-stage reads on the real Mistral trace
  and [replay identical extents on NVMe](../docs/EXTENT_REPLAY.md).
- [x] Integrate [bounded gapless reads](../docs/NATIVE_EXTENTS.md); check precharge,
  actual SQEs, per-packet validation, rollback, parity and end-to-end latency.
- [x] Profile the remaining Mistral decode time with READV enabled:
  [host clocks and separate CUDA trace](../docs/EXTENT_CLOCKS.md); the
  [fused finite-store candidate](../docs/CHECKED_PACKET_STORE.md) missed
  its prespecified 5% latency threshold and was not promoted.

- [x] Put the [per-forward aligned weight-read limit](../docs/ALIGNED_READ_LIMIT.md)
  in the generation path, pricing actual GPU/RAM residents before precision
  selection and charging before direct reads. Check two cold memory
  envelopes against Linux block bytes and independent mixed-history logits.

- [x] Pin revision, shard identity and disk budget, then gate shard 2 on real block-0 parity at all four prefixes.
- [x] Prepare 224 v2 projections and 67 shared weights; check 224 real tiles against NumPy.
- [x] Compare four independently generated W4 tokens and all 224,000 logits under zero and bounded retention with the one-matrix oracle.
- [x] Run separate fresh-process timings, reproduce both numerical and traffic audits from the tested clean source, and record latency, memory and hit counts.
- [x] Same-budget selective base retention vs demand, with zero-retention control:
  480 MiB less warm direct I/O, no change in logits. [Experiment](../docs/MISTRAL_BASE_RESIDENCY.md).
- [x] First held-out original/W4/W6 comparison: [negative W4 quality result](../docs/MISTRAL_HELDOUT_QUALITY.md).
- [x] Measure isolated and accumulated W4/W6 errors on training text, freeze two mixed
  budgets, and score 4,096 separate test targets. Only the 16-block profile passed its
  prespecified equal-byte comparison. [Study, including the 8-block failure](../docs/MISTRAL_MIXED_PREFIX.md).
- [x] Run live byte-budget generation using observed packet-cache occupancy, an explicit
  eligible-tier list and GPU KV; compare against a dense per-position precision replay.
- [x] Test end-to-end profile quality on separate calibration-side text before deployment.
  [Joint pair search and additive ranking selected the same eight blocks](../docs/MISTRAL_BLOCK_INTERACTIONS.md).
  Gate failed (7/16 vs ≥11/16 window wins); confirmation frozen but deliberately unscored.
- [x] On new training-only text, isolate attention vs MLP sensitivity and evaluate
  an inference-available prompt signal: [native mechanism passed; classifier rejected](../docs/MISTRAL_CAUSAL_SIGNAL.md).
- [x] Transplant actual early attention K/V histories and replay the same residuals
  eight positions later at identical measured bytes. [Controls and results](../docs/MISTRAL_KV_INTERVENTION.md).
- [x] Reuse bounded packets across prompt rows at identical precision and cache caps.
  [Two-model parity, measured traffic, replicated short-prompt TTFT](../docs/PACKET_PREFILL.md).
- [x] Stop a prompt tile before the live precision decision; both branches pass dense
  parity for 17 positions, including the prior scalar-native overlap.
- [x] Separate 16–128-token prompt scaling, process launch, and autoregressive decode;
  run a practical llama.cpp hybrid and resident control on the identical IDs and compare
  held-out representation quality. [Protocol and measurements](../docs/PROMPT_SCALING.md).
- [x] Compare at matched process-group RAM and CUDA-client allocation limits (not
  machine-wide physical memory): HARP-Q W6 vs conventional Q6_K and Q4_K_M,
  model files cold at launch, two enforced host budgets, four greedy outputs,
  actual per-token I/O and held-out quality. Q4 read no further blocks in three
  warm decode steps at 4 GiB. [Limits and negative comparison](../docs/CONSTRAINED_W6.md).
- [x] Test variable-length RAM slots for statically selected base packets under
  the same 4 GiB host / 2.5 GiB CUDA budget; retain complete dependency, rollback
  and checksum behavior, compare real token traffic and report actual H2D.
  [Two model checks and measured AB/BA pairs](../docs/COMPACT_RAM.md).
- [x] Attribute remaining warm W6 decode time to source setup, read wait,
  validation, H2D and compute; [exclusive host phases and independent device activities](../docs/MISTRAL_DECODE_PHASES.md).
- [x] Test single-source reuse within one matrix stage; keep per-read identity
  and CRC checks, bounded FDs and no speculative requests. Require ≥5% matched
  warm decode improvement in both fresh pairs at unchanged logits and traffic.
  [Both passed on RTX 4090](../docs/STAGE_SOURCE_REUSE.md).
- [x] Generate up to 32 autoregressive tokens from a frozen real prompt in
  both enforced memory envelopes. Verify GPU KV growth, step-level traffic,
  every output against dense W6, and compare sustained Q6_K at identical
  caps. [Four complete runs; conventional baseline faster](../docs/SUSTAINED_MISTRAL.md).
- [x] Replace repeated scale conversion with an opt-in exact lookup; test
  all FP16 patterns, two real W6 timing pairs, the 32-token trajectory, and
  TinyLlama zero-cache parity. [Passed both 5% gates](../docs/SCALE_TABLE.md).
- [x] Run two independent autoregressive requests through one HARP-Q packet
  traversal, validate isolated histories at every position and compare against
  round-robin HARP-Q and a real two-sequence conventional control. [Results](../docs/INDEPENDENT_REQUESTS.md).
- [x] Mixtral checkpoint preflight without weight payload: 995 meta names, exact 19-shard
  inventory and the bounded one-shard block-0 route. [Budget and limits](../docs/LARGE_MODEL_PILOT.md).
- [x] Before any new download, validate top-2 routed expert execution and
  unselected-expert read exclusion with existing full-size FFN packets on
  RTX 4090. [Controlled fixture; not a pretrained Mixtral result](../docs/MOE_ROUTING_PILOT.md).
- [x] Avoid the single global pack integrity scan for unselected experts at
  open, without weakening SHA/CRC coverage; [cold matched pairs and fault controls](../docs/LAZY_EXPERT_PACKS.md).
- [x] Bind checkpoint-named experts, router/norms from source and attention/KV
  in the first decoder layer. [Reduced-size four-prefix integration gate](../docs/MIXTRAL_CHECKPOINT_BLOCK.md).
- [ ] Run the separately scoped real first shard and compare learned routing,
  hidden and KV against packed-dense and original-checkpoint references.
  Audit reads for both selected and unselected experts: the [reduced
  fixture](../docs/MIXTRAL_EXPERT_TRAFFIC.md) is not trained-model evidence.

## Streamed TinyLlama (approved; acceptance in docs/SPEC_STREAMED_TINYLLAMA.md)

- [x] ST0: isolated Ubuntu hardware profile and CPU baseline.
- [x] ST1: verified global v2 and shared-only model assets (154 projections, 47 shared).
- [x] ST2: real CUDA tensor bridge and nondefault-stream smoke at all four prefixes.
- [x] ST3: 22-layer meta adapter and independent dense oracle.
- [x] ST4: two prompts, two prefixes, two budgets, and mixed-prefix parity (9/9).
- [x] ST5: nine separate unprofiled timings, one full-model independent copy trace plus
  positive control, Linux CUDA 25/25, Mac/Linux reference 241/241 and handoff.
  Evidence and scope limits: [streamed TinyLlama pilot](../docs/STREAMED_TINYLLAMA_PILOT.md).

## Device projection — DP0–DP8 / checkpoint D complete

Contract APPROVED: `docs/SPEC_DEVICE_PROJECTION.md`; implementation plan: `tasks/plan.md`.
Plan/tasks approved2026-11-04; continue sequentially from the first unchecked task. Each behavior change
gets a failing deterministic test first; each accepted increment gets focused tests, source
review and an atomic commit. Bookkeeping in this file/HANDOFF accompanies the code slices.
Checkpoint failures stop progression; new scope requires approval, passing checkpoints do not.

- [x] **DP0 — Isolated baseline.** Depends: plan/task approval. Scope: small, evidence only.
  - Evidence2026-11-04: clean d20bb7f on Linux; Mac/Linux233 tests, smoke/both goldens pass.
    Linux CUDA22/22 with zero skips; Mac CPU-native9 pass/13 explicit platform skips.
    Frozen52 host calls across four budgets pass independent NumPy/policy checks.
    User-approved CMake3.28.3 is isolated under Mac `build/tools`; system/venv unchanged.
  - Acceptance: fresh Linux root/clean source snapshot with recorded hashes; actual GPU,
    filesystem/toolchain and existing venv verified; CPU and old native CUDA gates pass with
    no required GPU/direct-I/O skip. Existing measured snapshots remain untouched.
  - Verify: full profile/CPU/CMake/CTest commands in the spec on the appropriate hosts;
    retain baseline old-probe fixtures/results for the DP1 differential comparison.
  - Files: `docs/HANDOFF.md`; logs/bundles/build outputs outside Git. No environment changes.

- [x] **DP1 — Shared weight execution without behavior change.** Depends: DP0. Scope: medium.
  - Evidence: Mac native9 pass/13 explicit platform skips; Linux CUDA22/22, zero skips.
    All52 frozen host responses/FP32 bits match; missing-stage-commit mutation is rejected,
    restored file hash matches, and both cached-chunk CTests pass again. No public device API yet.
  - Acceptance: one stage/cache/reader loop serves a private projection-I/O boundary; old
    host results, counters, stop reasons and failure/lifetime semantics remain identical;
    CPU-only consumers still compile without CUDA headers.
  - Verify: before/after baseline-probe differential plus `ctest --test-dir
    build/device-projection-cuda --output-on-failure -R 'native.cached_chunk'`; full Mac
    CPU native regression. No device API behavior is claimed at this extraction checkpoint.
  - Files: `native/src/cached_chunk_session.cpp`, `cached_chunk_session_internal.hpp`, new
    `cached_chunk_execution.cpp`, new `session_projection_io.hpp` (all under `native/src/`),
    `native/cuda/CMakeLists.txt`.

- [x] **DP2 — GPU-only finite validation.** Depends: DP1. Scope: medium.
  - Evidence: missing-implementation RED link failure, then406 CUDA finite cases and10 invalid
    views pass. Omitted-reset mutant fails and is restored/hash-checked. Final Linux CUDA23/23,
    zero skips; CPU-OFF10 pass/13 skips, Mac9 pass/14 skips. Mac/Linux233 tests/smoke/goldens pass.
    The helper is not yet connected to a public device projection or model adapter.
  - Acceptance: input/bias share one reset/reduction flag; chunk checks reuse it without
    stale status; finite/NaN/Inf, zeros, tails and successive calls match independent oracles.
    Only one uint32 status payload may leave GPU per check.
  - Verify: new `native.device_finite` CTest on RTX4090; explicit CPU unsupported registration.
  - Files: new `native/src/device_finite.hpp`, `device_finite.cu`, new
    `native/tests/device_finite_test.cu`, `native/cuda/CMakeLists.txt`, `native/CMakeLists.txt`.

- [x] **Checkpoint A (DP0–DP2):** baseline provenance retained, old host regression unchanged,
  finite helper proven on CUDA; review/report evidence before integrating device execution.

- [x] **DP3 — Borrowed device-view validation.** Depends: checkpoint A. Scope: medium.
  - RTX4090: boundary CTest passed, including an actual same-ordinal foreign context,
    mapped/pageable/managed storage, capture, overlap and unchanged sentinel.
  - Acceptance: approved result/view types and narrow preflight validate count/prefix,
    overflow/alignment/alias, device-memory ownership and capture restrictions with valid
    allocations. Rejection does not touch output/cache; no claim to detect dangling storage.
  - Verify: new `native.device_projection.boundary` on RTX4090 (host/managed/mapped memory,
    wrong sizes, alias and owner/access cases); CPU header portability check remains green.
    The declared execution entry point is not usable until DP4; do not provide a fake stub.
  - Files: new `native/include/harpq/device_projection.hpp`, new
    `native/src/device_projection_validation.hpp` / `.cpp`, new
    `native/tests/device_projection_boundary_test.cpp`, `native/cuda/CMakeLists.txt`.

- [x] **DP4 — Complete zero-cache device execution.** Depends: DP3. Scope: medium.
  - 2026-11-24: expected missing-symbol RED; RTX4090 48 zero-retention calls bitwise
    equal to the native host path and within 2e-4 of NumPy at all four prefixes.
    CUDA+io_uring ON 25/25 tests pass; no GPU/direct-I/O skip.
  - Acceptance: implement the approved synchronous operator via the shared executor; explicit
    producer/seed/consumer order, GPU finite checks, whole-stage commit and final D2D publish;
    all four prefixes, bias/no-bias, zeros/random/tails and changing matrices/inputs match
    NumPy at2e-4 and old host `Run` bit-for-bit, with ready output and unchanged input/bias.
  - Verify: new `native.device_projection` CTest using the new Python oracle driver;
    existing cached-chunk regression and full build remain green. Cache retention is zero
    for this first complete path; broader cache/failure acceptance follows in DP5.
  - Files: new `native/src/device_projection.cpp`, `native/include/harpq/cached_chunk_session.hpp`,
    `native/tests/device_projection_probe.cpp`, new `scripts/check_native_device_projection.py`,
    `native/cuda/CMakeLists.txt`.

- [x] **Checkpoint B (DP3–DP4):** small complete GPU-input/GPU-output path works; no activation
  array in the result, no new weight loader, no changed host API. Report proof and remaining gates.

- [x] **DP5 — Cache and failure equivalence.** Depends: checkpoint B. Scope: medium.
  - 2026-11-24 partial: four budgets, cold/warm/clear, host/device interleaving,
    pressure, NaN/Inf retry and partial-stage optional CRC rollback passed on RTX4090.
    DP5b: seven hard faults (base CRC/codec, final pack identity, RAM CRC, arithmetic,
    partial allocation and consumer status-copy errors) refused retry/clear and preserved
    prepublication output. CUDA/uring ON 25/25 pass on Ubuntu RTX4090.
  - Acceptance: all four G/R budgets exercise cold/warm/pressure/clear and host/device
    interleaving with real eviction/bypass; prefix/stop/cache/discard decisions equal the
    host path; invalid input keeps session usable while hard failures poison and optional
    residual corruption rolls back the entire stage without partial publication.
  - Verify: extend `native.device_projection` with NaN/Inf, nonfinite output, base/optional
    corruption, pack-identity change, internal-cache corruption and controlled allocation/copy
    injection; old cached-chunk CTests pass. No intentional illegal device accesses.
  - Files: `native/tests/device_projection_probe.cpp`, `scripts/check_native_device_projection.py`,
    `native/src/device_projection.cpp`, `cached_chunk_execution.cpp`,
    `cached_chunk_session_internal.hpp` (last two under `native/src/`, fixes/hooks only as needed).

- [x] **DP6 — Independent transfer and lifetime proof.** Depends: DP5. Scope: medium.
  - RTX4090: real linked memcpy/async and allocation/registration addresses audited across
    80 valid calls, plus faults and a 257→129→3 GPU chain. Delayed producer/seed/publish,
    no intermediate readback, fault cleanup and session destruction passed. Both disposable
    mutants failed for the intended reason and restored production source passed again.
  - Acceptance: two compatible projections share GPU output/input storage; operator-scoped
    copy ledger proves activation H2D=D2H=0 and status≤4*(1+computed_chunks); allocation ledger
    proves workspace/G/R/C bounds. Fixture input upload/final readback remain outside that scope.
  - Acceptance: delayed nonblocking producers/seeds/publication prove ordering/readiness;
    borrowed buffers remain unchanged, no pending consumer is freed/reused, clear/destruction
    and injected failures leave no leaks. Row-D2H and missing-wait mutants are both detected.
  - Verify: `native.device_projection` and old lifetime CTests; mutate only disposable source
    snapshots, restore/rebuild/retest. Missing required CUDA/direct I/O is FAIL, not fallback.
  - Files: new `native/tests/device_projection_ledger.hpp` / `.cpp`,
    `native/tests/device_projection_probe.cpp`, `scripts/check_native_device_projection.py`,
    `native/cuda/CMakeLists.txt`.

- [x] **Checkpoint C (DP5–DP6):** all synthetic cache/error gates and independent traffic,
  allocation/lifetime/mutation proofs pass before real frozen packets are used.

- [x] **DP7 — Frozen real-matrix checks.** Depends: checkpoint C. Scope: medium.
  - 16/16 pass on RTX4090, actual B1 files/first input rows rehashed and recomputed on audit.
  - Acceptance: pinned B1 catalog and payload identities verified; seed20261103 q_proj and
    down_proj first teacher row, four prefixes, zero/mixed cache give exactly16 complete
    native/NumPy parity checks, with traffic/memory evidence; no refit or model forward.
  - Acceptance: evidence validator rejects missing/duplicate cases, altered hashes, relaxed
    tolerances, wrong CUDA configuration and absent traffic proof; actual binary/source,
    fixture, driver/toolkit/filesystem and cache budgets accompany results.
  - Verify: new `test_device_projection_evidence.py` on Mac/Linux; planned real-check CLI
    in `tasks/plan.md` on RTX4090. Small metadata can be audited on Mac without claiming
    to verify payloads that remain Linux-only. Output directory must be newly created.
  - Files: new `scripts/check_device_projection_real.py`,
    `src/harpq/device_projection_evidence.py`, `tests/test_device_projection_evidence.py`.

- [x] **DP8 — Evidence closure and handoff.** Depends: DP7. Scope: medium, documentation.
  - Final source: both hosts 236 CPU tests/smoke/goldens; RTX4090 CUDA/uring ON 25/25.
    See docs/DEVICE_PROJECTION.md, including the separate Mac metadata and Linux payload audits.
  - Acceptance: actual results/limits, source and artifact hashes, exact reproduction commands
    and recovery paths recorded; small evidence copied/hash-checked; no weights or large
    output committed. Module 1 completion is not full-model/performance/quality success.
  - Verify: full Mac/Linux CPU tests/smoke/both goldens and appropriate native CTests on final
    source; required Linux skips fail the gate; review diff, evidence completeness and clean
    measured snapshots. Preserve unrelated user changes. No push/merge.
  - Files: new `docs/DEVICE_PROJECTION.md`, `docs/HANDOFF.md`,
    `docs/SPEC_DEVICE_PROJECTION.md`, `tasks/plan.md`, `tasks/todo.md`.

- [x] **Checkpoint D (DP7–DP8):** all seven spec acceptance gates mapped to passing evidence;
  hand off first-module result. `streamed-tinyllama` specification remains the next separate
  step; do not silently add its PyTorch adapter/full-model workload to these tasks.

## C2: representation diagnostic (complete; frozen quality gate FAIL)

Contract: `docs/SPEC_REPRESENTATION_DIAGNOSTIC.md`; implementation choices, CLI and limits:
`tasks/plan.md`. C2.0–C2.8 and checkpoints A/B/C are complete. No further sweep is authorized.
Actual results: `docs/REPRESENTATION_DIAGNOSTIC.md`; all candidates fail the fixed quality gate.
Each behavior change starts with failing deterministic tests. Use the full Mac/Linux
`make test smoke golden-check PYTHON=...` commands from the plan at checkpoints.

- [x] **C2.0 — Isolated preflight.** Depends: none. Scope: small, evidence + HANDOFF.
  - Acceptance: clean source snapshot, locked environment and healthy CUDA device identified;
    reused B1/P0/C1 assets and frozen catalog hash verify; old experiments remain read-only.
  - Verify: Linux CPU/smoke/golden gates, `pip check`, passive hardware/disk/process inventory.
    No repair, download or competing GPU workload is authorized by a failed check.
  - Files: `docs/HANDOFF.md`; ignored external preflight/source/hash logs.
  - Evidence: clean source b5954d7 in `/home/ilkergalipatak/harpq-representation.rJgnfF/preflight`;
    Linux201 tests/smoke/goldens, locked pip/CUDA checks and B1 payload verification pass.

- [x] **C2.1 — Numeric diagnostic pair.** Depends: C2.0. Scope: small, two files.
  - Evidence: eight numerical tests pass, including exact A05 parity across padding and
    multiple512-group chunks; Mac209 full tests/smoke/goldens pass (`build/c2-pair-full.log`).
    Deliberately weakened acceptance is rejected by tests (`build/c2-pair-mutation.log`).
  - Acceptance: A05 codes/scales/FP32 prefix values exactly match the existing fitter;
    both grids/lambdas follow exhaustive-pair and stored-scale acceptance oracles;
    sign-only/zero/rank-deficient/padded/overflow/tie cases are deterministic and safe.
  - Verify: `PYTHONPATH=src <locked-python> -m unittest discover -s tests -p 'test_representation_diagnostic.py' -v`.
    Include unequal moments, allzero moments and independent scale-objective checks.
  - Files: new `src/harpq/representation_diagnostic.py`, `tests/test_representation_diagnostic.py`.

- [x] **C2.2 — Diagnostic artifact boundary.** Depends: C2.1. Scope: small, two files.
  - Evidence: all four grids/conditions round-trip, explicit v2 rejection and identity/
    corruption/path/dtype mutations pass; Mac213 tests/smoke/goldens pass. Linux checkpoint A below also passed.
  - Acceptance: schema/grid/lambda/geometry/hash metadata and arrays round-trip exactly;
    invalid IDs/dtypes/scales/paths/corruption fail closed; diagnostic pairs cannot be
    passed as production matrices or opened by v2/native readers.
  - Verify: `PYTHONPATH=src <locked-python> -m unittest discover -s tests -p 'test_representation_artifacts.py' -v`.
    Exercise native-facing container rejection without a CUDA requirement on Mac.
  - Files: new `src/harpq/representation_artifacts.py`, `tests/test_representation_artifacts.py`.

### Checkpoint A — semantic safety

- [x] Focused and full CPU/smoke/golden gates pass; production sources/defaults/goldens
  unchanged. Review exact A05 parity and type isolation before real preparation.
  Evidence: Mac/Linux213 tests at8433f83, `build/c2-checkpoint-a-linux.log` and corresponding Mac log.

- [x] **C2.3 — Frozen protocol.** Depends: checkpoint A. Scope: small, two files.
  - Evidence: four deterministic protocol tests; Mac217 full tests/smoke/goldens pass.
    Real token file publication belongs to C2.4, not this pure selection implementation.
  - Acceptance: exact21 projections/four conditions/two prefixes; 64 sorted nonoverlapping
    train blocks exclude the three B1 sets and C1 blocks0–3; exact256 global rows and all
    protocol/source/token identities are mandatory, with insufficient data rejected.
  - Verify: `PYTHONPATH=src <locked-python> -m unittest discover -s tests -p 'test_representation_protocol.py' -v`.
    Mutation tests cover exclusions, seed, counts, duplicate/missing projection and token hash.
  - Files: new `src/harpq/representation_protocol.py`, `tests/test_representation_protocol.py`.

- [x] **C2.4 — Prepare/freeze the complete experiment.** Depends: C2.3. Scope: medium, <=4 files.
  - Evidence: Mac/Linux223 tests, smoke/goldens pass; all21 real A05 code/scale/prefix checks
    pass. All84 pairs and63 W4 references frozen at source c16c512 in Linux `prepared/`.
    All191 payload/metadata hashes reverified on Linux;85 metadata hashes/selection checked on Mac.
  - Acceptance: verify/reuse seed20261103 moments and21 original weights with exact A05
    parity against stored B1 packs; all84 candidate pairs and63 reference matrices are
    frozen before probe access; one-matrix fitting and exclusive outputs preserve old data.
  - Verify: new focused orchestration tests (tiny assets/failure injection), full Linux CPU
    gate, then the planned `prepare_representation.py` command. Missing/mutated artifacts
    or partial completion must prevent catalog publication and all downstream scoring.
  - Files: new `scripts/prepare_representation.py`, `tests/test_representation_preparation.py`;
    `representation_artifacts.py` and `representation_protocol.py` only if needed for binding.

### Checkpoint B — freeze barrier

- [x] Record clean source SHA, all21 real A05 parity checks, complete candidate/reference
  hashes and frozen protocol. No probe collection/scoring has run. A mismatch blocks progress.
  Frozen catalog `4c4becf4721830116fcef353f790be51f698bd931d4ae094d58ec12f4e0de299`;
  evidence/recovery details in HANDOFF. This is offline preparation, not a quality win.

- [x] **C2.5 — Selected CUDA teacher collection.** Depends: checkpoint B. Scope: small, two files.
  - Evidence: clean a56fb73, Linux223 CPU tests/smoke/goldens and three RTX4090 CUDA tests;
    all32768 teacher tokens/256 rows per21 projections collected. Catalog/payload/model hashes
    verify; collection hash f13fb529…a23764 (full hash in HANDOFF).
  - Acceptance: tiny CUDA proof covers selected hook/row order, cleanup on failure and
    unchanged teacher weights; real collection sees32768 tokens and keeps256 rows for
    each of21 projections; no CPU/MPS fallback or full activation history is retained.
  - Verify: planned `check_representation_cuda.py` then `collect_representation_probe.py`
    on RTX4090. Record actual environment, sample IDs and collection/payload hashes.
  - Files: new `scripts/collect_representation_probe.py`, `scripts/check_representation_cuda.py`.

- [x] **C2.6 — Paired local metrics.** Depends: C2.5. Scope: medium, three files.
  - Evidence: clean66cc506, Mac/Linux228 CPU tests/smoke/goldens, all231 rows and84 fit traces.
    NumPy FP64 local CPU evaluation; no fit/PPL/native performance run. Results hash
    dc2fd90b…9f85dc; pinned probe reader additionally checks all21 input payloads.
  - Acceptance: exactly168 candidate rows plus63 W4-reference rows share the same256 inputs;
    full/diagonal, signed-weight and realized-code statistics have independent small oracles;
    zero-energy/zero-scale undefined quantities are explicit, with no refit or row omission.
  - Verify: `PYTHONPATH=src <locked-python> -m unittest discover -s tests -p 'test_representation_metrics.py' -v`,
    then the planned `evaluate_representation.py` command after hash revalidation.
  - Files: new `src/harpq/representation_metrics.py`, `tests/test_representation_metrics.py`,
    `scripts/evaluate_representation.py`.

- [x] **C2.7 — Independent decision.** Depends: C2.6. Scope: medium, three files.
  - Evidence: clean87f7d3d, five decision tests, no-harm mutation caught and restored;
    tiny full21-matrix/231-row chain passes. Linux payload and Mac metadata summaries match
    except the verification-mode label; all three candidates FAIL, all matrices retained.
  - Acceptance: raw energies reproduce every ratio and G1/G2; complete coverage/provenance,
    undefined denominators and any per-matrix ratio>1.05 enforce the frozen gate; all four
    conditions survive in the summary regardless of success, with no favorable subset.
  - Verify: `PYTHONPATH=src <locked-python> -m unittest discover -s tests -p 'test_representation_summary.py' -v`,
    mutation tests for a single bad/missing/duplicate row and changed hashes, then independent
    Linux payload-verified/Mac metadata-only summaries. Test valid zero numerator separately.
  - Files: new `src/harpq/representation_summary.py`, `tests/test_representation_summary.py`,
    `scripts/summarize_representation.py`.

### Checkpoint C — valid result, including failure

- [x] All new/existing CPU gates pass on both hosts; tiny CUDA collection proof and real
  counts pass; independent arithmetic agrees. Report the frozen gate as observed, not as
  a target that permits more fitting. No new native throughput/CTest success is implied.
  Evidence: Mac/Linux233 CPU tests/smoke/goldens, three CUDA proof tests, both audited summaries.

- [x] **C2.8 — Evidence and return to streaming goal.** Depends: checkpoint C. Scope: medium, five files.
  - Evidence: report preserves every candidate/W4 matrix ratio; archive SHA a1804c5f…f6402e6
    matches across hosts. Mac summary also copied/hash-checked on Linux. Next boundary is
    device-resident tensor/ownership/stream events and bounded native model integration;
    low-bit quality is not solved, S-grid is not promoted, no automatic extra experiment.
  - Acceptance: small hash-verified evidence archive/reproduction commands and every result
    retained without weights/packs/activations in Git; report limits and next native
    device-tensor integration boundary explicitly; no automatic sweep/format/default change.
  - Verify: archive hashes on both machines, actual test logs, scoped diff and no user
    AGENTS.md/congress edits. Mark tasks complete only from recorded evidence.
  - Files: new `docs/REPRESENTATION_DIAGNOSTIC.md`; `docs/HANDOFF.md`, `docs/RESEARCH_PLAN.md`,
    `tasks/plan.md`, `tasks/todo.md`.

## Completed: B1 calibrated W4 comparison

- [x] B0 — New Linux experiment root, pinned upstream source, passive hardware and CPU gate.
  Verify clean source/revisions, file hashes, CUDA availability and locked `pip check`.
- [x] B1 — Deterministic train/evaluation selection and immutable token manifest.
  Files: protocol module, its unit tests, collection script (<=3); red/green selection/seed/hash tests.
- [x] B2 — Narrow GPTQ/grid adapter and proof on actual CUDA before full fitting.
  Files: adapter + CUDA gate script (2); direct upstream parity, full-block forward equality,
  input/grid errors, unexpected exception propagation, cleanup and coverage tests.
- [x] B3 — Train moments, unchanged C1 v2 fitting, official GPTQ and grid artifacts.
  Files: preparation runner + focused gates (<=3); all154 projections, three fixed seeds,
  immutable source/data hashes, identical HARP-Q physical/logical sizes; no evaluation yet.
- [x] B4 — Fresh-process20-condition evaluation with fixed32,768-target splits.
  Files: evaluation runner + GPU gate (<=2); NLL oracle, backend labels, no missing prefix.
- [x] B5 — Independent summary and deliberately failing pairing/gate tests.
  Files: summary module/script + tests (<=3); both splits/all seeds, source/data identity,
  finite NLL reconstruction and declared5% gate without favorable-seed selection.
- [x] B6 — Full proof, measured decision, small evidence archive and recovery handoff.
  Files: report, HANDOFF, research plan, task state; keep every failure and old evidence.

Contract: `docs/SPEC_W4_BASELINE_PILOT.md`. No native/default/format/dependency changes.

B0–B2: Linux root `/home/ilkergalipatak/harpq-w4-baseline.jd5fYi`; pinned upstream math unchanged.
Mac/Linux201 CPU tests + smoke/goldens pass; CUDA adapter/teacher, dense-artifact and evaluation
gates pass. B3 complete: all three HARP-Q/GPTQ pairs and grid control verified; all154 projections
share65,536 calibration tokens per pair, all physical/logical prefix budgets and24 native checks
pass. The artifact set was frozen before any held-out scoring. All20 conditions complete from
one source in fresh processes; no selection/tuning after scores. Both independent summaries
agree and all104 small-evidence file hashes verify across hosts. The quality gate FAILS:
12/24 subchecks pass; p2 is9.52–9.86% / 11.51–11.87% worse than same-seed GPTQ4. P4 stays
within1.17% of FP16; p1 remains unusable. Preserve every result and keep the candidate opt-in.
No native/VRAM/SSD speedup or matched-byte Pareto claim. Recovery and hashes are in HANDOFF.
Progress and precise remaining work: `docs/W4_BASELINE_PILOT.md`.

## Completed: C1 low-bit calibration (approved)

- [x] C0 — Preflight and frozen experiment contract; no active competing CUDA process.
- [x] C1 — Collect train-only activation statistics and diagnostic samples with asset hashes.
- [x] C2 — Test-first opt-in joint two-stage fitter; legacy/default bytes unchanged.
- [x] C3 — All-layer/category diagnostics, joint ablation and calibrated v2 artifacts.
- [x] C4 — CPU/CUDA gates and both held-out splits on RTX 4090; all diagonal candidate prefixes.
- [x] C5 — Independent evidence checks, actual gate decision, report and handoff.

Acceptance/commands: `docs/SPEC_CALIBRATION_PILOT.md`. No new native performance claim.
Decision: C1 passes, retain opt-in only. Diagonal p2 improves PPL 33.47% / 34.10% versus legacy
on validation/fresh test, but remains 3.33% / 3.78% above RTN4; p1 quality is unusable. Mac/Linux
174 tests and 16 native calibrated matrix/prefix comparisons pass. Archive hashes and CPU/GPU
provenance are in HANDOFF; full analysis in `docs/CALIBRATION_PILOT.md`.

## Completed: pretrained dense P0 quality-control pilot (approved)

- [x] P0 — Update research priority and predeclare a bounded measurement contract.
- [x] P1 — Isolated Linux environment, immutable public assets and hardware provenance.
- [x] P2 — Test-first next-token metrics, v2 prefix accounting/roundtrip and RTN control.
- [x] P3 — Fresh-process FP16/reconstructed-prefix GPU runner; explicit backend labels.
- [x] P4 — Run FP16, prefixes 1–4 and RTN W4 on RTX 4090; retain every result/failure.
- [x] P5 — Verify evidence, record limitations, lock dependencies and update handoff.

Future gates, not completed by P0–P5: 7B/strong baseline; native model execution; constrained
memory Pareto study; completion-aware scheduling; second-hardware replication and paper.

P1–P3 evidence: source `8e97d2b`; Mac/Linux 164 tests, smoke and goldens; CUDA NLL oracle,
KV/full-context token equality and serialized prefixes 1–4 pass. A reversed-prefix mutation is
caught; restored Mac bytecode was explicitly recompiled after a same-size/same-second stale-pyc
failure, and the unchanged restored source passes all tests. Six-condition measurement completed
in the isolated Linux directory; no native kernel or production backend is changed. P2 quality
triage fails, P4 passes; next priority is low-bit quality, not scheduler optimization.
Full result and scope: `docs/REAL_MODEL_PILOT.md`. No native/offload Pareto evidence yet.

## Completed: bounded borrowed validation (scope and plan/tasks approved)

Specification: `docs/SPEC_BORROWED_VALIDATION.md`; sequence/decisions: `tasks/plan.md`.
The user's "Onaylıyorum devam et" approves scope; "Uygula" approves the implementation sequence.
V0–V8 complete; candidate rejected/reverted, final delivery checks pass. Task file counts exclude
a short task-state/HANDOFF update when needed for cross-machine continuity. Read-only gates do
not authorize unrelated fixes. Historical experimental files below remain recoverable in Git;
their removal on rejection is intentional, not incomplete implementation.

- [x] V0 — Isolated baseline (small; depends: plan/task approval).
  Acceptance: verified source bundle/new Linux checkout; passive hardware profile and Linux CPU
  gate pass before CUDA edits; primary checkout and historical evidence remain untouched.
  Verify: bundle/source SHA-256, `scripts/profile_host.py --output build/validation-profile.json`,
  spec's `make test smoke golden-check` and CPU-OFF build/CTest; explicit CUDA-ON baseline.
  Files: `docs/HANDOFF.md`; generated profile/build logs/bundles stay ignored.
- [x] V1 — Private allocation-free validator (medium; depends: V0).
  Acceptance: same metadata/errors as unchanged owning decoder plus independent expected outcomes;
  exhaustive FP16, length/count/overflow/unaligned/null tests pass; zero successful-call allocations.
  Verify: red then green new `native.borrowed_validation` CTest, existing `native.stage_codec`,
  Python goldens, direct Mac Clang ASan/UBSan and supported Linux host sanitizer gate. Fixture setup
  is outside allocation counting; all 65,536 half encodings and every fixture truncation are covered.
  Files (4): `native/src/stage_codec.cpp`, new `native/src/stage_validation_internal.hpp`,
  new `native/tests/borrowed_validation_test.cpp`, `native/CMakeLists.txt`.
- [x] Checkpoint A — V1 proof recorded; owning decoder unchanged, private result holds no pointers.

- [x] V2a — Private build gate (medium; depends: checkpoint A).
  Acceptance: explicit private default-OFF switch configures both native/CUDA targets consistently;
  default/OFF/ON configurations compile without changing runtime behavior yet.
  Verify: default/OFF/ON CMake configuration and focused CPU/CUDA builds; inspect target compile
  definitions, no public definition leakage. No candidate performance claim at this wiring step.
  Files (3): `CMakeLists.txt`, `native/CMakeLists.txt`, `native/cuda/CMakeLists.txt`.
- [x] V2b — Cached call-site integration (medium; depends: V2a).
  Acceptance: the private switch selects both cached sources without changing controls;
  live owner supplies required copies with all checks/joins preserved; truthful scratch/copy counts.
  Verify: add failing deterministic scratch/variant assertions to the native probe before wiring;
  both variants pass focused codec/cache CTests on Linux, scoped lifetime diff;
  default/explicit OFF uses owning decoder, ON cannot disable CRC or admit invalid geometry.
  Files (3): `native/src/cached_chunk_session.cpp`, `native/tests/cached_chunk_probe.cpp`,
  new `native/src/cached_validation_internal.hpp` (private runtime variant accessor).
- [x] V3 — Runtime provenance and integration proof (medium; depends: V2b).
  Acceptance: probes/benchmark identify the actual linked cached variant; successful cached scratch
  matches that variant while serial remains allocating; rollback/poisoning/ownership tests pass.
  Verify: explicit CUDA-ON both-variant CTests, prefixes 1–4, warm/pressure/clear, late optional/base
  failures, RAM corruption, file identity, delayed seed and held-consumer cases. Expose provenance
  outside timing; require an explicit expected variant for the new checker assertions.
  Files (4): `native/benchmarks/weight_cache_benchmark.cpp`, `native/tests/cached_chunk_probe.cpp`,
  `scripts/check_native_cached_gemv.py`, `native/cuda/CMakeLists.txt`.
- [x] Checkpoint B — Both-variant integration proof recorded; no GPU/serial/public API changes.

- [x] V4 — Strict variant-aware benchmark oracle (small; depends: checkpoint B).
  Acceptance: explicit expected variant rejects mismatched runtime reports; borrowed cached scratch
  is zero and serial/control remains positive bounded; legacy K9/diagnostic callers stay strict.
  Verify: red/green `test_weight_cache_benchmark.py` unit discovery, existing diagnostic tests;
  wrong label, missing field, illegal zero/nonzero scratch and high-water-history tests fail correctly.
  Files (2): `scripts/benchmark_weight_cache.py`, `tests/test_weight_cache_benchmark.py`.
- [x] V5 — Paired runner (medium; depends: V4).
  Acceptance: identical fixtures/build settings except validation switch, exact complete trial pairing;
  independent outputs/counters for every call; provenance and predetermined gate in the summary.
  Verify: new `test_validation_benchmark.py` red/green tests for pairing/order/build/schema/ratio
  errors; plan's smoke command passes on RTX 4090 (252 trials / 504 calls across both variants).
  Files (3): new `scripts/benchmark_validation.py`, new `tests/test_validation_benchmark.py`,
  `docs/BENCHMARK_PROTOCOL.md`. Reuse K9 helpers; do not modify diagnostic OFF/ON semantics.
- [x] Checkpoint C — Smoke, independent oracle, actual variant and evidence-integrity gates pass.

- [x] V6 — Restored full correctness gate (small; depends: checkpoint C).
  Acceptance: Mac/Linux CPU and both explicit CUDA-ON suites pass with honest skip reporting;
  required mutants fail; restored binaries demonstrably contain restored code.
  Verify: spec's full commands, host sanitizers and missing-final-scale/accepted-bad-length/
  skipped-RAM-CRC mutants. Preserve failed logs; prove source hash and affected-object recompilation
  before rerunning the full passing gate. Host sanitizers do not imply device memcheck coverage.
  Files: test files from V1/V3 only if a missing assertion is exposed (separate tested increment);
  temporary mutations/logs stay isolated and are not committed as production changes.
- [x] V7 — Matched measurement/decision (small, evidence-only; depends: V6).
  Acceptance: full 2520 trials / 12600 calls validate; fixed primary/no-regression gates assessed;
  retain opt-in only on success, otherwise reject/revert and record the failed experiment.
  Verify: full runner command in plan, source/binary/artifact hashes and all paired groups; one
  identical confirmation block only if ambiguous. Do not tune thresholds or drop slow cases.
  Files: no planned runtime edits; candidate rollback, if needed, is a separate scoped change
  with regression checks, never a broad reset. Raw artifacts remain ignored.
- [x] Checkpoint D — Retain/reject decision, raw ranges/limits and complete restored gate recorded.
- [x] V8 — Evidence/recovery handoff (medium; depends: checkpoint D).
  Acceptance: exact commit/hardware/settings and retained/rejected result documented; verified
  cross-host source/evidence recovery; no default activation or model-level claim.
  Verify: scoped diff/checks, hash manifests and clean isolated Linux source, bundle verification;
  task statuses match evidence. Preserve previous evidence and the unrelated user edit.
  Files (5): `docs/HOST_BASELINE.md`, `docs/HANDOFF.md`, `docs/SPEC_BORROWED_VALIDATION.md`,
  `tasks/plan.md`, `tasks/todo.md`.

## Completed: bounded cache latency diagnostics ("uygula" approved)

- [x] D0: verify isolated Linux source, passive hardware profile and CPU baseline before CUDA edits.
  Verify existing `make test smoke golden-check` and CPU-OFF CTest; preserve primary checkout.
- [x] D1: private bounded collector, fake-clock tests, nested/unwind/missing/invalid cases and OFF gate.
  Verify direct Clang ASan/UBSan on Mac and native CTests; at most 16 phases / 16 KiB state.
  Files: private header, native test, root/native CMake. Checkpoint: collector tests pass before D2.
- [x] D2: instrument existing serial/cache Run; add benchmark JSON without timing its formatting.
  Verify full explicit CUDA-ON OFF/ON gates, no numerical/counter/lifetime regressions.
  Files: two runtime sources, benchmark, CUDA CMake; no public API/kernel/ordering change.
- [x] D3: reuse K9 oracle in paired OFF/ON runner; strict timing/source/schema/overhead validation.
  Verify Python tests, accounting/invalid-total mutants, 42 smoke trials per build on RTX 4090.
  Files: new runner/tests and benchmark protocol. Checkpoint: smoke passes before D4.
- [x] D4: 630 full trials / 3150 calls per build, matching fixtures and order rotation.
  Verify all numerical/traffic/memory/phase assertions, overhead ranges and artifact hashes.
- [x] D5: record findings/unknowns, tests and exact cross-host recovery; choose optimization separately.
  Verify scoped diff, clean Linux source, source/artifact hashes and complete recovery bundle.
  Files: HANDOFF, HOST_BASELINE, spec/README and this plan/task status as needed.

Completed source `1f9ccf1`: 152 Python tests on Mac/Linux, diagnostic OFF/ON each 22/22 CUDA
CTests; CPU-OFF 10 passes/12 explained skips. Final smoke 84 trials / 168 calls, full 1260 / 6300.
Collector sanitizers and four rejected mutants pass. All 126 source and 1277 full artifact hashes
match. Host validation is the leading wide warm-RAM region; three tail workload groups have
intrusive >5% paired-median effects. No optimization or improved model throughput is claimed.

## Completed: bounded persistent weight cache (plan/task list approved)

Scope approved by the user ("tamam uygula"); see D-033 and `docs/SPEC_WEIGHT_CACHE.md`.
Execution order and task list approved by the subsequent "devam et". K0–K10 are complete;
checkpoints A/B/C/D are approved; the explicit RTX 4090 K9 comparison request approved D.
Checkpoint E delivery is accepted by the subsequent "devam et". The diagnostic scope was then
approved by "uygula" and is completed below the current borrowed-validation tasks above. That
optimization scope and implementation plan are now approved. Model work is not implied.
Full gates are in the spec. Select:

```sh
# Mac:
HARPQ_PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
# Linux (existing locked environment):
HARPQ_PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
```

### K0 — Isolated baseline and Linux phase gate (small; depends: plan/task approval)

- [x] Prepare and verify a fresh source bundle/isolated checkout, preserving the primary checkout.
- Acceptance: record exact commit/source hashes and non-invasive hardware profile; CPU tests pass
  on Linux before CUDA work; explicit CUDA-ON baseline passes or reports a concrete blocker.
- Verify: `git bundle verify` plus cross-host SHA-256; `PYTHONPATH=src "$HARPQ_PYTHON" scripts/profile_host.py --output build/cache-profile.json`;
  CPU/CUDA configure/build/CTest commands from the spec and `make test smoke golden-check PYTHON="$HARPQ_PYTHON"`.
- Files: `docs/HANDOFF.md`; generated profile, bundle and build logs remain ignored. No new SSD sweep.

### K1 — Independent retention-policy oracle (small, 2 files; depends: approval; K0 may overlap logically)

- [x] Model demand lookup/admission/eviction, per-tier closure, source counters and clear in Python.
- Acceptance: zero/one/full/oversubscribed slots obey the exact budget and deterministic ordering;
  residuals cannot enter without resident ancestors; a rejected plan leaves prior residents intact.
- Verify: failing then passing `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_weight_cache.py' -v`;
  full Python/golden gate. Include protected suffixes, unsigned UTF-8 IDs, sequence overflow and
  independent hand-calculated GPU/RAM/SSD trace counts; no payload I/O or performance claims.
- Files: new `src/harpq/weight_cache.py`, `tests/test_weight_cache.py`.

### K2 — Portable C++ policy and cross-language replay (medium, 5 files; depends: K0, K1)

- [x] Implement bounded slot-policy state with a native replay probe.
- Acceptance: exact Python/C++ source selection, admissions, victims and final residents for fixed
  adversarial traces; all events respect charged slot capacities and lease/ancestor protection.
- Verify: failing then passing `ctest --test-dir build/cache-cpu -R '^native.weight_cache_policy$' --output-on-failure`;
  Mac/Linux CPU gates and ASan/UBSan for the new portable code; dependency and accounting mutants fail.
- Files: new `native/include/harpq/native/weight_cache_policy.hpp`, `native/src/weight_cache_policy.cpp`,
  `native/tests/weight_cache_policy_probe.cpp`, `scripts/check_native_weight_cache.py`; `native/CMakeLists.txt`.

### Checkpoint A — Policy parity

- [x] K0–K2 gates pass; source/counter expectations are independent of the native implementation.
- [x] Record source and evidence in HANDOFF; present checkpoint before CUDA ownership expansion.

Verified `14c059a`: 17 new policy tests / 139 total Python tests on Mac/Linux; 29 deterministic
Python/native traces covering 3563 events; Mac ASan/UBSan and Linux native-policy UBSan pass.
CPU-OFF: eight pass/ten explained skips. CUDA-ON: 18/18 pass, no skips; existing GPU runtime only,
not new GPU retention. Two weakened-policy mutants fail. All 112 selected source hashes match.
Python commits `ea82320`, `6c390bd`; native/replay `14c059a`. No GitHub push or main merge.

### K3 — Verified-RAM pooled transfer bridge (medium, 3 files; depends: checkpoint A)

- [x] Accept a verified ready host lease for pooled transfer without manufacturing disk statistics.
- Acceptance: pool exhaustion and rejected enqueue preserve retryability; RAM provenance has zero
  disk bytes; one host slot can refill while earlier GPU transfers remain resident; consumers still
  finish before eviction/destruction and no external consumer stream is admitted.
- Verify: fail/pass `ctest --test-dir build/cache-cuda -R '^native.cuda_direct_packet_io$' --output-on-failure`;
  existing allocating/direct tests and failure/move/facade-lifetime cases, full CUDA gate.
- Files: `native/include/harpq/cuda_direct_packet_io.hpp`, `native/src/cuda_direct_packet_io.cpp`,
  `native/tests/cuda_direct_packet_io_test.cpp`. Do not change old observation meanings.

Verified `d60cd25` on RTX 4090: one host slot feeds two distinct retained device slots; exhaustion,
invalid/moved/undersized pool, injected device/enqueue/dependency/query errors, moves and facade
destruction preserve the ownership contract. RAM observations have zero physical SSD bytes and
zero I/O service time. Reset/move-assignment drains the owned consumer before device reuse.
Fresh Linux phase gate: 139 Python tests, CPU-OFF eight pass/ten explained skips; full CUDA-ON
18/18 pass, zero skips. Focused host UBSan passes. Three deliberate mutants (disk bytes,
capacity predicate, omitted consumer wait) fail; restored-source full CUDA gate passes again.
All 112 source checksums match across hosts. No cache session or performance claim yet.

### K4 — Session construction and ownership (medium, 7 files; depends: K3)

- [x] Add nonmovable session/config/stats API and a lifecycle probe; initialize fixed storage safely.
- Acceptance: default zero-retention reserves only mandatory workspaces; configured storage is
  exact and overflow/alignment failures precede allocation; clear/destruction and partial-init
  unwind obey ownership; wrong-device/thread access and unsupported platforms reject explicitly.
- Verify: new `ctest --test-dir build/cache-cuda -R '^native.cached_chunk_lifetime$' --output-on-failure`;
  full CPU/CUDA gates and controlled allocation/registration failure tests. Runtime `Run` remains
  explicitly unavailable until K5; no partial implementation is exposed through the default CLI.
- Files: new `native/include/harpq/cached_chunk_session.hpp`, `native/src/cached_chunk_session.cpp`,
  `native/src/cached_chunk_session_internal.hpp`, `native/tests/cached_chunk_probe.cpp`,
  `scripts/check_native_cached_lifetime.py`; `native/CMakeLists.txt`, `native/cuda/CMakeLists.txt`.
  The private layout permits lifecycle testing without public CUDA handles; the Python harness
  reuses the existing real-v2 fixture writer, not a second handcrafted format encoder.

Verified `ebb8a5a` (ownership implementation `47183e5`): exact zero/nonzero reservations, immutable
config/snapshot, invalid/overflow geometry and reader-limit rejection, actual CUDA allocation and
registration counts, repeated partial-init failure/unwind, owner-thread/device/reentrancy guards,
poison-state inspection, held consumer clear/destruction and fail-stop destructor misuse pass.
Tests seed private entries solely to exercise teardown; no public demand/retention execution exists.
Corrupt index/pack SHA fails before payload allocation. One empty-boot-pack test setup error was
fixed by selecting a nonempty weight pack. Mac/Linux: 139 Python tests; CUDA-ON 19/19, no skips;
CPU-OFF eight pass/eleven explicit skips. Mac unsupported stub ASan/UBSan and Linux lifecycle host
UBSan pass. Thread-predicate, slot-charge and omitted-clear mutants fail; restored full gate passes.
All 117 source checksums match. No performance claim or device-memcheck pass.

### Checkpoint B — Persistent ownership

- [x] K3–K4 lifetime and failure gates pass on RTX 4090; no host-slot starvation or extra payload slot.
- [x] Record boundary/memory exclusions in HANDOFF and present checkpoint before K5 execution.

Approved by the user's subsequent "devam et"; K5 was implemented before retention work.

### K5 — Zero-retention file-to-GEMV session (medium, 7 files; depends: checkpoint B)

- [x] Implement synchronous `Run` using the owned reader/workspaces and current CUDA compute path.
- Acceptance: zero-cache outputs, stop/effective prefix and I/O counters match the old serial path
  for every prefix; finite/shape/cap preflight, identity checks and whole-stage rollback are intact;
  invalid inputs leave the session usable, fatal execution failures poison it.
- Verify: new `ctest --test-dir build/cache-cuda -R '^native.cached_chunk_gemv$' --output-on-failure`;
  Python-written v2 fixtures, NumPy/serial all-prefix comparison and existing v1/v2 regression gates.
- Files: session public header, source/private layout, `native/tests/cached_chunk_probe.cpp`,
  new `scripts/check_native_cached_gemv.py`, native and CUDA CMake registration.

Verified `91298c5` (Run implementation `23fba88`): 41 cases / 213 calls cover all-prefix NumPy/
old-serial parity, changing inputs/matrices, biased/unbiased tails, independent traffic counters,
early/middle/late optional CRC/codec rollback, missing optional coverage, invalid preflight/reuse,
vector-allocation unwind, consumer/arithmetic errors, counter exhaustion and pre/post-use file
mutation (also after a successful earlier call). Poisoned Run/Clear reject; stats remain inspectable.
Actual CUDA allocation/registration wrappers prove fixed packet storage and per-call cleanup.
Full CUDA: 20/20 pass, zero skips; Linux CPU-OFF eight pass/twelve explained skips; focused host
UBSan passes. Mac/Linux Python: 139 tests; Mac unsupported-stub ASan/UBSan passes. Five mutants
fail; restored runtime is byte-identical to `23fba88`; all 118 source hashes match across hosts.
These K5 results did not include retention, overlap, cache performance or device-memcheck evidence.

### K6 — GPU retention and pressure fallback (medium, 6 files; depends: K5)

- [x] Retain completed pooled transfers across calls and connect native policy admission/eviction.
- Acceptance: a fitting warmed prefix gives exactly S GPU hits and zero SSD/weight-H2D bytes;
  oversubscription preserves precision through streaming; valid siblings may survive optional
  rollback without changing output commit; each live/evicted slot follows completion rules.
- Verify: `ctest --test-dir build/cache-cuda -R '^native.cached_chunk_(gemv|lifetime)$' --output-on-failure`;
  changing inputs/prefixes/matrices, clear/reuse, protected-lease and warm-file-mutation cases;
  full gates after implementation and independent expected cache counters.
- Files: session public header, source/private layout, `native/tests/cached_chunk_probe.cpp`,
  `scripts/check_native_cached_gemv.py`, CUDA CMake test-only upload wrapper linkage.

Verified `b5b3aee` (implementation `2b79022`): 84 session cases / 739 calls, eight GPU slot budgets,
all-prefix NumPy/serial parity and independent Python policy/counter/slot/recency comparisons.
A fitting warmed prefix has exact GPU hits and zero SSD/weight-H2D; CUDA upload calls are also
counted independently. Held leases force streaming without precision loss; queued consumers drain
before victim reuse. Optional failures preserve output commit and verified sibling residency.
Warm identity/arithmetic/allocation/counter failures poison; invalid preflight leaves cache usable.
Failed replacement reports actual evictions without claiming admission. Clear preserves totals and
high-water values. Five mutants fail; all were restored, including the unchanged transfer primitive.
Full CUDA: 20/20, no skips; CPU-OFF: eight pass/twelve explained skips; 139 Python tests on Mac/Linux,
Mac unsupported-stub ASan/UBSan and Linux host UBSan pass. All 118 source hashes match.
No latency/LLM/device-memcheck claim; nonzero RAM Run remains gated for K7.

### Checkpoint C — GPU reuse

- [x] K5–K6 prove zero-retention parity, warm reuse and pressure fallback without precision loss.
- [x] Record result/source and present checkpoint before adding ordinary-RAM residency.

Checkpoint C is approved by the user's explicit K7 implementation/test request.

### K7 — Ordinary-RAM retention and promotion (medium, up to 4 files; depends: checkpoint C)

- [x] Admit verified SSD payloads into bounded ordinary RAM and promote hits via the K3 bridge.
- Acceptance: fitting RAM-only cache gives zero SSD reads with exact weight-H2D/copy counts;
  mixed independent tiers preserve prefix closure; cached-RAM corruption is fatal/poisoning;
  no entire host cache is pinned and no GPU eviction triggers D2H demotion.
- Verify: focused cached-session CTests, RAM-only/mixed/pressure/clear traces and per-event exact
  reservations; all-prefix NumPy and serial comparisons, then full CPU/CUDA gates.
- Files: session header/source, `native/tests/cached_chunk_probe.cpp`, `scripts/check_native_weight_cache.py`.

Implemented `dad32e1`; proof `651f05f`. Actual changes also include the private ownership header
and the existing cached-GEMV harness (`scripts/check_native_cached_gemv.py`). The native policy
header/source gained only additive `ValidateClear()` so held/revision checks finish for both tiers
before either mutates. This is a justified expansion of the four-file estimate, not a new policy.
RTX 4090: 160 cases / 1578 calls, RAM-only/mixed exact oracle, held/overflow atomic Clear,
RAM CRC/codec fatality, warm file identity and failed-consumer accounting. Full CUDA/CPU and
sanitizer evidence, limits and four rejected mutants are recorded in HANDOFF. K8 extends this below.

### K8 — Adversarial integrity, rollback and accounting proof (medium, up to 5 files; depends: K7)

- [x] Complete fault/interruption coverage and check the integrated session against independent traces.
- Acceptance: warm hits never suppress identity checks; first/middle/last optional failures preserve
  stage commit; failure unwind/clear/destruction never reuse active payloads; byte and high-water
  accounting hold for GPU/RAM/SSD paths and zero-denominator ratios are explicitly unavailable.
- Verify: full Mac/Linux CPU and NVIDIA-ON suites, host ASan/UBSan where supported; dependency,
  logical-versus-reserved accounting, double-counted transfer and rollback mutants must fail.
  Attempt existing device instrumentation without system changes; preserve its explicit limitation
  if unavailable. Do not equate host sanitizer or invariant assertions with a CUDA race detector.
- Files: session source, cached probe, cache checker, policy probe and `tests/test_weight_cache.py`.

Completed `0e03e8b`, including a real stage-seed ordering repair found by final Release tests.
The independent delayed-seed regression failed NumPy before the fix; both cached and serial v2
paths now finish default-stream initialization before nonblocking consumers. This justified seven
changed files (the existing serial v2 source and test wrapper CMake link added to the estimate),
not a policy/kernel/API change. RTX 4090: 20/20 CUDA CTests, 282 cases / 2454 calls; Mac/Linux 140
reference tests; Linux CPU-OFF eight passes/twelve explicit skips; host sanitizers pass. Seven
mutants fail and are restored. Installed device instrumentation still cannot launch; details and
cross-host source/artifact hashes are in HANDOFF. No performance result is claimed.

### Checkpoint D — Functional cache complete

- [x] All approved functional, budget, failure and replay criteria pass; presented for review before performance work.
- [x] Record exact source/environment and unresolved instrumentation limits in HANDOFF.
- [x] User approves checkpoint D before K9 starts (explicit RTX 4090 K9 comparison request).

### K9 — Matched cache measurement (medium, 5 files; depends: checkpoint D)

- [x] Add a checked runner comparing serial, persistent-zero-retention and cache-enabled modes.
- Acceptance: same synthetic weights/inputs and 256 KiB cap; repeated A, alternating A/B and
  over-budget traces at all prefixes; at least two nonzero budgets within 64 MiB per tier;
  creation/SHA and calls timed separately with exact counters and numerical validation.
- Verify: fail/pass `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_weight_cache_benchmark.py' -v`;
  `"$HARPQ_PYTHON" scripts/benchmark_weight_cache.py --build build/cache-cuda --scratch "$PWD/build/cache-scratch" --output build/cache-evidence/smoke --smoke`;
  then a separate `sweep` output without `--smoke`. Five trials, two warm-up and three measured
  calls per case; explicitly cleared-cache cases are separate. Numerical/counter mutants fail.
- Files: new `native/benchmarks/weight_cache_benchmark.cpp`, `scripts/benchmark_weight_cache.py`,
  `tests/test_weight_cache_benchmark.py`; `native/cuda/CMakeLists.txt`, `docs/BENCHMARK_PROTOCOL.md`.

Completed `25d5f11` (independent oracle `ae5d13b`): 42 smoke trials / 84 calls and 1260 full
trials / 6300 calls pass on RTX 4090, all outputs/counters/memory verified. 147 Python tests
pass on both hosts; CUDA-ON 20/20, no skips; CPU-OFF eight passes/twelve explained skips.
Numerical and accounting validator mutants fail. The first smoke exposed a profile-subprocess
PYTHONPATH issue before native calls; a failing regression and fix precede all passing runs.
Matched warm/pressure/clear results, construction costs and regressions are in HOST_BASELINE.

### K10 — Evidence and recovery handoff (medium, 5 documentation files; depends: K9)

- [x] Record verified source, measurements, limitations and a complete cross-host recovery bundle.
- Acceptance: functional completion and measured speed are separate; cache state/budgets and
  regressions are visible; no claim of lazy SHA startup, LLM TTFT/quality or closed W4/fio/H2D gates;
  new clean recovery clone matches source and contains the full approved contract/implementation.
- Verify: relevant final gates after last code change, scoped `git diff --check`, artifact/source
  SHA-256 and `git bundle verify` on both hosts. No GitHub push/merge or user AGENTS.md changes.
- Files: `docs/HANDOFF.md`, `docs/HOST_BASELINE.md`, `README.md`, `tasks/plan.md`, `tasks/todo.md`.

Complete measurement-checkpoint bundle and clean recovery clone are recorded in HANDOFF; all
121 selected source hashes match. SPEC_WEIGHT_CACHE and D-033 also have their stale K9-pending
status synchronized (seven documentation files, no contract or architecture change).

### Checkpoint E — Delivery

- [x] K9–K10 evidence/recovery complete; results and limits prepared for user review.
- [x] User accepts checkpoint E delivery by continuing after the reported results and limitations.
- [x] Choose the next scope separately: bounded host diagnostics approved by "uygula".

Diagnostic delivery is recorded above; prefetch/overlap/scheduler/model work remains separate.

## Completed: v2 chunk execution (plan/task list approved)

Scope and implementation sequence are approved by the user. Tasks remain unchecked until verified.
Existing completed tasks are preserved below. New tests/targets
appear with their task. Select the interpreter for the current host before running focused commands:

```sh
# Original Mac:
HARPQ_PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
# Or, in the isolated Linux checkout:
HARPQ_PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
```

### C1 — Lossless bounded chunk codec (small, 2 files; depends: approved plan)

- [x] Implement deterministic tile-row layout and extraction/reassembly of existing quantized data.
- Acceptance: physical sizes fit the cap; exact codes/scales at every prefix including padded edges;
  invalid group/cap/geometry and overflow reject before allocation. No requantization or v1 change.
- Verify: failing then passing `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_chunk_codec.py' -v`;
  then `make test smoke golden-check PYTHON="$HARPQ_PYTHON"`.
- Files: new `src/harpq/chunk_codec.py`, `tests/test_chunk_codec.py`.

### C2 — Transactional CPU execution oracle (small, 2 files; depends: C1)

- [x] Define matrix-wide prefix commit and optional-stage rollback with deterministic chunk order.
- Acceptance: all-prefix/bias/edge outputs match reference tolerance; first/middle/last optional
  failures preserve the prior output; required failures return no result and discarded work is counted.
- Verify: failing then passing `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_chunk_runtime.py' -v`;
  mutation removing commit isolation must fail; full Python gate.
- Files: new `src/harpq/chunk_runtime.py`, `tests/test_chunk_runtime.py`.

### C3 — Python v2 disk round trip (medium, up to 5 files; depends: C1, C2)

- [x] Write/read opt-in v2 catalogs, index records and aligned packs through explicit APIs.
- Acceptance: deterministic real-file metadata/payload round trips and shorter optional prefixes;
  version/coverage/dependency/integrity failures reject; v1 default output and API behavior unchanged.
- Verify: `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_chunk_container.py' -v`,
  full Python suite and golden checks; v1/v2 mutual-rejection tests and on-disk SHA/CRC corruption cases.
- Files: new `src/harpq/chunk_container.py`, `tests/test_chunk_container.py`, `docs/FORMAT_V2.md`;
  `src/harpq/container.py` only if private byte-envelope sharing is necessary; `docs/FORMAT.md` link.

### Checkpoint A — Reference and wire contract

- [x] C1–C3 tests, v1 regressions and exact-byte checks pass; review source and boundedness claims.
- [x] Record code checkpoint and updated HANDOFF.
- [x] Present checkpoint A for human review before native expansion (C4).

The user explicitly requested connecting v2 chunks to the GPU and testing on the RTX 4090.
C4–C7 proceeded in order, with recorded technical reviews at B/C. The user's subsequent
"Devam et kaldığın yerden" approved proceeding to the recorded C8/C9 next steps.

Source `b1a20e1`: 115 Python tests on Mac/Linux; Linux CPU CTest six passes/nine explicit CUDA-OFF
skips. Wrong extraction, output aliasing, omitted SHA and omitted dependency-check mutants fail
their intended tests. This describes checkpoint A, before the native/GPU work below. Evidence,
limitations and recovery paths are in `docs/HANDOFF.md`; the v1 default writer/CLI remains unchanged.

### C4 — Shared private native file safety (medium, up to 4 files; depends: checkpoint A)

- [x] Extract only the bounded JSON/regular-file/hash helpers required by the second reader.
- Acceptance: v1 public descriptors/errors and metadata remain unchanged; private helpers retain
  integer/depth limits, safe retained descriptors and SHA checks; no new dependencies.
- Verify: profile/CPU gate in isolated Linux clone; `ctest --test-dir build/chunk-cpu --output-on-failure`;
  existing `"$HARPQ_PYTHON" scripts/check_native_container.py --probe build/chunk-cpu/native/harpq_container_probe`
  and Mac ASan/UBSan.
- Files: `native/src/container_reader.cpp`, new `native/src/container_file_internal.hpp`,
  `native/src/container_file_internal.cpp` if needed, `native/CMakeLists.txt`.

### C5 — Native v2 reader (medium, 5 files; depends: C3, C4)

- [x] Parse and validate Python-written v2 descriptors, read CRC-checked chunk payloads on CPU.
- Acceptance: exact catalog/metadata and all-prefix numerical parity; malformed coverage/geometry,
  resource limits, optional gaps, symlinks and changed packs handled without weakening v1.
- Verify: new `ctest --test-dir build/chunk-cpu -R 'native\.(chunk_container|container)$' --output-on-failure`;
  full CPU CTest, Python gate, Mac ASan/UBSan and Linux host UBSan.
- Files: new `native/include/harpq/native/chunked_container_reader.hpp`,
  `native/src/chunked_container_reader.cpp`, `native/tests/chunked_container_probe.cpp`,
  `scripts/check_native_chunks.py`; `native/CMakeLists.txt`.

### Checkpoint B — Real-file native correctness

- [x] Python-written v2 files decode independently in C++; all supported prefixes and v1 gates pass.
- [x] Review malformed-input defenses and source hashes; update HANDOFF before GPU expansion.

### C6 — Serial chunk GPU composition (medium, 5 files; depends: checkpoint B)

- [x] Connect retained descriptors, direct reads and one pooled GPU slot to stage-transaction GEMV.
- Acceptance: finite input/bias and shape/cap validation; all-prefix/edge outputs within existing
  tolerance; distinct output scratch and owned-stream completion before packet reuse.
- Verify: fresh CPU/profile gate before CUDA work; CUDA/io_uring explicitly ON; new
  `ctest --test-dir build/chunk-cuda -R native.chunk_container_gemv --output-on-failure`, then full CTest.
- Files: new `native/include/harpq/chunked_container_gemv.hpp`, `native/src/chunked_container_gemv.cpp`;
  `native/tests/chunked_container_probe.cpp`, `scripts/check_native_chunks.py`, `native/cuda/CMakeLists.txt`.

### C7 — Rollback, lifetime and memory proof (medium, up to 5 files; depends: C6)

- [x] Add late-failure, allocation-budget and lifetime fault cases with explicit byte accounting.
- Acceptance: failed optional work never reaches committed output; base/CUDA failures are fatal;
  per-owner weight allocations remain O(cap), not O(full stage), and no hidden overflow slot exists.
- Verify: full CPU/CUDA gates, host UBSan, available device checks; commit-barrier and premature-reuse
  mutants fail deterministically. Record CUDA memcheck as blocked if its launcher still fails.
- Files: `native/src/chunked_container_gemv.cpp`, `native/tests/chunked_container_probe.cpp`,
  `scripts/check_native_chunks.py`. Fault cases reuse the probe; no second failure-test binary is needed.

### Checkpoint C — Safe bounded execution

- [x] All numerical, rollback, lifetime, memory-accounting and v1 regression gates pass.
- [x] Technical review, limitations and functional source checkpoint recorded before measurement.
- [x] Human review of checkpoint C before C8 measurement work (user: "Devam et kaldığın yerden").

Verified source `b8f7639`: 115 Python tests on Mac/Linux; 17 CUDA-ON CTests, zero skips;
CPU-OFF seven passes/ten explained skips. Native v2 checks cover 50 CPU and 66 GPU contract cases,
including every prefix, all supported groups, wide/cancellation inputs, first/middle/last optional
failures and fatal CUDA faults. Mac ASan/UBSan and Linux host UBSan pass. Partial-stage commit and
early packet-release mutants fail. The latter is a deterministic live-lease invariant check, not
CUDA race-detector evidence; the known device-memcheck launcher limitation remains unresolved.
C4 `ff0a5b5`, C5 `52f4f3e`, C6 `c667112`, C7 `b8f7639` are separate local commits. No push/merge.
This is the functional checkpoint; C8/C9 completion is recorded below.

### C8 — Matched chunk-capacity measurement (medium, 5 files; depends: checkpoint C)

- [x] Measure the same synthetic matrices/prefixes at 64 KiB, 256 KiB and 1 MiB caps on the 4090 host.
- Acceptance: identical weights, integrity enabled and tail chunks included; startup hashing is
  separate from execution; five measured repetitions follow explicit warm-up and report ranges,
  actual bytes, wasted work and packet allocations. No model/overlap/optimized-W4 claim.
- Verify: `PYTHONPATH=src "$HARPQ_PYTHON" -m unittest discover -s tests -p 'test_chunk_benchmark.py' -v`;
  new runner `"$HARPQ_PYTHON" scripts/benchmark_chunks.py --build build/chunk-cuda --scratch "$PWD/build/chunk-scratch" --output build/chunk-evidence/cap-smoke --smoke`,
  then omit `--smoke` and use a new `cap-sweep` output path; validate artifact/source/environment hashes.
- Files: new `native/benchmarks/chunk_benchmark.cpp`, `scripts/benchmark_chunks.py`,
  `tests/test_chunk_benchmark.py`; `native/cuda/CMakeLists.txt`, `docs/BENCHMARK_PROTOCOL.md`.

### C9 — Evidence and recovery handoff (medium, 5 documentation files; depends: C8)

- [x] Record verified implementation state, command lines, measurements and remaining limits.
- Acceptance: numerical and performance claims stay separate; whole-model RAM/model-quality gates
  remain open; a complete Git bundle is verified locally and on Linux without publishing the branch.
- Verify: final relevant gates after last code edit, source equality, `git diff --check` excluding only
  the existing AGENTS.md user edit, bundle verification and matching SHA-256; human review before merge.
- Files: `docs/HANDOFF.md`, `docs/HOST_BASELINE.md`, `README.md`, `tasks/plan.md`, `tasks/todo.md`.

Verified `f369244`: 122 Python tests on both hosts, 17 CUDA-ON CTests without skips, CPU-OFF
seven passes/ten explicit skips; 15 smoke + 195 full trials, 243 artifact hashes and 106 source
hashes verified. Benchmark-harness UBSan checks 15 GPU cases; its runtime archives are unchanged
and not instrumented in that build. Numerical/counter-validation mutants are rejected. Large-matrix
1 MiB execution is faster in this workload, but small-row read amplification is 1.594 (>1.2).
No default/runtime optimization, full-model claim, GitHub push or merge. See HANDOFF for recovery.

## Completed: device-pool tasks

- [x] Pool admission and serial bridge ownership (depends: existing bridge).
  Acceptance: fixed capacity, retry-safe exhaustion/errors, deterministic allocation reuse.
  Files: bridge header/source/test. Verify: failing new test then focused CUDA CTest.
- [x] Lifetime and failure proof (depends: admission).
  Acceptance: queued consumers finish before reuse; move/facade lifetimes and cleanup failures safe.
  Files: bridge header/source/test. Verify: fault/death/mutation tests, full CPU/CUDA and UBSan.
- [x] Checkpoint: functional contract passes with existing behavior unchanged.
- [x] Matched performance comparison (depends: lifetime proof).
  Acceptance: checked pooled mode, same read volume/checksums, repeated measured improvement.
  Files: transfer benchmark, runner, runner tests, protocol. Verify: Python tests and smoke/full sweep.
- [x] Handoff checkpoint (depends: measurement).
  Acceptance: source/environment/results/limitations recorded; reproducible Git bundle on Linux.
  Files: decisions, handoff, baseline, this checklist. Verify: diff checks and artifact hashes.

Verified: 85 Python tests on both hosts; 12 CUDA-ON CTests; CPU-OFF five pass/seven explicit skips;
strict UBSan; cleanup death tests; omitted-consumer-wait mutant; 152 smoke/sweep JSON hashes;
existing feedback/replay. Code checkpoint `298a197`, recovery bundle `build/pool-check/validated-pool.bundle`.
Remaining limits: CUDA memcheck launcher, real multi-GPU testing, full-model/overlap/cache integration.

## Streamed GEMV integration

- [x] Hardware/profile and CPU gate in isolated Linux clone.
- [x] NumPy-generated default-tile fixture and drift check; failing integration expectations.
- [x] SSD → registered RAM → pooled GPU → serial GEMV; prefix and failure-policy tests.
- [x] Full CPU/CUDA gates, mutation proof, review and documentation.
- [x] Complete recovery bundle transfer/checksum verification.

Code `5399b18`: 86 Python tests on both hosts; 13 CUDA-ON CTests; five CPU pass/eight CUDA skips;
strict host UBSan; missing-dependency and missing-contribution mutants rejected. No public runtime,
format or kernel change. Next boundary: validated native v1 manifest/index descriptors (HANDOFF).

## Native container integration

- [x] Python-writer/native-reader round trip and bounded metadata/SHA validation.
- [x] Negative cases: malformed JSON/index, extents, geometry, paths, dependencies and integrity.
- [x] Reuse serial GPU compute with real descriptors, all prefixes and missing optional packs.
- [x] Mac/Linux CPU, CUDA-ON, sanitizers and mutation checks.
- [x] Documentation and complete recovery-bundle checkpoint.

Code `aede20c`: 87 Python tests on both hosts; 47 container contract cases on CPU/GPU; 15 CUDA-ON
CTest passes; CPU-OFF six passes/nine explicit skips. Mac ASan/UBSan and Linux host UBSan pass;
hash, dependency and post-validation identity-check mutants all fail as intended. Public C++
RunContainerGemv has explicit prefix/shape/packet-budget validation and optional-residual stop
reasons. No v1 format change, full-model, cache, overlap or NVIDIA performance claim.
Recovery bundle: `build/container-check/validated-container.bundle`, with verified Linux copy at
`/home/ilkergalipatak/harpq-container.CnHfk1/validated-container.bundle`. No GitHub push/merge.
