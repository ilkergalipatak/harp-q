# HARP-Q implementation plans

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
