# Device-pool tasks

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
