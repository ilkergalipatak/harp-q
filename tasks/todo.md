# HARP-Q tasks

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
