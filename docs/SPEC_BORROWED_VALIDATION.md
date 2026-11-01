# Spec: bounded borrowed-payload validation experiment

Status: **experiment completed; candidate rejected and reverted**. Scope was approved by
"Onaylıyorum devam et", implementation by "Uygula". Both full blocks pass functional checks and
the primary speedup gate, but fail the unchanged no-regression gate; see HOST_BASELINE/HANDOFF.
The protocol below is the historical experiment at `9d384fd`, not an enabled feature in current
HEAD. Current CMake rejects an ON request. Delivery/recovery completion is tracked in `tasks/todo.md`.
Measured baseline: `1f9ccf1`, diagnostic evidence/recovery `fa4cd3b`; concept-document commit
`a4996fd` changes no runtime source. Related: D-033/D-034, SPEC_WEIGHT_CACHE,
SPEC_CACHE_DIAGNOSTICS and HOST_BASELINE.

## Objective and evidence

Test whether removing temporary validation-only payload/code/scale allocations reduces synchronous
`CachedChunkSession::Run` latency without changing any validation decision or execution ordering.
This is one optimization experiment, not a new cache, quantizer, parser API or execution pipeline.

The previous RTX 4090 diagnostic measured 6.588 ms in host validation within a 9.213 ms warm
RAM32 call for the wide matrix at prefix 4. That region includes CRC, codec work and copies;
the measurement does not establish which suboperation dominates. Source inspection identifies
an experiment, not a proven speedup:

- RAM hits copy retained bytes into a temporary vector, call `DecodeStagePayload`, then copy
  the temporary into the registered transfer slot.
- SSD misses copy the ready slot into a temporary vector and call the same decoder before
  possible RAM admission.
- The owning decoder copies packed codes and constructs FP32 scale storage. These objects are
  used to validate geometry/scales, not as the GPU weight representation in these cached paths.

Success requires a measurable matched-call improvement and unchanged numerical, integrity,
traffic, policy and lifetime behavior. Reduced allocation count alone is insufficient to retain
an optimization that does not improve the selected latency metric.

## Assumptions and scope

- C++17 remains the hot path; Python/NumPy remains the independent offline oracle.
- Change only validation/materialization in cached RAM-hit and SSD-miss paths. GPU-hit behavior,
  serial v2, v1 and the public allocating decoder remain unchanged controls.
- Borrow bytes synchronously from their existing owner; no borrowed pointer survives the call,
  enters a cache entry or escapes in a result.
- Keep FP16-to-FP32 scale conversion and finite/nonnegative checks equivalent to the existing
  decoder. Bit-level shortcuts, SIMD scale validation or approximate checks are separate work.
- Keep the necessary RAM-to-pinned and SSD-to-retained-RAM copies. This is not zero-copy H2D.
- No format, packet capacity, budget, public API, CUDA kernel, synchronization or scheduler change.
- Introduce a private build experiment switch, proposed name
  `HARPQ_ENABLE_BORROWED_VALIDATION`, default OFF. OFF preserves the allocating runtime path;
  ON selects the candidate. It does not disable checks. A default change needs separate approval.

## Private validation contract

The candidate accepts a read-only byte pointer and length, expected stage and `ScaleShape`.
It returns only bounded value metadata: code byte count, scale count and validated offsets.
No public owning decoder signature changes. The private result is not a lifetime-bearing view
and is not a general-purpose authorization token for later use of mutable bytes.

For a successful call, it must not allocate heap storage or copy/materialize the payload, packed
codes or scale array. Fixed stack/local scalar state is allowed. Exception construction may
allocate; do not claim allocation-free failure handling or allocation-free entire Run.

Preserve existing checks and their order for inputs representable by the owning decoder:

1. Minimum header length and exact magic.
2. Codec version and expected stage equality.
3. Positive scale dimensions and checked multiplication.
4. Exact scale count and overflow-safe expected payload length, including rejection of trailing
   or truncated bytes.
5. Every serialized FP16 scale, including the final one, decoded and checked for finite,
   nonnegative value. Preserve the current acceptance of negative zero.
6. Caller-level chunk code geometry check before admission, publication or H2D.

Do not introduce new constraints on code bit patterns, padding or stage values that the old
decoder does not enforce. Scalar reads must remain little-endian and alignment-safe, with no
read beyond the supplied length. Null nonempty input must fail before dereference; the caller
still owns the responsibility for a real accessible allocation of that length.

Keep `StageCodecError` categories/messages for corresponding codec failures and preserve caller
error mapping. Removed temporary allocations naturally remove their `bad_alloc` failure points;
this is not a promise to reproduce allocation failure at the same instruction.

RAM CRC remains before codec validation. An internal cached-RAM CRC/codec mismatch remains fatal
and poisons the session. Optional SSD residual codec failure still discards the candidate stage
and returns the last complete prefix; base failure remains fatal. File identity checks, initial
SHA scanning, finite output checks and all consumer joins remain unchanged.

The immutable-container and single-owner-thread preconditions remain. Validate and consume the
same bytes while the original RAM entry or ready-slot lease remains live. No new concurrent-writer
or arbitrary device-memory-corruption guarantee is introduced.

## Observability and memory accounting

All existing request, SSD/H2D byte, hit, admission, eviction, prefix and failure counters retain
their definitions and must match the allocating control. In particular, required staging copies
must still be counted even when their source changes from a temporary vector to owned bytes.

`host_validation_peak_bytes` continues to mean the observed dynamic validation scratch capacity,
not the validated packet length or whole-process RAM. Successful candidate validation should not
charge removed vectors; fixed stack state and existing staging/cache reservations must not be
misreported as freed system memory. Preserve high-water semantics and disclose failure-accounting
limitations. Tests must use an explicit expected variant, not silently relax all bounds to zero.

Default-OFF latency diagnostics keep the same region labels and source-linked counts. Performance
decisions use diagnostics OFF; an optional ON run may explain attribution but cannot replace the
uninstrumented comparison. Report which validation variant produced every benchmark artifact.

## Project structure and style

Expected source areas, not an implementation task sequence:

- `native/src/stage_codec.cpp` and a narrow private header under `native/src/`: borrowed validator;
  keep `native/include/harpq/native/stage_codec.hpp` and its public decoder contract unchanged.
- `native/src/cached_chunk_session.cpp`: the two bounded call sites and truthful scratch accounting.
- Root/native CMake: explicit private experiment switch and portable tests.
- `native/tests/`: decoder differential tests, allocation proof and existing cached failure probes.
- `scripts/` and `tests/`: paired comparison using the existing K9 independent oracle and fixtures.
- `docs/BENCHMARK_PROTOCOL.md`, HOST_BASELINE and HANDOFF: protocol, retained/rejected result and
  recovery evidence. Keep the congress concept document unchanged.

Use existing two-space C++ indentation, explicit checked arithmetic and narrow RAII lifetimes.
Do not move lease owners or synchronization into new helper scopes. A representative existing
style and invariant to preserve is:

```cpp
if (Crc32c(bytes, descriptor.request.logical_bytes) != descriptor.request.expected_crc32c) {
  throw ContainerError("cached RAM CRC mismatch");
}
```

No new library, language standard, generated public binding or generic parser framework.

## Testing strategy

- Add failing deterministic tests before candidate behavior. Compare with the unchanged allocating
  decoder, Python-generated golden payloads and independent expected outcomes, not only helpers
  shared by both paths.
- Cover all 65,536 FP16 encodings, including signed zero, subnormals, finite extrema, infinities
  and NaNs; malformed headers/counts/lengths, overflow, every truncation boundary, odd alignment,
  and a late invalid scale after earlier valid scales. Count/header mutations must not cause OOB.
- Prove zero successful-path heap allocation in a narrowly scoped native test after fixture setup;
  do not count setup or exception construction as validator allocations. Use ASan/UBSan for host
  bounds/alignment checks on supported hosts.
- Reject deliberate missing-last-scale, accepted-invalid-length and skipped-RAM-CRC mutants.
  Restore source with extraction-time mtimes or forced rebuild and prove the affected object was
  recompiled; source hashes alone do not remove stale mutant binaries.
- Rerun all CPU tests on Mac/Linux and all explicit CUDA-ON tests for both validation variants.
  Cover prefixes 1–4, warm/pressure/clear traces, optional rollback, fatal corruption, poisoning,
  file changes, cache ownership and existing delayed-stage-seed regression.
- Numerical tolerance stays `2e-4 + 2e-4*abs(reference)` for fused GEMV. No skipped CUDA/direct-I/O
  gate may be reported as a pass; unsupported host tests need explicit reasons.

## Matched experiment and retain/reject rule

Before CUDA edits, establish an isolated Linux source/profile/CPU gate. Preserve the primary
Ubuntu checkout and previous measured workspaces. Use the existing locked environment; do not
repair drivers, permissions or tools as an implicit part of this experiment.

Primary endpoint: total Run latency for wide `257x32769`, prefix 4, repeated A, RAM-only 32 MiB,
with diagnostics OFF. This choice is fixed from the preceding diagnostic, before candidate results.
Compare allocating and borrowed variants from identical source/build settings except the switch.
Use the same synthetic inputs, 256 KiB packet cap, stage order and checks.

Full coverage: three K9 shapes, prefixes 1–4, seven modes and repeat/alternate/cleared traces;
five fresh-process trials per condition and variant, two warm-ups plus three measured calls.
That is 1260 trials / 6300 checked calls per variant. Alternate variant order by trial and rotate
modes. Validate every output, policy/traffic counter and variant-specific scratch value independently.
Do not misuse the existing diagnostic OFF/ON runner as a validation-variant comparison without
explicit variant-aware checks; reuse its evidence conventions and the K9 oracle, not its labels.

Proposed acceptance gate:

- Primary paired median `control_ms / candidate_ms >= 1.05`, with the candidate faster in all
  five paired trial medians. This is an engineering gate, not a statistical significance claim.
- No other condition has a paired median candidate/control ratio above 1.05. Retain all raw
  ranges, including unchanged serial/GPU-hit controls and cold/pressure regressions.
- All correctness, ownership and accounting gates pass, and the targeted validation allocation
  reduction is demonstrated separately from the latency result.

If timing is ambiguous, allow one additional identical full block, report both and require the
same gates in the confirmation block. No selective rerun or post-hoc workload exclusion. Reject
or revert the candidate if benefit remains unproven, any regression remains, or correctness fails.
Keep a short evidence ledger for rejected attempts. A successful experiment may retain the opt-in
path and allocating control; enabling it by default is outside this scope.

Startup SHA/construction, Clear, destruction and subprocess time remain separately reported.
Record CPU/GPU, driver/CUDA, compiler, filesystem, build flags, clocks/background observations,
fixtures, warm-ups and sample counts. No real-model quality, TTFT, overlap or pure-DMA claim.

## Commands

Current Mac reference command (already available):

```sh
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
```

The following build interface was implemented/tested at **historical source `9d384fd`**, then
removed on rejection. For reproduction use that source in an isolated Linux checkout, not current
HEAD, and the existing Python environment:

```sh
make test smoke golden-check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake -S . -B build/validation-cpu -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/validation-cpu -j2
ctest --test-dir build/validation-cpu --output-on-failure
cmake -S . -B build/validation-control -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF \
  -DHARPQ_ENABLE_BORROWED_VALIDATION=OFF \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake -S . -B build/validation-candidate -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF \
  -DHARPQ_ENABLE_BORROWED_VALIDATION=ON \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/validation-control -j2
cmake --build build/validation-candidate -j2
ctest --test-dir build/validation-control --output-on-failure
ctest --test-dir build/validation-candidate --output-on-failure
```

The variant-aware paired runner and its command are defined in `tasks/plan.md`. Existing
`scripts/benchmark_weight_cache.py --help` documents the
single-build oracle runner, but sequential single-build sweeps are not the paired acceptance gate.

## Boundaries and approval

- Always: preserve CRC/SHA/codec/finite checks, prefix fallback, owners, numerical tolerance and
  independent evidence; keep performance claims restricted to the measured NVIDIA workload.
- Ask first: default activation, broader decoder/serial/v1 changes, changed public errors or format,
  scale-conversion shortcuts, new dependencies, larger budgets, host repairs or model downloads.
- Never: omit checks to win, hide scratch in another allocation, relax failing tests, change cache
  policy or synchronization, add prefetch/overlap, publish results without evidence, push/merge main,
  edit the unrelated AGENTS.md change or rewrite the congress concept document.

Scope, retain/reject gate and implementation sequence/tasks were approved and executed. The
candidate is rejected, not awaiting activation approval. Further runtime optimization requires
new scope; the prior evidence and paired research runner are preserved.
