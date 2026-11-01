# Spec: bounded cache call-latency diagnostics

Status: **approved for implementation** by the user's explicit "uygula". Implementation sequence
and verification tasks are recorded in `tasks/plan.md` and `tasks/todo.md`; this authorization is
for diagnostics, not runtime optimization. D0–D5 are complete: measured source `1f9ccf1`,
1260 total OFF/ON trials / 6300 checked calls, 22/22 CTests in each CUDA build and 152 Python tests.
Results, intrusive cases and limits are in HOST_BASELINE; recovery is in HANDOFF.
Baseline: measured source `25d5f11`, evidence/recovery `ea8721e`; D-033 remains unchanged.

## Objective and evidence

Explain where synchronous serial/zero/GPU/RAM-cache calls spend host-observed elapsed time, so
the next optimization is chosen from evidence rather than from the total-latency difference.
K9 wide prefix-4 repeat medians are 18.489 / 18.452 / 1.477 / 9.050 ms for serial, zero, GPU32
and RAM32. Construction/SHA is approximately 113 ms separately. These are synthetic operator
measurements, not LLM token latency. See `HOST_BASELINE.md` and `BENCHMARK_PROTOCOL.md`.

Source inspection identifies candidates, not measured bottlenecks:

- `cached_chunk_session.cpp` constructs a direct-I/O source for each SSD-sourced packet.
- RAM hits perform CRC, payload copying/decoding and a copy into the pinned staging slot.
- Every chunk joins its compute stream and copies rows back for a finite-output check.
- Lookup, admission, eviction, file identity checks and per-call workspace allocation remain.

`CudaPacketTransferState::Complete` records host time when completion is observed. In the session,
that observation can occur after compute has completed. Existing `h2d_service_us` must therefore
not be relabelled as pure DMA duration or subtracted from Run to infer kernel time.

Success is a checked attribution report with measured observer overhead and explicit unknowns.
No speedup is promised or required; optimizing the identified component is a separate scope.

## Scope and assumptions

- Preserve `CachedChunkSession::Run`, serial execution, file formats, default budgets, packet cap,
  all integrity checks, stage ordering/rollback, ownership, poisoning and numerical tolerances.
- Add diagnostic instrumentation only, compiled out by default. The build option is
  `HARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF`; use a separate explicit-ON build for observation.
- Use private, bounded C++ instrumentation around the actual existing paths, not a duplicate
  benchmark implementation. No Python calls, per-packet printing or filesystem writes in Run.
- Host steady-clock regions only in this slice. No added CUDA waits/events, polling, stream
  reordering or skipped validation to obtain a more convenient timing boundary.
- Retain existing pure H2D microbenchmarks as historical separate evidence, not denominators for
  this integrated workload. CUDA-event kernel/DMA attribution and an overlap timeline are deferred.

## Observation contract

Distinguish constructor, CUDA initialization, Clear, Run and destruction exactly as K9 does.
The new breakdown is limited to Run; do not turn it into a lazy-startup/SHA optimization.
Use at most 16 fixed phase categories and bounded aggregates (count and elapsed nanoseconds);
diagnostic state must occupy at most 16 KiB per active observation. No log grows with packet count.
Report that storage separately from cache payload and existing workspace counters.

Host regions should distinguish the following work where existing control flow permits:

| Category | Meaning and limitation |
| --- | --- |
| Preflight/workspace | Argument and identity checks, allocation and input/bias setup |
| Stage seed | Existing candidate initialization and its existing completion join |
| Policy/ownership | Lookup, admission, victim handling and lease bookkeeping |
| SSD source setup | Existing direct-source construction; separately identify cleanup if feasible |
| SSD submit/wait | Host time inside submit/completion, including its validation/dispatch work; not pure NVMe time |
| Host payload validation | CRC/codec and validation copies outside the SSD submit/wait region |
| RAM copying | Staging and admission payload copies; do not count GPU hits as copies |
| Transfer enqueue | CPU-side transfer setup/enqueue, not transfer completion or bandwidth |
| Compute/wait/finite | Launch through existing completion and output validation; may wait for outstanding H2D |
| Finalization | Output retrieval, return-time checks and owned cleanup within the call |
| Other/unattributed | Remaining host time; never silently distribute it to SSD, H2D or kernels |

Categories are exclusive host intervals. Parent/child intervals may not both be added to totals.
If a boundary cannot be separated without changing lifetime/order, keep the combined region and
name it honestly. Normal, optional-fallback and exceptional exits must close active regions.
The private collector must not throw during unwind or hide the original failure. Invalid/overflowed
observations are explicit diagnostic failures, never apparently valid zero timings.

Record outer elapsed time, phase sum, unattributed time and external K9-style Run timing separately.
Clock/bookkeeping overhead and caller-side interval differences are visible. Validate containment
with documented clock-resolution tolerance; never clamp an invalid negative remainder into success.
Missing observations are unavailable, not zero. On GPU-only warm calls, SSD/validation/enqueue
counts must reflect the actual absent work; a hit cannot reuse old transfer timings as new service.

## Measurement protocol and success criteria

Reuse K9 fixtures, input schedule, oracle, prefix/traffic/memory checks and bounded output handling.
Do not introduce new model weights, dependencies or a generic profiler framework.

1. Both diagnostics-OFF and ON builds pass existing CPU/CUDA correctness gates, including all
   prefixes, pressure, optional rollback and fatal failures. Every profiled benchmark call passes
   the unchanged NumPy tolerance and exact independent source/policy/counter checks.
2. Deterministic fake-clock tests prove exclusive accounting, nested-region handling, exception
   cleanup, no stale state between calls and explicit invalid-observation rejection. Mutants that
   double-count a region, lose an unwind interval or accept inconsistent totals must fail.
3. Profile the K9 tail/medium/wide shapes at prefixes 1 and 4, all seven modes, and repeat/alternate/
   cleared traces. Five fresh-process trials, two warm-up and three measured calls per case:
   630 trials / 3150 calls per build. Alternate OFF/ON order by trial; rotate modes as in K9.
   Smoke uses K9's 42 trials / 84 calls per build and is correctness evidence only.

Compare OFF versus ON total latency on identical workloads, not against historical K9 timing alone.
Report paired observer-overhead ratios and full trial-median ranges. Proposed attribution warning:
if ON median paired overhead exceeds 5%, label the result intrusive; do not claim the phase shares
are an accurate breakdown of uninstrumented execution. Reduce granularity or report inconclusive
attribution rather than hiding overhead. Small differences inside run-to-run variation are not gains.
Five trials do not establish tail percentiles, causality or production performance.

Preserve source/binary hashes, exact build flags, driver/CUDA/CPU/GPU/filesystem, inputs, warm-ups,
raw outputs and phase records in ignored artifacts. Report positive findings and inconclusive cases.
The next-step recommendation must name the measured region and its limits, not assume overlap wins.

## Commands and project structure

These commands describe the implemented interface. Select the existing locked Python interpreter
for CTest with `-DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python`.
Use an isolated Linux checkout; profile hardware and pass the CPU phase gate before CUDA changes.
The existing locked Python environment remains `/home/ilkergalipatak/projects/harp-q/.venv/bin/python`.

```sh
cmake -S . -B build/cache-diag-off -DCMAKE_BUILD_TYPE=Release \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF
cmake -S . -B build/cache-diag-on -DCMAKE_BUILD_TYPE=Release \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CACHE_DIAGNOSTICS=ON
cmake --build build/cache-diag-off -j2
cmake --build build/cache-diag-on -j2
ctest --test-dir build/cache-diag-off --output-on-failure
ctest --test-dir build/cache-diag-on --output-on-failure
make test smoke golden-check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/profile_weight_cache.py \
  --reference-build build/cache-diag-off --diagnostic-build build/cache-diag-on \
  --scratch "$PWD/build/cache-scratch" --output build/cache-evidence/diag-smoke --smoke
```

For full measurement, choose a new output directory and omit `--smoke`. Scratch must exist on
the target filesystem. Implemented locations: private native diagnostic helper/tests, existing serial/cache C++ paths,
`native/benchmarks/`, `scripts/profile_weight_cache.py`, Python validator tests under `tests/`,
and the existing benchmark protocol/host baseline/handoff documents. No public session API change.

Style follows the existing C++17/std::chrono and Python unittest/NumPy code. An actual K9 pattern
to preserve is ending the timer before copying stats or formatting output:

```cpp
const auto result = session->Run(name, x, prefix, bias);
elapsed = Elapsed(start);  // End before copying/reporting returned stats and vectors.
```

## Boundaries and approval

- Always: failing deterministic tests before behavior changes; independent numerical/accounting
  validation; explicit CUDA-ON on RTX 4090; default-OFF instrumentation; scoped commits and handoff.
- Ask first: runtime optimization, changed public interface, packet format/capacity, larger budgets,
  CUDA-event profiling, new dependencies/tools, model downloads or any host security/driver change.
- Never: remove integrity/finite checks, relax tolerances, change synchronization for measurement,
  reinterpret host-observed service as pure DMA/kernel time, page active KV to SSD, or commit
  packs/secrets/large results. No push/main merge or edits to the unrelated user AGENTS.md changes.

Known limits remain: historical `perf` sampling permission restriction and device memcheck launcher
failure. This host-clock diagnostic neither fixes those tools nor substitutes for CUDA race proof.
Existing specifications and unfinished checkpoint entries remain intact until explicitly advanced.

Scope approved. Prefetch, copy/compute overlap and real-model integration remain deferred.
