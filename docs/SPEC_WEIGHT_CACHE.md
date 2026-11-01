# Spec: bounded persistent weight cache

Status: **scope and implementation plan approved** ("tamam uygula", then "devam et").
K0–K2 policy/reference components are implemented and verified (`14c059a`), as is the K3 verified-
RAM pooled-transfer bridge (`d60cd25`). K4 session construction/ownership is verified (`ebb8a5a`).
Checkpoint B is approved; K5 zero-retention Run is verified (`91298c5`, implementation `23fba88`).
K6 GPU-only retention is verified (`b5b3aee`, implementation `2b79022`): warm reuse, pressure
fallback and independent traffic/policy parity pass on RTX 4090. Checkpoint C is approved by the
explicit K7 request. K7 implements bounded ordinary-RAM retention and promotion (`dad32e1`);
verification details are in HANDOFF. K8 expands integrated adversarial proof and fixes v2 stage
initialization ordering (`0e03e8b`). The explicit RTX 4090 K9 request approves checkpoint D.
K9 (`25d5f11`) completes 1260 matched trials / 6300 checked calls; K10 evidence/recovery is in
HANDOFF and measured fit/pressure/clear results are in HOST_BASELINE. Checkpoint E awaits review;
these synthetic operator results do not close real-model performance gates. See `tasks/plan.md` and
`tasks/todo.md` for execution status; interface sections below remain the full target contract.
Baseline: C1–C9, functional source `b8f7639`, measurement tooling `f369244`, handoff `409ad2a`.
Related: `SPEC_CHUNKED_CONTAINER.md`, `FORMAT_V2.md`, D-028–D-033, `HOST_BASELINE.md`.

## Objective and assumptions

Reuse verified v2 weight packets across synchronous batch-one GEMV calls without changing the
requested precision, whole-stage commit semantics, or observable numerical contract. The user
chooses ordinary-RAM and GPU retention budgets; a matrix need not fit either budget to execute.
This is the deterministic demand-cache baseline for later adaptive scheduling, not a new quantizer
or a claim of adaptive precision, model throughput, or universally faster execution.

Approved scope assumptions:

- One immutable container, one caller-selected CUDA device and one owner thread per session.
- Retention is opt-in: GPU and ordinary-RAM cache budgets default to zero. Packet capacity remains
  256 KiB. No automatic reservation based on currently free VRAM/RAM.
- RAM cache is pageable ordinary memory. Only the single transfer slot is registered/pinned.
- No prefetch, concurrent calls, copy/compute overlap, live budget resizing or scheduler feedback.
- Keep existing serial APIs, v1/v2 formats, kernels and CLI defaults unchanged. No new dependencies.

## Scope and interface

Add a synchronous, noncopyable/nonmovable `CachedChunkSession` under `harpq::native_runtime`.
It owns its `ChunkedContainerReader`, allocations and CUDA device identity. Construction takes
the container directory, existing reader limits and `WeightCacheConfig`; it performs the existing
mandatory index/pack SHA checks. Ownership avoids borrowed-reader lifetime and cross-container
key ambiguity. Linux/CUDA support is explicit; unsupported platforms do not silently run a CPU path.

Proposed configuration fields are `packet_capacity_bytes`, `gpu_cache_bytes`, and
`ram_cache_bytes`. Construction validates alignment, integer arithmetic and allocation sizes
before reserving storage. Allocation/registration failure throws; it does not silently shrink
budgets, switch to pageable transfers or bypass integrity checks.

- `Run(matrix_id, input, prefix, bias = {})` takes the same host-vector semantics as
  `RunChunkedContainerGemv`. It returns a `CachedChunkGemvResult` containing the existing
  `ChunkedGemvResult` computation fields plus per-call cache counters and a memory snapshot.
- `ClearWeights()` synchronously empties both caches after consumer completion. Reserved storage
  remains available; cumulative counters remain unchanged. It does not reopen or rehash files.
- `Stats()` returns a value snapshot of cumulative counters and current/high-water occupancy.
- No caller-visible device pointers, streams or mutable packet bytes escape the session.

Wrong device/thread, concurrent/reentrant calls, invalid input/prefix or oversized packets are
rejected before changing cache state or submitting work. Budgets are fixed for the session;
changing them requires a new session. Destruction follows existing completion-safe ownership.

## Memory contract

Let `C` be the positive 4096-byte-aligned packet capacity, `G` the GPU retention budget and `R`
the ordinary-RAM retention budget. `G` and `R` must be nonnegative exact multiples of `C`;
zero is valid. Fixed slots charge their full capacity, even for a short packet. No compressed-size
accounting, rounding up, hidden overflow slots or unbounded request history is allowed.

| Allocation | Contract | Lifetime |
| --- | --- | --- |
| GPU retained weights | `G/C` slots, reserved payload bytes `G` | Session |
| Ordinary-RAM retained weights | `R/C` slots, reserved payload bytes `R` | Session |
| Registered host staging | One slot of `C` bytes, independent of `R` | Session |
| GPU streaming workspace | One slot of `C` bytes, independent of `G` | Session |
| Codec validation temporaries | Bounded by one packet/decoded chunk; report actual peak capacities | Call |
| Device vectors/scratch | `(columns + 2*rows + 128) * sizeof(float)` | Call |
| Host row finite-check scratch | `128 * sizeof(float)` | Call |
| Touched-pack flags | Measured byte-vector capacity, bounded by reader pack count | Call |

The cache budgets bound payload storage, **not whole-process RAM/VRAM**. Report metadata/control
storage separately where measurable; cache bookkeeping is bounded by slot count, reader metadata
by `ContainerLimits`. Caller vectors, returned output, allocator overhead, CUDA context/stream/event
resources, kernel and filesystem memory are excluded and must not be presented as budgeted payload.
In particular, retaining pooled transfers also retains their owned streams. No full decoded-weight
matrix may be kept. The mandatory workspace means zero retention budgets still execute.

Unlike the existing per-call path, which sizes staging to the requested matrix's largest packet
up to its cap, the session reserves `C` for reuse across matrices. Measurements must report this
difference. Vector/codec temporaries remain per-call in this scope; do not attribute their costs
to cache misses or claim that every runtime allocation has been removed.

K5 stats report lifetime high-water of observed call workspaces, not still-live allocations after
Run. Validation accounting observes the serialized payload and successfully returned decoded-code/
scale capacities; it does not instrument decoder-internal temporaries on a throwing decode. This
is not a whole-process peak measurement. Direct-I/O source setup also remains per packet.

K6 reuses the existing fixed-slot native policy. Its slot/key metadata and temporary admission
plans are bounded by the configured slot count and reader limits, but are not included in the
measured session/entry-array bookkeeping field. GPU occupancy is measured from retained transfer
owners; reservation still charges every full slot, including empty ones. No extra payload slot or
decoded-weight matrix is allocated. These counters do not measure total host/control overhead.

## Lookup, admission and deterministic eviction

The cache key is `(matrix_id, numeric_chunk_index, stage_index)` within the session's immutable
reader namespace. Stage indices are 0–3; public prefix counts are 1–4. Different sessions never
share entries, even for identical filenames. Cache only serialized verified payloads, not outputs.

For each demanded packet, after normal stage-availability preflight:

1. A GPU hit reuses verified device payload: no weight SSD read or weight H2D transfer.
2. Otherwise an ordinary-RAM hit copies logical payload bytes into the registered slot and
   transfers them to a retained GPU destination if admitted, or to the streaming workspace.
3. Otherwise read through existing `io_uring + O_DIRECT` into the registered slot, validate
   CRC/codec/geometry, then transfer. A successful SSD load may enter either or both caches.

Ordinary-RAM entries store logical bytes only within a full-capacity slot. Padding is not H2D
data. A RAM hit rechecks CRC/codec before use. GPU bytes are trusted after a verified successful
upload; this is not a detector for arbitrary subsequent device-memory corruption. A GPU hit uses
bounded stored geometry/offset metadata and still performs the existing finite-result check.

Each tier independently maintains **resident prefix closure per chunk**: stage `s > 0` may be
admitted only if stages `0..s-1` are resident in that same tier. Admission never fetches a missing
ancestor just to populate a cache. Missing ancestors cause retention bypass, not execution failure
or a lower precision. GPU residency does not require a duplicate RAM entry; evicting one tier
does not invalidate the other. GPU eviction drops read-only bytes, without D2H demotion.

On a miss, choose retention only after payload validation. Find sufficient eligible victim slots
before evicting anything. Protect the incoming entry's required ancestors and every active lease.
Evicting stage `s` removes its resident suffix `s..3` in that tier, preserving closure. A suffix
containing a protected/leased entry cannot be evicted. If no admissible victim set exists, bypass
retention and use the mandatory workspace; do not allocate an extra slot.

Victim ordering is lexicographic `(is_base, last_use_sequence, matrix_id_bytes, chunk_index,
stage_index)`, with residuals before bases (`is_base=0` for residuals), oldest first, unsigned
bytewise matrix IDs and numeric indices. A demand increments one session sequence counter; hits
and successful admissions use that sequence. Zero-initialized state and canonical stage/chunk
iteration make the plan deterministic; no wall clock, hash-map iteration or random tie-breaking.
Use the lowest free slot index. Sequence overflow is an explicit error before cache mutation.
When both tiers admit an SSD load, process RAM then GPU; their replacement decisions are independent.

Base entries are favored but not permanently pinned: retaining the entire base would prevent
execution under small budgets. This policy can thrash on sequential working sets larger than the
cache. Variable-sized packing, cross-chunk quality optimization and smarter admission are deferred,
not implicit promises of this baseline.

## Completion and failure semantics

Preserve current stage-major/chunk-major accumulation order, bias handling, per-chunk finite
checks and the sole matrix-wide stage commit point. A cache miss is not a precision decision.
Missing optional coverage returns the last completed prefix; optional SSD read/CRC/codec failure
discards the entire candidate stage. Required-base, file-identity, CUDA and arithmetic failures
remain fatal. Never execute a residual before its earlier stages have contributed to this call.

Cache retention and output commit are separate: valid packets used before a later optional chunk
fails may remain cached. The failing packet is never admitted. No partially updated candidate
output is returned; cached siblings cannot turn an unavailable/invalid stage into an effective
prefix. Do not negative-cache failures. Subsequent calls repeat availability/integrity checks.

Retained-file identity/size/timestamp checks run before each packet use, including GPU/RAM hits,
and for every touched pack before returning output. A detected change invalidates the session;
reopening requires a new reader and SHA verification. No per-hit full-pack hash is introduced.
The existing immutable-file precondition remains: these checks are not publisher authentication
or a hostile concurrent-writer snapshot guarantee. Initial full-pack SHA scanning still occurs.

An internal cached-RAM CRC/codec mismatch is fatal and poisons the session, rather than hiding
possible memory corruption behind SSD fallback. CUDA/arithmetic failure also poisons it; only
stats inspection and destruction remain allowed. Ordinary validation mistakes before work do not.
Destructor cleanup retains existing fail-stop behavior if safe completion cannot be established.

An in-use packet cannot be recycled, evicted or freed until **both H2D and all consumers finish**.
The existing pooled `CudaPacketTransfer::Wait()` recycles its host lease after H2D while retaining
the device lease; its destructor joins the owned consumer stream. Reuse this contract for resident
entries. H2D completion alone is not compute completion. Keep the host slot reusable while GPU
entries remain resident, and prove it with a one-host-slot/many-device-entry test.

The current pooled enqueue accepts `CudaDirectReadyPacket`, whereas RAM hits produce a
`CudaReadySlotLease`. A narrow transfer bridge must support that verified source without fake disk
statistics or external-stream ownership. It must preserve retryable ready leases on validation or
submission failure and label RAM versus direct-I/O provenance. This is an interface requirement,
not permission to weaken D-028/D-029 ownership or rewrite the existing allocating control path.

## Accounting and reproducible evidence

Every packet lookup chooses exactly one source: GPU hit, RAM hit or SSD attempt. A failed SSD
attempt still counts. Track requests, each source count/logical-byte count, successful admissions,
dependency/capacity bypasses, evictions and suffix-cascade victims per tier. Invalid calls before
execution do not increment demand counters. Report stage rollback work independently of residency.

Preserve existing computation counters' meanings: actual SSD physical/logical bytes, weight H2D
bytes, committed logical bytes and discarded work. Cached contributions count as committed logical
bytes but not SSD/H2D bytes. Add RAM-to-staging copy bytes; do not mix activation H2D with weights.
Do not sum lifetime `CudaPacketTransfer` observations again on hits. Stats provide per-call deltas
and cumulative totals, allocated/occupied/high-water slot bytes, validation peak and vector bytes.
Fatal errors remain inspectable through cumulative stats; incomplete execution is not a success.

K5 counts weight H2D logical bytes after a successful pooled enqueue, preserving the serial path's
meaning; it does not measure partial DMA traffic on a failed enqueue. Required read failures count
reported completed bytes. A final identity failure may leave completed-stage counters visible, but
returns no output and poisons the session. Conservative whole-call counter headroom is checked
before work; exhaustion poisons without partially incrementing counters.

K6 uses cumulative request count as the demand sequence; Clear preserves it. GPU-hit logical bytes
count source selection even when a subsequent identity/compute check fails. Runtime eviction
counters count victims actually released, even if the incoming upload/compute later fails;
admissions count only completed uploaded/computed packets installed in a slot. The poisoned
policy is never reused or treated as a valid replay state. Stats still report remaining payload
occupancy and actual completed/failed work. Successful call-boundary policy state/counters match
the independent oracle exactly; no production request trace is retained.

K7 applies those counters independently to RAM. GPU hits do not touch a duplicate RAM entry.
RAM-hit logical bytes count source selection before integrity checks; staging-copy bytes count
only the completed logical-byte CPU copy. CRC/codec checks occur before publication and are
outside optional disk-failure recovery. RAM admission commits after successful SSD validation,
before GPU admission/compute; that valid RAM entry survives a later GPU error in poisoned stats.
The GPU admission counter still requires successful compute. RAM victim-slot discovery and all
fallible policy validation precede its payload changes. The synchronous CPU copy needs no retained
RAM lease: the owned registered slot supplies the subsequent DMA independently.

`WeightCacheTier::ValidateClear()` is a non-mutating full preflight (held entries and revision
overflow), unlike `CanClear()`'s held-entry predicate. Session Clear validates both tiers before
mutating either, then clears policy/payloads without allocation, preserving counters/high-water.
This narrow additive interface is needed for all-or-nothing two-tier clearing; formats and existing
single-tier policy behavior are unchanged. Tests inject held entries and exhausted revisions in
either tier. Metadata remains excluded from whole-process accounting as specified above.

Report both SSD physical / SSD logical and SSD physical / committed logical ratios, with explicit
denominators. Zero-denominator ratios are unavailable, not NaN/infinity or an invented success.
The K8 test report encodes unavailable ratios as JSON `null`; production Stats still exposes raw
counters. Injected direct-I/O completion results verify reported short/failed-byte accounting, not
actual device traffic: the test overrides CQE results after the kernel completes a real read.
No prefetch occurs: prefetch and wasted-prefetch bytes are explicitly zero/disabled. Demand-loaded
entries evicted without a later hit may be counted separately, not labelled speculative traffic.

Replay comparison ignores timings but includes source selection, admissions, evictions, final
resident keys and counters. A bounded test-only trace sink may collect these events; production
must not retain an ever-growing trace in the session.

## Acceptance and test strategy

Use Python `unittest` as the independent policy/NumPy oracle and existing CTest/native harness
conventions. CPU policy tests run on Mac and Linux; CUDA integration runs on the RTX 4090 host.
New behavior requires deterministic tests before implementation and independent expected counters.

- All prefixes 1–4, biased/unbiased, row/column tails, multiple matrices and changing inputs:
  cached/zero-retention/old-serial outputs, effective prefix and stop reason must agree. NumPy
  tolerance remains `abs(error) <= 2e-4 + 2e-4*abs(reference)`; do not relax it for cache hits.
- For a fixed successful prefix with `S` distinct packets, after one complete warm-up:
  `G=S*C,R=0` must produce `S` GPU hits, zero SSD reads and zero weight H2D; `G=0,R=S*C` must
  produce `S` RAM hits, zero SSD reads and exactly the requested logical weight H2D bytes.
  With both budgets zero, read/H2D/commit counters match the serial baseline.
- Zero, one-slot and oversubscribed budgets; residual admission without ancestors; cascade eviction;
  protected ancestors; deterministic ties; alternating matrices; changing prefixes; repeated clear.
  Replaying the same trace must give identical residency and packet plans in Python and C++.
- Exact payload reservation/occupancy bounds at every event, including partial initialization and
  failure unwind. No additional payload slots or whole-matrix materialization. Test overflow and
  unaligned budgets, too-large packets and registration/allocation failures explicitly.
- Missing optional packs and early/late optional failures after some hits must preserve whole-stage
  rollback. Required-base corruption, warm-cache file mutation and poisoned-session reuse fail.
  Verify cache warmth never suppresses the file checks or changes effective precision.
- One host slot with multiple retained device entries, held-consumer eviction rejection, clear and
  destruction after completion, upload failure and wrong-device/thread calls. Fault-injection and
  sanitizers complement numerical tests; unavailable device instrumentation is reported, not passed.
- Stage initialization must finish before nonblocking packet consumers. D2D `cudaMemcpy` alone
  does not establish this dependency. Both cached and serial v2 paths join the default stream
  after each candidate seed, also completing earlier input/bias initialization. A delayed-seed
  regression covers all prefixes with zero, GPU-only, RAM-only and mixed retention budgets.
- Queued-compute interruption tests inject failure after a real kernel enqueue and require the
  owned stream to drain before vectors are freed. Clear/destruction also cover caches populated
  by real execution. These are lifetime/order checks, not device race detection or a cancellation API.
- Mutants removing dependency checks, charging logical instead of reserved bytes, double-counting
  hit transfers or bypassing rollback must be rejected by the relevant tests.

Benchmark only after correctness. Compare (a) existing per-call serial path, (b) new persistent
session with zero retention, and (c) identical session with retention. This separates lifecycle
amortization from cache reuse. Use repeated A, alternating A/B and over-budget traces, all four
prefixes, at least two nonzero budget configurations, and small/medium/wide synthetic shapes.
Keep packet capacity fixed at 256 KiB; cap fixture/cache allocations at 64 MiB per retention tier
for this experiment, reporting exact sizes. No trained-model download is part of this contract.

Record hardware/driver/CUDA/filesystem/source hashes, call sequence, actual reservations, cache
state, process/open time, warm-up and measurement settings. Retain C8's five trials, two warm-up
and three measured calls per case; report medians/ranges and all byte counters. An explicitly
emptied-cache case is separate from warm-up. Warm-cache speed is not cold-start TTFT, a fio/H2D
gate, an optimized-W4 comparison or evidence of model quality. A latency regression is reported
and investigated, not hidden; no blanket percentage speedup is promised.

## Locations, style and verification commands

Proposed source locations: `native/include/harpq/` for the session API,
`native/include/harpq/native/` and `native/src/` for portable replacement policy and ownership;
`src/harpq/` for the independent Python policy reference; `tests/`, `native/tests/` and `scripts/`
for tests/contract harnesses. Keep future measurement evidence in ignored `build/` directories
and summaries in `docs/HOST_BASELINE.md`. This document does not replace the completed C1–C9 tasks.

Follow existing C++17/CUDA types, PascalCase APIs and snake_case fields; use move-only RAII leases
internally. Example from the existing runtime's style, extended to this proposed config:

```cpp
if (config.packet_capacity_bytes == 0 || config.packet_capacity_bytes % 4096 != 0) {
  throw ContainerError("cache packet capacity must be positive and aligned");
}
```

These are future verification commands from the repository root, not tests run for this spec.
Use installed locked dependencies; no configure-time download. Cache-specific tests must be wired
into these gates once implemented, rather than claiming today's suite proves the proposed cache.

Mac reference and CPU-native gate:

```sh
make check NATIVE_CUDA=OFF NATIVE_IO_URING=OFF \
  PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
```

Ubuntu CPU and explicit CUDA gates (existing locked Linux interpreter):

```sh
mkdir -p build/cache-scratch
cmake -S . -B build/cache-cpu -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=ON \
  -DBUILD_TESTING=ON -DCMAKE_CXX_COMPILER=g++-12 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch" make check \
  NATIVE_BUILD_DIR=build/cache-cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON \
  PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake -S . -B build/cache-cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/cache-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch" \
  ctest --test-dir build/cache-cuda --output-on-failure
```

Platform-only omissions need explicit reasons. No CUDA test may silently skip in the NVIDIA-ON
evidence gate. CPU/MPS timings are never NVIDIA evidence; the unresolved CUDA memcheck launcher
failure stays visible until independently resolved.

## Boundaries and approval record

- Always: preserve stage dependencies/integrity, deterministic tests, actual byte accounting,
  lifetime-safe completion, unchanged legacy controls and up-to-date handoff.
- Ask first: dependency or format changes, automatic budget selection, resizing, eviction-policy
  changes, prefetch/overlap/scheduler integration, larger evidence runs or model downloads.
- Never: page active KV to SSD, silently lower requested precision on a cache miss, exceed payload
  budgets, commit packs/secrets/raw large results or claim whole-process memory bounds.

The user approved zero retention defaults with explicit budgets, fixed-slot per-tier prefix
closure, ordinary-RAM retention plus one pinned staging slot and serial demand-only scope.
These choices trade utilization and potential speed for an auditable baseline. The implementation
sequence and task list in `tasks/plan.md` and `tasks/todo.md` were approved by the subsequent
"devam et"; proceed incrementally through the recorded review checkpoints.
