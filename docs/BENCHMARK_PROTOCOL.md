# Linux/NVIDIA benchmark protocol

No benchmark in this document is considered executed until its raw JSON metadata and summarized
result are produced on the target NVIDIA/Linux host. Mac CPU/MPS timings are functional evidence
only.

For measured status against these gates, see the [Ubuntu acceptance ledger](LINUX_ACCEPTANCE.md).

## Environment record

Run the passive profile first, then the active profile on the filesystem that will hold model
packs:

```sh
PYTHONPATH=src python -m harpq profile-host --output artifacts/host.json
PYTHONPATH=src python -m harpq profile-host --active \
  --scratch /target/nvme/harpq-scratch --output artifacts/host-active.json
```

The active command uses a dedicated temporary subdirectory and removes it after the bounded fio
run. Preserve the reports outside Git if they are large; commit only small summaries.

Every published run records GPU name and VRAM, driver, CUDA toolkit/runtime, compiler, CPU, RAM,
PCIe generation/width, NVMe device and filesystem/mount options, model checksum, HARP-Q commit,
batch size, prompt/decode lengths, cache budgets, warm-up count, and random seed.

## Microbenchmarks and gates

1. Measure pinned-host H2D with `harpq_h2d_benchmark` at the runtime's actual transfer size.
2. Measure target-filesystem sequential direct I/O with fio using the same block sizes and queue
   depth as the runtime.
3. Measure static W4 GEMV/GEMM baselines with identical shapes, batches, clocks, and warm-up.
4. Measure each progressive prefix and the fused multi-stage path against the NumPy reference.
5. Measure copy/compute overlap on separate CUDA streams with events, not host wall-time alone.

Before any runtime storage timing, the CPU direct reader must pass a functional differential
against the buffered `pread` oracle for the same canonical packets and logical CRCs. Record
`STATX_DIOALIGN`, actual offset/length/buffer alignment, queue depth, submission/completion counts,
logical bytes, physical requested bytes, and file bytes returned. Ordinary `IORING_OP_READ` into a
`PacketRing` slot is not io_uring fixed-buffer evidence. A legacy unpadded terminal tail is a
buffered-only compatibility case and must be excluded from the `O_DIRECT` denominator rather than
silently routed through buffered I/O.

Acceptance gates from the project plan:

- progressive 4-bit kernel throughput is at least 85% of the static W4 baseline;
- pinned H2D reaches at least 80% of its isolated microbenchmark;
- `O_DIRECT` runtime reads reach at least 75% of matched fio bandwidth;
- read amplification, physical bytes divided by useful packet bytes, is at most 1.2;
- every FP32 CUDA-oracle prefix satisfies
  `abs(actual - expected) <= 1e-4 + 1e-4 * abs(expected)` for each finite element. A lower-precision
  path requires its own predeclared dtype/order-specific tolerance. The FP32 fused progressive GEMV
  uses the separately declared `2e-4 + 2e-4 * abs(expected)` bound.

If a gate fails, report the value and reason; never silently relax the denominator or compare
different shapes.

For scheduler feedback, measure `critical_path_us` from storage submission until the packet is
device-ready under the lifetime-safe SSD-to-CUDA path. Label every observation with its exact
`service_class`, logical packet bytes, and physical I/O bytes; do not reuse a sample across another
class or byte bucket. Record I/O and H2D component times when their clock domains and endpoints are
well defined, but treat them as audit metadata only. Do not add the components or infer overlap
from them: report overlap separately using the event timeline required above.

### Direct-H2D correctness observations (not acceptance evidence)

`CudaDirectPackFile` now retains the registered ring through original read CQEs and H2D completion.
The native test emits `direct-h2d/host-observed-v1` samples from immediately before the first SQE
preparation through successful host observation of the completion event. Durations include CPU
polling/dispatch, CRC and destination allocation in the critical path. I/O ends after CRC and ready
wrapping; the H2D component starts after allocation, so components intentionally omit intervening
host work. They must not be interpreted as isolated device-transfer rates.

Use an existing scratch directory on the target filesystem:

```sh
HARPQ_DIRECT_IO_TEST_DIR=/target/nvme/harpq-scratch \
  build/native-cuda/native/cuda/harpq_cuda_direct_packet_io_test --json \
  > build/native-service-observations.json
PYTHONPATH=src python scripts/check_native_feedback.py build/native-service-observations.json
```

The assert-based checker must run without Python `-O`. Three completed serial reads at each of
64 KiB, 256 KiB and 1 MiB use two host slots, configured queue depth 8 (effective depth 1), 29 bytes of padding per
packet, and a fresh GPU allocation per upload. The fixture has no calibration warm-up, computes no
model, and verifies every logical byte through D2H. Its samples prove schema ingestion, exact-byte
bucket selection and deterministic replay, not percentile stability or a tuned runtime policy.
Matched fio/H2D runs at representative queue depth, preallocated device storage, and an event
timeline for overlap remain prerequisites for throughput acceptance and production feedback.

`harpq_gemv_benchmark` currently uses a benchmark-local naive static-W4 kernel with matched launch
geometry. It is useful for regression and tuning direction only: its output explicitly sets
`acceptance_evidence=false`, and it cannot satisfy the 85% gate until an optimized production or
library-parity W4 denominator is selected and documented. Before emitting a timing ratio, that
naive kernel must pass its CPU reduction-tree oracle at
`abs(actual - expected) <= 2e-5 + 2e-6 * abs(expected)`; see D-021.

## Bounded SSD/H2D sweep

The opt-in runner creates a new 256 MiB deterministic pack in a unique temporary directory on the
requested filesystem, fsyncs it, and removes only its own fixture at exit. fio receives
`--readonly --allow_file_create=0 --direct=1 --ioengine=io_uring`. No raw device, existing pack,
clock setting, cache-dropping sysctl or other user's workload is modified. fio option semantics
follow the [official fio documentation](https://fio.readthedocs.io/en/latest/fio_doc.html).

From the repository root, after the explicit CUDA-ON/io_uring-ON **Release** build and correctness
suite, run (the output directory must not exist):

```sh
.venv/bin/python scripts/benchmark_transfers.py \
  --build build/native-cuda --scratch /target/nvme/harpq-scratch \
  --output benchmarks/results/transfer-sweep
```

Add `--smoke` for one 128 KiB functional round at 64 KiB, including invalid argument/volume and
corrupt-CRC rejection checks. Smoke rates are not performance evidence. The full sweep uses
64 KiB, 256 KiB and 1 MiB payloads, 16 MiB warm-up, 256 MiB timed volume and five repetitions per
case, reversing size/method order on alternating repetitions. Report the median and full observed
range, not the best run. Methods:

- fio sequential reads at QD1 and QD8; ordinary buffers, submit/completion batches of one. Validate
  successful completion, exact read volume, zero writes and at least 90% of timed requests in the
  target depth bucket. Short warm-up runs retain the depth distribution without that threshold.
- `harpq_transfer_benchmark direct PACK BYTES WARMUP ITERATIONS`: the existing CPU direct reader,
  one ordinary aligned ring slot and QD1, with CRC and dispatch included in host wall time.
- The same executable's `bridge` mode: registered ring, QD1, per-packet GPU allocation/free and
  completion wait included. Pre/post full-payload D2H checks are outside timing; every timed read
  checks CRC. Both modes require logical=physical bytes and record SQE/CQE totals, statx alignment,
  critical-path p50/p95 and host-observed component means. Each native case has two additional
  untimed verification packets; timings include fixed harness checks and sample collection.
- Existing `harpq_h2d_benchmark`: equal payload/warm-up/timed volume, one stream with queued copies
  bracketed by CUDA events, allocation outside timing and sampled D2H verification afterward.
  It is not queue-semantics-matched to serial per-packet runtime waits.

The native QD1/fio-QD1 ratio diagnoses runtime overhead, not a raw NVMe limit. fio QD8 and queued
H2D are separate capability denominators; never divide a host-observed runtime component into the
CUDA-event denominator to claim the 80% gate. `acceptance_evidence=false` remains explicit because
this is a short, warm, synthetic baseline without model/compute overlap, cold-cache control,
production queueing or locked clocks. Read amplification of 1 only describes these fully aligned
fixtures. Preserve all command/stdout/stderr records, binary hashes, GPU snapshots and JSON hashes.

### Opt-in pooled bridge comparison

The transfer runner also accepts opt-in `--include-pooled`. This adds `bridge-pool` adjacent to
`bridge` and reverses both with the other methods on odd repetitions. `bridge-pool` has one fixed
destination and owned consumer stream created before timing; its release synchronization remains
inside the timed read loop. No compute is submitted. CRC, SQE/CQE accounting, payloads, pre/post
full D2H verification and volumes are identical to `bridge`; the runner validates the pool's exact
one-slot byte budget, zero occupied slots at the end and distinct service class. Smoke includes
corrupt-CRC rejection for the pooled path. Default runs retain the previous method set.

```sh
.venv/bin/python scripts/benchmark_transfers.py --build build/native-cuda \
  --scratch /target/nvme/harpq-scratch --output benchmarks/results/pool-sweep --include-pooled
```

Pool construction/free is amortized outside timing; fresh-path per-packet allocation/free is inside.
Report that asymmetry and the fixed VRAM reservation. This measures warm serial packet service,
not cold-start TTFT, compute overlap, a production cache or full-model throughput.

## Standalone CRC32C diagnostic

`harpq_crc32c_benchmark` measures the public CPU checksum implementation independently
of storage, CUDA, allocation and packet dispatch. After a Release build, run:

```sh
build/native-cpu/native/harpq_crc32c_benchmark
```

It tests hot buffers of 64 KiB, 256 KiB and 1 MiB in that order, with byte `i % 256`, checks each
against an independent bitwise CRC oracle, and records five trials per size. Each trial has
16 MiB warm-up and 256 MiB timed checksum volume. A changing seed and observable output prevent
loop hoisting; wall time, process CPU time, bytes/second, microseconds/packet and final checksum
are emitted as JSON. No files or devices are read or modified. `--smoke` uses one warm-up and four
timed calls per size, one trial, and is registered as a CTest correctness check. Other arguments
are rejected. An unavailable/wrapped process clock fails explicitly.

Record source revision/dirty diff, compiler and flags, binary hash, CPU/OS and concurrent load with
the raw output. Report medians and ranges, not a single best trial. This is a hot-buffer CPU
diagnostic (`acceptance_evidence=false`), not NVIDIA throughput or a storage benchmark. Compare
its per-packet cost with the direct-loop observations on the **same Linux host** before deciding
on acceleration; do not subtract independently measured times as an exact decomposition. Rerun
the unchanged end-to-end transfer sweep before and after any optimization under matched drivers
and settings, with integrity checks enabled throughout.

For the SSE4.2 comparison, build separate directories with
`-DHARPQ_FORCE_PORTABLE_CRC32C=OFF` (default; runtime CPU detection) and `=ON` (portable control).
Keep all other flags, compiler, driver, payloads and measurement settings identical. This option
changes only the native checksum backend; it never bypasses validation. Run the full CPU suite,
CUDA-ON/io_uring-ON suite, sanitizer boundary tests and corruption smoke for **both** builds before
timing. Record the mode with each artifact and retain both binary hashes. Confirm the accelerated
function is actually entered on the test host; an unsupported CPU falling back is not acceleration
evidence. The current implementation accelerates GNU-compatible x86-64 with SSE4.2 only; Mac ARM
and other targets retain the portable loop. No project-wide ISA compiler flag is added.

## Serial CUDA destination allocation diagnostic

After the explicit CUDA-ON Release build, run:

```sh
.venv/bin/python scripts/benchmark_destinations.py \
  --build build/native-cuda --output benchmarks/results/destination-sweep
```

This bounded diagnostic compares fresh `cudaMalloc/cudaFree` per packet with one destination
allocated before the trial and reused **only after H2D completion**. It uses the existing registered
host ring and its copy/event/wait path, one slot and no downstream compute. There is no SSD access,
production device pool or change to runtime ownership. Host preparation, CRC verification,
registration and reusable-buffer setup/teardown are outside each measured transaction; CRC remains
enabled. Timed intervals are host wall-clock allocation, enqueue-plus-completion-wait, free and
their containing transaction. They are not CUDA-event bandwidth or an exact decomposition of the
SSD bridge, and cannot close the H2D, SSD or model acceptance gates.

The full run tests 64 KiB, 256 KiB and 1 MiB with 16 MiB warm-up and 256 MiB timed transfer volume
per case, five repetitions, reversing size and fresh/reuse order on odd repetitions. Payload
patterns alternate. Before warm-up and after timing, two untimed transfers poison the destination,
wait for the poison operation, then verify every byte via D2H. Explicit synchronization precedes
the nonblocking copy stream because memset can be asynchronous with respect to the host; see
[CUDA synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html).
The reused destination is never freed while a copy is in flight. This says nothing about reuse
while a downstream compute consumer still owns the data.

`--smoke` runs two 64 KiB cases, one warm-up and two measured transfers, plus invalid-argument
rejection. The runner validates exact trial order, volume, allocation/free counts and timing
consistency, reports median/min/max across trials, and preserves raw commands, source status,
binary hashes and GPU snapshots. Keep the source diff/new files and hardware profile alongside
these records when testing uncommitted code. An unavailable GPU exits 77 with an explicit reason;
CUDA-ON CTest treats that as a failure, not a successful skip. No clocks or host settings change.

## V2 chunk-capacity measurement

The opt-in C8 harness compares 64 KiB, 256 KiB and 1 MiB packet caps with identical quantized
weights/input/bias, group 32 and batch one. The runtime and its 256 KiB default remain unchanged.
Questions: how does capacity affect whole-call latency, physical/logical read amplification,
packet memory and discarded optional-stage work? No model, overlap or optimized-W4 claim follows.

`harpq_chunk_benchmark CONTAINER PREFIX CAP WARMUP ITERATIONS` emits schema-v1 JSON. It selects
CUDA device zero, initializes CUDA outside startup/execution timing, measures reader construction
as `open_validate_ms` (JSON/metadata validation AND mandatory index/present-pack SHA, not pure hash
time), and reports the validated index-plus-present-pack byte count as `startup_hash_bytes`.
The synchronous public GEMV call is timed with a steady host clock, including allocation,
registration, direct reads, CRC/codec checks, H2D, compute, finite checks, D2H and cleanup. It is
not isolated kernel time. Warm-up calls and measured calls return outputs/counters for independent
Python validation outside timing. Startup metadata, host oracle and fixtures are not packet RAM.

The runner requires a new evidence directory and existing scratch directory. It creates/removes
only its own temporary fixtures, fsyncs files, preserves source/binary/fixture hashes and raw
commands, and never drops caches or changes clocks/settings. Startup is warm/uncontrolled-cache;
all present packs are scanned even when requesting a short prefix. Every output must meet
`2e-4 + 2e-4*abs(reference)` before a timing is accepted. Failed work stays in the denominators.

Full settings: shapes `129x7`, `257x4097`, `257x32769`; prefixes 1–4; two warm-up calls and three
measured calls per process, five trials with capacity order reversed on odd trials. A separate
wide-matrix case corrupts the indexed CRC of the last chunk of residual stage 1 (pack SHA remains
valid), requests prefix 4 and must roll back to prefix 1. Report each trial's median, then median
and full range across five trials; retain every sample. Smoke uses shapes `129x7`, `129x32769`,
prefixes 1/4, all three caps, one warm-up, one measured call and one trial plus the rollback case.
Smoke is correctness evidence only. No CUDA/device availability failure may become a successful skip.

```sh
python scripts/benchmark_chunks.py --build build/chunk-cuda --scratch "$PWD/build/chunk-scratch" \
  --output build/chunk-evidence/cap-smoke --smoke
python scripts/benchmark_chunks.py --build build/chunk-cuda --scratch "$PWD/build/chunk-scratch" \
  --output build/chunk-evidence/cap-sweep
```

## K9 matched weight-cache measurement

Questions: how much latency comes from per-call resource setup versus retained weights; which
tier removes SSD/H2D traffic; and when do small budgets or clearing remove that benefit?
`scripts/benchmark_weight_cache.py` compares the unchanged K8 serial v2 path, persistent zero
retention and opt-in two-tier sessions. There is no runtime/policy/kernel tuning in this experiment.
The native `harpq_weight_cache_benchmark CONTAINER` reads one bounded JSON request from stdin
and emits schema-v1 JSON. This diagnostic interface is separate from the public session API.

Fixed settings: device zero RTX 4090, explicit CUDA/io_uring ON, Release, G++ 12 CUDA host compiler,
SM89, 256 KiB packet cap, group 32, four 2-bit stages, batch one, no LLM context/KV workload.
The seven modes are serial; persistent zero; GPU-only 1/32 MiB; RAM-only 1/32 MiB; GPU 1 MiB +
RAM 32 MiB. Each tier remains below the approved 64 MiB ceiling. Full serialized A/B fixtures
also stay below 64 MiB; offline quantization/NumPy temporary memory is not that payload bound.

Full shapes are `129x7`, `257x4097`, `257x32769`, each with two distinct deterministic matrices
A/B and identical per-call inputs across modes. Inputs use coordinate-v1 with factors
`[1, -0.75, 0.5, 1.25, -1]`; bias is present on even call indices. Prefixes 1–4 each run:

- repeat: `A,A,A,A,A`;
- alternate: `A,B,A,B,A` (two warm-ups visit both matrices);
- cleared: `A,A,A,A,A`, explicitly emptying retained weights before every call, including warm-up.

The first two calls are warm-ups, the next three measured. Over-budget cases are those same
repeat/alternate traces under the 1 MiB modes (wide matrices exceed that budget even at prefix 1),
not a different input trace that would confound the comparison. Larger budgets show fit and
pressure as the working set grows. Five fresh-process trials per case rotate the seven-mode
order by trial. Full coverage is 1260 trials / 6300 calls; smoke is the tail shape, prefixes 1/4,
one warm-up/one measurement/one trial, 42 trials / 84 calls. Smoke establishes correctness only.

Native steady-clock endpoints:

- `cuda_init_ms`: context initialization, separate from construction/calls.
- `construct_ms`: serial reader construction OR cache-session construction, including mandatory
  index/present-pack SHA and, for sessions, fixed storage setup. It is not pure hashing time.
  `startup_hash_bytes` is the independently verified index-plus-pack volume. Bounded manifest
  inspection occurs before construction; there is no second pre-open/SHA pass in the native process.
- `elapsed_ms`: the synchronous public Run call through completion/owned per-call cleanup.
  JSON, NumPy verification, benchmark input construction and stats copies are outside this timer.
  Serial still reserves the actual largest packet; sessions reserve the configured capacity.
  Actual workspace/residency bytes are reported, so this baseline distinction remains visible.
- `clear_ms`: explicit Clear latency, separate from Run; zero/not applicable for serial and other
  traces. Cleared cases are not warm-cache results or cold-OS-cache measurements. Add Clear and Run
  samples when evaluating an application that explicitly clears each time.
- `teardown_ms`: session/reader destruction. Python also records full subprocess wall time,
  including startup, all warm-up/measured calls, JSON and exit; it is not per-call latency.

Every warm-up and measured output must satisfy the unchanged NumPy tolerance
`2e-4 + 2e-4*abs(reference)`. Independent per-packet policy replay checks exact source/copy/read/
commit/discard counters, both tiers' admissions/evictions, and reserved/occupied/high-water payloads.
Construction/timing fields must be finite with valid sign; warm-ups cannot enter measured medians.
Five trial medians are summarized with full min/max range; speedups are paired to the same trial's
serial and zero-retention medians. Raw samples remain available; five trials do not establish tail
latency percentiles. Zero-denominator read ratios are null, not fabricated zeros or bandwidth.

The runner creates a new evidence directory, exclusively owns/disposes temporary synthetic packs,
and preserves source/binary/fixture hashes, raw requests/results, CMake/toolchain, filesystem and
before/after GPU state. It never drops OS caches, changes clocks, stops desktop workloads or
repairs tools. Startup caching, SSD controller caching and desktop/clock variability are uncontrolled.
Failures leave their raw evidence and never become passing skips. The known device memcheck
launcher limitation is separate from these checked runtime measurements. These are synthetic
batch-one operator results, not TTFT, tokens/s, model quality or closed optimized-W4/fio/H2D gates.

```sh
python scripts/benchmark_weight_cache.py --build build/cache-cuda --scratch "$PWD/build/cache-scratch" \
  --output build/cache-evidence/k9-smoke --smoke
python scripts/benchmark_weight_cache.py --build build/cache-cuda --scratch "$PWD/build/cache-scratch" \
  --output build/cache-evidence/k9-sweep
```

## Paired cache host-latency diagnostics

`scripts/profile_weight_cache.py` compares the same source built with
`HARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF` and `ON`. Both must be explicit CUDA/io_uring ON, Release,
G++ 12 host compiler, SM89. Instrumentation is compiled out by default; no public API, kernel,
synchronization, capacity, integrity check or source-selection policy changes are permitted.
Use the commands in `SPEC_CACHE_DIAGNOSTICS.md`, including separate build/output directories.

Reuse the K9 A/B fixtures and all seven modes. Full profiling uses tail/medium/wide shapes,
prefixes 1/4, repeat/alternate/cleared traces, five trials, two warm-ups and three measured calls.
There are 630 trials / 3150 calls per build (1260 / 6300 total). OFF/ON order alternates by
trial and mode order rotates as in K9. Smoke has 42 trials / 84 calls per build. Every call uses
the independent K9 numerical, traffic, retention-policy and memory oracle before attribution.

The additive `diagnostics_enabled` field identifies the binary. Per-sample `diagnostics` is null
when compiled OFF, otherwise schema-v1 `steady-host-ns` data: available/valid/closed/exception,
bounded storage bytes, total/phase-sum/unattributed nanoseconds and fixed phase counts/durations.
The root starts at Run entry and ends after local-owner cleanup; benchmark JSON/stats copies
remain outside both root and external Run timing. Rejected/exceptional runtime calls close the
collector without throwing or masking the original error; successful benchmark samples require
a valid, closed, nonexceptional observation. Each Run resets the bounded aggregate state.

Phases are exclusive host intervals: workspace, stage seed, policy/ownership, source setup,
SSD submit/wait, host validation, RAM copy/preparation, transfer enqueue, compute/wait/finite,
finalization, and other. Scope resume does not increment entry counts. The sum including other
must equal root time exactly; no parent/child double count. External timer containment allows
only 1000 ns endpoint quantization tolerance. Raw differences are retained, never clamped.
Warm GPU hits must have zero SSD, host-validation, RAM-copy and enqueue regions. Source-region
counts are checked against the independent packet oracle, not just internally against timing sums.

This is host attribution, not kernel or DMA profiling. SSD submit/wait includes CRC/dispatch
performed within those calls. Host validation covers work outside that interval; RAM preparation
includes acquisition/publication of the existing staging lease. Compute/wait/finite can include
outstanding H2D, stream completion, D2H and CPU finite checks. Normal direct-source destruction
is in other; workspace/output-owner destruction is in finalization. Exceptional unwinds may leave
cleanup in the active region and are correctness tests, not successful throughput samples.
No resource lifetime is moved to manufacture a more convenient boundary. Existing transfer
`h2d_service_us` is not reused: a late host completion observation can include consumer execution.

Summaries report medians/ranges of trial medians and paired ON/OFF overhead ratios. A paired
median ratio >1.05 is labelled intrusive; phase shares then cannot be claimed as an accurate
breakdown of uninstrumented execution. Per-phase medians need not add to the total median;
exact containment is checked per sample. No p95/p99, speedup or causal claim follows from five
trials. Hash/provenance/failed-run evidence and clock/background-work limits follow K9 above.
An inconclusive result is retained explicitly. Optimization and GPU event timelines require a
separate scope; this diagnostic does not resolve the existing device-memcheck limitation.

Mutation recovery must rebuild the affected object, not just restore source hashes. A transferred
restoration can carry an mtime older than the mutant object. Use extraction-time mtimes (`tar -m`)
or explicitly force the affected rebuild, verify the build log, and run the active-observation gate
before evidence runs. Source equality alone does not prove the executable excludes a prior mutant.

## Borrowed validation comparison (V5–V7)

Historical experiment at `9d384fd`: both blocks failed the no-regression gate, so the delivery
runtime reverted the candidate. Use that historical source to reproduce ON/OFF; current HEAD
rejects ON explicitly. The paired runner and strict owning-path metadata remain for research.
Defer evidence archiving/transfers until timing finishes; the recorded early-confirmation transfer
is disclosed in HOST_BASELINE, with no trial exclusions or unapproved third block.

`scripts/benchmark_validation.py` compares the private default-OFF allocating control with
`HARPQ_ENABLE_BORROWED_VALIDATION=ON`. Both builds require explicit CUDA/io_uring ON, Release,
GCC/G++ 12, SM89 and diagnostics OFF. CMake settings must match except the private flag and actual
build-directory paths. Runtime-owned `cached_validation` reports the linked variant;
`validation_path` is always `owning` for serial v2. Missing/wrong variants fail validation.
The benchmark oracle requires zero dynamic validation scratch only for the borrowed cached path;
allocating cached/serial paths keep positive bounded scratch, and cached high-water cannot decrease.
This does not remove staging storage/copies or promise an allocation-free entire Run.

The runner requires clean committed source and a new output directory. It preserves source/binary
hashes, both CMake caches, hardware/compiler/filesystem snapshots, fixture metadata and every raw
trial. Source and binary hashes are checked again after timing. Run from the Linux repository root
using the commands in `tasks/plan.md`; fixtures live only in an owned temporary scratch directory.

Full: all three K9 shapes, prefixes 1–4, seven modes, three traces, five fresh-process trials,
two warm-ups and three measured calls: 2520 trials / 12600 checked calls across both variants.
Smoke: all three shapes, prefixes 1/4, all modes/traces, one trial and one warm-up/measurement:
252 trials / 504 calls total. Variant order alternates by trial; mode order rotates. Independent
NumPy/policy/traffic/memory checks include warm-ups. Construction/SHA, Clear, destruction and
process wall time are separate from the total Run endpoint. Smoke cannot authorize retention.

Primary: wide prefix-4 repeated A, RAM32. Retain opt-in only if median paired control/candidate
is >=1.05, all five primary pairs improve and no other group's paired candidate/control median
exceeds 1.05, plus all functional/allocation/ownership gates. The summary records `retain_opt_in`
or `reject`; these are engineering decisions, not significance or whole-model throughput claims.
If ambiguous, one identical full confirmation block is allowed, with both blocks preserved and
the same gates required. No selective reruns or exclusions. Default activation is separate scope.

## End-to-end model protocol

Start with Mistral-7B dense, then Mixtral-8x7B MoE. For each model use at least two constrained
GPU/host-cache budgets and compare against static quantization and an offload baseline. Report:

- time to first token (TTFT), including cold and warm cache;
- median, p95, and p99 inter-token latency;
- tokens/second after warm-up;
- physical SSD bytes/token and useful SSD bytes/token;
- H2D bytes/token and achieved bandwidth;
- copy/compute overlap ratio and deadline misses;
- VRAM, pinned RAM, ordinary RAM, and cache hit rates;
- perplexity or task metric for each realized precision policy.

For Mixtral, include router prediction accuracy, expert-prefetch hit rate, incorrect prefetch bytes,
and expert cold-start latency. Active KV cache stays off SSD. A Pareto claim requires at least one
HARP-Q point that is no worse in quality and latency and strictly better in one dimension under the
same hardware and memory budget.
