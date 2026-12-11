# Architectural decisions

This log records decisions that affect the research contract or on-disk compatibility. “Accepted”
means the Mac reference follows the decision; it does not imply the Linux implementation or paper
claim has been validated.

## D-062 — Opt-in HQSP0001 symmetric mid-riser 2+2+2+2 + RHT-128 pack container

Status: accepted as opt-in research container (does not alter v1/v2 formats).

Addresses the risk noted in D-003 (asymmetry of `[-2, -1, 0, 1]`): `HQSP0001` stores opt-in
symmetric mid-riser `{-3, -1, +1, +3}` progressive `2+2+2+2` stages on `128 x 128` tiles with
optional orthonormal 128-point Randomized Walsh-Hadamard rotation (`RHT-128`, 64-bit seed bound
into every packet header). In `nested` mode, stage 0 (`base.pack`) holds the sole FP16 per-group
scale (`2.125 bpw`) and stages `1..3` (`refine-1..3.pack`) carry zero scale bytes (`s_k = s_0 / 4^k`,
giving exact `4.125 / 6.125 / 8.125 bpw`). Every packet is 4096-byte aligned for `O_DIRECT`,
protected by Castagnoli CRC32C (header + payload) and SHA-256 (payload + `index.bin`), and binds
its predecessor's SHA-256 (`parent_sha256`). Stage 0 executes standalone; missing or corrupted
optional residual stages cleanly fall back to the longest verified contiguous prefix in resilient
mode or raise explicitly in strict mode. Existing v1/v2 packs and `harpq.quantization` remain
byte-compatible and untouched.

## D-061 — Bind the W2 trellis to the descriptor, not to the file extension

HQTCBANK1 keeps the V4 envelope and prices, but its 4 KiB dictionary
page starts with HQTCBK01. Its distinct SHA-256 is in every frame and
the catalog. Reset the 1-bit state at each 64-weight scale group; a
missing band never changes the decode state in a different band. Never
attach original V4 residuals to a two-state parent. This is an opt-in
research decoder, not a public pack-version change. The [crossed language
test](MISTRAL_W2_TRELLIS.md) did not justify deploying it despite favorable
weight SSE. Adding [privileged selector information](MISTRAL_REFINEMENT_REGRET.md)
did not pass the predictor gate either.

## D-060 — Keep role dependencies independent and price the actual frames

The V4 up refinement and first down refinement require their **own**
parents, not each other. A missing up child triggers reranking on the
achieved activation; a missing down child keeps the paid up correction.
HQVS3201 is a separate research frame that binds a 32-channel subband
to its projection, precision, source bank and parent; it does not change
the 128×128 quantizer or reinterpret any previous format. Charge repeated
scales/padding, the separate index and each actual read. Paid rank order
must match the dense witness exactly; report unpaid rank differences.
Neither [role separation](MISTRAL_SPLIT_PURCHASE.md) nor [smaller frames](MISTRAL_SUBBAND32.md)
passed the predeclared language gates. Do not promote either to default.

## D-059 — Bind the experimental conditional-up book, do not deploy it

HQCU0001 is a weight-only calibration oracle tied to the original V4
dictionary and immutable physical bank digest, with its own size, padding,
CRC32C and SHA-256. It never reinterprets a scalar frame or silently
changes the V4 default. The [full-model comparison](MISTRAL_CONDITIONAL_UP.md)
did not justify the extra 528,384 bytes; no conditional bank was promoted.
Benchmark admission continues to use the observed peak, not just a
configured memory.max; a completed job can still be inadmissible.

## D-058 — Isolate the Mistral vector prefix from deployed scalar formats

Status: experimental, not promoted. HQV40001 is a four-weight vector
residual frame with a separately authenticated HQV4CB01 dictionary. It
does not change the HARP v2 or scalar B1-T reader. The projection, stage,
physical coordinates, dictionary and parent identity are bound; a bad or
absent purchased extension must leave the verified base executable.
The [operator replay](MISTRAL_VECTOR_PREFIX.md) passed integrity/fallback,
but calibration language did not pass the promotion rule. Existing
serving defaults and model-family gates stay unchanged.

## D-001 — Research identity

Status: accepted.

Use the name **HARP-Q: Hierarchy-Aware Residual Progressive Quantization**. Frame the project as a
joint quantization/format/scheduler/kernel study. Do not claim novelty for generic SSD offload,
progressive precision, mixed precision, or residual decomposition.

## D-002 — Mac is the semantic oracle

Status: accepted.

The NumPy implementation defines deterministic stage bytes, prefix reconstruction, progressive
linear output, distortion metrics, container validation, allocation, and scheduler replay. Mac CPU
or MPS timings are never NVIDIA evidence. Every CPU test must pass unchanged after Linux handoff.

## D-003 — Default quantization geometry

Status: accepted for format v1; subject to ablation.

Use `(out_features, in_features)` weights, `128 x 128` tiles, groups of 128 along input features,
four ordered signed-int2 stages, and FP16 scales. Edge matrices are zero-padded. The code alphabet
is two's-complement `[-2, -1, 0, 1]`, packed four values per byte.

Rationale: fixed tile/group geometry provides a clear kernel and packet contract. Risk: signed
int2 is asymmetric around zero and may be too weak for the base; compare alternate alphabets,
rotations, and group sizes without silently changing v1 files.

## D-004 — Residual is formed from decoded bytes

Status: accepted.

After each stage, compute the next residual from codes multiplied by the exact stored FP16 scales,
not higher-precision encoder-only scales. This guarantees encoder/decoder prefix agreement and
prevents hidden state from making pack replay non-reproducible.

## D-005 — Base is executable; refinements are optional

Status: accepted.

Stage zero is required, has no dependency, and must allow execution. Stage `n > 0` is optional and
depends on stage `n-1` for the same matrix. Missing residual packs fall back to the longest
available prefix. Missing base data, malformed dependency closure, or checksum failure is explicit.

## D-006 — Directory container with 4 KiB packet alignment

Status: accepted as format v1.

Use `manifest.json`, `index.bin`, `boot.pack`, `base.pack`, and `refine-n.pack`. Payload offsets are
4096-byte aligned. The binary index is header plus length-prefixed canonical JSON records. Matrix
stages use a versioned little-endian binary payload. See `FORMAT.md`.

Rationale: it is simple to inspect on Mac and maps cleanly to later direct I/O. A fixed-record index
or coalescing table may be justified by Linux data; incompatible changes require a version bump.

## D-007 — Two integrity layers

Status: accepted.

Use SHA-256 for immutable index/pack identity and CRC32C for each packet after reading. Alignment
padding is excluded from packet CRC. Do not treat checksum success as authorization or authenticity;
signed release manifests are a separate future concern.

## D-008 — Offline allocation is exact at reference scale

Status: accepted.

Model each matrix/tile ladder as dependency-closed prefix choices, then solve the multiple-choice
knapsack with a sparse Pareto dynamic program. Base packets are mandatory. Residual gain is the
non-negative reduction in a selected measured distortion metric. The reference solver favors
determinism over model-scale speed; approximation/hierarchical solvers require comparison to it.

## D-009 — Runtime scheduler models refinement cache

Status: accepted.

Assume the executable base is handled by the placement plan. Schedule residuals using gain, reuse,
importance, measured or modeled transfer cost, kernel cost, deadline, cache capacity, minimum
residency, and hysteresis. Eviction preserves dependency closure. Required requests fail loudly;
late optional requests are skipped atomically.

Logical resident bytes and physical I/O bytes are separate. A standalone direct read rounds to
alignment until coalescing metadata exists. Decisions record useful bytes, physical bytes, read
amplification, copy time, cache state, loads, evictions, skips, and scores.

## D-010 — Trace is a reproducibility artifact

Status: accepted.

Serialize scheduler config, initial cache, complete input requests, timing inputs, and decisions to
versioned JSON. Replay regenerates each decision and rejects divergence. Small deterministic traces
may be committed; large benchmark traces remain artifacts with checksums/summaries only.

## D-011 — Linux implementation target

Status: accepted.

Target one consumer NVIDIA GPU on Linux with CUDA C++/PyTorch custom ops, registered pinned memory,
`io_uring + O_DIRECT`, CUDA copy/compute streams, and event dependencies. Begin with Mistral-7B,
then Mixtral-8x7B. Multi-GPU, Windows, Apple production kernels, and a production serving control
plane are out of scope for the first six months.

## D-012 — Active KV cache does not go to SSD

Status: accepted.

The first prototype streams model weights/refinements only. Active KV cache remains in GPU/RAM.
This prevents weight-format research from being confounded by a separate latency-sensitive KV
paging problem.

## D-013 — Hardware capabilities require evidence

Status: accepted.

Passive profiling may assert CUDA only after `cuInit` and a positive device count, and io_uring only
after a successful setup syscall. O_DIRECT is filesystem-specific and remains unverified until the
bounded active fio test succeeds on the explicit scratch mount. NVIDIA performance support stays
false until CUDA code and acceptance tests exist.

## D-014 — Benchmark gates are fixed before optimization

Status: accepted.

Use the gates in `BENCHMARK_PROTOCOL.md`: ≥85% of matched static-W4 kernel throughput, ≥80% of
isolated pinned-H2D bandwidth, ≥75% of matched fio bandwidth, read amplification ≤1.2, reference
numeric agreement, and dense/MoE Pareto evidence at two memory budgets.

## D-015 — Repository is the durable context

Status: accepted.

The authoritative remote is `https://github.com/ilkergalipatak/harp-q.git`, branch `main`. Keep
requirements, rules, research state, decisions, and handoff notes in Git. Model weights, secrets,
pack files, and large benchmark outputs are ignored. If Codex task handoff fails, `HANDOFF.md` is
the bootstrap source for a new task.

## D-016 — Python remains the oracle; the runtime is native

Status: accepted.

Keep the deterministic NumPy quantizer, distortion experiments, offline allocator, pack writer,
trace simulator, model adaptation, and CLI in Python. Implement the latency-critical reader,
scheduler, cache, asynchronous I/O, and buffer/event lifetime management in C++; implement GPU
decode and linear kernels in CUDA C++. The Python and native implementations must be compared with
generated byte-level and numeric golden vectors at every supported prefix.

Use C++17 as the initial compiler floor because it is supported by the installed CUDA 12.0/GCC 12
toolchain and is compatible with the intended PyTorch extension boundary. Rust is deferred: CUDA
and PyTorch already require C++ interfaces, so adding a third native-language FFI would increase
prototype risk without accelerating the measured data path. This decision does not prevent a later
Rust serving or network control plane.

## D-017 — Native Ubuntu is the primary NVIDIA evidence host

Status: accepted.

Use the bare-metal Ubuntu 24.04 installation on the RTX 4090 workstation as the primary CUDA and
storage-development host. WSL2 remains a fallback development environment, not the source of final
NVMe, pinned-memory, cold-cache, tail-latency, or Pareto evidence. Preserve the exact host, driver,
toolkit, compiler, filesystem, and benchmark metadata with every measured claim.

The first verified host baseline is recorded in `HANDOFF.md`. GPUDirect Storage is not an initial
dependency; the portable path remains direct SSD reads into a registered pinned-RAM ring followed
by asynchronous H2D copies.

## D-018 — Native numeric agreement is declared before tuning

Status: accepted.

Require exact agreement for serialized payload bytes and materialized FP32 prefix weights. For the
correctness-first FP32 CUDA materialization plus pedantic cuBLAS SGEMM path, require every output to
be finite and satisfy
`abs(actual - expected) <= 1e-4 + 1e-4 * abs(expected)` at prefixes zero through four. The absolute
term protects values near zero and the relative term permits harmless FP32 accumulation-order
differences. The current small golden fixture happens to match exactly; zero observed error does
not tighten the declared contract.

Fused kernels that use FP16/BF16 output, tensor-core accumulation, or a different reduction order
must receive a separate documented tolerance before performance tuning. Do not relax a tolerance
after observing a failing benchmark without recording a new decision and justification.

## D-019 — The first fused decode kernel is a device-view GEMV

Status: accepted for the correctness-first CUDA slice.

For batch-one decode, expose an asynchronous CUDA launch that consumes device-resident signed-int2
code arrays and raw FP16 scale bits for a contiguous prefix of up to four stages. Accumulate input,
decoded residual weights, and output in FP32; add bias exactly once. Do not materialize an FP32
weight matrix and do not expose Python objects at the kernel boundary. The caller owns device
buffer lifetime, stream ordering, and completion; a separate owning host wrapper exists only for
differential tests and bring-up.

Because the fused block reduction and FMA order differ from the scalar/SGEMM oracle, require each
finite FP32 output to satisfy
`abs(actual - expected) <= 2e-4 + 2e-4 * abs(expected)` at prefixes zero through four. This
tolerance was fixed before throughput tuning. It does not apply to a future FP16/BF16 output path.

## D-020 — Pinned-H2D baseline uses future-ring-compatible memory

Status: accepted.

Measure the isolated H2D denominator with ordinary page-aligned host memory registered through
`cudaHostRegister`, not a pageable fallback and not `cudaHostAlloc`. This mirrors the ownership and
alignment strategy intended for the future `O_DIRECT`/`io_uring` ring. Use a nonblocking CUDA
stream, CUDA events around timed H2D copies only, bounded warm-up/iteration volumes, and a sampled
D2H checksum after the run. Registration failure is explicit.

Treat this tool as a link-level microbenchmark, never as model throughput. Runtime H2D acceptance
remains at least 80% of a size-matched run captured with the same device, driver/runtime, payload,
registration strategy, and background-load conditions.

## D-021 — The first static-W4 comparison is exploratory and oracle-checked

Status: accepted for kernel bring-up, not for the throughput acceptance gate.

The first fused-GEMV timing tool compares against a benchmark-local signed-int4 kernel with the
same output-row mapping and block-reduction geometry. Before reporting any ratio, validate that
static kernel element by element against a deterministic CPU implementation of its packing, scale
indexing, FMA lanes, warp tree, and block tree. The FP32 validation bound is fixed at
`abs(actual - expected) <= 2e-5 + 2e-6 * abs(expected)`.

Always label this denominator `exploratory_matched_naive_baseline` and emit
`acceptance_evidence=false`. It is a regression and tuning aid only; the project's 85% gate still
requires an optimized production or library-parity static-W4 implementation under matched shape,
warm-up, clocks, and measurement settings.

## D-022 — Canonical v1 packs have a zero-padded physical tail

Status: accepted; backward-compatible writer clarification.

After writing the final payload, the canonical v1 writer pads every non-empty pack with zero bytes
to the manifest's 4096-byte alignment. Packet offsets, logical lengths, index records, and packet
CRC32C values do not change. Pack size and SHA-256 include all inter-packet and terminal padding.
An empty `boot.pack` remains zero bytes.

This does not increment the format version: existing readers already accept unreferenced trailing
bytes, and new buffered readers must continue to accept legacy unpadded v1 packs. A packet is safe
for a full aligned direct read only when
`offset + align_up(logical_length, alignment) <= declared_pack_size`. A legacy terminal short tail
may use an explicit buffered compatibility path; it must never be silently presented as successful
`O_DIRECT` evidence.

## D-023 — The packet ring separates I/O geometry from allocation geometry

Status: accepted for the synchronous correctness backend.

The CPU-portable packet ring owns one contiguous allocation and move-only, generation-tagged
leases. Its only normal state path is
`free -> filling -> ready -> H2D-in-flight -> free`; cancellation may return filling/ready slots to
free, but an in-flight slot is not recycled until a completion object proves it safe. Leases share
storage ownership so destroying the facade cannot invalidate a live slot.

Format I/O alignment and host allocation alignment are distinct. The v1 I/O alignment is 4096,
while allocation alignment is at least `max(io_alignment, host_page_size)` and slot stride is
rounded to that allocation alignment. This matters on the Apple-silicon reference host, whose page
size is 16384 bytes, even though the Linux target currently uses 4096 for both.

The first `pread` backend is buffered and synchronous. It validates extents before the syscall,
retries `EINTR`/partial reads, checks CRC32C over logical bytes only, and records logical bytes,
planned physical bytes, actual file bytes, and syscall count separately. Required packet failure is
fatal; an optional residual can become explicitly unavailable, while ring-full and cancellation
remain distinct non-fallback outcomes. These results are functional evidence only, never NVMe or
overlap performance evidence.

## D-024 — CUDA registration ownership follows every slot lease

Status: accepted for the first registered-host-memory adapter.

The CUDA facade registers the ring's complete contiguous backing allocation once with
`cudaHostRegisterDefault`. Registration is exact-or-fail: there is no pageable fallback and no
silent reduction in slot count. CUDA-specific filling, ready, and in-flight leases all retain one
shared control object, so destroying the facade cannot destroy the copy stream, completion events,
host registration, or backing allocation while any slot is still observable.

The adapter owns one nonblocking H2D stream and one disable-timing completion event per slot. It
copies logical packet bytes, records the event, and exposes `MakeStreamWait` so a compute stream can
depend on that exact copy without exposing the raw copy stream. The synchronous `pread` adapter can
load directly through the registered ring and wraps the core ready lease before it leaves the CUDA
facade. Validation or enqueue failure retains the caller's ready lease; a failure after work may
have been accepted first establishes stream or device completion before returning.

Host-memory safety takes precedence over graceful recovery. If event synchronization, owned-stream
synchronization, and the captured-device synchronization fallback all fail to prove that DMA has
stopped, the process terminates rather than recycle a slot or unregister/free its backing memory.
Likewise, teardown does not free an allocation after a failed `cudaHostUnregister`. A later faulted
ring/quarantine mode may replace this fail-stop policy, but silent reuse is forbidden.

## D-025 — The first io_uring/O_DIRECT backend is a strict CPU correctness adapter

Status: accepted for the Linux CPU correctness slice.

Open immutable pack files with `O_DIRECT` and admit direct reads only when `statx` reports non-zero
`STATX_DIOALIGN` memory and offset alignment. Filesystem block size or page size may be retained as
diagnostic fallback geometry, but it is not authoritative enough to submit an `O_DIRECT` request.
Each admitted operation uses an ordinary `IORING_OP_READ` directly into an acquired, sufficiently
aligned `PacketRing` filling slot. This slice does not register fixed io_uring buffers and does not
borrow private storage from `CudaPacketRing`.

Queue depth is a hard admission bound and ring backpressure remains distinct from optional-packet
unavailability. Cancellation is cooperative: check it before submission and after completion, but
do not recycle the slot until the original CQE proves the kernel no longer owns the destination.
Short/error completions and CRC32C over logical bytes follow the buffered oracle's required-versus-
optional policy. A valid legacy v1 terminal packet whose aligned physical extent crosses its
unpadded EOF returns an explicit `buffered-only` result; the direct backend never performs a silent
buffered fallback.

`DirectPackFile` must not be live when the process calls `fork`, even with no read in flight;
destroy it before `fork` and construct a new instance after `exec`. Mapping exclusions and PID
guards are defense in depth, not fork support. Its first acceptance target is a deterministic
functional differential against
`PreadPackFile`, including cancellation, short/error completion, CRC, queue pressure, and legacy
tail policy. This is not fixed-buffer evidence, a lifetime-safe CUDA bridge, asynchronous-overlap
evidence, or an NVMe throughput claim.

Operation IDs are monotonically unique only within one `DirectPackFile`; a future multi-pack
runtime must identify an operation by both its source and ID (or introduce a process-wide allocator).
The build gate compile-links the liburing APIs used by this adapter, while the runtime capability
probe remains authoritative for the target filesystem and `IORING_OP_READ` support.

## D-026 — Scheduler trace v2 carries deterministic measured-service feedback

Status: accepted for the Python reference scheduler.

The runtime supplies completed `ServiceObservation` records to the next scheduling event; the
scheduler never samples a clock. Observations have strictly increasing sequence IDs and are kept in
exact `(service_class, logical_bytes, physical_io_bytes)` buckets. The serialized policy parameters
define a bounded rolling window, minimum sample count, and quantile; the default estimate is the
nearest-rank p95 of the current exact bucket. An explicit per-request `transfer_us` remains the
highest-precedence estimate, and a bucket below its minimum sample count uses the serialized
bandwidth/fixed-latency model. Applying observations and scheduling the event is atomic: a failed
required request rolls back cache, feedback samples, and sequence state so a retry cannot
double-count or lose the observations.

`critical_path_us`, measured from storage submission until the packet becomes device-ready, is the
only observed service value used for scoring and deadline checks. Optional `io_service_us` and
`h2d_service_us` are audit fields: they are not added together and do not imply an overlap ratio.
Every request records the estimate and its source for replay, including a hypothetical reload
estimate for a cache hit; only actually loaded packets contribute copy time or byte counters.

Trace format v2 serializes feedback configuration, request service class, ordered observations, and
the resulting transfer estimates. Trace v1 remains readable and exactly replayable under its old
modeled/explicit-cost semantics, and v1 artifacts cannot silently acquire v2 feedback fields.

## D-027 — An owning direct-I/O/CUDA bridge reports host-observed service costs

Status: accepted for the fifth correctness slice; performance acceptance remains open.

`CudaDirectPackFile` retains a private shared `CudaPacketRing` facade before constructing its
`DirectPackFile`. Reverse member destruction drains original CQEs before releasing registration.
Only this owning adapter may bind to the core ring; no public raw-core accessor is exposed.
This narrowly scoped friendship supersedes D-025's composition restriction without changing the
standalone CPU reader's lifetime contract. The original CUDA facade may move or die; each ready
or in-flight CUDA lease retains the same control independently. No extra io_uring fixed-buffer
registration or CPU copy is introduced.

The ready lease can enqueue H2D without the original facade. `CudaPacketTransfer` owns the GPU
allocation and in-flight lease, with completion proved before destination destruction. Allocation
or safely recovered enqueue errors preserve the ready lease. The existing fail-closed CUDA rule
still applies. Downstream compute is outside this ownership boundary: consumers must retain the
transfer through their own completion, and call `MakeStreamWait` before polling/waiting recycles
its event. This avoids pretending to track arbitrary external CUDA streams.

Per-packet `cudaMalloc/cudaFree` is a correctness-first limitation, not a device cache. Replace it
with bounded reusable allocations when the GPU cache is implemented; do not claim overlap or
steady-state throughput from this path.

Capture `steady_clock` immediately before preparing the first read SQE, preserving it across
short-read retries. Successful H2D event observation closes the end-to-end interval. Emit only
durations, never process-local clock epochs. `io_service_us` ends after CQE handling/CRC/wrapping;
`h2d_service_us` begins after destination allocation and ends at host-observed event completion.
The gap, including allocation and caller dispatch delay, remains in `critical_path_us`. These are
conservative host-observed costs, not device-event bandwidth measurements. Failed/cancelled or
abandoned transfers emit no success observation. `physical_io_bytes` counts successful CQE bytes.

Use service class `direct-h2d/host-observed-v1`; the caller assigns globally ordered sequence IDs
when exporting to D-026's schema, never reuses source-scoped operation IDs as global IDs. The
native fixture emits nine samples for schema/p95/replay checks only. Production feedback requires
representative queueing/warm-up and matched fio/H2D measurements. Pack v1 and trace v2 are unchanged.

## D-028 — Runtime-selected SSE4.2 CRC32C preserves the portable checksum contract

Status: accepted for the scoped CPU checksum optimization; production acceptance remains open.

The isolated post-reboot CPU probe measured approximately 1.538 ms per 1 MiB checksum, making
the portable byte-table loop a substantial software cost. Add one private x86-64 implementation
using eight-byte CRC32C instructions and byte tails. Preserve the public signature, arbitrary
incremental seeds, initial/final XOR, null/empty contract and every packet integrity check.
Use guarded `memcpy` loads to support unaligned data without aliasing violations or tail over-read.
The on-disk format and polynomial do not change.

Use [GCC's runtime CPU detection](https://gcc.gnu.org/onlinedocs/gcc/x86-Built-in-Functions.html)
for SSE4.2 and a function-local [target attribute](https://gcc.gnu.org/onlinedocs/gcc/x86-Attributes.html).
This keeps the caller and existing portable loop free of a global SSE requirement. CRC32C operand
intrinsics are documented in the [LLVM header reference](https://clang.llvm.org/doxygen/crc32intrin_8h_source.html).
Do not use `-march=native` or global `-msse4.2`, a mutable backend selector, or disabled checksums.
Non-GNU-compatible/non-x86-64 builds retain the original implementation.

`HARPQ_FORCE_PORTABLE_CRC32C=ON` compiles out the accelerated path for differential testing and
matched performance controls; the default is OFF, with runtime fallback. Test both builds against
the independent bitwise oracle, multi-chunk seeds, all short lengths/alignments, large boundaries,
single-bit corruption and ASan/UBSan. Keep this single-chain implementation only if the unchanged
SSD/H2D sweep improves beyond variance. Multi-stream folding, PCLMUL and ARM acceleration are not
part of this slice, nor is this a new quantization algorithm or a model-throughput claim.

Both modes passed all 11 CUDA-ON native tests, the CPU-only gate, sanitizer boundary tests and
corruption smoke on the RTX 4090 host. At 1 MiB, five-trial median CRC time fell from 1526.353 to
72.557 µs; native direct throughput rose from 0.576 to 3.126 GB/s and SSD-to-GPU from 0.534 to
2.246 GB/s. Auto-path worst trials exceeded portable-path best trials for both native modes at
every tested size. Retain the change. See `HOST_BASELINE.md` for full ranges, artifact provenance
and the sequential-variant/background-load limitations; the 64 KiB ordering effect remains.

## D-029 — Fixed packet destination pool owns the consumer stream

Status: user-approved opt-in design; implementation verification and measurements in HANDOFF.

The isolated destination diagnostic identified repeated cudaMalloc/cudaFree as a substantial
packet cost. `CudaPacketDevicePool` preallocates a fixed number of equal-capacity destinations and
one nonblocking consumer stream per slot on the current device. It never grows or allocates an
overflow slot. `TryEnqueueH2d` returns empty on exhaustion without consuming ready data; geometry,
capacity and device validation errors throw before admission. The existing allocating API remains
the control, with unchanged caller-owned downstream-compute lifetime obligations.

The existing move-only `CudaPacketTransfer` owns a pooled slot until destruction, not merely H2D
completion. Its `consumer_stream()` establishes the copy dependency and exposes the owned stream;
all pooled asynchronous consumers must use it. External-stream MakeStreamWait is rejected for this
new path. Shared backing survives pool/ring/reader facade destruction. Destruction first proves H2D
safety, then synchronizes the consumer stream before freeing occupancy. Unprovable cleanup aborts;
never put a potentially live allocation back into the pool. Owner-thread confinement, no fork or
graph capture, and caller device selection for launches are explicit constraints.

An externally supplied stream/final event would be more flexible, but a forgotten completion record
would permit premature reuse. Multiple streams require a separate completion protocol. Stream
destruction alone is not a completion proof; the explicit wait follows the
[CUDA 12 stream contract](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__STREAM.html).

Export `PacketServiceObservation::service_class_id` per observation. The allocating identifier
remains `direct-h2d/host-observed-v1`; pooled transfers use `direct-h2d-pooled/host-observed-v1`.
Both end at host-observed H2D completion, not consumer completion. Keep separate calibration buckets.
Pack v1, trace v2, quantization and kernels are unchanged. This pool is not a packet cache, eviction
policy, async-overlap engine or model integration. Full contract: `SPEC_DEVICE_POOL.md`.

## D-030 — Prove streamed GEMV serially before multi-packet scheduling

Status: implemented and verified as a private integration harness (`5399b18`), not a public runtime API.

A pooled packet's asynchronous consumers must all run on that slot's owned stream (D-029).
Combining pointers from several independent leases into a fused launch on just one stream would
not establish the other leases' compute lifetimes. The first integration therefore reads and
validates stages in order, admits one packet, and uses the existing GEMV to add that stage's
contribution to the already committed output. Two output buffers avoid undocumented bias/output
aliasing. Transfer destruction joins H2D and the consumer before committing the new prefix and
reusing storage. The kernel and wire format remain unchanged; FP32 weights are not materialized.

The private orchestrator rejects standalone/reordered residuals. Missing, cancelled, CRC-invalid
or codec-invalid optional stages stop at the last committed prefix; no dependent stage is read.
A missing, cancelled or invalid required base fails the operation. Prefix zero is only a mathematical
test control, not an executable model without a base. Backpressure preserves the ready packet and
output for retry; it is not a reason to degrade precision.

This proves functional composition only. The harness uses explicit fixture descriptors, retains
host oracle data, decodes host metadata for validation and serializes each contribution. It does
not implement a native manifest/index adapter, bounded whole-model RAM usage, tile/chunk scheduling,
an eviction cache, production fallback policy or copy/compute overlap. No quality/speed superiority
or novelty claim follows from these synthetic tests. A future fused multi-packet pipeline needs an
explicit joint completion/ownership contract; do not bypass D-029 to obtain overlap.

## D-031 — Read verified v1 containers into the serial GPU path

Status: implemented and verified (`aede20c`); container/stage versions remain 1.

`HARPQ::container` is a bounded POSIX reader for the existing Python writer, with a narrow public
descriptor API and verbatim manifest/record JSON. Keep JSON and SHA-256 implementations private:
pinned, unchanged MIT headers and licenses are listed in `native/third_party/README.md` and their
hashes are tested. No configure-time network or Python interpreter is needed by the reader itself.
Native contract tests use the locked Python/NumPy environment as an independent encoder/oracle.

Validate types, versions, canonical child names, extents, stage identities, geometry and dependency
closure before scanning pack hashes. SHA-256 is mandatory for the index and every present pack;
an absent optional pack degrades availability, but an existing hash-invalid pack fails opening.
Use retained regular-file descriptors, `openat`/`O_NOFOLLOW`, bounded metadata and 64 KiB hash
buffers. Reject duplicate JSON keys, nesting beyond 64 and integer tokens outside int64/uint64
rather than silently converting integers to doubles. These are explicit native-reader limits,
not changes to the language-neutral format. Unknown boot metadata can round-trip; execution is
limited to the progressive matrix codec.

Linux reopens retained pack inodes through `/proc/self/fd` for direct I/O. Identity/size/timestamp
checks detect subsequent in-place changes before reuse; files must still remain immutable.
This is integrity checking, not publisher authentication or a hostile-writer snapshot guarantee.
Opening scans all present pack bytes once: bounded RAM does not mean lazy startup I/O. Runtime
byte counters exclude this scan and count only stage reads. No startup-latency claim is made.

`HARPQ::container_gemv` exposes synchronous batch-one `RunContainerGemv(reader, matrix_id, input,
prefix, bias, max_packet_bytes)`. It accepts host vectors, not test metadata. Prefix must be 1–4
and within the matrix's declared stage count. The caller selects the CUDA device. One registered
host slot and one pooled GPU destination feed the unchanged D-030 serial computation; each
contribution completes before committing the prefix. Empty bias means zero. The default 64 MiB
limit bounds each packet buffer, not total RAM/VRAM: metadata, temporary codec validation, vectors
and two device outputs consume additional memory. Oversized whole-stage packets fail explicitly.

Missing optional stages stop at the last committed prefix. Optional read/CRC/codec failure reports
an invalid-residual stop; required-base, metadata and CUDA failures throw. Legacy unpadded tails
remain CPU-readable but this GPU path refuses them explicitly, with no buffered fallback. Results
report effective prefix, stop reason, physical bytes read, logical bytes applied and packet capacity.
The API does not retain an eviction cache, overlap work, connect the live scheduler, or support a
real-model adapter. Keep it as the differential baseline for a separately versioned chunking plan.

## D-032 — Opt-in v2 tile-row chunks with matrix-wide stage commit

Status: specification approved by the user ("devam"); implemented and verified through C1–C9.
Functional source `b8f7639`, matched-capacity measurement tooling `f369244`; see `HOST_BASELINE.md`.

Keep v1 semantics and its default writer unchanged. Opt-in container/index v2 identifies bounded
chunks explicitly through a matrix catalog and versioned chunk descriptors. A chunk contains one
128-row tile band and consecutive tile columns; codes are packed in local row-major order while
FP16 scales retain tile order. Reuse the v1 stage payload encoding only under the new descriptor
contract. Repacking must preserve codes/scales exactly, not repeat quantization.

Use a configurable 256 KiB default physical packet capacity, with one registered host slot and
one pooled GPU destination. This caps weight staging, not metadata, activations or total RAM/VRAM.
The cap is a starting configuration, not a performance optimum. Small row tails can exceed the
read-amplification target; measurement must include them.

Commit a stage only after every chunk completes. A failed optional chunk discards candidate output
and returns the prior matrix-wide prefix. Per-chunk mixed precision would be more adaptive, but
needs a separate numerical/quality contract and cannot be labelled as one uniform prefix. Preserve
the existing owned-stream completion rules, SHA/CRC checks and fatal-base policy. Full-pack SHA
startup scanning remains explicit; chunking alone does not provide lazy startup verification.

Alternatives deferred: full-width row strips cannot guarantee the cap for arbitrarily wide
matrices; one tile per read has excessive padding overhead; cross-row aggregation adds layout
complexity before a measured need. A full weight cache, scheduler, overlap engine and model adapter
remain out of scope. Full contract: `SPEC_CHUNKED_CONTAINER.md`. Plan/task review precedes coding.

## D-033 — Bounded demand-cache contract

Status: scope approved ("tamam uygula"); implementation plan/tasks approved ("devam et").
K0–K2 implemented (`14c059a`): independent Python oracle and portable native retention policy
match on 29 traces / 3563 events, with cross-host tests and sanitizers. K3 (`d60cd25`) adds a
verified-RAM ready-lease to pooled-GPU transfer boundary, with zero disk-service accounting and
the same owned-consumer completion contract. Producer CRC/codec verification precedes this API;
it performs neither file I/O nor codec validation. RTX 4090 regressions and host UBSan pass.
K4 (`ebb8a5a`, implementation `47183e5`) owns the verified reader, exact fixed storage and
owner-device/thread lifecycle. After checkpoint B approval, K5 (`91298c5`, implementation `23fba88`)
connects zero-retention Run to real v2 files and the unchanged GEMV kernel, with whole-stage commit,
immutable-file checks, per-call/cumulative accounting and fatal-error poisoning. K6 (`b5b3aee`,
implementation `2b79022`) adds GPU-only retention through the unchanged native policy and pooled
transfer owners. RTX 4090 proves warm zero-SSD/H2D, pressure fallback and all-prefix parity.
The subsequent explicit K7 request approves checkpoint C. K7 (`dad32e1`) adds ordinary-RAM slots
and GPU → RAM → SSD lookup. RAM admission is independent and precedes GPU admission; RAM hits
recheck CRC/codec, copy logical bytes into the one registered slot and use the K3 bridge. Internal
RAM corruption is fatal even for residuals; optional disk failure retains whole-stage rollback.
No GPU eviction demotes bytes with D2H and the RAM cache is not registered/pinned. A narrow native
`ValidateClear()` addition checks both tiers, including revision overflow, before either changes;
checking only held entries could otherwise leave a partially cleared healthy session.
K8 (`0e03e8b`) adds integrated fault/replay/accounting proof and fixes a discovered stage-seed race
in both cached and serial v2 execution. D2D `cudaMemcpy` may return before the default-stream copy
finishes; nonblocking packet consumers do not implicitly wait for it. An explicit default-stream
join after the seed establishes readiness of the candidate and prior input/bias initialization.
The delayed-seed regression failed against NumPy before this fix without changing tolerances.
This is a correctness repair, not overlap work or a new policy/API/kernel/format. Historical C8
timings precede this repair and are not current-path performance evidence. Following explicit
checkpoint D approval, K9 (`25d5f11`) compares the repaired serial, zero-retention and cached paths
without runtime tuning: 1260 trials / 6300 checked calls. Fitting GPU/RAM retention reduces warm
latency, while pressure reduces the benefit and some no-reuse cases regress. Construction/SHA
cost remains separate. HOST_BASELINE records ranges, traffic and limits; HANDOFF records recovery
and the unresolved device-instrumentation limitation. No new architecture decision is implied.
Sources: [CUDA 12.0 API synchronization](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/api-sync-behavior.html),
[stream synchronization](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/stream-sync-behavior.html).

K4 bookkeeping reports the session object and entry arrays, excluding reader and pool/ring control
allocations, allocator/CUDA overhead and caller vectors. Host page alignment is checked before
allocation so registration cannot silently round the staging slot beyond its capacity.
K5 reuses that fixed packet storage, not all runtime allocations: device vectors, validation
temporaries, touched-pack flags and direct-source setup remain per call/packet. Workspace stats
are observed lifetime peaks, not live post-call or whole-process bytes. Existing per-call serial
execution remains the control. Full contract: `SPEC_WEIGHT_CACHE.md`; D-032 semantics are unchanged.

K6 keeps a hit's transfer locally owned during compute so failure drains its consumer before call
vectors unwind. Successful misses commit residency only after upload/compute completion and host
lease recycling. Victim release waits for the owned consumer; failed replacement still records
actual evictions and poisons the session. Runtime counters, not a partially applied poisoned policy,
are the failure-accounting authority. Policy tables/keys/plan temporaries remain outside measured
bookkeeping; fixed payload reservations do not imply a whole-process memory bound.

Use a single-reader/device/thread session with independently budgeted fixed-slot GPU and
ordinary-RAM retention, both opt-in, plus one registered host and one device streaming slot.
Ordinary RAM avoids pinning the whole host cache; mandatory workspace permits execution when
neither tier can retain the base. Per-tier prefix closure and deterministic residual-first/LRU
suffix eviction preserve dependencies. Cache pressure bypasses retention, never lowers precision.

Keep whole-stage commit, immutable-file checking and completion-safe pooled ownership. Separate
output rollback from retention of already verified packets. Compare old serial, persistent-zero-
retention and cached sessions so resource-lifecycle savings are not mislabelled cache savings.

Deferred alternatives: variable-sized allocation improves utilization but complicates fragmentation
and budget proofs; cross-tier-only dependencies improve residency but complicate recovery; permanent
base pinning requires a minimum model-sized budget. Prefetch, overlap, resizing and learned/quality-
aware admission require later contracts. No format/default CLI change or trained-model download.

## D-034 — Private default-OFF host latency attribution

Status: approved by "uygula"; collector `ffdeb2f`, runtime markers/proof `259f9fe`, paired runner
`1f9ccf1`. K9 total timings do not identify a safe optimization. Add bounded private host-clock
scopes around existing Run control flow; compile them out by default and preserve all owners,
synchronization, CRC/codec/finite checks, formats and the public session API. Report exclusive
intervals with an explicit other category, fixed aggregate storage and exception-safe closure.
Existing transfer service observations can include late completion/consumer time, so they are
not reused as pure DMA duration. CUDA-event profiling and overlap are separate future scopes.

The diagnostic must pay its own measurement cost visibly: paired same-source OFF/ON trials,
independent output/traffic/memory checks, phase/source counts and a >5% median intrusion warning.
Do not claim speedup from a negative noisy observer effect. Fake-clock, mutation and active-runtime
failure tests guard attribution; source restoration after a mutant also requires an actual rebuild,
because transferred mtimes can leave a stale object despite correct source hashes. Full measured
results and the three intrusive small-workload cases are in HOST_BASELINE. This adds evidence,
not an optimization, a generic profiler framework or a replacement for device instrumentation.

## D-035 — Quality-first pretrained pilot before new scheduling

Status: accepted by the user's real-model pilot request, 2026-11-01.

Retain the tested C++/CUDA runtime and first test whether its unchanged NumPy representation
preserves useful pretrained-model quality. Start with TinyLlama-1.1B and reconstructed FP16
PyTorch execution as an independent quality control; this is not a production backend decision.
Keep actual encoded bytes separate from dense runtime VRAM/latency. Strong calibrated baselines,
7B evaluation and native pack-consuming inference remain necessary before any Pareto claim.
Whole-stage completion-aware scheduling is a later research hypothesis, not a novelty assertion.
This avoids spending on complex scheduling before establishing the representation's quality.
No dependency/format/runtime default changes; isolated optional research dependencies only.

## D-036 — Opt-in, same-format joint prefix calibration

Status: user-approved calibration follow-on, 2026-11-03; experimental, not a default change.

P0 low-bit loss is first investigated without changing the format or native kernel. Fit the
first two residual code arrays and stored FP16 scales together, with a small base-prefix term
and a protected prefix2 objective. Keep an unweighted ablation and a diagonal teacher-input
energy candidate so their effects can be distinguished. Refit the remaining two stages with
the old fitter. This preserves tile/group geometry, positive scales and progressive dependencies;
no new inference-side calibration state is introduced.

Freeze the coefficient, iterations, initializations, train-only statistics, two evaluation
subsets and success thresholds before measurement. Local distortion improvement is not a PPL
guarantee, and finite base execution is not evidence that 2-bit quality is useful. The diagonal
proxy is not full Hessian/GPTQ compensation. Wider representation changes and default promotion
require a later explicit decision, even if this pilot passes. All experimental candidates and
unfavorable prefix/baseline results remain recoverable. Protocol: `SPEC_CALIBRATION_PILOT.md`;
diagnosis and measured decision: `CALIBRATION_PILOT.md`.

Outcome: the frozen C1 gate passes on RTX4090 (p2 PPL reductions 33.47% / 34.10%, p4 within 5%
of FP16, same physical/logical bytes). Retain experimentally only: RTN4 is still better and
p1 is not useful. No default promotion, native performance or novelty claim is authorized.

## D-037 — Matched calibration with original GPTQ and a separate grid control

Status: accepted by explicit user approval, 2026-11-03; B1 complete, quality triage failed.

Keep the C1 fitter and measure its remaining quality gap before introducing another quantizer.
Use unchanged original GPTQ core/quantizer at a pinned commit, with a narrow tested wrapper for
the installed Transformers model API. Preserve its FP32 affine grid and FP16 output weights;
rounding its scales to HARP-Q's FP16 format would change the baseline. A grid-matched RTN control
separates grid effects from the combined GPTQ compensation/ordering effect, without claiming a
complete causal ablation. Retain the older symmetric FP16-scale RTN as a separate condition.

Three identical-budget train samples are shared across methods, not three independent test
corpora. Freeze all candidate artifacts before held-out scoring. Dense replay artifacts are
permitted for quality only; their file size is not physical W4 storage. HARP-Q uses real v2 packs.
No dependency, format, native implementation or runtime default changes are required. The MoE
question is answered as future research feasibility; it does not replace this dense experiment.

Outcome: all20 conditions and independent audits complete. HARP-Q p2 misses the same-seed
GPTQ and grid-RTN5% gates; p4/FP16 and symmetric-RTN checks pass. Preserve all results and
the unchanged opt-in/default boundary. Details: `W4_BASELINE_PILOT.md`. Read-only analysis
of existing train diagnostics is in `REPRESENTATION_DIAGNOSIS.md`; it does not alter this
experiment's settings or constitute a new quality run.

## D-038 — Keep read eligibility separate from language quality

Status: accepted for the pinned Mistral research pilot, 2026-11-25.

The live runner only considers precision profiles explicitly supplied by the caller.
From those it chooses the most promoted profile that fits the aligned direct-read budget
at the start of the forward. It uses occupied native slots, not reserved capacity.
If no eligible profile fits, it stops before that forward; there is no hidden W4 fallback.
This backend models only empty or fully occupied disjoint 256/256 MiB base caches on the
pinned manifest, not arbitrary cache policies or hardware.

More third-stage packets are not a language-quality ordering: an eight-block promotion
scored worse than W4. Keep this negative arm in research records. The allowlist does
not certify the included profiles, particularly under changing precision and historical KV.
Do not rank or select future profiles using this test split. No format or default session
change. See [experiment and independent reference](MISTRAL_MIXED_PREFIX.md).

## D-039 — Reuse a verified packet across bounded causal prompt rows

Status: accepted, opt-in native research path, 2026-11-25.

Keep one session traversal and one matrix-stage transaction for up to eight
contiguous token rows requesting the same precision. Extend the existing
CUDA grid over tokens; do not stage an entire layer or dequantize the model.
The activation workspace grows with rows; the weight slot does not. Keep
the old scalar ABI. Missing/bad optional stages roll all rows back together.
Cut a span *before* an unobserved precision decision, even if this leaves
room in the tile. A persistent KV cache is an input to each new span, never
SSD storage. This reduces actual prefill transfers even at zero retention;
replaying a projection once per token in a larger cache would not provide
that property. No format or default precision change; see [tests and limits](PACKET_PREFILL.md).

## D-040 — Pack immutable selected bases into ordinary RAM on first demand

Status: accepted as opt-in, 2026-11-25. Keep fixed slots for dynamic eviction,
GPU retention and the pinned transfer ring. Only the statically ranked RAM bases
have known lifetime and byte size: assign nonoverlapping 64-byte-rounded spans
at open, populate on first validated use, clear their resident bits together.
This avoids fragmentation and moving live packets without changing disk layout
or checksum/rollback semantics. No speculation, eviction or prefetch in this
tier. This saves SSD bytes, not GPU upload bytes; see [measured trade-off](COMPACT_RAM.md).

## D-041 — Reuse one direct source only within a verified matrix stage

Status: accepted, opt-in, 2026-11-25. Use the v2 reader's single canonical
pack per stage to bound file and io_uring lifetime. Reopen on first miss of
the next stage; never hold a source across requests or model sessions.
Preserve the pack identity check on every use. Keeping all packs open or
submitting speculative packets is not necessary for this result. [Gate and limits](STAGE_SOURCE_REUSE.md).

## D-042 — Dispatch verified packets from actual expert rows, not a guessed router

Accepted for the controlled top-2 block. Keep the installed model's routing,
weight normalization and combination on GPU; replace only expert linear layers.
Empty expert batches must return without opening a direct source or requesting
a single packet. A nonempty batch uses at most eight rows per projection.
This makes forward selection measurable without changing model semantics or
assuming the next expert can be predicted. The global open-time pack SHA scan
is still mandatory; this decision applies to forward demand, not boot I/O or
pretrained Mixtral accuracy. [Evidence and negative control](MOE_ROUTING_PILOT.md).

## D-043 — Scope verification to the selected expert, not the entire MoE

Accepted for the opt-in routed experiment; the ordinary v2 reader remains
unchanged. Package each expert's three projections in its own complete v2
container. The pinned top-level catalog binds each local manifest. Reuse
the existing verified reader rather than bypassing pack hashing. Open on
first nonempty projection only, and keep at most two sessions with zero
weight retention in this pilot. Eviction can therefore require another
full expert hash scan. The [cold first-use comparison](LAZY_EXPERT_PACKS.md)
measures both the deferred scan and actual weight reads, not merely boot.

## D-044 — Distinguish block correctness from quantization-induced expert changes

Run three offline processes on the same four embedding rows: native progressive
3+1 with GPU KV, dense decoded four-position causal attention, and an original
unquantized checkpoint block. Exact ordered top-2 plus hidden/router/KV tolerance
gate the native vs packed comparison. Changed expert choices vs the original are
reported rather than treated as a kernel bug. Require pinned official weights
for any pretrained label; a reduced-size full-block fixture tests the path
but cannot establish Mixtral quality. [Protocol](MIXTRAL_CHECKPOINT_BLOCK.md).

## D-045 — Reuse exact scalar conversions, never packet validation outcomes

Keep the scalar decoder as the default. Opt-in builds may store the results
of the same conversion for all 65,536 FP16 inputs in a 256 KiB immutable
host table. Still verify CRC, geometry, finiteness and sign on every normal
packet read. This table is not cache admission or an authorization to reuse
packet content. The [exhaustive and matched model gates](SCALE_TABLE.md)
passed; this decision does not enable the rejected borrowed-buffer experiment.

## D-046 — Share bounded projection rows, not autoregressive histories

As measured in the [two-request experiment](INDEPENDENT_REQUESTS.md), the offline
generator may share a projection across bounded, equal-length independent
requests, never mixing their attention histories. Default generation is
unchanged; no claim is made about a general serving scheduler.

## D-047 — Bound requested weight reads, not an estimated token cost

Offer an optional aligned-byte allowance per complete forward. For zero or
selective base retention, quote complete uniform prefixes from the open
catalog and actual resident base extents. Pick only among explicitly eligible
prefixes. Independently charge each SSD miss *before* source open/submission;
do not refund failed reads. This protects the bound even if an estimator is
wrong. Do not attribute startup scans or all device traffic to this ledger,
or count one shared group forward multiple times. The calibrated mixed-block
research controller is a separate experiment. [Contract and evidence](ALIGNED_READ_LIMIT.md).

## D-048 — Group contiguous misses, never stage or cache boundaries

Offer opt-in four-slot direct READV only under zero or static base retention.
Cap a submission at four packets/1 MiB, precharge its entire physical extent,
retain per-packet CRC/codec checks and stage-atomic output. No new pack
format or GPU payload reservation. Missing/corrupt residuals still permit a
lower precision result. Do not read across cache hits to manufacture larger
requests. Keep single reads as default. [Evidence and limits](NATIVE_EXTENTS.md).

## D-049 — Authenticate physical chunks on demand only under an external pin

Keep eager v2 as the default, including its rejection of a present but
corrupted, unused residual at open. Opt-in readers accept a caller-pinned
SHA-256 of a separate `demand.sha256` table; do not infer trust from a file
in the model directory. The 44-byte little-endian header is `<8s32sI>`:
`HQSHA001`, SHA-256 of the exact manifest bytes (which pin the index), then
the index record count. Each following 32-byte digest covers one complete
aligned physical extent, in index order. Sealing verifies pack hashes and
requires complete, gapless coverage. An old v2 package needs no rewrite.

Hash on each actual read before publishing to any cache or GPU; preserve CRC
and codec checks. A bad required base is fatal; a bad optional stage cannot
contribute to the result. The application can reject a lower effective prefix.
This saves the initial scan, not all other startup I/O. SHA per read has a
decode cost. Caching a verification bit for reread bytes would not provide
the same assurance. This is not a signature, an anti-rollback mechanism, or
protection against a compromised runtime. See [experiment](LAZY_OPEN_GATE.md).

## D-050 — Bind demand verification to routed groups, without opening every expert

Status: opt-in research implementation; the stage-source default is unchanged.

For a packaged Mixtral block, offline sealing binds nine existing D-049
table pins (attention plus eight named experts) to the exact outer block
receipt in one small external index. Inference receives the trusted index
digest separately. Do not discover a table and then trust its own hash;
do not touch an inactive expert to construct this mapping. On the first
actual route, the group-local manifest check and native packet authentication
still apply. The two-live-expert LRU is unchanged; eviction does not grant
future reads an exemption from verification. Missing optional stages still
fall back; a missing base is fatal to the selected projection. The v2 pack
format is unchanged. [Validation protocol and threat boundary](MOE_DEMAND_OPEN.md).

## D-051 — Keep verified second-stage host retention optional

Status: accepted for the measured Mistral profile; not a serving default.

In verified compact-extent sessions, allocate no additional host or device
cache budget. Give every base packet priority; only otherwise spare host
space may retain an ordered second-stage packet, after successful completion
of its matrix stage. Do not credit that packet for W2, move active KV to
disk, change the v2 format, or assume a RAM hit avoids H2D. The base-only
path remains the control. Making residual retention automatic was rejected:
it increased occupied host memory and first-token latency at 4 GiB, and
had no spare slots at 2 GiB. [Matched traffic, output and timing](SECOND_STAGE_RAM.md#rtx-4090-sonucu).

## D-052 — Group verified tokens only when the complete read budget preserves precision

Status: accepted for the opt-in repaired Mistral second-stage-RAM profile.

One packet pass may serve the actual history token and up to three past-text
proposals. Admit a group only if the prior pass completed without fallback,
packet quotes are unchanged, and one through four input rows plus the full
streamed head all select the same ordinary precision. The cheaper MLP split
cannot justify a group that would not admit ordinary W6. Keep real read
charges, target greedy verification and GPU KV rollback; do not publish a
guess or skip its cost on rejection. Fixed precision, ordinary promotion and
other direct-row profiles retain their old restrictions. [Boundary and actual
traffic controls](JOINT_HISTORY.md). This is not a routing policy for MoE.

## D-053 — Authenticate on cache miss without changing expert placement or read granularity

Status: accepted as an opt-in research mode, not a new default.

The two-session routed decoder can use `--opening demand-stage` with D-050's
external nine-group pin. Use the existing single registered slot and reused
stage source; retain the same all-stage LRU. Do not turn on extent coalescing
or change cache placement as a side effect of choosing an integrity policy.
Authenticate each actual read before publishing it. A GPU cache hit reuses
previously accepted bytes, not permission to trust new bytes from disk.
Whole-pack scanning remains available, with its different detection time
for corruption of an unused residual. No pack rewrite or default change.
[Matched transfer, integrity and timing evidence](EXPERT_PACKET_AUTH.md).

## D-054 — Enroll verified HQKA frames without changing runtime defaults

HQAT0001 is an optional publisher-side companion, not a replacement for the
HQKA manifest/frame format. Only trusted offline enrollment over a complete
validated package can establish the table pin. Bind its version, manifest,
ordered decoder inventory and every aligned file chunk; validate demanded
bytes and dependencies before releasing an immutable body. No sidecar is
needed by existing readers. A missing optional residual may still stop at a
valid prefix; a bad proof is not equivalent to a missing residual. This
amortizes setup across requests without preloading future weights. Do not
promote it by default: the [cold-request experiment](MISTRAL_K_ATTEST.md)
passed the internal gate only at 4 GiB and lost to the external control.

## D-055 — Authenticate private benchmark copies before guest-cache eviction

On WSL/ext4, a same-size rewrite occasionally retained both observed inode
timestamps. A matching inode receipt cannot prove matching contents.
Hash private copies against the frozen source digest before eviction. Sample
the initial residency before hashing; after eviction check identities and
residency without reading payload bytes. This is untimed preparation for
both arms. It establishes a **guest page-cache cold** condition, not a cold
drive or host cache. Past timing receipts remain historical and unchanged.

## D-056 — Version the RTN8-exact Granite prefix format separately

`HQRG3201` is an opt-in experimental 128-row stripe container with signed
group32 RTN8 magnitudes split across four ordered 2-bit stages. Its larger
base also contains FP16 scales. Retain HQRA0001 and HARP pack v2 unchanged:
an existing stage must never be reinterpreted with the other decoder.
Each aligned frame binds matrix identity, position, shape/column width,
ordinal, parent frame SHA, payload SHA and CRC32C. Pin the complete stage
file and manifest. A missing optional suffix falls back to the last complete
prefix; corruption is an error, not a missing file. The shared BF16 core
is independently pinned. For the [qualification and limitations](GRANITE_RTN_MIXED.md),
the physical worker may not mount any original expert weights.

## D-057 — Separate matched-history clocks from autonomous generation evidence

Status: accepted (evidence contract; no new on-disk format).

Use identical sealed token histories when comparing two physical readers:
otherwise one changed early prediction can change every later expert and
invalidate a paired systems comparison. Such a clock may establish faster
execution of those forwards, **not** that the bounded worker generated the
continuation autonomously. For the latter claim, mount prompt IDs only,
select each new ID from the worker's own logits, and audit all consumed IDs
and first-argmax choices against the raw rows. Keep the two archives and
their claims separate. See [clock](GRANITE_CONTEXT32.md) and
[prompt-only gate](GRANITE_SELF_FEED.md).

## D-058 — Version `HQSP0002` for matched-block `RHT-g` (`group_size in {32, 64, 128}`) while preserving `HQSP0001` v1 compatibility

Status: accepted (versioned on-disk extension; strict backward compatibility).

`HQSP0002` (format version `2`) extends the 4096-byte-aligned, SSE4.2 CRC32C-authenticated
symmetric mid-riser `2+2+2+2` pack container (`HQSP0001`, version `1`) to support finer
quantization group sizes `group_size ∈ {32, 64, 128}` paired with a **matched-block**
Randomized Hadamard Transform (`RHT-g`, block size equal to `group_size`):

- **Why matched-block `RHT-g`:** Empirical G65/G65-B sweeps on compact `<3B` models
  (`Qwen3-1.7B`, `Qwen2.5-3B`) proved that shrinking quantization groups to `g=32` under
  `RHT-128` smears outliers across four 32-element sub-groups (`26.96` PPL), while dropping
  rotation (`unrot g=32 asym`) leaves outliers heavy-tailed (`28.80` PPL). Matching `RHT-32`
  to `g=32` contains outliers inside each quantized group, beats `Colibri Q4_K_M` on live
  `Qwen3-1.7B` (`down_v_p3`: `26.0431` vs `26.5705`, `-1.98%` PPL, `+17.8%` faster) and beats
  `BF16` at `p3` (`25.3857` vs `25.5047`, `-0.47%`), AND runs on GPU via 5 register-only
  `__shfl_xor_sync` warp instructions with zero shared memory.
- **On-disk wire compatibility:** The existing 2-byte `uint16` `reserved` field inside the
  64-byte `HQSP` packet header stores `group_size` for `HQSP0002` (`version == 2`), while
  `group_size == 128` continues emitting exact `HQSP0001` (`version == 1`) headers unchanged.
  Readers accept both `HQSP0001` (defaulting `group_size = 128`) and `HQSP0002`, reject
  unknown magic/version/group sizes fail-closed, preserve 4096-byte alignment, CRC32C
  integrity, and stage-0 executability, and never reinterpret one codec with another.
- **Native & CUDA parity:** C++17 (`FwhtBlockInPlace`, `RhtForward`/`RhtInverse`) and Ada
  `sm_89` CUDA (`LaunchSymmetricProgressiveGemvPreRotatedF16` + additive `*_g_f16_cuda` C ABI)
  must match the NumPy reference at every supported prefix `p1..p4` and `group_size ∈ {32, 64, 128}`.
  See [G64–G67 Result](G64_G67_SURPASSING_COLIBRI_RESULT.md).

## D-059 — Zero-Host-RAM-Mirror Streaming Containers (`HQMOE001` / `HQDN0001`) and Zero-Byte RMSNorm Outlier Folding

Status: accepted (opt-in pure C++17/CUDA small-PC streaming formats; existing `HQSP0001`/`HQSP0002` untouched).

To fulfill HARP-Q's core small-PC thesis (running `30B–70B+` models when both GPU VRAM and Host
System RAM are tightly constrained, eliminating the `17+ GB` pinned Host-RAM mirror observed in
upstream `Colibri`), G68 and G69 introduce two 4096-byte-aligned, SSE4.2 CRC32C-authenticated
standalone streaming pack layouts consumed by zero-Python/zero-PyTorch/zero-cuBLAS C++17/CUDA
runtimes (`native/tools/harpq_run_moe.cu`, `native/tools/harpq_run_dense_stream.cu`):

- **On-disk demand-read embeddings (`token_embd_f16.bin`):** Embedding rows are stored at exact
  4096-byte multiples (`hidden * 2 ∈ {4096, 8192, 16384}` B) and read 1 sector per token via
  aligned `pread`, consuming `0 MB` VRAM and `0 MB` Host RAM (saving `622 MB` on `Qwen3-30B` and
  `2.00 GB` on `DeepSeek-R1-70B`).
- **Separated progressive stage files (`HQMOE001` `experts_s0/s1/s2.bin` & `HQDN0001` `layers_s0/s1.bin`):**
  Every per-expert or per-layer packet carries a 64-byte header with its stage ordinal and hardware
  SSE4.2 CRC32C checksum, padded to 4096 bytes for direct `O_DIRECT` transfers through a small
  fixed staging buffer (`Host Peak RSS = 0.172–0.346 GB`). Stage `0` (`p1`) is always sufficient to
  execute; a corrupted optional refinement packet (`s1`/`s2`) fails its CRC32C check and falls back
  cleanly to the verified lower prefix without crashing (`tamper_resilience_ok = true`).
- **Offline zero-byte RMSNorm outlier folding (`pack_dense_llama_gguf_to_hqsp.py`):** On deep
  Llama-3 models (`n_layers >= 40`) where a layer's `RMSNorm` vector contains extreme
  anti-correlated near-zero channels (`min(|norm_w|) < 1e-3`, e.g. `DeepSeek-R1-70B` `L0` & `L33`
  with `W = +91.516, norm_w = -1.1e-5`), the packer folds `W_eff = W * norm_w` and stores
  `norm_w_eff = 1.0`. This exact identity adds zero disk or VRAM bytes, collapses block scales by
  `310×–4,844×`, and restores fluent 4-bit `p2` generation on `70.6B` models down to `2.95 GB`
  VRAM + `0.346 GB` Host RAM (`3.30 GB` combined). Verified by
  `tests/test_small_pc_streaming_helpers.py` and [G68–G69 Result](G68_G69_SMALL_PC_GIANT_MODELS_RESULT.md).

## D-060 — Model-Agnostic Dense Fast Streaming: Concurrent GF(2) CRC32C Pipelining, Lossless Amortization, and `HQDN0002` Output-Rotated Exact-Sector Per-Neuron `io_uring`

Status: accepted (opt-in pure C++17/CUDA dense streaming format `HQDN0002` + `HQDN0001` runtime upgrades; existing `HQSP0001`/`HQSP0002`/`HQMOE001`/`HQDN0001` formats untouched and backward-compatible).

To break the `35.30 GB/token` dense SSD bandwidth wall observed on `DeepSeek-R1-Distill-Llama-70B` (`70.6B`, `141.1 GB` BF16) in G69 without retraining, without calibration data, and without reintroducing a Host-RAM mirror (`Host Peak RSS <= 0.54 GB`), G70 and G71 adopt four verified mechanisms:

- **Concurrent `s0+s1` `O_DIRECT` + exact GF(2) Castagnoli parallel CRC32C (`harpq_run_dense_stream.cu`):**
  Reading progressive `s0` and `s1` layer payloads concurrently and computing 4-way parallel SSE4.2
  CRC32C combined via exact GF(2) Castagnoli zero-extension matrices (`crc32c_combine_castagnoli`,
  verified bit-exact against serial CRC32C in `tests/test_small_pc_streaming_helpers.py`) raises
  effective `O_DIRECT` throughput on `DeepSeek-R1-70B` from `2.46` to `5.56 GB/s` (`2.26×`),
  preserving `4/4`–`5/5` greedy parity and 1-bit tamper resilience.
- **100% lossless zero-extra-VRAM amortization (`--spec-mode lookup`, `--parallel-batch B`):**
  Batched `B=1..256` forward execution inside the same `3.08–5.39 GB` VRAM envelope amortizes the
  `35.30 GB` weight stream across `K+1` verified lookup tokens (`2.94 GB/tok`, `1.90 tok/s` in
  `3.61 GB` combined on `rag_qa`, `11/11` exact parity) or `B ∈ {4, 8, 16}` independent open-ended
  branches (`8.82 / 4.41 / 2.21 GB/tok`, `0.63 / 1.26 / 2.52 tok/s` in `4.05–5.92 GB`, `4/4` exact).
- **`HQDN0002` zero-bloat exact-`H`-byte per-neuron layout (`pack_dense_neuron_hqdn2.py`, `harpq_run_dense_neuron.cu`):**
  Because G71 proved coarse `16/32/128`-neuron static chunks destroy dense SwiGLU `70.6B` PPL
  (`+71%..+2,147%`) while `blk=1` per-neuron `gate_p2` Top-K (`40–50%` active, end-4 dense) is
  nearly lossless (`+0.26%` probe / `+2.87%` physical) with zero calibration data, `HQDN0002`
  applies **output-rotated `RHT-128`** along the hidden dimension `H` of transposed `W_down.T`
  (`y = RHT_inv(sum_{j in A} h_j * RHT_fwd(W_down[:, j]))`) and stores FP16 scales + per-neuron
  CRC32C table in `layers_core.bin`. Every individual neuron record `[up_s0|up_s1|down_T_s0|down_T_s1]`
  is therefore **exact `H` bytes** (`8,192 B = 2 × 4096 B` on `70B`, `4,096 B` on `7B`, `0.00%` disk
  bloat) and streamed selectively via Linux `io_uring` (`QD=128`) with gap coalescing, deterministic
  zero-`atomicAdd` split-reduction CUDA kernels, and per-neuron SSE4.2 CRC32C tamper detection
  (`-70.9%` to `-75.5%` physical SSD bytes at `B=1`; **`3.93 tok/s` / `0.856 GB/tok`** when stacked
  with G70 lookup).
- **Exact weight-outlier RMSNorm folding criterion (`max(|W|) > 1.0`):**
  Refines `D-059`'s folding trigger from `min(|norm_w|) < 1e-3` (which over-folded 56 normal
  attention layers on `DeepSeek-R1-70B` toward FP16 subnormals) to `max(|W|) > 1.0`, folding only
  genuine outlier layers while keeping normal weights untouched (`HQDN0002` dense PPL `138.52 → 27.88`).
  Verified in `tests/test_small_pc_streaming_helpers.py` and [G70–G71 Result](G70_G71_DEEPSEEK70B_FAST_STREAMING_RESULT.md).

## D-061 — Zero-Dependency Small-PC Product CLI, Portable GGUF Tokenizer, Persistent `--serve-stdio` Worker Protocol, and OpenAI-Compatible HTTP/SSE Server (`S7`)

Status: accepted (additive user-facing CLI/server layer and backward-compatible `--serve-stdio` flag on standalone CUDA runtimes; all existing CPU reference commands and G68–G71 single-shot flags remain unchanged).

To turn HARP-Q's standalone pure C++17/CUDA streaming runtimes (`harpq_run_moe`,
`harpq_run_dense_stream`, `harpq_run_dense_neuron`) into a cohesive, clean-install small-PC user
tool (`S7`) without adding heavy Python dependencies (`torch`, `transformers`, `fastapi`, or even
`numpy` at inference/serving time):

- **Self-contained portable tokenizer (`src/harpq/gguf_tokenizer.py`, `tokenizer.hqtok.json`):**
  Parses GGUF v2/v3 metadata directly in pure Python stdlib, exports a portable
  `tokenizer.hqtok.json` into every pack directory, and implements exact GPT-2/Llama-3/Qwen3
  byte-level BPE (with 3-digit `[0-9]{1,3}` pre-tokenization), SentencePiece score merging +
  `<0xXX>` byte fallback, RFC-3629 incremental UTF-8 streaming (`codecs.getincrementaldecoder`),
  and native chat templates (ChatML, DeepSeek-R1, Llama-3, Mistral).
- **Preflight planner & hardware SSE4.2 pack verifier (`src/harpq/model_runtime.py`):**
  Auto-detects `HQMOE001` / `HQDN0001` / `HQDN0002`, maps `--vram 4G|8G|12G|16G|20G|auto` and
  `--max-seq` into exact residency/cache flags while accounting for CUDA context + `max_batch=128`
  scratchpad headroom, fails closed on unsupported architectures / missing base stages / missing
  `io_uring`, and accelerates `harpq model-verify` via `ctypes` `libharpq_sym_gemv.so`
  `harpq_crc32c` (`native_sse42`, verifying `38 GB` 70B packs in `< 2 s`) with automatic fallback
  to `harpq.integrity.crc32c` on CPU-only/Mac hosts.
- **Persistent warm `--serve-stdio` protocol (`native/tools/harpq_run_{moe,dense_stream,dense_neuron}.cu` + `src/harpq/engine_session.py`):**
  Boots GPU weights and caches once, accepts `REQ <id> <max_tokens> <spec_mode> <spec_k> <stop_csv> <prompt_csv>`
  lines on stdin (chunking long prompts across `max_batch=128` on dense engines), and flushes
  JSONL `ready`/`token`/`done`/`error` events on stdout for real-time terminal and SSE streaming.
- **Zero-dependency OpenAI HTTP/SSE server (`src/harpq/server.py`, `harpq serve`):**
  Stdlib `ThreadingHTTPServer` exposing `/health`, `/v1/models`, `/v1/harpq/telemetry`,
  `/v1/completions`, and `/v1/chat/completions` (`stream: false` and `stream: true` SSE). Verified
  on Mac (`tests/test_product_cli_and_server.py`) and live on bare WSL2 Python `3.14.4`
  (`numpy=False`) on exclusive `0 MiB` RTX 4090 GPU 0 across `Qwen3-Coder-30B-A3B` (`11.93 GB` VRAM +
  `0.20 GB` RAM, `59.3 → 86.0 tok/s` SSE Turkish), `Mistral-7B`, and `DeepSeek-R1-70B` (`3.84 GB` VRAM +
  `0.53 GB` RAM `HQDN0001` and `1.27 tok/s` / `2.68 GB/tok` `HQDN0002+lookup`). See
  [Quickstart](QUICKSTART_SMALL_PC.md) and [S7 SHA-256 Ledger](evidence/s7_product_cli_and_server.sha256).

## D-062 — Model-Agnostic `VERIFY`/`DRAFT` Speculative Protocol and `head_dim=64|128` Dense Support (`G72`)

Status: accepted (additive `--serve-stdio` primitives + `SpeculativeEngineSession` + `--draft-pack` CLI/server flags; backward-compatible with all existing packs and runtimes).

To accelerate single-user **open-ended** dense `70.6B` streaming (where prompt lookup cannot match novel completions) without losing a single token of `DeepSeek-R1-70B` quality:

- **`head_dim ∈ {64, 128}` templated FlashGQA & tied-embedding packing:** `FlashGqaSplitKDecodeF16Kernel`,
  `FlashGqaSplitKReduceF16Kernel`, and `CausalFlashGqaBatchF16Kernel` in
  `native/tools/harpq_run_dense_stream.cu` are templated on `kHeadDim ∈ {64, 128}` and
  `scripts/pack_dense_llama_gguf_to_hqsp.py` falls back from `output.weight` to `token_embd.weight`
  for tied-embedding models, enabling `Llama-3.2-1B-Instruct` (`16L`, `head_dim=64`, `0.50 GB` `p2`,
  `464.9 tok/s`) alongside `DeepSeek-R1-Distill-Llama-8B` (`32L`, `head_dim=128`, `154.4 tok/s`).
- **Modular `VERIFY` / `DRAFT` `--serve-stdio` primitives & exact KV synchronization:** Any
  resident `HQDN0001` draft pack pairs with any streamed `HQDN0001` or `HQDN0002` target pack
  sharing a vocabulary via `SpeculativeEngineSession` (`--draft-pack DIR --draft-k K`). After
  verifying `[cur_tok, d_0..d_{m-1}]` at `old_pos` with `accepted` matches and `bonus_tok = pred[accepted]`,
  the draft KV cache stays exact by feeding `[d_{m-1}, bonus_tok]` at `old_pos + m` when
  `accepted == m` and `[bonus_tok]` at `old_pos + accepted + 1` otherwise (verified `288/288`
  bit-exact on live `DeepSeek-R1-70B` `HQDN0001` and in `tests/test_product_cli_and_server.py`).
- **Honest combined memory reporting:** Because WSL2 WDDM `cudaMemGetInfo` reports per-process
  VRAM, `SpeculativeEngineSession` sums `target_vram + draft_vram` and `target_rss + draft_rss`
  so total GPU VRAM (`6.14–19.59 GB`) and Host RAM (`0.70–0.77 GB`) are never under-reported.
  See [G72 Result](G72_DEEPSEEK70B_OPEN_SPECULATIVE_RESULT.md) and
  [G72 SHA-256 Ledger](evidence/g72_deepseek70b_open_speculative.sha256).

## D-063 — `HQGOE001` Zero-Padding `g=32` Progressive MoE Container & Split-Pool `paged_prog_p1_p2` Runtime for `116.8B` `gpt-oss` (`G73 / S8`)

Status: accepted (opt-in pure C++17/CUDA standalone format `HQGOE001` and `harpq_run_gptoss` runtime; fully integrated into `harpq pack / model-inspect / model-verify / run / chat / serve`; all existing formats backward-compatible).

To scale HARP-Q's zero-Host-RAM-mirror streaming architecture into the `100B+` frontier class (`OpenAI gpt-oss:120b`, `116.8B` params, `36L × 128E = 4,608` experts, `~234 GB` BF16 / `65.4 GB` GGUF) on consumer `4–20 GB` GPUs:

- **Matched-block `HQSP0002` (`g=32`, `RHT-32`) with zero expert padding:** Because `gpt-oss` uses
  `hidden = inter = 2880 = 90 × 32` (divisible by `32`, not `128`), experts are packed natively
  into exact unpadded `2880 × 2880` `g=32` progressive `s0` (`2.5 bpw`, `7.795 MB` incl. FP16
  expert biases) and `s1` (`+2.0 bpw → 4.5 bpw`, `6.222 MB`) packets with hardware SSE4.2 CRC32C,
  and executed via zero-SMEM `__shfl_xor_sync` `RHT-32` + fused Top-4 `g=32` clamped-SwiGLU
  (`alpha=1.702, limit=7.0`) CUDA kernels. Source `MXFP4` (`GGML_TYPE_MXFP4`, `type=39`) GPU
  dequantization matches `llama.cpp` bit-for-bit (`0.000e+00` error), and full `20B` `HQGOE001`
  `p2` matches official PyTorch FP32 GGUF NLL within `0.00263 nat` (`3.7931` vs `3.7957`).
- **FP32 residual stream & exact `gpt-oss` attention semantics:** Because deep `gpt-oss` residual
  norms exceed `33,000` (approaching FP16 max `65,504`), `d_hidden`, `attn_o`, and weighted MoE
  accumulation stay in FP32 while normalized/clamped activations use FP16. Exact YaRN RoPE
  (`attention_factor=1.34657359`, NEOX half-split), even-layer Sliding Window (`128`), and learned
  per-head `attn_sinks` (folded into Split-K FlashGQA-8 `head_dim=64` LSE reduction) preserve exact
  model semantics. `token_embd_f16.bin` (`8,192 B`/row) is demand-read via `O_DIRECT` (`0 MB` VRAM/RAM).
- **Split-pool progressive paging (`paged_prog_p1_p2`):** Splits the VRAM expert budget into a `62%`
  base `s0` LFRU pool and `38%` refinement `s1` LFRU pool, guaranteeing `p2` for the Top-2 active
  experts while allowing cold rank-3/4 tail experts to execute at `p1` (zero extra `s1` I/O, or
  free `p2` on `s1` hit). On `gpt-oss:120b` across `4.15–19.64 GB` VRAM (`0.242 GB` Host Peak RSS
  in all 15/15 runs), `paged_prog_p1_p2` delivers `+24%..+44%` speedup (`3.59–10.81 tok/s`) and
  `-25%..-30%` SSD traffic with zero PPL loss (`51.48` vs `52.60` `p2`; `58.40` pure `p1`), while
  preserving `100%` bit-exact parity across all `4–20 GB` budgets and 1-bit CRC32C tamper resilience.
- **Tokenizer pre-tokenization fix (`gguf_tokenizer.py`):** Fixed `_GPT2_PRETOK_RE` to include `_`
  in punctuation runs (`(?:[^\s\w]|_)+`) so identifiers like `binary_search` round-trip losslessly,
  and added native OpenAI Harmony chat formatting + stop tokens (`<|return|>`, `<|call|>`).
  See [G73 Result](G73_GPTOSS120B_SMALL_PC_MOE_RESULT.md) and
  [G73 SHA-256 Ledger](evidence/g73_gptoss120b_small_pc_moe.sha256).

## D-064 — `HQGLM001` Absorbed-MLA + 19,200-Expert Zero-Host-RAM-Mirror Progressive Container & Standalone `harpq_run_glm5` Runtime for `744B` `GLM-5.3` (`G74`)

Status: accepted (opt-in pure C++17/CUDA standalone format `HQGLM001` and `harpq_run_glm5` runtime; integrated into `harpq pack / model-inspect / model-verify / run / chat / serve`; all existing formats backward-compatible).

To extend HARP-Q's zero-Host-RAM-mirror progressive execution to sub-trillion absorbed-MLA MoE models (`GLM-5.3`, `744B` params, `1,488 GB` BF16, `78` layers = `3` dense + `75` MoE × `256` routed + `1` shared = `19,200` experts, `Top-8` sigmoid routing with `exp_probs_b` and `routed_scale = 2.5`) inside `16 GB` and `24 GB` consumer GPUs:

- **Matrix-absorbed FlashMLA with compressed 576-dim KV cache:** Packs per-head absorption weights
  `k_b` and `v_b` natively in `HQSP0001` (`g=128`, `RHT-128`) and executes them via a fused
  `BatchedHeadHqsp128GemvF16Kernel`, keeping the entire 78-layer × 2,048-token compressed FP16 KV
  cache inside **`184 MB` VRAM**. Matched official HuggingFace `transformers 5.8.1`
  `GlmMoeDsaForCausalLM` (`eager`) to `2.345e-05` max absolute error and FP32 reference CUDA
  logits to `cos_sim = 0.998352` (`0.000e+00` paged vs resident diff, `5/5` bit-exact determinism).
- **Multi-shard GGML `libggml-base.so` GPU packer & demand-read embeddings (`pack_glm5_moe_gguf_to_hqsp.py`):**
  Dequantizes arbitrary multi-shard GGUF types (`IQ4_XS`, `IQ3_S`, `Q8_0`, `Q6_K`, `Q5_K`) via
  multi-threaded `ggml_get_type_traits` and quantizes on GPU into 4096B-aligned `trunk_glm5.bin`
  (`10.17 GB`), `token_embd_f16.bin` (`1.90 GB`, exact `12,288 B`/row demand-read via `O_DIRECT`
  with `0 MB` VRAM/RAM), `experts_s0.bin` (`192.60 GB`), and `experts_s1.bin` (`181.27 GB`),
  cleanly skipping optional MTP (`blk.78.*`) and DSA indexer (`*.indexer.*`) tensors. Prefill
  `cudaEvent_t emb_done_ev` synchronizes `h_emb_row` DMA before reuse.
- **Verified `744B` execution inside `15.49–23.24 GB` VRAM + `0.269–0.270 GB` Host RAM (`G74`):**
  On exclusive `0 MiB` RTX 4090 GPU 0, `harpq_run_glm5` executes the full `744B` model in
  **`15.49 GB` VRAM + `0.270 GB` Host RAM (`15.76 GB` combined — `94.4×` smaller than BF16)** at
  `0.469` (`paged_p2`) / **`0.627` (`paged_prog_p1_p2`, `+33.7%`, `-27.4%` SSD)** / `0.883 tok/s`
  (`paged_p1`), and at `23.24 GB` VRAM (`23.51 GB` combined) at `0.580 / 0.782 (+34.8%) / 1.143 tok/s`,
  with `3/3` bit-exact parity across all VRAM tiers, `4/4` live 1-bit CRC32C tamper fallbacks,
  better BOS-prefixed PPL for `paged_prog_p1_p2` (`108.14` vs `121.79` `p2`, `186.31` `p1`), and
  clean live `--serve-stdio` English & Turkish answers (`"The capital of France is Paris."`,
  `"Türkiye'nin başkenti Ankara'dır."`). See [G74 Result](G74_GLM53_744B_SMALL_PC_MOE_RESULT.md)
  and [G74 SHA-256 Ledger](evidence/g74_glm53_744b_small_pc_moe.sha256).

## D-065 — `G75` GLM-5.3 (744B) Batched MoE Prefill, Native `blk.78` MTP Sidecar (`HQMTP001`), and 4× RTX 4090 Full Layer-Pipeline

Status: accepted and sealed on exclusive 4× RTX 4090 (`G75`, 2026-12-11).

- **Additive `HQMTP001` v1 MTP Sidecar (`scripts/pack_glm5_mtp_sidecar.py`):**
  Packs Shard 9's native `blk.78.*` NextN Multi-Token Prediction layer into 4096B-aligned,
  CRC32C-verified sidecar files (`mtp_trunk.bin` `175.25 MB`, 132-byte `MtpHeader`, 19 sections;
  `mtp_experts_s0.bin` `2.57 GB`; `mtp_experts_s1.bin` `2.42 GB`; `mtp_manifest.json`) inside an
  existing `HQGLM001` pack directory in `27.0 s` on RTX 4090 without modifying the `385.94 GB` base
  pack. Uses exact 64-byte `ExpertPktHeader` (`<4sIIIIII`) matching `HQGLM001`. Base `HQGLM001`
  remains fully executable without `HQMTP001`.
- **Layer-by-Layer Batched MoE Prefill & Verification (`step_batch`, `--batch-prefill`):**
  Groups all `B × top_k` routed pairs per MoE layer by unique `expert_id` and streams each unique
  expert from NVMe once per chunk via race-free multi-token CUDA kernels
  (`MoeSingleExpertMultiTokGateUpSiluG128Kernel`, `MoeSingleExpertMultiTokDownAddResidualF32Kernel`).
  On strict `<16 GB` VRAM (`15.75–15.77 GB` VRAM, `0.267 GB` Host RSS), cuts 40-token `GLM-5.3`
  TTFT from `88.71 → 31.72 s` (`2.80×`, `paged_p2`), `66.85 → 26.47 s` (`2.53×`, `paged_prog`), and
  `43.62 → 18.60 s` (`2.35×`, `paged_p1`).
- **Full Layer-Pipeline Multi-GPU Sharding (`DevStageCtx`, `--peer-gpus 1,2,3`):**
  Replaces high-overhead WDDM weight-shuttling (`0.290 tok/s`) and per-layer activation-shipping
  (`128` switches/tok, `0.409 tok/s`) with contiguous 4-stage pipeline sharding of trunk + MLA +
  KV + MoE across 4× RTX 4090 (`4` handoffs of `24 KB`/tok, `~72–75 GB` combined L1 expert VRAM,
  shared pinned staging keeping `Host Peak RSS = 0.518–0.555 GB`, zero Host-RAM weight mirror).
  Reaches `0.728` (`paged_p2`, `68.6%` L1, `3.67 GB/tok`), `0.918` (`paged_prog`, `69.5%` L1,
  `2.36 GB/tok`), and `1.566–1.595 tok/s` (`paged_p1`, `84.2%` L1, `0.95 GB/tok`), with `19/19`
  bit-exact parity against single-GPU `<16 GB` `paged_p2`.
- **Native `blk.78` Self-Speculative Decoding (`--mtp-k 1`, `eh` order) & SSD-Paged MoE Break-Even Law:**
  Verified `[enorm(emb), hnorm(h)]` fusion achieves `40.9–55.0%` (`p1`) and `72.2%` (`p2` code,
  `1.68 tok/pass`, `35/35` bit-exact parity) real top-1 greedy acceptance over `154,880` vocab.
  On high-L1-hit (`80–84%`) 4× RTX 4090 `paged_p1`, `--mtp-k 1 --mtp-mode resident_p1` yields net
  lossless speedup on both prose (`1.566 → 1.768 tok/s`, `+12.9%`) and code (`1.595 → 1.790 tok/s`,
  `+12.2%`, `p50 = 511.7 ms`, `3.82×` vs `<16 GB` `paged_p2`); on low-L1-hit `<16 GB` single GPU
  (`15.66 GB` VRAM + `0.306 GB` RAM fit verified), unique-expert miss expansion `U(2)/U(1) ≈ 1.78`
  exceeds `1.5–1.68` tok/pass so `--mtp-k 0` remains default at low L1 hit rates. See
  [G75 Result](G75_GLM53_744B_MTP_PIPE_RESULT.md) and
  [G75 SHA-256 Ledger](evidence/g75_glm53_744b_mtp_pipe_speedup.sha256).

## D-066 — `G76` Ada `sm_89` 2-Stage L1-Optimal `cp.async` + `K=128` Chunked `mma.f16→fp32` + Warp-Split `GateUpSiLU` & In-Register FlashAttention-2 Prefill

Status: accepted and sealed on exclusive RTX 4090 GPU 0 (`G76`, 2026-12-11).

- **2-Stage L1-Optimal `cp.async` + XOR-16B Swizzled `ldmatrix.x4` (`64×128×32`, `24 KB` SMEM):**
  Replaces the single-buffered `64×64×32` WMMA prefill kernels in
  `native/src/symmetric_progressive_gemv.cu` with coalesced 64B `cp.async.cg.shared.global`,
  L2-persistent CTA swizzling (`blockIdx.x = N-tile`, `blockIdx.y = M-tile`), single-cycle
  `__byte_perm` + IEEE-754 `0x6400` FP16 SIMD weight unpack, and single-barrier warp-shuffle
  `RHT-128`. Empirically proved that keeping SMEM at `24 KB` (`2` stages, leaving `80 KB` L1 data
  cache per SM on Ada's `128 KB` unified SRAM) beats a `36 KB` 3-stage pipeline by `10.9 ms` on
  `p3` because 32-byte packed weight sectors stay L1-resident across `K=128` groups.
- **`2×`-Rate `mma.sync.aligned.m16n8k16.f16` with `K=128` Chunked FP32 Outer Accumulation:**
  Uses Ada `sm_89`'s `2×`-throughput FP16 Tensor Core instruction (`369.6` vs `184.8 TFLOP/s`
  boost) inside each `K=128` block and flushes to FP32 accumulators once per `K=128` (`<1.5%`
  cost), eliminating the `0.047` pure-FP16 rounding drift on `SiLU(g)*u` caught by
  `symmetric_progressive_cuda_test` while preserving `0.0002–0.0014` G42 `32×64` PPL parity
  (`9.2978 / 9.0331 / 8.9768`) and `32/32` bit-exact greedy token parity vs G67.
- **Warp-Split Zero-Spill `32×128×32` Fused `Gate+Up+SiLU`:**
  Splits warps `0..3` (Gate) and `4..7` (Up) sharing `X` in `24 KB` SMEM (`8` weights/thread,
  `111–112` regs, **`0 B` local-memory spills** vs `244 B` spills in dual-accumulator warps),
  raising `14,336×4,096 B=512` `Gate+Up+SiLU` to `179.8 / 171.2 / 158.9 / 134.8 TFLOP/s` (`+37%`
  to `2.38×` vs G64) and GEMM to `182.9 / 169.7 / 163.8 / 136.6 TFLOP/s`.
- **In-Register Tensor Core FlashAttention-2 Prefill (`native/tools/harpq_run.cu`):**
  Replaces scalar prefill attention (`14.95 ms`) with `Br=64 × Bc=32`, `D=128` `ldmatrix.x4(.trans)`
  + `mma.m16n8k16` and zero-SMEM warp-register online softmax (`1.17 ms`, `12.8×` faster).
- **Exclusive ABBA `Mistral-7B` `pp=512` Result (`0 MiB / 0%` GPU 0):**
  Pure C++ `harpq_run` jumped `1.76×–2.27×` vs G67 to **`11,567 / 10,336 / 10,459 / 10,098 / 9,788 tok/s`**
  (`p1 / p2 / q4tier / q4_equal_attn / p3`), reaching **`78.5%–92.8%` of `llama.cpp Q4_K_M FA1`
  (`12,470.6 tok/s`)** while beating PyTorch SDPA+MMA by `+8.4%..+13.6%` and maintaining `+11.8%..+67.6%`
  decode superiority across all 5 context depths (`d=16..2048`). See
  [G76 Result](G76_SM89_PIPELINED_MMA_PREFILL_RESULT.md) and
  [G76 SHA-256 Ledger](evidence/g76_sm89_prefill_speedup.sha256).

## Open decisions for Linux evidence

HQBF0001 is an opt-in [Mistral development codec](MISTRAL_W2_FIRST.md).
Train coarse group assignments against the original BF16 FFNs; never
reinterpret HQRA's W2 or W4 bytes. S/G have two supported stages, T has
four and shares exactly G's base. Each of the 128-row stripe frames
contains row, width, codec/tag/matrix identity, complete preceding frame
digest, payload digest and CRC32C. Direct readers admit only contiguous
prefixes; optional truncation may fall back, corruption must fail closed.
Charge both centroids, tables, scales and padding. HQSX0001 is a distinct
4 KiB research overlay used only for a paid, weight-only counterfactual,
not a new serving default or an independent progressive stage.

HQGT0001 is an opt-in [Mistral gate-table experiment](MISTRAL_GATE_TAIL_TABLE.md),
not a change to HARP v2 or HQRA decoding. W2 and W4 retain the exact
original calibrated HQRA frames and parent hashes. Upper frames reuse the
aligned HQRA envelope with a new identity that binds codec, table digest
and projection name. An ordinary reader therefore rejects a table-based
W6/W8 frame. The table is one independently authenticated 4 KiB page with
320 bytes of device payload. Its presence is not required at W2 or W4.
Only verified operators may dispatch this manifest; it is not a default.

HQGC0001 is a separate, opt-in [Granite experiment](GRANITE_FLAT_CONTROL.md):
four original linked stages, naturally aligned whole-expert components
and a separately pinned integrity index. It does not reinterpret HQRG3201
or change the HARP v2 runtime. It is not a serving default until the native
cache, full forward, fault handling and allocation limits are requalified.

HQLF0001 is an experimental detached stage-2 catalog only for the
[four-row Mistral quality and direct-read study](MISTRAL_DETACHED_PAGES.md).
It is not a replacement for HQRA0001 or a change to HARP pack v2. A verified
W4 parent and separately pinned catalog are required before consuming any
optional leaf. Visible corruption is fatal; an absent optional extension
leaves W4 executable. Its measured sparse I/O lost the whole-residual
sequential control, so it is not a runtime default.

- final tile aggregation and coalescing metadata;
- base placement split between VRAM and pinned/ordinary RAM;
- exact multi-prefix Hessian objective and compensation order;
- GEMV/GEMM code layout and accumulation dtype;
- queue depth, ring count, registered-buffer size, and cancellation policy;
- production service-class taxonomy, component-measurement endpoints, deadline source, and
  router-prediction model;
- production model checkpoint revisions, calibration corpus, and evaluation tasks.
