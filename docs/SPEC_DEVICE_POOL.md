# Spec: bounded CUDA packet destination pool

Status: approved by the user ("Tamam yap"); implemented and verified on the RTX 4090 host.
Evidence and remaining platform limitations are recorded in HANDOFF and HOST_BASELINE.

## Objective and scope

Remove repeated destination allocation from the existing SSD-to-GPU bridge while preserving
packet integrity and safe reuse. The consumer is the native HARP-Q runtime. The standalone
allocation diagnostic in `HOST_BASELINE.md` motivates this change but does not predict its
end-to-end speedup.

The first version is opt-in, single-device and owner-thread confined, with fixed slot count and
fixed per-slot byte capacity. It is a reusable allocation pool, not a weight cache: no eviction,
packet lookup, scheduler policy, concurrent host access or multi-GPU support. Keep the existing
allocating path unchanged as the control. Pack v1, trace v2, quantization and kernels do not change.

## Public contract

Extend `native/include/harpq/cuda_direct_packet_io.hpp` using existing C++17 naming and move-only
ownership conventions. Usage after obtaining a ready packet:

```cpp
CudaPacketDevicePool pool(2, 1048576);
auto transfer = std::move(ready).TryEnqueueH2d(pool);
if (!transfer) {
  // Capacity is occupied; ready remains valid for a later retry or release.
  return;
}
cudaStream_t compute = transfer->consumer_stream();
// Submit consumers on compute, on the pool's device, while transfer remains alive.
// Destruction waits for H2D and queued consumers before returning the slot.
```

- Construction captures the current device, validates positive dimensions and multiplication
  overflow, and reserves all destination allocations and one nonblocking consumer stream per slot.
  Allocation failure throws and releases partially constructed resources; no smaller silent pool.
- Expose read-only slot count, slot capacity, device ordinal and occupied-slot count. Acquisition
  is deterministic (lowest available slot), never grows the pool and never falls back to cudaMalloc.
- `TryEnqueueH2d(pool) &&` returns `optional<CudaPacketTransfer>`. Exhaustion returns empty without
  consuming the ready packet. Invalid/moved-from pool, incompatible device and insufficient capacity
  throw before consuming it. H2D submission failures preserve the existing ready-retry guarantee.
- A successful transfer owns its slot exclusively. `Wait()`/`Poll()` complete H2D and recycle the
  host slot only; they do not release the device slot. Move transfers ownership; moved-from objects
  have the existing empty-transfer behavior. Move assignment safely drains the overwritten owner.
- `consumer_stream()` is available only for a valid pooled transfer. It establishes the H2D event
  dependency before exposing the owned stream; after successful host-observed H2D completion no
  dependency is needed. Repeated calls are safe. A dependency-setup failure throws while retaining
  transfer ownership. Failed transfers never expose a usable consumer stream.
- All asynchronous consumers of a pooled pointer must use that stream. External-stream
  `MakeStreamWait` is rejected for pooled transfers; its behavior on allocating transfers is
  unchanged. Synchronous inspection after successful H2D completion remains allowed while retained.
- Transfer destruction waits for both H2D safety and completion of the owned consumer stream before
  marking the slot free. If completion or cleanup cannot be proved safe, use the existing fail-stop
  policy rather than reusing memory. A pointer or stream handle must not outlive its transfer.
- Transfers retain shared backing ownership if the pool, reader or ring facade is destroyed first.
  No fork, CUDA device reset, external stream destruction, graph capture or concurrent submission
  against an owner being destroyed is supported. The caller selects the pool's device for launches.
- Preserve allocating-path service observations. Give pooled observations a distinct service-class
  identifier, available per observation, so scheduler calibration cannot silently mix the two paths.
  Host-observed H2D completion remains the endpoint; consumer completion is not model-latency data.

The stream restriction deliberately trades flexibility for a bounded ownership proof. A caller-owned
stream plus a manually recorded final event is an alternative, but a missing record could permit
early reuse. Supporting multiple consumer streams requires a separately specified completion DAG.
Simply destroying a CUDA stream is not a completion wait; the proposed release path must explicitly
synchronize. See the toolkit-matched [CUDA 12 stream API](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__STREAM.html).

## Structure and stack

- C++17 / CUDA Runtime 12.0 on the existing Ubuntu/RTX 4090 host; no new dependencies.
- Public contract: `native/include/harpq/cuda_direct_packet_io.hpp`.
- Pool/transfer ownership: `native/src/cuda_direct_packet_io.cpp`; reuse existing device guards.
- Integration/error tests: `native/tests/cuda_direct_packet_io_test.cpp`, using its current CTest target.
- Measurement integration: existing transfer benchmark and runner, only after correctness passes.
- Accepted decisions remain in `docs/DECISIONS.md`; recovery state remains in `docs/HANDOFF.md`.

## Verification commands

From a new isolated Linux checkout, using the existing locked venv (set PYTHON to its absolute
path if it is outside the checkout), capture the profile and pass the CPU gate before CUDA work:

```sh
mkdir -p build/evidence build/scratch
PYTHONPATH=src .venv/bin/python -m harpq.cli profile-host --output build/evidence/host.json
cmake -S . -B build/pool-cpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-12 -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=ON
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" make check PYTHON=.venv/bin/python \
  NATIVE_BUILD_DIR=build/pool-cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/pool-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON
cmake --build build/pool-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" ctest --test-dir build/pool-cuda --output-on-failure
```

Mac runs reference tests, doctor and golden-fixture checks only for this CUDA-owned feature.
Use new evidence directories; preserve the prior measurements and primary Linux checkout.

## Acceptance and testing strategy

Add failing tests before implementing each behavior, using existing real CUDA/direct-I/O fixtures:

- Zero/overflow geometry, undersized slot and invalid/moved-from handles reject without consuming
  a ready packet; repeated exhaustion never allocates extra device memory or loses packet data.
- Capacity-one reuse returns the same allocation only after the prior transfer releases it.
  Capacity-two transfers never alias while both are alive. H2D completion alone does not free either.
- Full D2H payloads match the buffered oracle across 64 KiB, 256 KiB and 1 MiB, including padded tails.
- Queued consumers finish before release, including abandonment and move assignment; test with
  controlled pending stream work, not a throughput threshold. A mutation omitting the wait must fail.
- Facade destruction before completion preserves allocations, streams and registered host memory.
- H2D submission/dependency/completion errors release or retain ownership safely. Inject failures
  at safety-critical cleanup points and verify fail-stop behavior in isolated child processes.
- Existing cancellation, optional-residual fallback, corruption rejection, golden prefix and replay
  tests continue passing. Explicit CUDA-ON runs must fail rather than skip unavailable GPU tests.
- UBSan and available CUDA memory checks supplement the suite. The existing Compute Sanitizer
  launcher failure is unresolved; do not label that check passing or silently omit its limitation.

After correctness, compare the serial pooled bridge with the unchanged allocating bridge under
the recorded transfer protocol: same CRC, payloads, verification, warm-up, repetitions and driver.
Keep direct/fio/H2D denominators separate; report ranges and total work. No overlap, real-model
throughput or production acceptance claim follows from this pool alone.

## Boundaries and approval question

- Always: preserve checksums, explicit backpressure and fail-closed lifetime rules; verify before
  committing implementation; record source/hardware/settings with any measurements.
- Ask first: external-stream/multi-GPU support, format changes, dependencies, driver/package repair,
  global host settings, merging or publishing the branch.
- Never: page active KV to SSD, commit raw packs/weights/secrets, overwrite user work, substitute
  Mac timings for NVIDIA results, or silently grow beyond the configured device allocation budget.

The user approved the owned-consumer-stream restriction for this first version. Broader stream
interoperability requires a separate completion-ownership protocol. No new performance target is
proposed before the matched bridge run.
