#include "harpq/cuda_direct_packet_io.hpp"
#include "harpq/native/stage_codec.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <csignal>
#include <thread>
#include <stdexcept>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace harpq::native_runtime {
class CudaPacketRingTestAccess final {
 public:
  static void EventRecordFailure() { CudaPacketRing::InjectFaultsForTest(1U << 1U); }
  static void EventQueryFailure() { CudaPacketRing::InjectFaultsForTest(1U << 2U); }
};
class CudaPacketDevicePoolTestAccess final {
 public:
  static void Fault(std::uint32_t mask, std::size_t after = 0) {
    CudaPacketDevicePool::InjectFaultsForTest(mask, after);
  }
};
}  // namespace harpq::native_runtime

namespace {
using namespace harpq::native_runtime;
constexpr std::size_t kAlignment = 4096;

void Require(bool condition, const char* message) {
  if (!condition) { throw std::runtime_error(message); }
}
void Check(cudaError_t error) {
  if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

class Fixture final {
 public:
  Fixture(std::size_t physical = kAlignment, std::size_t logical = 3000)
      : bytes(physical), logical_bytes(logical) {
    for (std::size_t i = 0; i < logical; ++i) { bytes[i] = (i * 37 + 11) % 251; }
    const char* parent = std::getenv("HARPQ_DIRECT_IO_TEST_DIR");
    std::string pattern = std::string(parent && *parent ? parent : "/tmp") + "/harpq-bridge.XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = mkstemp(name.data());
    if (fd < 0) { throw std::runtime_error("cannot create bridge test pack"); }
    path = name.data();
    try {
      std::size_t written = 0;
      while (written < bytes.size()) {
        const ssize_t count = write(fd, bytes.data() + written, bytes.size() - written);
        if (count < 0 && errno == EINTR) { continue; }
        Require(count > 0, "write bridge fixture failed");
        written += static_cast<std::size_t>(count);
      }
      Require(fsync(fd) == 0, "fsync fixture failed");
    } catch (...) {
      close(fd);
      unlink(path.c_str());
      throw;
    }
    close(fd);
  }
  ~Fixture() { unlink(path.c_str()); }
  PacketReadRequest Request(PacketRequirement requirement = PacketRequirement::kRequired) const {
    return {"packet", 0, logical_bytes, ((logical_bytes + 4095) / 4096) * 4096,
            Crc32c(bytes.data(), logical_bytes), requirement};
  }
  std::string path;
  std::vector<std::uint8_t> bytes;
  std::size_t logical_bytes;
};

void Registered(const void* pointer) {
  cudaPointerAttributes attr{};
  Check(cudaPointerGetAttributes(&attr, pointer));
  Require(attr.type == cudaMemoryTypeHost, "direct destination lost CUDA registration");
}

CudaDirectPacketLoadResult Load(CudaDirectPackFile& source, const Fixture& fixture) {
  auto submitted = source.Submit(fixture.Request());
  Require(submitted.status == DirectPacketLoadStatus::kSubmitted, "read was not submitted");
  auto ready = source.Wait();
  Require(ready.status == DirectPacketLoadStatus::kReady && ready.ready.has_value(), "read not ready");
  Require(ready.operation_id == submitted.operation_id, "operation ID changed");
  Require(ready.stats.logical_bytes == fixture.logical_bytes, "logical bytes changed");
  Require(ready.stats.file_bytes_returned == fixture.bytes.size(), "physical read bytes changed");
  Registered(ready.ready->view().data);
  return ready;
}

PacketServiceObservation Verify(CudaPacketTransfer& transfer, const Fixture& fixture) {
  Require(transfer.Wait() == CompletionState::kComplete, "H2D failed");
  Require(transfer.Wait() == CompletionState::kComplete, "terminal wait changed state");
  std::vector<std::uint8_t> copied(fixture.logical_bytes);
  Check(cudaMemcpy(copied.data(), transfer.device_data(), copied.size(), cudaMemcpyDeviceToHost));
  Require(std::equal(copied.begin(), copied.end(), fixture.bytes.begin()), "SSD to GPU bytes differ");
  const auto* observation = transfer.observation();
  Require(observation != nullptr, "successful transfer has no observation");
  Require(observation->logical_bytes == fixture.logical_bytes, "observation logical bytes differ");
  Require(observation->physical_io_bytes == fixture.bytes.size(), "observation physical bytes differ");
  Require(std::isfinite(observation->critical_path_us) && observation->critical_path_us > 0,
          "invalid critical-path duration");
  Require(observation->io_service_us >= 0 && observation->h2d_service_us >= 0 &&
              observation->io_service_us + observation->h2d_service_us <= observation->critical_path_us + 1e-6,
          "component intervals exceed critical path");
  return *observation;
}

void TestFacadeLifetimes(const Fixture& fixture) {
  auto ring = std::make_unique<CudaPacketRing>(PacketRingConfig{1, 4096, 4096});
  auto source = std::make_unique<CudaDirectPackFile>(*ring, fixture.path, fixture.bytes.size());
  Require(source->Submit(fixture.Request()).status == DirectPacketLoadStatus::kSubmitted, "submit");
  ring.reset();
  auto ready = source->Wait();
  source.reset();
  Registered(ready.ready->view().data);
  auto transfer = std::move(*ready.ready).EnqueueH2d();
  Require(!ready.ready->valid(), "upload did not consume ready lease");
  ready.ready.reset();
  static_cast<void>(Verify(transfer, fixture));

  CudaPacketRing surviving_ring(PacketRingConfig{1, 4096, 4096});
  {
    CudaDirectPackFile abandoned(surviving_ring, fixture.path, fixture.bytes.size());
    Require(abandoned.Submit(fixture.Request()).status == DirectPacketLoadStatus::kSubmitted, "submit");
  }
  auto filling = surviving_ring.TryAcquireFilling();
  Require(filling.has_value(), "reader destructor failed to drain CQE and release slot");
  Registered(filling->bytes().data);
}

void TestPolicies(const Fixture& fixture) {
  CudaPacketRing ring(PacketRingConfig{1, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size(), DirectPacketIoConfig{1});
  CancellationSource cancellation;
  cancellation.Cancel();
  auto cancelled = source.Submit(fixture.Request(), cancellation.token());
  Require(cancelled.status == DirectPacketLoadStatus::kCancelled && source.in_flight() == 0,
          "pre-cancel touched I/O");

  CancellationSource in_flight_cancel;
  Require(source.Submit(fixture.Request(), in_flight_cancel.token()).status ==
              DirectPacketLoadStatus::kSubmitted, "submit cancelled read");
  auto blocked = source.Submit(fixture.Request(PacketRequirement::kOptional));
  Require(blocked.status == DirectPacketLoadStatus::kWouldBlock, "backpressure became fallback");
  in_flight_cancel.Cancel();
  Require(!ring.TryAcquireFilling(), "cancel recycled slot before CQE");
  Require(source.Wait().status == DirectPacketLoadStatus::kCancelled, "cancel completion lost");

  auto bad = fixture.Request(PacketRequirement::kOptional);
  bad.expected_crc32c ^= 1;
  static_cast<void>(source.Submit(bad));
  auto failure = source.Wait();
  Require(failure.status == DirectPacketLoadStatus::kOptionalUnavailable && !failure.ready,
          "optional CRC policy changed");
  bad.requirement = PacketRequirement::kRequired;
  static_cast<void>(source.Submit(bad));
  bool threw = false;
  try { static_cast<void>(source.Wait()); }
  catch (const RequiredPacketLoadError&) { threw = true; }
  Require(threw && source.in_flight() == 0, "required error lost or CQE still tracked");

  auto ready = Load(source, fixture);
  CudaPacketRingTestAccess::EventRecordFailure();
  threw = false;
  try { static_cast<void>(std::move(*ready.ready).EnqueueH2d()); }
  catch (const std::runtime_error&) { threw = true; }
  Require(threw && ready.ready->valid(), "enqueue error consumed ready packet");
  auto retry = std::move(*ready.ready).EnqueueH2d();
  CudaPacketRingTestAccess::EventQueryFailure();
  Require(retry.Poll() == CompletionState::kFailed && retry.observation() == nullptr,
          "failed transfer emitted a successful sample");
  Require(ring.TryAcquireFilling().has_value(), "failed transfer did not safely recycle");

  Fixture legacy(37, 37);
  CudaDirectPackFile old_source(ring, legacy.path, legacy.bytes.size());
  auto old = old_source.Submit(legacy.Request());
  Require(old.status == DirectPacketLoadStatus::kBufferedOnlyLegacyTail && !old.ready &&
              old.stats.read_submissions == 0, "legacy tail silently submitted");
}

void TestOrderedConsumer(const Fixture& fixture) {
  CudaPacketRing ring(PacketRingConfig{1, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size());
  auto ready = Load(source, fixture);
  auto transfer = std::move(*ready.ready).EnqueueH2d();
  cudaStream_t compute = nullptr;
  Check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  try {
    Check(transfer.MakeStreamWait(compute));
    std::vector<std::uint8_t> copy(fixture.logical_bytes);
    Check(cudaMemcpyAsync(copy.data(), transfer.device_data(), copy.size(), cudaMemcpyDeviceToHost, compute));
    Check(cudaStreamSynchronize(compute));
    Require(std::equal(copy.begin(), copy.end(), fixture.bytes.begin()), "event-ordered consumer mismatch");
  } catch (...) {
    cudaStreamSynchronize(compute);
    cudaStreamDestroy(compute);
    throw;
  }
  Check(cudaStreamDestroy(compute));
  static_cast<void>(Verify(transfer, fixture));
}

void TestPoolAdmission(const Fixture& fixture) {
  for (const auto& geometry : {std::pair<std::size_t, std::size_t>{0, 4096}, {1, 0},
                             {2, std::numeric_limits<std::size_t>::max()}}) {
    bool rejected = false;
    try { CudaPacketDevicePool invalid(geometry.first, geometry.second); }
    catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "invalid pool geometry accepted");
  }
  CudaPacketRing ring({2, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size());
  CudaPacketDevicePool pool(1, 4096);
  Require(pool.slot_count() == 1 && pool.slot_capacity() == 4096 && pool.in_use() == 0,
          "pool geometry mismatch");
  auto first = Load(source, fixture);
  auto transfer = std::move(*first.ready).TryEnqueueH2d(pool);
  Require(transfer.has_value() && !first.ready->valid(), "pooled admission failed");
  const void* address = transfer->device_data();
  auto observation = Verify(*transfer, fixture);
  Require(std::string(observation.service_class_id) == "direct-h2d-pooled/host-observed-v1",
          "pooled service class was mixed with allocating path");
  auto second = Load(source, fixture);
  for (int attempt = 0; attempt < 3; ++attempt) {
    Require(!std::move(*second.ready).TryEnqueueH2d(pool) && second.ready->valid(),
            "exhaustion consumed ready or grew pool");
  }
  Require(pool.in_use() == 1, "H2D wait prematurely released device slot");
  transfer.reset();
  Require(pool.in_use() == 0, "destructor did not release pool slot");
  auto retry = std::move(*second.ready).TryEnqueueH2d(pool);
  Require(retry && retry->device_data() == address, "pool did not reuse allocation");
  static_cast<void>(Verify(*retry, fixture));
}

template <class F>
void Reject(F&& operation, const char* message) {
  bool rejected = false;
  try { operation(); } catch (const std::exception&) { rejected = true; }
  Require(rejected, message);
}

CudaReadySlotLease PublishRam(CudaPacketRing& ring, const std::vector<std::uint8_t>& bytes) {
  auto filling = ring.TryAcquireFilling();
  Require(filling.has_value(), "RAM producer has no reusable host slot");
  auto storage = filling->bytes();
  Require(bytes.size() <= storage.capacity, "RAM fixture exceeds slot");
  std::memset(storage.data, 0, storage.capacity);
  std::copy(bytes.begin(), bytes.end(), storage.data);
  const auto crc = Crc32c(bytes.data(), bytes.size());
  Require(Crc32c(storage.data, bytes.size()) == crc, "RAM producer CRC mismatch");
  return std::move(*filling).Publish({"ram-packet", bytes.size(), storage.capacity, crc});
}

void VerifyRam(CudaPacketTransfer& transfer, const std::vector<std::uint8_t>& expected) {
  Require(transfer.Wait() == CompletionState::kComplete, "RAM transfer failed");
  Require(transfer.Wait() == CompletionState::kComplete, "RAM terminal wait changed");
  std::vector<std::uint8_t> actual(expected.size());
  Check(cudaMemcpy(actual.data(), transfer.device_data(), actual.size(), cudaMemcpyDeviceToHost));
  Require(actual == expected, "RAM payload changed on GPU");
  const auto* sample = transfer.observation();
  Require(sample && sample->logical_bytes == expected.size() && sample->physical_io_bytes == 0 &&
          sample->io_service_us == 0 && std::string(sample->service_class_id) ==
          "ram-h2d-pooled/host-observed-v1", "RAM transfer invented disk service");
  Require(std::isfinite(sample->critical_path_us) && sample->critical_path_us > 0 &&
          sample->h2d_service_us >= 0 && sample->h2d_service_us <= sample->critical_path_us,
          "invalid RAM transfer intervals");
}

void TestRamAdmission() {
  CudaPacketRing ring({1, 4096, 4096});
  CudaPacketDevicePool pool(2, 4096);
  const std::vector<std::uint8_t> a(3000, 0x2a), b(2053, 0xd7), c(133, 0x71);
  auto first = PublishRam(ring, a);
  auto one = CudaPacketTransfer::TryEnqueueFromRam(std::move(first), pool);
  Require(one && !first.valid(), "RAM admission did not consume ready lease");
  VerifyRam(*one, a);
  const auto first_address = one->device_data();
  auto second = PublishRam(ring, b);  // Wait recycled host slot but retained device destination.
  auto two = CudaPacketTransfer::TryEnqueueFromRam(std::move(second), pool);
  Require(two && one->device_data() != two->device_data() && pool.in_use() == 2,
          "RAM cache entries alias or failed to retain GPU slots");
  VerifyRam(*two, b);
  VerifyRam(*one, a);  // Host slot overwrite must not affect the old destination.
  auto blocked = PublishRam(ring, c);
  const auto generation = blocked.view().generation;
  for (int attempt = 0; attempt < 3; ++attempt) {
    Require(!CudaPacketTransfer::TryEnqueueFromRam(std::move(blocked), pool) &&
            blocked.valid() && blocked.view().generation == generation,
            "RAM backpressure consumed ready or allocated overflow");
  }
  one.reset();
  auto retry = CudaPacketTransfer::TryEnqueueFromRam(std::move(blocked), pool);
  Require(retry && retry->device_data() == first_address && pool.in_use() == 2,
          "RAM retry did not reuse the released allocation");
  VerifyRam(*retry, c);
  VerifyRam(*two, b);
  Require(retry->MakeStreamWait(retry->consumer_stream()) == cudaErrorInvalidResourceHandle,
          "RAM pooled transfer accepted an external consumer stream");
}

void TestRamErrorsAndFacades() {
  auto ring = std::make_unique<CudaPacketRing>(PacketRingConfig{1, 4096, 4096});
  auto pool = std::make_unique<CudaPacketDevicePool>(1, 4096);
  const std::vector<std::uint8_t> bytes(2053, 0x93);
  auto ready = PublishRam(*ring, bytes);
  CudaPacketDevicePool small(1, 1);
  auto moved = std::move(small);
  for (auto* invalid : {&small, &moved}) {
    Reject([&] { static_cast<void>(CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), *invalid)); },
           "RAM ready accepted moved/undersized pool");
  }
  CudaReadySlotLease empty;
  Reject([&] { static_cast<void>(CudaPacketTransfer::TryEnqueueFromRam(std::move(empty), *pool)); },
         "empty RAM ready was admitted");
  CudaPacketDevicePoolTestAccess::Fault(64);
  Reject([&] { static_cast<void>(CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), *pool)); },
         "RAM device mismatch accepted");
  CudaPacketRingTestAccess::EventRecordFailure();
  Reject([&] { static_cast<void>(CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), *pool)); },
         "RAM enqueue failure ignored");
  Require(ready.valid() && pool->in_use() == 0, "RAM rejection lost host or GPU lease");
  CudaPacketDevicePoolTestAccess::Fault(1);
  auto transfer = CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), *pool);
  Require(transfer.has_value(), "RAM retry failed");
  Reject([] { CudaPacketDevicePool allocation_probe(1, 4096); },
         "RAM transfer secretly allocated a fresh pooled destination");
  CudaPacketDevicePoolTestAccess::Fault(4);
  Reject([&] { static_cast<void>(transfer->consumer_stream()); }, "RAM consumer dependency fault lost");
  Require(pool->in_use() == 1, "RAM dependency error released device lease");
  Check(cudaStreamSynchronize(transfer->consumer_stream()));
  pool.reset(); ring.reset();  // Transfer retains both owners beyond facade destruction.
  CudaPacketTransfer owner(std::move(*transfer));
  Require(transfer->device_data() == nullptr && transfer->Wait() == CompletionState::kFailed,
          "RAM moved-from transfer still owns destination");
  VerifyRam(owner, bytes);

  CudaPacketRing failed_ring({1, 4096, 4096});
  CudaPacketDevicePool failed_pool(1, 4096);
  auto retry_ready = PublishRam(failed_ring, bytes);
  auto failed = CudaPacketTransfer::TryEnqueueFromRam(std::move(retry_ready), failed_pool);
  CudaPacketRingTestAccess::EventQueryFailure();
  Require(failed->Poll() == CompletionState::kFailed && failed->observation() == nullptr,
          "failed RAM transfer reported success");
  Require(failed_ring.TryAcquireFilling().has_value() && failed_pool.in_use() == 1,
          "failed RAM H2D recycled the wrong owner");
  Reject([&] { static_cast<void>(failed->consumer_stream()); }, "failed RAM transfer exposed stream");
  failed.reset();
  Require(failed_pool.in_use() == 0, "failed RAM transfer leaked device slot");
}

void TestPoolErrors(const Fixture& fixture) {
  for (const unsigned fault : {1U, 2U}) {
    CudaPacketDevicePoolTestAccess::Fault(fault, 1);  // Partial construction: second slot fails.
    Reject([] { CudaPacketDevicePool pool(2, 4096); }, "partial pool failure was ignored");
  }
  CudaPacketDevicePool pool(1, 4096), small(1, 1);
  auto moved = std::move(small);
  Require(small.slot_count() == 0 && small.device_ordinal() == -1 && small.in_use() == 0,
          "moved pool still owns slots");
  CudaPacketRing ring({1, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size());
  auto ready = Load(source, fixture);
  Reject([&] { static_cast<void>(std::move(*ready.ready).TryEnqueueH2d(small)); }, "moved pool accepted");
  Reject([&] { static_cast<void>(std::move(*ready.ready).TryEnqueueH2d(moved)); }, "small pool accepted");
  CudaPacketDevicePoolTestAccess::Fault(64);
  Reject([&] { static_cast<void>(std::move(*ready.ready).TryEnqueueH2d(pool)); }, "wrong device accepted");
  CudaPacketRingTestAccess::EventRecordFailure();
  Reject([&] { static_cast<void>(std::move(*ready.ready).TryEnqueueH2d(pool)); }, "enqueue fault ignored");
  Require(ready.ready->valid() && pool.in_use() == 0, "error lost ready or leaked pool slot");
  auto transfer = std::move(*ready.ready).TryEnqueueH2d(pool);
  CudaPacketDevicePoolTestAccess::Fault(4);
  Reject([&] { static_cast<void>(transfer->consumer_stream()); }, "dependency fault ignored");
  Require(pool.in_use() == 1, "dependency error released owner");
  const auto stream = transfer->consumer_stream();
  Require(stream != nullptr && stream == transfer->consumer_stream(), "consumer stream not stable");
  Require(transfer->MakeStreamWait(stream) == cudaErrorInvalidResourceHandle,
          "pooled external-stream API accepted");
  CudaPacketRingTestAccess::EventQueryFailure();
  Require(transfer->Poll() == CompletionState::kFailed && transfer->observation() == nullptr,
          "failed pooled transfer published success");
  Reject([&] { static_cast<void>(transfer->consumer_stream()); }, "failed transfer exposed stream");
  transfer.reset();
  CudaPacketTransfer empty;
  Reject([&] { static_cast<void>(empty.consumer_stream()); }, "empty transfer exposed stream");
  auto old_ready = Load(source, fixture);
  auto allocating = std::move(*old_ready.ready).EnqueueH2d();
  Reject([&] { static_cast<void>(allocating.consumer_stream()); }, "allocating transfer exposed owned stream");
  Require(std::string(Verify(allocating, fixture).service_class_id) == PacketServiceObservation::service_class,
          "allocating service class changed");
}

struct PinnedOutput final {
  explicit PinnedOutput(std::size_t size) { Check(cudaMallocHost(&data, size)); }
  ~PinnedOutput() { if (cudaFreeHost(data) != cudaSuccess) { std::abort(); } }
  void* data = nullptr;
};

struct ConsumerEvent final {
  ConsumerEvent() { Check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
  ~ConsumerEvent() { if (cudaEventDestroy(event) != cudaSuccess) { std::abort(); } }
  cudaEvent_t event = nullptr;
};

void TestPoolConsumerRelease(const Fixture& fixture, bool overwrite, bool ram = false) {
  std::atomic<bool> consumed{false};  // Callback state outlives every transfer, including on error.
  ConsumerEvent completion;
  PinnedOutput output(fixture.logical_bytes);
  std::memset(output.data, 0, fixture.logical_bytes);
  CudaPacketDevicePool pool(2, 4096);
  CudaPacketRing ring({ram ? 1U : 2U, 4096, 4096});
  std::unique_ptr<CudaDirectPackFile> source;
  if (!ram) { source = std::make_unique<CudaDirectPackFile>(ring, fixture.path, fixture.bytes.size()); }
  const auto upload = [&]() {
    if (ram) {
      auto ready = PublishRam(ring, {fixture.bytes.begin(), fixture.bytes.begin() + fixture.logical_bytes});
      return CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), pool);
    }
    auto ready = Load(*source, fixture);
    return std::move(*ready.ready).TryEnqueueH2d(pool);
  };
  auto owner = upload();
  const auto stream = owner->consumer_stream();
  // Delay a consumer independently of H2D. No latency threshold is an acceptance condition.
  Check(cudaLaunchHostFunc(stream, [](void* flag) {
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    static_cast<std::atomic<bool>*>(flag)->store(true);
  }, &consumed));
  Check(cudaMemcpyAsync(output.data, owner->device_data(), fixture.logical_bytes,
                        cudaMemcpyDeviceToHost, stream));
  Check(cudaEventRecord(completion.event, stream));
  Require(owner->Wait() == CompletionState::kComplete && pool.in_use() == 1,
          "H2D completion released device lease");
  auto other = upload();
  Require(pool.in_use() == 2 && owner->device_data() != other->device_data(), "live slots alias");
  if (overwrite) {
    *owner = std::move(*other);
    Require(other->device_data() == nullptr && other->Wait() == CompletionState::kFailed,
            "move retained second owner");
  } else { owner.reset(); }
  const bool completed_before_return = consumed.load() && cudaEventQuery(completion.event) == cudaSuccess;
  // Keep the test safe even when deliberately testing an omitted-wait mutant.
  Check(cudaStreamSynchronize(stream));
  Require(completed_before_return &&
          std::equal(fixture.bytes.begin(), fixture.bytes.begin() + fixture.logical_bytes,
                     static_cast<const std::uint8_t*>(output.data)), "consumer not drained before reuse");
  Require(pool.in_use() == 1, "release/move occupancy mismatch");
}

void TestPoolFacadeAndSizes() {
  for (std::size_t size : {65536U, 262144U, 1048576U}) {
    Fixture fixture(size, size - 29);
    auto pool = std::make_unique<CudaPacketDevicePool>(1, size);
    auto ring = std::make_unique<CudaPacketRing>(PacketRingConfig{1, size, 4096});
    auto source = std::make_unique<CudaDirectPackFile>(*ring, fixture.path, fixture.bytes.size());
    PacketRing buffered_ring({1, size, 4096});
    PreadPackFile buffered(fixture.path, fixture.bytes.size());
    auto oracle = buffered.Load(buffered_ring, fixture.Request());
    auto ready = Load(*source, fixture);
    Require(std::equal(oracle.ready->view().data, oracle.ready->view().data + fixture.logical_bytes,
                       ready.ready->view().data), "pooled source differs from buffered oracle");
    auto transfer = std::move(*ready.ready).TryEnqueueH2d(*pool);
    auto moved_pool = std::make_unique<CudaPacketDevicePool>(std::move(*pool));
    pool.reset(); moved_pool.reset(); source.reset(); ring.reset();
    CudaPacketTransfer moved_transfer(std::move(*transfer));
    Require(transfer->device_data() == nullptr, "move construction duplicated owner");
    static_cast<void>(Verify(moved_transfer, fixture));
    Check(cudaStreamSynchronize(moved_transfer.consumer_stream()));
  }
}

void PoolDeath(unsigned fault) {
  const rlimit no_core{0, 0};
  Require(setrlimit(RLIMIT_CORE, &no_core) == 0, "disable death-test core dump");
  Fixture fixture;
  CudaPacketRing ring({1, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size());
  CudaPacketDevicePool pool(1, 4096);
  auto ready = Load(source, fixture);
  auto owner = std::move(*ready.ready).TryEnqueueH2d(pool);
  Require(unlink(fixture.path.c_str()) == 0, "remove death-test private fixture before abort");
  CudaPacketDevicePoolTestAccess::Fault(fault);
}  // Injected release/synchronization/destroy/free failure must abort.

void TestPoolFailClosed(const char* executable) {
  for (const auto* fault : {"8", "16", "32"}) {
    char* args[]{const_cast<char*>(executable), const_cast<char*>("--pool-death"),
                 const_cast<char*>(fault), nullptr};
    pid_t pid = 0;
    Require(posix_spawn(&pid, executable, nullptr, nullptr, args, environ) == 0, "spawn death test");
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) { Require(errno == EINTR, "wait death test"); }
    Require(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "cleanup failure was not fail-closed");
  }
}

void TestConcurrentPollAndAbandonment(const Fixture& fixture) {
  CudaPacketRing ring(PacketRingConfig{2, 4096, 4096});
  CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size(), DirectPacketIoConfig{2});
  auto first = fixture.Request();
  auto second = first;
  second.packet_id = "second";
  const auto a = source.Submit(first);
  const auto b = source.Submit(second);
  Require(a.operation_id != b.operation_id, "concurrent IDs not unique");
  std::vector<std::uint64_t> completed;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (completed.size() < 2) {
    Require(std::chrono::steady_clock::now() < deadline, "poll completion timeout");
    auto polled = source.Poll();
    if (!polled) { continue; }
    Require(polled->ready.has_value(), "poll result lost ready lease");
    const bool is_first = polled->operation_id == a.operation_id;
    Require(is_first || polled->operation_id == b.operation_id, "poll returned unknown ID");
    Require(polled->ready->view().packet_id == (is_first ? "packet" : "second"), "poll metadata mismatch");
    completed.push_back(polled->operation_id);
    {
      auto abandoned = std::move(*polled->ready).EnqueueH2d();
      // Destructor must finish DMA before releasing its destination and slot.
    }
  }
  Require(completed[0] != completed[1] && !source.Poll(), "poll duplicated completion");
  auto fill_a = ring.TryAcquireFilling();
  auto fill_b = ring.TryAcquireFilling();
  Require(fill_a.has_value() && fill_b.has_value(), "abandoned transfer retained slots");
  CudaPacketTransfer empty;
  Require(empty.Wait() == CompletionState::kFailed && empty.observation() == nullptr &&
              empty.device_data() == nullptr && empty.size_bytes() == 0, "empty transfer contract");
}

std::vector<PacketServiceObservation> TestMeasuredSizes() {
  std::vector<PacketServiceObservation> observations;
  for (std::size_t size : {65536U, 262144U, 1048576U}) {
    Fixture fixture(size, size - 29);
    PacketRing oracle_ring(PacketRingConfig{1, size, 4096});
    PreadPackFile oracle(fixture.path, fixture.bytes.size());
    auto buffered = oracle.Load(oracle_ring, fixture.Request());
    Require(buffered.ready.has_value(), "buffered oracle failed");
    CudaPacketRing ring(PacketRingConfig{2, size, 4096});
    CudaDirectPackFile source(ring, fixture.path, fixture.bytes.size());
    for (int sample = 0; sample < 3; ++sample) {
      auto ready = Load(source, fixture);
      const auto expected = buffered.ready->view();
      Require(std::equal(expected.data, expected.data + expected.logical_bytes, ready.ready->view().data),
              "direct read differs from pread oracle");
      auto transfer = std::move(*ready.ready).EnqueueH2d();
      Require(transfer.observation() == nullptr, "sample published before event completion");
      observations.push_back(Verify(transfer, fixture));
    }
  }
  return observations;
}

void PrintObservations(const std::vector<PacketServiceObservation>& observations) {
  std::cout << std::setprecision(17) << "{\"observations\":[";
  for (std::size_t index = 0; index < observations.size(); ++index) {
    if (index) { std::cout << ','; }
    const auto& item = observations[index];
    std::cout << "{\"sequence_id\":" << index << ",\"packet_id\":\"packet\",\"service_class\":\""
              << item.service_class_id << "\",\"logical_bytes\":" << item.logical_bytes
              << ",\"physical_io_bytes\":" << item.physical_io_bytes
              << ",\"critical_path_us\":" << item.critical_path_us
              << ",\"io_service_us\":" << item.io_service_us
              << ",\"h2d_service_us\":" << item.h2d_service_us << '}';
  }
  std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--pool-death") == 0) {
    PoolDeath(static_cast<unsigned>(std::stoul(argv[2])));
    return 1;
  }
  const bool json = argc == 2 && std::strcmp(argv[1], "--json") == 0;
  if (argc != 1 && !json) { std::cerr << "usage: cuda_direct_packet_io_test [--json]\n"; return 2; }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "CUDA direct-I/O test requires a working GPU\n";
    return HARPQ_TEST_REQUIRE_CUDA ? 1 : 77;
  }
  try {
    Fixture fixture;
    try {
      CudaPacketRing probe_ring(PacketRingConfig{1, 4096, 4096});
      CudaDirectPackFile probe(probe_ring, fixture.path, fixture.bytes.size());
      if (!probe.direct_capability().supported) {
        std::cerr << "direct-I/O capability unavailable; reason="
                  << static_cast<int>(probe.direct_capability().unsupported_reason) << '\n';
        return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
      }
    } catch (const PacketIoError& error) {
      const auto& failure = error.failure();
      if (failure.code == PacketIoErrorCode::kOpenFailed &&
          (failure.system_error == EPERM || failure.system_error == ENOSYS || failure.system_error == EOPNOTSUPP)) {
        std::cerr << "direct-I/O setup unavailable: " << error.what() << '\n';
        return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
      }
      throw;
    }
    TestFacadeLifetimes(fixture);
    TestPolicies(fixture);
    TestOrderedConsumer(fixture);
    TestPoolAdmission(fixture);
    TestPoolErrors(fixture);
    TestRamAdmission();
    TestRamErrorsAndFacades();
    TestPoolConsumerRelease(fixture, false);
    TestPoolConsumerRelease(fixture, true);
    TestPoolConsumerRelease(fixture, false, true);
    TestPoolConsumerRelease(fixture, true, true);
    TestPoolFacadeAndSizes();
    TestPoolFailClosed(argv[0]);
    TestConcurrentPollAndAbandonment(fixture);
    const auto observations = TestMeasuredSizes();
    if (json) { PrintObservations(observations); }
    else { std::cout << "CUDA direct-I/O bridge tests passed (9 service observations)\n"; }
  } catch (const std::exception& error) {
    std::cerr << "CUDA direct-I/O bridge test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
