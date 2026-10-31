#include "harpq/cached_chunk_session.hpp"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#ifdef HARPQ_CACHED_CUDA
#include "../src/cached_chunk_session_internal.hpp"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
extern char** environ;

// Test-only link wrappers count actual successful CUDA payload allocations and
// registrations, not requested budgets or cudaMemGetInfo (other processes vary).
struct AllocationLedger {
  struct Slot { void* pointer = nullptr; std::size_t bytes = 0; } slots[64];
  std::size_t live = 0, peak = 0;
  void Add(void* pointer, std::size_t bytes) {
    for (auto& slot : slots) {
      if (!slot.pointer) { slot = {pointer, bytes}; live += bytes; peak = std::max(peak, live); return; }
    }
    std::abort();
  }
  void Remove(void* pointer) {
    for (auto& slot : slots) {
      if (slot.pointer == pointer) { live -= slot.bytes; slot = {}; return; }
    }
    std::abort();
  }
} device_allocations, host_registrations;
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaHostRegister(void*, std::size_t, unsigned int);
extern "C" cudaError_t __real_cudaHostUnregister(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, std::size_t bytes) {
  const auto status = __real_cudaMalloc(pointer, bytes);
  if (status == cudaSuccess) { device_allocations.Add(*pointer, bytes); }
  return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* pointer) {
  const auto status = __real_cudaFree(pointer);
  if (status == cudaSuccess && pointer) { device_allocations.Remove(pointer); }
  return status;
}
extern "C" cudaError_t __wrap_cudaHostRegister(void* pointer, std::size_t bytes, unsigned int flags) {
  const auto status = __real_cudaHostRegister(pointer, bytes, flags);
  if (status == cudaSuccess) { host_registrations.Add(pointer, bytes); }
  return status;
}
extern "C" cudaError_t __wrap_cudaHostUnregister(void* pointer) {
  const auto status = __real_cudaHostUnregister(pointer);
  if (status == cudaSuccess) { host_registrations.Remove(pointer); }
  return status;
}
namespace harpq::native_runtime {
class CachedChunkSessionTestAccess {
 public:
  static auto& State(CachedChunkSession& session) { return *session.impl_; }
  static void FailRam() { CachedChunkSession::Impl::fail_ram_allocation = true; }
};
class CudaPacketDevicePoolTestAccess {
 public:
  static void Fault(std::uint32_t mask, std::size_t after = 0) {
    CudaPacketDevicePool::InjectFaultsForTest(mask, after);
  }
};
class CudaPacketRingTestAccess {
 public:
  static void FailRegistration() { CudaPacketRing::InjectFaultsForTest(1); }
};
}
#endif

using namespace harpq::native_runtime;
namespace {
void Require(bool condition, const char* message) {
  if (!condition) { throw std::runtime_error(message); }
}
template <typename Error, typename F> void Reject(F&& operation, const char* message) {
  bool rejected = false;
  try { operation(); } catch (const Error&) { rejected = true; }
  Require(rejected, message);
}
static_assert(!std::is_copy_constructible_v<CachedChunkSession>);
static_assert(!std::is_move_constructible_v<CachedChunkSession>);

#ifdef HARPQ_CACHED_CUDA
void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
std::size_t FileCount() {
  return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                       std::filesystem::directory_iterator{});
}
void EmptyResources() {
  Require(device_allocations.live == 0 && host_registrations.live == 0,
          "session leaked CUDA payload or pinned registration");
}
void Reservations(const std::string& path) {
  for (const auto config : {WeightCacheConfig{}, WeightCacheConfig{8192, 0, 0},
                           WeightCacheConfig{8192, 16384, 24576},
                           WeightCacheConfig{8192, 0, 8192}}) {
    CachedChunkSession session(path, config);
    auto initial = session.Stats();
    Require(device_allocations.live == config.gpu_cache_bytes + config.packet_capacity_bytes &&
            host_registrations.live == config.packet_capacity_bytes, "hidden payload allocation/registration");
    auto& state = CachedChunkSessionTestAccess::State(session);
    Require(state.gpu_entries.size() == config.gpu_cache_bytes / config.packet_capacity_bytes &&
            state.ram_entries.size() == config.ram_cache_bytes / config.packet_capacity_bytes &&
            bool(state.retention_pool) == bool(config.gpu_cache_bytes) &&
            bool(state.ram_payload) == bool(config.ram_cache_bytes), "wrong fixed slot geometry");
    if (state.ram_payload) { std::memset(state.ram_payload.get(), 0x73, config.ram_cache_bytes); }
    Require(initial.memory.gpu_reserved_bytes == config.gpu_cache_bytes &&
            initial.memory.ram_reserved_bytes == config.ram_cache_bytes &&
            initial.memory.registered_host_bytes == config.packet_capacity_bytes &&
            initial.memory.streaming_device_bytes == config.packet_capacity_bytes,
            "incorrect fixed payload reservation");
    Require(initial.memory.gpu_occupied_bytes == 0 && initial.memory.ram_occupied_bytes == 0 &&
            initial.memory.device_vector_bytes == 0 && initial.memory.host_validation_peak_bytes == 0 &&
            initial.counters.requests == 0 && !initial.poisoned, "new session is not empty");
    Require(initial.memory.bookkeeping_bytes > 0, "missing measurable bookkeeping");
    initial.memory.gpu_reserved_bytes = 1;
    Require(session.Stats().memory.gpu_reserved_bytes == config.gpu_cache_bytes,
            "stats snapshot aliases session");
    for (int i = 0; i < 3; ++i) { session.ClearWeights(); }
    Reject<std::logic_error>([&] { static_cast<void>(session.Run("a/İ", {}, 1)); },
                             "invalid/gated Run unexpectedly executes");
    Require(session.Stats().counters.requests == 0 && !session.Stats().poisoned,
            "rejected Run mutated session");
  }
  EmptyResources();
}
void PreflightAndFailureUnwind(const std::string& path) {
  const auto before_fds = FileCount();
  device_allocations.peak = host_registrations.peak = 0;
  const auto largest_aligned = std::numeric_limits<std::uint64_t>::max() & ~std::uint64_t{4095};
  for (auto config : {WeightCacheConfig{0, 0, 0}, WeightCacheConfig{4097, 0, 0},
                     WeightCacheConfig{8192, 4096, 0}, WeightCacheConfig{8192, 0, 8193},
                     WeightCacheConfig{largest_aligned, 0, 0},
                     WeightCacheConfig{4096, largest_aligned, 4096},
                     WeightCacheConfig{4096, 0, std::uint64_t{1} << 63}}) {
    Reject<std::invalid_argument>([&] { CachedChunkSession invalid("missing-before-reader", config); },
                                  "invalid geometry reached reader/allocation");
    EmptyResources();
  }
  ContainerLimits tiny;
  tiny.manifest_bytes = 1;
  Reject<ContainerError>([&] { CachedChunkSession invalid(path, {}, tiny); }, "reader limits ignored");
  Reject<ContainerError>([] { CachedChunkSession invalid("missing-session-container"); }, "missing reader accepted");
  const WeightCacheConfig full{8192, 16384, 24576};
  for (int repeat = 0; repeat < 3; ++repeat) {
    CudaPacketRingTestAccess::FailRegistration();
    Reject<std::exception>([&] { CachedChunkSession failed(path, full); }, "registration failure ignored");
    EmptyResources();
    for (const auto bit : {1U, 2U}) {  // Allocation and consumer-stream creation, each partial slot.
      for (std::size_t after = 0; after < 3; ++after) {
        CudaPacketDevicePoolTestAccess::Fault(bit, after);
        Reject<std::exception>([&] { CachedChunkSession failed(path, full); }, "partial pool failure ignored");
        EmptyResources();
      }
    }
    CachedChunkSessionTestAccess::FailRam();
    Reject<std::bad_alloc>([&] { CachedChunkSession failed(path, full); }, "RAM allocation failure ignored");
    EmptyResources();
    { CachedChunkSession retry(path, full); }
    EmptyResources();
    Require(FileCount() == before_fds, "construction failure leaked reader descriptors");
  }
  for (const auto config : {WeightCacheConfig{8192, 0, 0}, full}) {
    CudaPacketDevicePoolTestAccess::Fault(1, 1 + config.gpu_cache_bytes / config.packet_capacity_bytes);
    {
      CachedChunkSession exact(path, config);
      exact.ClearWeights();
      Reject<std::exception>([] { CudaPacketDevicePool extra(1, 8192); }, "session allocated an extra destination");
    }
    EmptyResources();
  }
  Require(device_allocations.peak <= full.gpu_cache_bytes + full.packet_capacity_bytes &&
          host_registrations.peak <= full.packet_capacity_bytes, "partial-init high-water exceeded budget");
}
void AccessGuards(const std::string& path) {
  WeightCacheConfig config{8192, 0, 8192};
  CachedChunkSession session(path, config);
  config.ram_cache_bytes = 0;
  Require(session.Stats().memory.ram_reserved_bytes == 8192, "caller changed live config");
  auto& state = CachedChunkSessionTestAccess::State(session);
  const auto rejected_calls = [&](const std::string& reason) {
    int count = 0;
    const auto matched = [&](const std::logic_error& error) { return std::string(error.what()).find(reason) != std::string::npos; };
    try { static_cast<void>(session.Stats()); } catch (const std::logic_error& error) { count += matched(error); }
    try { session.ClearWeights(); } catch (const std::logic_error& error) { count += matched(error); }
    try { static_cast<void>(session.Run("a/İ", {}, 1)); } catch (const std::logic_error& error) { count += matched(error); }
    return count;
  };
  int thread_rejections = 0;
  std::thread other([&] { thread_rejections = rejected_calls("thread mismatch"); });
  other.join();
  Require(thread_rejections == 3, "foreign thread accessed session");
  state.busy = true;
  const auto busy_rejections = rejected_calls("already active");
  state.busy = false;
  Require(busy_rejections == 3, "reentrant access accepted");
  const int device = state.device;
  state.device = -1;  // Single-device host: deterministic mismatch, not multi-GPU evidence.
  const auto device_rejections = rejected_calls("device mismatch");
  state.device = device;
  Require(device_rejections == 3, "wrong device accepted");
  Require(session.Stats().counters.requests == 0 && !session.Stats().poisoned, "rejection changed state");
  state.poisoned = true;  // Execution failures will set this in K5; verify the lifecycle boundary now.
  Require(session.Stats().poisoned, "poisoned state not inspectable");
  Reject<std::logic_error>([&] { session.ClearWeights(); }, "poisoned session cleared");
  Reject<std::logic_error>([&] { static_cast<void>(session.Run("a/İ", {}, 1)); }, "poisoned session ran");
}
void RetainedConsumer(const std::string& path, bool destroy) {
  std::atomic<bool> consumed{false};  // Outlives session even on assertion failure.
  auto session = std::make_unique<CachedChunkSession>(path, WeightCacheConfig{8192, 16384, 8192});
  auto& state = CachedChunkSessionTestAccess::State(*session);
  const auto& matrix = state.reader.matrices().front();
  const auto& chunk = matrix.chunks.front();
  const auto& stage = *chunk.stages[0];
  const auto payload = state.reader.ReadChunk(matrix.id, 0, 0);
  for (auto& entry : state.gpu_entries) {
    auto filling = state.ring->TryAcquireFilling();
    Require(filling.has_value(), "retained entry starved host staging");
    std::copy(payload.begin(), payload.end(), filling->bytes().data);
    auto ready = std::move(*filling).Publish({stage.request.packet_id, payload.size(), 8192,
                                            stage.request.expected_crc32c});
    entry.transfer = CudaPacketTransfer::TryEnqueueFromRam(std::move(ready), *state.retention_pool);
    Require(entry.transfer && entry.transfer->Wait() == CompletionState::kComplete, "seed transfer failed");
    entry.chunk = &chunk; entry.stage = &stage;
  }
  state.ram_entries[0] = {&chunk, &stage};
  std::copy(payload.begin(), payload.end(), state.ram_payload.get());
  state.memory.gpu_high_water_bytes = 16384;
  state.memory.ram_high_water_bytes = 8192;
  state.counters.requests = 7;  // Prove Clear preserves totals, not fake demand execution.
  const auto before = session->Stats();
  const auto* original_ram = state.ram_payload.get();
  const auto* original_pool = state.retention_pool.get();
  Require(before.memory.gpu_occupied_bytes == 16384 && before.memory.ram_occupied_bytes == 8192,
          "occupied bytes charged logical size instead of full slot");
  const auto stream = state.gpu_entries[0].transfer->consumer_stream();
  Check(cudaLaunchHostFunc(stream, [](void* flag) {
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    static_cast<std::atomic<bool>*>(flag)->store(true);
  }, &consumed));
  if (destroy) { session.reset(); } else { session->ClearWeights(); }
  const bool drained_before_return = consumed.load();
  Check(cudaDeviceSynchronize());  // Keeps the deliberate omitted-clear mutant safe.
  Require(drained_before_return, "clear/destructor returned before owned consumer");
  if (!destroy) {
    const auto cleared = session->Stats();
    Require(original_ram == state.ram_payload.get() && original_pool == state.retention_pool.get(),
            "clear replaced fixed storage");
    Require(cleared.memory.gpu_occupied_bytes == 0 && cleared.memory.ram_occupied_bytes == 0 &&
            cleared.memory.gpu_high_water_bytes == 16384 && cleared.memory.ram_high_water_bytes == 8192 &&
            cleared.counters.requests == 7 && cleared.memory.gpu_reserved_bytes == 16384 &&
            cleared.memory.ram_reserved_bytes == 8192, "clear changed storage/history or retained entries");
    CudaPacketDevicePoolTestAccess::Fault(1);
    session->ClearWeights();
    Reject<std::exception>([] { CudaPacketDevicePool extra(1, 8192); }, "clear allocated CUDA storage");
    Require(state.ring->TryAcquireFilling().has_value() && state.retention_pool->in_use() == 0,
            "clear leaked host/device leases");
  }
  session.reset();
  EmptyResources();
}
void Death(const char* executable, const char* path, const char* mode) {
  pid_t child;
  char* arguments[] = {const_cast<char*>(executable), const_cast<char*>(path), const_cast<char*>(mode), nullptr};
  Require(posix_spawn(&child, executable, nullptr, nullptr, arguments, environ) == 0, "spawn failed");
  int status = 0;
  Require(waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
          "unsafe session destruction was not fail-stop");
}
using Json = nlohmann::json;
Json Computation(const ChunkedGemvResult& r) {
  return {{"output", r.output}, {"prefix", r.effective_prefix}, {"stop", int(r.stop)},
          {"reads", r.reads}, {"physical", r.physical_bytes}, {"logical", r.logical_bytes_read},
          {"h2d", r.h2d_bytes}, {"applied", r.applied_logical_bytes}, {"computed", r.computed_chunks},
          {"discarded", r.discarded_chunks}, {"wasted_physical", r.discarded_physical_bytes},
          {"wasted_logical", r.discarded_logical_bytes}, {"wasted_h2d", r.discarded_h2d_bytes}};
}
Json Counters(const WeightCacheCounters& c) {
  return {{"requests", c.requests}, {"gpu_hits", c.gpu_hits}, {"ram_hits", c.ram_hits},
          {"ssd_attempts", c.ssd_attempts}, {"physical", c.ssd_physical_bytes},
          {"logical", c.ssd_logical_bytes}, {"h2d", c.weight_h2d_bytes},
          {"applied", c.committed_logical_bytes}, {"computed", c.computed_chunks},
          {"discarded", c.discarded_chunks}, {"wasted_physical", c.discarded_physical_bytes},
          {"wasted_logical", c.discarded_logical_bytes}, {"wasted_h2d", c.discarded_h2d_bytes},
          {"ram_copy", c.ram_staging_copy_bytes}};
}
void Gemv(const std::string& path) {
  const auto request = Json::parse(std::cin);
  const auto cap = request.value("capacity", std::size_t{8192});
  ChunkedContainerReader serial_reader(path);
  CachedChunkSession session(path, {cap, 0, 0});
  Json responses = Json::array();
  for (const auto& operation : request.at("operations")) {
    if (operation.value("op", "run") == "clear") { session.ClearWeights(); continue; }
    const auto id = operation.at("matrix").get<std::string>();
    const auto input = operation.at("input").get<std::vector<float>>();
    const auto bias = operation.value("bias", std::vector<float>{});
    const auto prefix = operation.at("prefix").get<std::size_t>();
    const auto run = session.Run(id, input, prefix, bias);
    const auto control = RunChunkedContainerGemv(serial_reader, id, input, prefix, bias, cap);
    Require(Computation(run.computation) == Computation(control), "session/serial mismatch");
    Require(device_allocations.live == cap && host_registrations.live == cap,
            "Run leaked per-call storage or changed persistent slots");
    Require(run.memory.gpu_occupied_bytes == 0 && run.memory.ram_occupied_bytes == 0,
            "zero-retention Run retained payload");
    responses.push_back({{"result", Computation(run.computation)}, {"call", Counters(run.counters)},
                         {"total", Counters(session.Stats().counters)}});
  }
  std::cout << responses.dump() << '\n';
}
#endif
}

int main(int argc, char** argv) {
  try {
#ifdef HARPQ_CACHED_CUDA
    if (argc != 2 && argc != 3) { return 2; }
    int devices = 0;
    Require(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "K4 requires a working CUDA device");
    if (argc == 3 && std::string(argv[2]) == "--gemv") {
      Gemv(argv[1]); EmptyResources(); return 0;
    }
    if (argc == 3) {
      const rlimit no_core{0, 0};
      setrlimit(RLIMIT_CORE, &no_core);
      auto session = std::make_unique<CachedChunkSession>(argv[1]);
      if (std::string(argv[2]) == "--invalid") { return 2; }
      if (std::string(argv[2]) == "--death-thread") {
        auto* raw = session.release();
        std::thread other([&] { delete raw; }); other.join();
      } else if (std::string(argv[2]) == "--death-busy") {
        CachedChunkSessionTestAccess::State(*session).busy = true;
        session.reset();
      } else { return 2; }
      return 1;
    }
    Reservations(argv[1]);
    PreflightAndFailureUnwind(argv[1]);
    AccessGuards(argv[1]);
    EmptyResources();
    RetainedConsumer(argv[1], false);
    RetainedConsumer(argv[1], true);
    Death(argv[0], argv[1], "--death-thread");
    Death(argv[0], argv[1], "--death-busy");
    std::cout << "session reservations, guards, partial-init unwind and consumer lifetime pass\n";
    return 0;
#else
    static_cast<void>(argc); static_cast<void>(argv);
    Reject<ContainerDirectUnavailable>([] { CachedChunkSession unavailable("unused"); },
                                       "unsupported session silently constructed");
    std::cout << "SKIP: session requires Linux CUDA + io_uring; rejecting API stub verified\n";
    return 77;
#endif
  } catch (const std::exception& error) {
    std::cerr << "cached session test failed: " << error.what() << '\n';
#ifdef HARPQ_CACHED_CUDA
    if (device_allocations.live || host_registrations.live) {
      std::cerr << "payload ownership leaked on error\n";
      return 2;
    }
#endif
    return 1;
  }
}
