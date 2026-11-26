#include "harpq/cached_chunk_session.hpp"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#ifdef HARPQ_CACHED_CUDA
#include "diagnostic_call_check.hpp"
#include "../src/cached_chunk_session_internal.hpp"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
extern char** environ;
#include <liburing.h>
extern "C" int __real_io_uring_submit(io_uring*);
static std::size_t readv_calls=0;
extern "C" int __wrap_io_uring_submit(io_uring* ring) {
  const auto& sq=ring->sq;
  const bool readv=sq.sqe_tail-sq.sqe_head==1 && sq.sqes[sq.sqe_head & sq.ring_mask].opcode==IORING_OP_READV;
  const int n=__real_io_uring_submit(ring);
  if (readv && n==1) ++readv_calls;
  return n;
}
extern "C" int __real_io_uring_queue_init(unsigned, io_uring*, unsigned);
extern "C" void __real_io_uring_queue_exit(io_uring*);
static std::size_t opened_queues = 0, live_queues = 0, peak_queues = 0;
static std::function<void()> after_upload;
extern "C" int __wrap_io_uring_queue_init(unsigned entries, io_uring* q, unsigned flags) {
  const auto status = __real_io_uring_queue_init(entries, q, flags);
  if (!status) { ++opened_queues; peak_queues = std::max(peak_queues, ++live_queues); }
  return status;
}
extern "C" void __wrap_io_uring_queue_exit(io_uring* q) {
  __real_io_uring_queue_exit(q);
  if (!live_queues) std::abort();
  --live_queues;
}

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
int malloc_failure_after = -1;  // Test-only vector-allocation failure, owner thread.
std::uint64_t weight_upload_bytes = 0;
std::atomic<bool> eviction_consumer_done{true};
bool guard_eviction_upload = false;
std::size_t eviction_guards = 0;
int interrupt_compute_after = -1;
bool delay_stage_seed = false;
std::atomic<bool> interrupted_consumer_done{true};
std::size_t interrupted_consumers = 0, premature_vector_releases = 0;
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaHostRegister(void*, std::size_t, unsigned int);
extern "C" cudaError_t __real_cudaHostUnregister(void*);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
  if (delay_stage_seed && kind == cudaMemcpyDeviceToDevice) {
    // Widen the default-stream seed / nonblocking-consumer race on warm cache hits.
    const auto status = cudaLaunchHostFunc(nullptr, [](void*) {
      std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }, nullptr);
    if (status != cudaSuccess) { return status; }
  }
  return __real_cudaMemcpy(dst, src, bytes, kind);
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                            cudaMemcpyKind kind, cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToDevice && stream && interrupt_compute_after >= 0) {
    if (interrupt_compute_after-- == 0) {
      ++interrupted_consumers;
      interrupted_consumer_done = false;
      const auto queued = cudaLaunchHostFunc(stream, [](void*) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        interrupted_consumer_done = true;
      }, nullptr);
      if (queued != cudaSuccess) { interrupted_consumer_done = true; return queued; }
      // The real GEMV is already queued on this stream. Its owner must drain before
      // per-call vectors unwind. The guard below also makes lifetime mutants safe.
      return cudaErrorUnknown;
    }
  }
  if (kind == cudaMemcpyHostToDevice && guard_eviction_upload && !eviction_consumer_done.load()) {
    return cudaErrorNotReady;  // Fail safely rather than overwrite a guarded consumer's payload.
  }
  const auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
  if (status == cudaSuccess && kind == cudaMemcpyHostToDevice) {
    weight_upload_bytes += bytes;
    if (after_upload && bytes >= 4096) { auto once=std::move(after_upload); after_upload=nullptr; once(); }
  }
  return status;
}
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, std::size_t bytes) {
  if (malloc_failure_after == 0) { malloc_failure_after = -1; return cudaErrorMemoryAllocation; }
  if (malloc_failure_after > 0) { --malloc_failure_after; }
  const auto status = __real_cudaMalloc(pointer, bytes);
  if (status == cudaSuccess) { device_allocations.Add(*pointer, bytes); }
  return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* pointer) {
  if (pointer && !interrupted_consumer_done.load()) {
    ++premature_vector_releases;
    if (cudaDeviceSynchronize() != cudaSuccess) { std::abort(); }
  }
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
class WeightCachePolicyTestAccess {
 public:
  static std::uint64_t& Revision(WeightCacheTier& tier) { return tier.revision_; }
};
class DirectPacketIoTestAccess {
 public:
  static void Completions(std::vector<int> results) { DirectPackFile::InjectCompletionResultsForTest(std::move(results)); }
  static void Clear() { DirectPackFile::ClearCompletionResultsForTest(); }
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
void RetainedConsumer(const std::string& path, bool destroy, bool execute = false) {
  std::atomic<bool> consumed{false};  // Outlives session even on assertion failure.
  auto session = std::make_unique<CachedChunkSession>(path, WeightCacheConfig{8192, 16384, 8192});
  auto& state = CachedChunkSessionTestAccess::State(*session);
  const auto& matrix = state.reader.matrices().front();
  const auto& chunk = matrix.chunks.front();
  const auto& stage = *chunk.stages[0];
  const auto payload = state.reader.ReadChunk(matrix.id, 0, 0);
  if (execute) {
    static_cast<void>(session->Run(matrix.id, std::vector<float>(matrix.geometry.original_columns, 0.125F), 4));
  } else {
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
  }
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
            cleared.counters.requests == before.counters.requests && cleared.memory.gpu_reserved_bytes == 16384 &&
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
          {"ram_copy", c.ram_staging_copy_bytes}, {"gpu_bytes", c.gpu_hit_logical_bytes},
          {"ram_bytes", c.ram_hit_logical_bytes}};
}
Json PolicyCounters(const CachePolicyCounters& c) {
  return {{"admissions", c.admissions}, {"dependency_bypasses", c.dependency_bypasses},
          {"capacity_bypasses", c.capacity_bypasses}, {"evictions", c.evictions},
          {"cascade_victims", c.cascade_victims}};
}
// Evidence-report ratios only; the production API deliberately exposes raw counters.
Json Ratios(const WeightCacheCounters& c) {
  const auto divide = [&](std::uint64_t denominator) {
    return denominator ? Json(static_cast<double>(c.ssd_physical_bytes) / static_cast<double>(denominator)) : Json(nullptr);
  };
  return {{"physical_per_read_logical", divide(c.ssd_logical_bytes)},
          {"physical_per_committed_logical", divide(c.committed_logical_bytes)}};
}
void Gemv(const std::string& path) {
  const auto request = Json::parse(std::cin);
  const auto cap = request.value("capacity", std::size_t{8192});
  const auto gpu_budget = request.value("gpu_budget", std::size_t{0});
  const auto ram_budget = request.value("ram_budget", std::size_t{0});
  const bool compact = request.value("compact_ram", false);
  const bool ext=request.value("extent_reads",false);
  const auto pinned=cap*(ext?4:1);
  std::optional<std::string> pin;
  if (request.contains("demand_sha256")) pin=request.at("demand_sha256").get<std::string>();
  ChunkedContainerReader serial_reader(path,{},pin);
  const bool second=request.value("second_ram",false);
  CachedChunkSession session(path, {cap, gpu_budget, ram_budget, compact, compact, request.value("reuse_stage_source",false),ext,second},{},pin);
  auto& state = CachedChunkSessionTestAccess::State(session);
  const auto session_fds = FileCount();
  std::size_t observed_vector_high_water = 0;
  const auto observe_run_peak = [&] {
    Require(device_allocations.peak >= cap + gpu_budget && host_registrations.peak == pinned,
            "Run changed pinned registration or device reservation");
    observed_vector_high_water = std::max(observed_vector_high_water, device_allocations.peak - cap - gpu_budget);
  };
  static std::function<void()> before_return;
  Json responses = Json::array();
  for (const auto& operation : request.at("operations")) {
    Json response;
    const auto interrupted_before = interrupted_consumers;
    std::optional<std::uint64_t> run_upload_start;
    try {
      if (operation.value("op", "run") == "clear") {
        if (operation.contains("exhaust_revision")) {
          auto* tier = operation["exhaust_revision"] == "ram" ? state.ram_policy.get() : state.gpu_policy.get();
          Require(tier != nullptr, "revision injection requires enabled tier");
          auto& revision = WeightCachePolicyTestAccess::Revision(*tier);
          const auto saved = revision;
          revision = std::numeric_limits<std::uint64_t>::max();
          try { session.ClearWeights(); }
          catch (...) { revision = saved; throw; }
          revision = saved;
          throw std::runtime_error("exhausted clear unexpectedly succeeded");
        }
        session.ClearWeights(); response["clear"] = true;
      } else if (operation.value("op", "run") == "hold" || operation.value("op", "run") == "release") {
        auto* tier = operation.value("tier", "gpu") == "ram" ? state.ram_policy.get() : state.gpu_policy.get();
        Require(tier != nullptr, "hold requires enabled tier");
        for (const auto& entry : tier->Snapshot().entries) {
          if (operation["op"] == "hold") { tier->Hold(entry.key); }
          else { tier->Release(entry.key); }
        }
        response["control"] = operation["op"];
      } else {
        const auto id = operation.at("matrix").get<std::string>();
        auto input = operation.at("input").get<std::vector<float>>();
        auto bias = operation.value("bias", std::vector<float>{});
        const auto prefix = operation.at("prefix").get<std::size_t>();
        if (operation.contains("nonfinite")) {
          if (operation["nonfinite"] == "input") { input.at(0) = std::numeric_limits<float>::infinity(); }
          else { bias.at(0) = std::numeric_limits<float>::quiet_NaN(); }
        }
        if (operation.value("arithmetic", false)) { std::fill(input.begin(), input.end(), std::numeric_limits<float>::max()); }
        if (operation.contains("exhaust_counter")) {
          if (operation["exhaust_counter"] == "requests") { state.counters.requests = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "gpu_hits") { state.counters.gpu_hits = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "gpu_bytes") { state.counters.gpu_hit_logical_bytes = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "evictions") { state.counters.gpu.evictions = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "ram_hits") { state.counters.ram_hits = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "ram_bytes") { state.counters.ram_hit_logical_bytes = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "ram_copy") { state.counters.ram_staging_copy_bytes = std::numeric_limits<std::uint64_t>::max(); }
          else if (operation["exhaust_counter"] == "ram_evictions") { state.counters.ram.evictions = std::numeric_limits<std::uint64_t>::max(); }
          else { state.counters.ssd_physical_bytes = std::numeric_limits<std::uint64_t>::max(); }
        }
        if (operation.contains("consumer_failure_after")) {
          CudaPacketDevicePoolTestAccess::Fault(4, operation["consumer_failure_after"].get<std::size_t>());
        }
        malloc_failure_after = operation.value("malloc_failure_after", -1);
        interrupt_compute_after = operation.value("interrupt_compute_after", -1);
        delay_stage_seed = operation.value("delay_stage_seed", false);
        if (operation.contains("read_completions")) {
          DirectPacketIoTestAccess::Completions(operation["read_completions"].get<std::vector<int>>());
        }
        if (operation.value("no_new_packet", false)) { CudaPacketDevicePoolTestAccess::Fault(1); }
        if (operation.value("queued_eviction", false)) {
          state.before_eviction_for_test = [](CudaPacketTransfer& victim) {
            ++eviction_guards;
            eviction_consumer_done = false;
            guard_eviction_upload = true;
            Check(cudaLaunchHostFunc(victim.consumer_stream(), [](void*) {
              std::this_thread::sleep_for(std::chrono::milliseconds(80));
              eviction_consumer_done = true;
            }, nullptr));
          };
        }
        const auto mutate_pack = [&, id] {
          const auto& stage = *state.reader.matrix(id).chunks.front().stages.at(operation.value("mutate_stage", std::size_t{0}));
          std::fstream file(path + "/" + state.reader.packs()[stage.pack_index].name,
                            std::ios::binary | std::ios::in | std::ios::out);
          char byte = 0;
          file.read(&byte, 1); byte ^= 1; file.seekp(0); file.write(&byte, 1); file.flush();
          Require(bool(file), "fixture mutation failed");
        };
        if (operation.value("mutate_before", false)) { mutate_pack(); }
        if (operation.value("mutate_after_upload", false)) { after_upload=mutate_pack; }
        if (operation.contains("corrupt_ram")) {
          const CacheKey key{id, operation.value("corrupt_chunk", std::uint64_t{0}),
                             operation.value("corrupt_stage", std::uint64_t{0})};
          const auto& chunk = state.reader.matrix(id).chunks.at(key.chunk_index);
          std::size_t offset;
          if (compact) {
            auto* slot = state.base_plan->Compact(chunk,key.stage);
            Require(slot && slot->resident, "compact corruption needs resident packet");
            offset = slot->offset;
          } else {
            Require(state.ram_policy && state.ram_policy->Contains(key), "RAM corruption needs resident packet");
            offset = *state.ram_policy->Plan(key).slot() * cap;
          }
          auto* bytes = state.ram_payload.get() + offset;
          // CRC case changes valid packed codes; codec case damages the header.
          bytes[operation["corrupt_ram"] == "codec" ? 0 : 20] ^= 1;
          if (operation["corrupt_ram"] == "codec") {
            // Test-only: bypass CRC to prove the independent codec check is fatal too.
            auto& descriptor = const_cast<ContainerStage&>(*chunk.stages.at(key.stage));
            descriptor.request.expected_crc32c = Crc32c(bytes, descriptor.request.logical_bytes);
          }
        }
        if (operation.value("mutate_after", false)) {
          before_return = mutate_pack;
          state.before_return_for_test = [] { before_return(); };
        }
        const auto upload_before = weight_upload_bytes;
        run_upload_start = upload_before;
        device_allocations.peak = device_allocations.live;
        host_registrations.peak = host_registrations.live;
        const auto guards_before = eviction_guards;
        const auto queues_before = opened_queues;
        const auto vectors_before=readv_calls;
        if (operation.contains("limit")) session.BeginReadLimit(operation.at("limit").get<std::uint64_t>());
        peak_queues = 0;
        const auto run = ObservedRun([&] { return session.Run(id, input, prefix, bias); });
        const auto actual_opens = opened_queues - queues_before;
        const auto actual_queue_peak = peak_queues;
        Require(actual_opens == run.counters.direct_source_opens, "reported/actual direct source count mismatch");
        const auto actual_upload = weight_upload_bytes - upload_before;
        observe_run_peak();
        run_upload_start.reset();  // Exclude the independent serial control below.
        DirectPacketIoTestAccess::Clear();
        Require(run.counters.weight_h2d_bytes == actual_upload, "reported/actual CUDA weight upload mismatch");
        if (operation.value("no_new_packet", false)) {
          Reject<std::exception>([&] { CudaPacketDevicePool extra(1, cap); }, "Run allocated a fresh packet destination");
        }
        if (operation.value("control", true)) {
          const auto control = ObservedRun([&] { return RunChunkedContainerGemv(serial_reader, id, input, prefix, bias, cap); });
          const auto actual = Computation(run.computation), expected = Computation(control);
          if (!gpu_budget && !ram_budget) { Require(actual == expected, "session/serial mismatch"); }
          else {
            for (const auto* key : {"output", "prefix", "stop", "applied", "computed", "discarded"}) {
              Require(actual.at(key) == expected.at(key), ("cached/serial computation mismatch: " + std::string(key) +
                      " actual=" + actual.at(key).dump() + " expected=" + expected.at(key).dump()).c_str());
            }
          }
        }
        Require(run.memory.gpu_occupied_bytes <= gpu_budget && run.memory.ram_occupied_bytes <= ram_budget,
                "Run exceeded retention budget");
        response = {{"result", Computation(run.computation)}, {"call", Counters(run.counters)}};
        if (operation.contains("limit")) response["charged"]=session.EndReadLimit();
        response["gpu_call"] = PolicyCounters(run.counters.gpu);
        if (ext) response["readv_calls"]=readv_calls-vectors_before;
        response["ram_call"] = PolicyCounters(run.counters.ram);
        response["call_ratios"] = Ratios(run.counters);
        response["actual_weight_h2d"] = actual_upload;
        response["opened_queues"] = actual_opens;
        response["peak_queues"] = actual_queue_peak;
        response["guarded_evictions"] = eviction_guards - guards_before;
      }
    } catch (const std::exception& error) {
      response["error"] = error.what();
      if (run_upload_start) {
        observe_run_peak();
        response["actual_weight_h2d"] = weight_upload_bytes - *run_upload_start;
      }
    }
    after_upload = nullptr;
    Require(live_queues == 0, "I/O queue escaped Run/failure");
    state.before_return_for_test = nullptr; before_return = {};
    state.before_eviction_for_test = nullptr;
    if (guard_eviction_upload) {
      guard_eviction_upload = false;
      Check(cudaDeviceSynchronize());  // Also keeps deliberate early-release mutants safe.
      Require(eviction_consumer_done.load(), "eviction consumer did not drain");
    }
    malloc_failure_after = -1; CudaPacketDevicePoolTestAccess::Fault(0);
    interrupt_compute_after = -1;
    delay_stage_seed = false;
    Require(interrupted_consumer_done.load() && premature_vector_releases == 0,
            "interrupted consumer outlived call vectors");
    response["interrupted_consumers"] = interrupted_consumers - interrupted_before;
    DirectPacketIoTestAccess::Clear();
    Require(device_allocations.live == cap + gpu_budget && host_registrations.live == pinned,
            "Run leaked per-call storage or changed persistent slots");
    Require(state.streaming_pool->in_use() == 0 && state.ring->TryAcquireFilling().has_value(),
            "Run leaked an active streaming lease");
    const auto stats = session.Stats();
    if (stats.counters.computed_chunks) {
      Require(stats.memory.host_validation_peak_bytes > 0, "owning validation scratch lost");
    }
    Require(FileCount() == session_fds, "Run/Clear leaked file descriptors");
    Require(stats.memory.device_vector_bytes == observed_vector_high_water, "observed/reported vector high-water mismatch");
    response["total"] = Counters(stats.counters);
    response["total_ratios"] = Ratios(stats.counters);
    response["poisoned"] = stats.poisoned;
    response["parallel_auth_groups"] = stats.counters.parallel_auth_groups;
    response["gpu_total"] = PolicyCounters(stats.counters.gpu);
    response["ram_total"] = PolicyCounters(stats.counters.ram);
    if (!stats.poisoned) {
      if (second) response["quotes"]=session.AlignedReadQuotes();
      auto residents = Json::array();
      if (state.gpu_policy) {
        const auto policy = state.gpu_policy->Snapshot();
        Require(policy.occupied_bytes == stats.memory.gpu_occupied_bytes &&
                policy.high_water_bytes == stats.memory.gpu_high_water_bytes &&
                PolicyCounters(policy.counters) == PolicyCounters(stats.counters.gpu), "policy/payload accounting mismatch");
        for (const auto& entry : policy.entries) {
          const auto& payload = state.gpu_entries.at(entry.slot);
          const auto& chunk = state.reader.matrix(entry.key.matrix_id).chunks.at(entry.key.chunk_index);
          Require(payload.transfer && payload.transfer->device_data() && payload.chunk == &chunk &&
                  payload.stage == &*chunk.stages.at(entry.key.stage), "policy/payload residency mismatch");
          residents.push_back({{"matrix", entry.key.matrix_id}, {"chunk", entry.key.chunk_index},
              {"stage", entry.key.stage}, {"slot", entry.slot}, {"last_use", entry.last_use}, {"held", entry.held}});
        }
      }
      response["resident"] = std::move(residents);
      auto ram_residents = Json::array();
      if (state.ram_policy) {
        const auto policy = state.ram_policy->Snapshot();
        Require(policy.occupied_bytes == stats.memory.ram_occupied_bytes &&
                policy.high_water_bytes == stats.memory.ram_high_water_bytes &&
                PolicyCounters(policy.counters) == PolicyCounters(stats.counters.ram), "RAM policy/payload accounting mismatch");
        for (const auto& entry : policy.entries) {
          const auto& payload = state.ram_entries.at(entry.slot);
          const auto& chunk = state.reader.matrix(entry.key.matrix_id).chunks.at(entry.key.chunk_index);
          Require(payload.chunk == &chunk && payload.stage == &*chunk.stages.at(entry.key.stage),
                  "RAM policy/payload residency mismatch");
          ram_residents.push_back({{"matrix", entry.key.matrix_id}, {"chunk", entry.key.chunk_index},
              {"stage", entry.key.stage}, {"slot", entry.slot}, {"last_use", entry.last_use}, {"held", entry.held}});
        }
      }
      response["ram_resident"] = std::move(ram_residents);
    }
    response["memory"] = {{"host", stats.memory.registered_host_bytes},
        {"streaming", stats.memory.streaming_device_bytes}, {"vectors", stats.memory.device_vector_bytes},
        {"validation", stats.memory.host_validation_peak_bytes}, {"metadata", stats.memory.host_metadata_peak_bytes},
        {"gpu_reserved", stats.memory.gpu_reserved_bytes}, {"gpu_occupied", stats.memory.gpu_occupied_bytes},
        {"gpu_peak", stats.memory.gpu_high_water_bytes}, {"ram_reserved", stats.memory.ram_reserved_bytes},
        {"ram_occupied", stats.memory.ram_occupied_bytes}, {"ram_peak", stats.memory.ram_high_water_bytes}};
    response["cached_validation"] = "owning";
    responses.push_back(std::move(response));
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
    RetainedConsumer(argv[1], false, true);
    RetainedConsumer(argv[1], true, true);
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
