#include "harpq/cached_chunk_session.hpp"
#include "../src/cache_diagnostics_internal.hpp"
#include "../src/cached_validation_internal.hpp"
#include <nlohmann/json.hpp>
#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace {
constexpr std::size_t cap = 262144, mib = 1048576;
void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
std::size_t Number(const Json& value, std::size_t maximum) {
  if (!value.is_number_integer() || value.get<std::uint64_t>() > maximum) {
    throw std::invalid_argument("invalid bounded integer");
  }
  return value.get<std::size_t>();
}
double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
Json Policy(const CachePolicyCounters& c) {
  return {{"admissions", c.admissions}, {"evictions", c.evictions}, {"cascade_victims", c.cascade_victims},
          {"capacity_bypasses", c.capacity_bypasses}, {"dependency_bypasses", c.dependency_bypasses}};
}
Json Counts(const WeightCacheCounters& c) {
  return {{"requests", c.requests}, {"gpu_hits", c.gpu_hits}, {"ram_hits", c.ram_hits},
          {"ssd_attempts", c.ssd_attempts}, {"gpu_bytes", c.gpu_hit_logical_bytes},
          {"ram_bytes", c.ram_hit_logical_bytes}, {"physical", c.ssd_physical_bytes},
          {"logical", c.ssd_logical_bytes}, {"h2d", c.weight_h2d_bytes}, {"ram_copy", c.ram_staging_copy_bytes},
          {"applied", c.committed_logical_bytes}, {"computed", c.computed_chunks}, {"discarded", c.discarded_chunks},
          {"wasted_logical", c.discarded_logical_bytes}, {"wasted_physical", c.discarded_physical_bytes},
          {"wasted_h2d", c.discarded_h2d_bytes}};
}
Json Memory(const WeightCacheMemory& m) {
  return {{"gpu_reserved", m.gpu_reserved_bytes}, {"gpu_occupied", m.gpu_occupied_bytes},
          {"gpu_peak", m.gpu_high_water_bytes}, {"ram_reserved", m.ram_reserved_bytes},
          {"ram_occupied", m.ram_occupied_bytes}, {"ram_peak", m.ram_high_water_bytes},
          {"host", m.registered_host_bytes}, {"streaming", m.streaming_device_bytes}, {"vectors", m.device_vector_bytes}};
}
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
Json Diagnostic(const diagnostics::Collector& collector) {
  const auto& value = collector.result();
  if (!value.available || !value.valid || !value.closed || value.exception) {
    throw std::runtime_error("missing or invalid Run diagnostics");
  }
  Json phases = Json::object();
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < value.phases.size(); ++i) {
    phases[diagnostics::names[i]] = {{"ns", value.phases[i].ns}, {"count", value.phases[i].count}};
    sum += value.phases[i].ns;
  }
  return {{"schema_version", 1}, {"clock", "steady-host-ns"}, {"available", value.available},
    {"valid", value.valid}, {"closed", value.closed}, {"exception", value.exception},
    {"storage_bytes", sizeof(diagnostics::Collector) + sizeof(diagnostics::Binding) +
        sizeof(diagnostics::Call) + 16 * sizeof(diagnostics::Scope)},
    {"total_ns", value.total_ns}, {"phase_sum_ns", sum}, {"unattributed_ns", value.phases[0].ns}, {"phases", phases}};
}
#endif
}

int main(int argc, char** argv) {
  try {
    if (argc != 2) { throw std::invalid_argument("usage: harpq_weight_cache_benchmark CONTAINER < request.json"); }
    std::array<char, 4096> line{};
    if (!std::cin.getline(line.data(), line.size())) { throw std::invalid_argument("invalid bounded request"); }
    const auto request = Json::parse(line.data());
    const std::map<std::string, std::pair<std::size_t, std::size_t>> modes{
      {"serial", {0, 0}}, {"zero", {0, 0}}, {"gpu1", {mib, 0}}, {"gpu32", {32*mib, 0}},
      {"ram1", {0, mib}}, {"ram32", {0, 32*mib}}, {"mixed", {mib, 32*mib}}};
    const auto mode = request.at("mode").get<std::string>(), trace = request.at("trace").get<std::string>();
    const auto prefix = Number(request.at("prefix"), 4), warmup = Number(request.at("warmup"), 2);
    const auto iterations = Number(request.at("iterations"), 3);
    if (!modes.count(mode) || !prefix || (trace != "repeat" && trace != "alternate" && trace != "cleared") ||
        !((warmup == 1 && iterations == 1) || (warmup == 2 && iterations == 3))) {
      throw std::invalid_argument("invalid bounded benchmark settings");
    }
    const auto [gpu, ram] = modes.at(mode);
    const auto manifest_path = std::filesystem::path(argv[1]) / "manifest.json";
    if (std::filesystem::file_size(manifest_path) > mib) { throw std::invalid_argument("benchmark manifest too large"); }
    std::ifstream input_manifest(manifest_path);
    const auto manifest = Json::parse(input_manifest);
    const auto& matrices = manifest.at("matrices");
    if (matrices.size() != 2) { throw std::invalid_argument("benchmark requires matrices A and B"); }
    const auto shape = matrices.at(0).at("original_shape");
    if (shape.size() != 2) { throw std::invalid_argument("invalid shape"); }
    const auto rows = Number(shape.at(0), 1025), columns = Number(shape.at(1), 65536);
    if (!rows || !columns) { throw std::invalid_argument("empty shape"); }
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& matrix = matrices.at(i);
      if (matrix.at("id") != (i ? "B" : "A") || matrix.at("original_shape") != shape ||
          matrix.at("total_stage_count") != 4 || matrix.at("group_size") != 32) {
        throw std::invalid_argument("requires equal group-32 four-stage matrices A and B");
      }
    }
    std::size_t hashed = Number(manifest.at("index").at("size"), 64*mib);
    for (const auto& pack : manifest.at("packs")) {
      hashed += Number(pack.at("size"), 64*mib);
      if (hashed > 64*mib) { throw std::invalid_argument("benchmark fixture exceeds 64 MiB"); }
    }
    // Metadata inspection above is outside construction timing. Each constructor below
    // still performs mandatory SHA verification exactly once; no pre-open reader warms it.
    const auto init_start = Clock::now();
    Check(cudaSetDevice(0)); Check(cudaFree(nullptr)); Check(cudaDeviceSynchronize());
    const auto init_ms = Elapsed(init_start);
    cudaDeviceProp device{};
    Check(cudaGetDeviceProperties(&device, 0));
    int driver = 0, runtime = 0;
    Check(cudaDriverGetVersion(&driver)); Check(cudaRuntimeGetVersion(&runtime));
    ContainerLimits limits; limits.packet_bytes = cap;
    std::unique_ptr<ChunkedContainerReader> reader;
    std::unique_ptr<CachedChunkSession> session;
    const auto construct_start = Clock::now();
    if (mode == "serial") { reader = std::make_unique<ChunkedContainerReader>(argv[1], limits); }
    else { session = std::make_unique<CachedChunkSession>(argv[1], WeightCacheConfig{cap, gpu, ram}, limits); }
    const auto construct_ms = Elapsed(construct_start);
    const char* cached_validation = detail::BorrowedValidationEnabled() ? "borrowed" : "owning";
    Json report{{"schema_version", 1}, {"status", "ok"}, {"acceptance_evidence", false},
      {"cached_validation", cached_validation},
      {"validation_path", mode == "serial" ? "owning" : cached_validation},
      {"diagnostics_enabled", static_cast<bool>(HARPQ_ENABLE_CACHE_DIAGNOSTICS)},
      {"mode", mode}, {"trace", trace}, {"prefix", prefix}, {"shape", shape}, {"cap", cap},
      {"gpu_budget", gpu}, {"ram_budget", ram}, {"warmup", warmup}, {"iterations", iterations},
      {"input_scheme", "coordinate-v1"}, {"startup_hash_bytes", hashed}, {"cuda_init_ms", init_ms},
      {"construct_ms", construct_ms}, {"samples", Json::array()},
      {"device", {{"name", device.name}, {"ordinal", 0}, {"major", device.major}, {"minor", device.minor},
                  {"vram_bytes", device.totalGlobalMem}, {"driver_api", driver}, {"runtime", runtime}}}};
    auto total = Counts({});
    constexpr float factors[]{1.F, -0.75F, 0.5F, 1.25F, -1.F};
    for (std::size_t step = 0; step < warmup + iterations; ++step) {
      const std::string name = trace == "alternate" && step % 2 ? "B" : "A";
      std::vector<float> x(columns), bias(step % 2 ? 0 : rows);
      for (std::size_t i = 0; i < columns; ++i) { x[i] = static_cast<float>(static_cast<int>(i*7%23)-11)/128*factors[step]; }
      for (std::size_t i = 0; i < bias.size(); ++i) { bias[i] = static_cast<float>(i%7)/16; }
      double clear_ms = 0;
      if (session && trace == "cleared") {
        const auto start = Clock::now(); session->ClearWeights(); clear_ms = Elapsed(start);
      }
      ChunkedGemvResult computation;
      WeightCacheCounters counters;
      WeightCacheMemory memory;
      double elapsed = 0;
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
      diagnostics::Collector diagnostic;
      diagnostics::Binding binding(diagnostic);
#endif
      if (session) {
        const auto start = Clock::now();
        const auto result = session->Run(name, x, prefix, bias);
        elapsed = Elapsed(start);  // End before copying/reporting returned stats and vectors.
        computation = result.computation; counters = result.counters; memory = result.memory;
      } else {
        const auto start = Clock::now();
        computation = RunChunkedContainerGemv(*reader, name, x, prefix, bias, cap);
        elapsed = Elapsed(start);
        counters.requests = counters.ssd_attempts = computation.reads;
        counters.ssd_physical_bytes = computation.physical_bytes; counters.ssd_logical_bytes = computation.logical_bytes_read;
        counters.weight_h2d_bytes = computation.h2d_bytes; counters.committed_logical_bytes = computation.applied_logical_bytes;
        counters.computed_chunks = computation.computed_chunks; counters.discarded_chunks = computation.discarded_chunks;
        counters.discarded_physical_bytes = computation.discarded_physical_bytes;
        counters.discarded_logical_bytes = computation.discarded_logical_bytes; counters.discarded_h2d_bytes = computation.discarded_h2d_bytes;
        memory.registered_host_bytes = computation.host_packet_bytes; memory.streaming_device_bytes = computation.device_packet_bytes;
        memory.device_vector_bytes = computation.device_vector_bytes; memory.host_validation_peak_bytes = computation.host_validation_peak_bytes;
      }
      const auto counts = Counts(counters);
      for (auto it = counts.begin(); it != counts.end(); ++it) { total[it.key()] = total[it.key()].get<std::uint64_t>() + it.value().get<std::uint64_t>(); }
      report["samples"].push_back({{"matrix", name}, {"step", step}, {"elapsed_ms", elapsed}, {"clear_ms", clear_ms},
        {"counts", counts}, {"gpu_policy", Policy(counters.gpu)}, {"ram_policy", Policy(counters.ram)},
        {"memory", Memory(memory)}, {"validation_peak", memory.host_validation_peak_bytes},
        {"effective_prefix", computation.effective_prefix}, {"stop", static_cast<int>(computation.stop)}, {"output", computation.output}});
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
      report["samples"].back()["diagnostics"] = Diagnostic(diagnostic);
#else
      report["samples"].back()["diagnostics"] = nullptr;
#endif
    }
    report["total"] = session ? Counts(session->Stats().counters) : total;
    const auto end = Clock::now(); session.reset(); reader.reset(); report["teardown_ms"] = Elapsed(end);
    std::cout << report.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "cache benchmark failed: " << error.what() << '\n';
    return 1;  // CUDA/direct-I/O unavailability is never passing benchmark evidence.
  }
}
