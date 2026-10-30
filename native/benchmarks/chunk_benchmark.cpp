#include "harpq/chunked_container_gemv.hpp"
#include <nlohmann/json.hpp>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <string>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace {
void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
std::size_t Number(const char* text) {
  const std::string value(text);
  if (value.empty() || value.size() > 8 || value.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("invalid bounded integer");
  }
  return std::stoull(value);
}
double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
Json Sample(const ChunkedContainerReader& reader, const std::vector<float>& x,
            const std::vector<float>& bias, std::size_t prefix, std::size_t cap) {
  const auto start = Clock::now();
  const auto r = RunChunkedContainerGemv(reader, "matrix", x, prefix, bias, cap);
  const auto elapsed = Elapsed(start);  // Public synchronous call, including owned resource cleanup.
  return {{"elapsed_ms", elapsed}, {"output", r.output}, {"effective_prefix", r.effective_prefix},
      {"reads", r.reads}, {"physical_bytes", r.physical_bytes}, {"logical_bytes_read", r.logical_bytes_read},
      {"h2d_bytes", r.h2d_bytes}, {"applied_logical_bytes", r.applied_logical_bytes},
      {"computed_chunks", r.computed_chunks}, {"discarded_chunks", r.discarded_chunks},
      {"discarded_physical_bytes", r.discarded_physical_bytes},
      {"discarded_logical_bytes", r.discarded_logical_bytes}, {"discarded_h2d_bytes", r.discarded_h2d_bytes},
      {"host_packet_bytes", r.host_packet_bytes}, {"device_packet_bytes", r.device_packet_bytes},
      {"host_validation_peak_bytes", r.host_validation_peak_bytes},
      {"device_vector_bytes", r.device_vector_bytes}, {"host_row_scratch_bytes", r.host_row_scratch_bytes},
      {"stop", static_cast<int>(r.stop)}};
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 6) { throw std::invalid_argument("usage: harpq_chunk_benchmark CONTAINER PREFIX CAP WARMUP ITERATIONS"); }
    const auto prefix = Number(argv[2]), cap = Number(argv[3]);
    const auto warmup = Number(argv[4]), iterations = Number(argv[5]);
    if (prefix < 1 || prefix > 4 || (cap != 65536 && cap != 262144 && cap != 1048576) ||
        warmup < 1 || warmup > 16 || iterations < 1 || iterations > 16) {
      throw std::invalid_argument("invalid bounded benchmark settings");
    }
    const auto init_start = Clock::now();
    Check(cudaSetDevice(0));
    Check(cudaFree(nullptr));
    Check(cudaDeviceSynchronize());
    const auto init_ms = Elapsed(init_start);
    cudaDeviceProp device{};
    Check(cudaGetDeviceProperties(&device, 0));
    int driver = 0, runtime = 0;
    Check(cudaDriverGetVersion(&driver));
    Check(cudaRuntimeGetVersion(&runtime));
    ContainerLimits limits;
    limits.packet_bytes = cap;
    const auto open_start = Clock::now();
    ChunkedContainerReader reader(argv[1], limits);
    const auto open_ms = Elapsed(open_start);
    const auto& matrix = reader.matrix("matrix");
    const auto rows = matrix.geometry.original_rows, columns = matrix.geometry.original_columns;
    if (reader.matrices().size() != 1 || rows > 1025 || columns > 65536 ||
        matrix.total_stage_count != 4 || matrix.geometry.group_size != 32) {
      throw std::invalid_argument("benchmark requires one bounded group-32 four-stage matrix");
    }
    std::vector<float> x(columns), bias(rows);
    for (std::size_t i = 0; i < columns; ++i) { x[i] = static_cast<float>(static_cast<int>(i * 7 % 23) - 11) / 128; }
    for (std::size_t i = 0; i < rows; ++i) { bias[i] = static_cast<float>(i % 7) / 16; }
    // All present packs and the index are mandatorily SHA-checked by successful construction.
    std::uint64_t hashed = Json::parse(reader.manifest_json()).at("index").at("size").get<std::uint64_t>();
    for (const auto& pack : reader.packs()) { if (pack.available) { hashed += pack.size; } }
    Json result{{"schema_version", 1}, {"status", "ok"}, {"acceptance_evidence", false},
        {"matrix_id", "matrix"}, {"input_scheme", "coordinate-v1"}, {"original_shape", {rows, columns}},
        {"group_size", matrix.geometry.group_size}, {"chunks", matrix.chunks.size()},
        {"prefix", prefix}, {"packet_cap_bytes", cap}, {"warmup", warmup}, {"iterations", iterations},
        {"cuda_init_ms", init_ms}, {"open_validate_ms", open_ms}, {"startup_hash_bytes", hashed},
        {"device", {{"name", device.name}, {"vram_bytes", device.totalGlobalMem},
                     {"driver_api", driver}, {"runtime", runtime}, {"ordinal", 0}}},
        {"warmups", Json::array()}, {"samples", Json::array()}};
    for (std::size_t i = 0; i < warmup; ++i) { result["warmups"].push_back(Sample(reader, x, bias, prefix, cap)); }
    for (std::size_t i = 0; i < iterations; ++i) { result["samples"].push_back(Sample(reader, x, bias, prefix, cap)); }
    std::cout << result.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "chunk benchmark failed: " << error.what() << '\n';
    return 1;  // An unavailable CUDA/direct-I/O path is a failure, never successful evidence.
  }
}
