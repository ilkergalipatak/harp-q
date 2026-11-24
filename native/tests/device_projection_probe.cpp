// Test harness only: uploads and oracle readbacks bracket the measured operator.
#include "harpq/device_projection.hpp"
#include "nlohmann/json.hpp"
#include "../src/serial_gemv_internal.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
void CheckProjectionFault(const std::string& directory, const std::string& mode);
namespace {
bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
}
void Upload(float* dst, const std::vector<float>& src, cudaStream_t stream) {
  detail::Check(cudaMemcpyAsync(dst, src.data(), src.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
}
std::vector<float> Read(const float* src, std::size_t count) {
  std::vector<float> values(count);
  detail::Check(cudaMemcpy(values.data(), src, count*sizeof(float), cudaMemcpyDeviceToHost));
  return values;
}
// Value fields only (never compare struct padding or intentionally different
// host/device activation workspace high-waters).
auto Counts(const WeightCacheCounters& c) {
  return std::array<std::uint64_t, 26>{
      c.requests, c.gpu_hits, c.ram_hits, c.ssd_attempts, c.gpu_hit_logical_bytes,
      c.ram_hit_logical_bytes, c.ssd_logical_bytes, c.ssd_physical_bytes,
      c.weight_h2d_bytes, c.ram_staging_copy_bytes, c.committed_logical_bytes,
      c.computed_chunks, c.discarded_chunks, c.discarded_logical_bytes,
      c.discarded_physical_bytes, c.discarded_h2d_bytes,
      c.gpu.admissions, c.gpu.dependency_bypasses, c.gpu.capacity_bypasses, c.gpu.evictions,
      c.gpu.cascade_victims, c.ram.admissions, c.ram.dependency_bypasses,
      c.ram.capacity_bypasses, c.ram.evictions, c.ram.cascade_victims};
}
auto CacheMemory(const WeightCacheMemory& m) {
  return std::array<std::uint64_t, 8>{m.gpu_reserved_bytes, m.gpu_occupied_bytes, m.gpu_high_water_bytes,
      m.ram_reserved_bytes, m.ram_occupied_bytes, m.ram_high_water_bytes,
      m.streaming_device_bytes, m.registered_host_bytes};
}
}
int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string(argv[2]) == "--test-fault") {
      CheckProjectionFault(argv[1], argv[3]); return 0;
    }
    if (argc != 2) return 2;
    Json request; std::cin >> request;
    WeightCacheConfig config{request.at("cap"), request.value("gpu", 0U), request.value("ram", 0U)};
    CachedChunkSession host(argv[1], config), device(argv[1], config);
    cudaStream_t producer{};
    detail::Check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    Json observations = Json::array();
    for (const auto& item : request.at("calls")) {
      const auto id = item.at("id").get<std::string>();
      const auto prefix = item.at("prefix").get<std::size_t>();
      const auto x = item.at("x").get<std::vector<float>>();
      const auto b = item.at("bias").get<std::vector<float>>();
      const auto stream = item.value("default", false) ? nullptr : producer;
      if (item.value("clear", false)) {
        host.ClearWeights(); device.ClearWeights();
        const auto m = device.Stats().memory;
        if (m.gpu_occupied_bytes || m.ram_occupied_bytes) throw std::runtime_error("clear retained packets");
      }
      if (item.value("host_warm", false)) {
        const auto h = host.Run(id, x, prefix, b), d = device.Run(id, x, prefix, b);
        if (!Same(h.computation.output, d.computation.output) || Counts(h.counters) != Counts(d.counters))
          throw std::runtime_error("host call on mixed session diverged");
      }
      const auto expected = host.Run(id, x, prefix, b);
      const auto rows = expected.computation.output.size();
      detail::DeviceFloats input(x.size()), output(rows);
      std::optional<detail::DeviceFloats> bias;
      Upload(input.data, x, stream);
      if (!b.empty()) { bias.emplace(b.size()); Upload(bias->data, b, stream); }
      const ProgressiveGemvIoDeviceView io{input.data, x.size(), bias ? bias->data : nullptr,
                                          b.size(), output.data, rows};
      if (item.contains("bad_value")) {
        const bool bad_bias = item.at("bad_value") == "bias_inf";
        const auto before = device.Stats();
        const std::vector<float> bad{bad_bias ? std::numeric_limits<float>::infinity()
                                               : std::numeric_limits<float>::quiet_NaN()};
        const std::vector<float> sentinel(rows, 123.0F);
        Upload(output.data, sentinel, stream);
        Upload(bad_bias ? bias.value().data : input.data, bad, stream);
        bool rejected = false;
        try { (void)RunDeviceProjection(device, id, io, prefix, stream); }
        catch (const std::invalid_argument&) { rejected = true; }
        const auto after = device.Stats();
        if (!rejected || after.poisoned || Counts(before.counters) != Counts(after.counters) ||
            CacheMemory(before.memory) != CacheMemory(after.memory) || !Same(Read(output.data, rows), sentinel))
          throw std::runtime_error("invalid input changed session/output or not rejected");
        if (bad_bias) Upload(bias->data, b, stream); else Upload(input.data, x, stream);
      }
      const auto actual = RunDeviceProjection(device, id, io, prefix, stream);
      const auto y = Read(output.data, rows);
      if (!Same(y, expected.computation.output) || !Same(x, Read(input.data, x.size())) ||
          (bias && !Same(b, Read(bias->data, b.size()))) ||
          actual.effective_prefix != expected.computation.effective_prefix ||
          actual.stop != expected.computation.stop || Counts(actual.counters) != Counts(expected.counters) ||
          Counts(device.Stats().counters) != Counts(host.Stats().counters) ||
          CacheMemory(actual.memory) != CacheMemory(expected.memory))
        throw std::runtime_error("host/device bitwise or metadata parity failure: "+id);
      observations.push_back({{"output",y},{"prefix",actual.effective_prefix},
        {"stop",static_cast<int>(actual.stop)},{"chunks",actual.counters.computed_chunks},
        {"ssd",actual.counters.ssd_physical_bytes},{"weights",actual.counters.weight_h2d_bytes},
        {"gpu_hits",actual.counters.gpu_hits},{"ram_hits",actual.counters.ram_hits},
        {"evictions",actual.counters.gpu.evictions+actual.counters.ram.evictions},
        {"bypasses",actual.counters.gpu.dependency_bypasses+actual.counters.ram.dependency_bypasses},
        {"discarded",actual.counters.discarded_chunks},
        {"activation_h2d",actual.activation_h2d_bytes},{"activation_d2h",actual.activation_d2h_bytes},
        {"workspace",actual.device_workspace_bytes},{"status",actual.status_d2h_bytes},
        {"host_status",actual.host_status_bytes},{"input_bytes",actual.caller_input_bytes},
        {"bias_bytes",actual.caller_bias_bytes},{"output_bytes",actual.caller_output_bytes}});
    }
    detail::Check(cudaStreamDestroy(producer));
    std::cout << observations.dump() << '\n';
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
