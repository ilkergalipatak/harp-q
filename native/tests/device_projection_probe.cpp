// Test harness only: uploads and oracle readbacks bracket the measured operator.
#include "harpq/device_projection.hpp"
#include "nlohmann/json.hpp"
#include "../src/serial_gemv_internal.hpp"
#include <cstring>
#include <iostream>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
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
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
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
      const auto expected = host.Run(id, x, prefix, b);
      const auto rows = expected.computation.output.size();
      detail::DeviceFloats input(x.size()), output(rows);
      std::optional<detail::DeviceFloats> bias;
      Upload(input.data, x, stream);
      if (!b.empty()) { bias.emplace(b.size()); Upload(bias->data, b, stream); }
      const ProgressiveGemvIoDeviceView io{input.data, x.size(), bias ? bias->data : nullptr,
                                          b.size(), output.data, rows};
      const auto actual = RunDeviceProjection(device, id, io, prefix, stream);
      const auto y = Read(output.data, rows);
      if (!Same(y, expected.computation.output) || !Same(x, Read(input.data, x.size())) ||
          (bias && !Same(b, Read(bias->data, b.size()))) ||
          actual.effective_prefix != expected.computation.effective_prefix ||
          actual.stop != expected.computation.stop)
        throw std::runtime_error("host/device bitwise or metadata parity failure: "+id);
      observations.push_back({{"output",y},{"prefix",actual.effective_prefix},
        {"stop",static_cast<int>(actual.stop)},{"chunks",actual.counters.computed_chunks},
        {"ssd",actual.counters.ssd_physical_bytes},{"weights",actual.counters.weight_h2d_bytes},
        {"activation_h2d",actual.activation_h2d_bytes},{"activation_d2h",actual.activation_d2h_bytes},
        {"workspace",actual.device_workspace_bytes},{"status",actual.status_d2h_bytes},
        {"host_status",actual.host_status_bytes},{"input_bytes",actual.caller_input_bytes},
        {"bias_bytes",actual.caller_bias_bytes},{"output_bytes",actual.caller_output_bytes}});
    }
    detail::Check(cudaStreamDestroy(producer));
    std::cout << observations.dump() << '\n';
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
