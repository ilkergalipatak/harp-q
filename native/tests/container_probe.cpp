#include "harpq/native/container_reader.hpp"
#include "nlohmann/json.hpp"
#include <iostream>
#include <cerrno>
#ifdef HARPQ_CONTAINER_GPU
#include "harpq/container_gemv.hpp"
#include <cuda_runtime_api.h>
#endif

using namespace harpq::native_runtime;
using Json = nlohmann::json;
#ifdef HARPQ_CONTAINER_GPU
class RuntimeUnavailable : public std::runtime_error {
 public:
  RuntimeUnavailable(const char* message, bool cuda) : std::runtime_error(message), cuda(cuda) {}
  bool cuda;
};
#endif
int main(int argc, char** argv) {
  if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--gate")) { return 2; }
  try {
    ContainerReader reader(argv[1]);
    // Test-only synchronization point for a post-validation file mutation.
    if (argc == 3) {
      std::cout << "READY\n" << std::flush;
      std::string signal;
      if (!std::getline(std::cin, signal)) { throw ContainerError("test gate closed"); }
    }
#ifdef HARPQ_CONTAINER_GPU
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      throw RuntimeUnavailable("container GEMV requires a working CUDA GPU", true);
    }
#endif
    Json result;
    result["manifest"] = Json::parse(reader.manifest_json());
    result["records"] = Json::array();
    for (const auto& record : reader.record_json()) { result["records"].push_back(Json::parse(record)); }
    result["matrices"] = Json::object();
    for (const auto& matrix : reader.matrices()) {
      auto& output = result["matrices"][matrix.id];
      output["available"] = Json::array();
      for (const auto& stage : matrix.stages) { output["available"].push_back(stage.available); }
      output["prefixes"] = Json::array();
      const auto& sample = result["manifest"]["metadata"]["samples"][matrix.id];
      const auto input = sample["input"].get<std::vector<float>>();
      const auto bias = sample["bias"].get<std::vector<float>>();
#ifndef HARPQ_CONTAINER_GPU
      ProgressiveMatrix decoded{matrix.geometry, {}};
      for (std::size_t i = 0; i < matrix.stages.size() && matrix.stages[i].available; ++i) {
        decoded.stages.push_back(DecodeStagePayload(reader.ReadStage(matrix.id, i), i, matrix.scale_shape));
      }
#else
      output["services"] = Json::array();
      for (const auto invalid_prefix : {std::size_t{0}, matrix.total_stage_count + 1}) {
        bool rejected = false;
        try { static_cast<void>(RunContainerGemv(reader, matrix.id, input, invalid_prefix, bias)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("invalid public prefix accepted"); }
      }
      bool rejected = false;
      try { static_cast<void>(RunContainerGemv(reader, matrix.id, {}, 1, bias)); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) { throw std::runtime_error("invalid public input shape accepted"); }
      rejected = false;
      try { static_cast<void>(RunContainerGemv(reader, matrix.id, input, 1, bias, 1)); }
      catch (const ContainerError&) { rejected = true; }
      if (!rejected) { throw std::runtime_error("public packet budget ignored"); }
      output["no_bias"] = RunContainerGemv(reader, matrix.id, input, 1).output;
#endif
      for (std::size_t prefix = 1; prefix <= matrix.total_stage_count; ++prefix) {
#ifdef HARPQ_CONTAINER_GPU
        const auto execution = RunContainerGemv(reader, matrix.id, input, prefix, bias);
        Json service{{"output", execution.output}, {"prefix", execution.effective_prefix},
                     {"reads", execution.reads}, {"physical_bytes", execution.physical_bytes},
                     {"logical_bytes", execution.applied_logical_bytes}, {"pool_capacity", execution.packet_pool_bytes},
                     {"stop", static_cast<int>(execution.stop)}};
        output["prefixes"].push_back(service.at("output"));
        service.erase("output");
        output["services"].push_back(service);
#else
        output["prefixes"].push_back(ProgressiveLinearReference(input, 1, decoded,
            std::min(prefix, decoded.stages.size()), bias));
#endif
      }
    }
    std::cout << result.dump() << '\n';
#ifdef HARPQ_CONTAINER_GPU
  } catch (const RuntimeUnavailable& error) {
    std::cerr << error.what() << '\n';
    return (error.cuda ? HARPQ_TEST_REQUIRE_CUDA : HARPQ_TEST_REQUIRE_IO) ? 1 : 77;
  } catch (const ContainerDirectUnavailable& error) {
    std::cerr << error.what() << '\n';
    return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
  } catch (const PacketIoError& error) {
    std::cerr << error.what() << '\n';
    const auto& failure = error.failure();
    if (failure.code == PacketIoErrorCode::kOpenFailed &&
        (failure.system_error == EPERM || failure.system_error == ENOSYS || failure.system_error == EOPNOTSUPP)) {
      return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
    }
    return 1;
#endif
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
