#include "harpq/native/container_reader.hpp"
#include "nlohmann/json.hpp"
#include <iostream>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
int main(int argc, char** argv) {
  if (argc != 2) { return 2; }
  try {
    ContainerReader reader(argv[1]);
    Json result;
    result["manifest"] = Json::parse(reader.manifest_json());
    result["records"] = Json::array();
    for (const auto& record : reader.record_json()) { result["records"].push_back(Json::parse(record)); }
    result["matrices"] = Json::object();
    for (const auto& matrix : reader.matrices()) {
      auto& output = result["matrices"][matrix.id];
      output["available"] = Json::array();
      for (const auto& stage : matrix.stages) { output["available"].push_back(stage.available); }
      ProgressiveMatrix decoded{matrix.geometry, {}};
      for (std::size_t i = 0; i < matrix.stages.size() && matrix.stages[i].available; ++i) {
        decoded.stages.push_back(DecodeStagePayload(reader.ReadStage(matrix.id, i), i, matrix.scale_shape));
      }
      output["prefixes"] = Json::array();
      const auto& sample = result["manifest"]["metadata"]["samples"][matrix.id];
      const auto input = sample["input"].get<std::vector<float>>();
      const auto bias = sample["bias"].get<std::vector<float>>();
      for (std::size_t prefix = 1; prefix <= matrix.total_stage_count; ++prefix) {
        output["prefixes"].push_back(ProgressiveLinearReference(input, 1, decoded,
            std::min(prefix, decoded.stages.size()), bias));
      }
    }
    std::cout << result.dump() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
