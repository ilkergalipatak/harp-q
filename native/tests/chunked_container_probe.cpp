#include "harpq/native/chunked_container_reader.hpp"
#include "nlohmann/json.hpp"
#include <iostream>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
int main(int argc, char** argv) {
  if (argc != 2) { return 2; }
  try {
    ChunkedContainerReader reader(argv[1]);
    Json result{{"manifest", Json::parse(reader.manifest_json())}, {"records", Json::array()},
                {"matrices", Json::object()}};
    for (const auto& record : reader.record_json()) { result["records"].push_back(Json::parse(record)); }
    for (const auto& matrix : reader.matrices()) {
      auto& out = result["matrices"][matrix.id];
      out["chunks"] = Json::array();
      for (const auto& chunk : matrix.chunks) {
        Json decoded = Json::array();
        for (std::size_t stage = 0; stage < matrix.total_stage_count; ++stage) {
          if (!chunk.stages[stage] || !chunk.stages[stage]->available) { break; }
          const auto payload = reader.ReadChunk(matrix.id, stage, chunk.index);
          const auto local = DecodeStagePayload(payload, stage, chunk.scale_shape);
          decoded.push_back({{"codes", local.packed_codes}, {"scales", local.scales},
                             {"crc", Crc32c(payload)}});
        }
        out["chunks"].push_back(decoded);
      }
    }
    std::cout << result.dump() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
