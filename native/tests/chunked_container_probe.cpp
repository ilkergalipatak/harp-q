#include "harpq/native/chunked_container_reader.hpp"
#include "nlohmann/json.hpp"
#include <iostream>
#ifdef HARPQ_CHUNK_GPU
#include "harpq/chunked_container_gemv.hpp"
#include <cuda_runtime_api.h>
#include <limits>
#endif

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
#ifdef HARPQ_CHUNK_GPU
      int devices = 0;
      if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        throw std::runtime_error("v2 GPU test requires a working CUDA device");
      }
      const auto& sample = result["manifest"]["metadata"]["samples"][matrix.id];
      const auto input = sample["input"].get<std::vector<float>>();
      const auto bias = sample["bias"].get<std::vector<float>>();
      for (const auto prefix : {std::size_t{0}, matrix.total_stage_count + 1}) {
        bool rejected = false;
        try { static_cast<void>(RunChunkedContainerGemv(reader, matrix.id, input, prefix, bias)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("invalid chunk prefix accepted"); }
      }
      for (const auto& invalid : {std::vector<float>{}, std::vector<float>(input.size(), std::numeric_limits<float>::infinity())}) {
        bool rejected = false;
        try { static_cast<void>(RunChunkedContainerGemv(reader, matrix.id, invalid, 1, bias)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("invalid chunk input accepted"); }
      }
      bool rejected = false;
      try { static_cast<void>(RunChunkedContainerGemv(reader, matrix.id, input, 1, bias, 4096)); }
      catch (const ContainerError&) { rejected = true; }
      if (!rejected) { throw std::runtime_error("undersized packet cap accepted"); }
      out["no_bias"] = RunChunkedContainerGemv(reader, matrix.id, input, 1).output;
      out["services"] = Json::array();
      for (std::size_t prefix = 1; prefix <= matrix.total_stage_count; ++prefix) {
        const auto run = RunChunkedContainerGemv(reader, matrix.id, input, prefix, bias);
        out["services"].push_back({{"output", run.output}, {"prefix", run.effective_prefix},
            {"reads", run.reads}, {"physical", run.physical_bytes}, {"logical", run.logical_bytes_read},
            {"h2d", run.h2d_bytes}, {"applied", run.applied_logical_bytes},
            {"computed_chunks", run.computed_chunks}, {"discarded_chunks", run.discarded_chunks},
            {"wasted_physical", run.discarded_physical_bytes}, {"wasted_logical", run.discarded_logical_bytes},
            {"wasted_h2d", run.discarded_h2d_bytes}, {"host_packet", run.host_packet_bytes},
            {"device_packet", run.device_packet_bytes}, {"validation_peak", run.host_validation_peak_bytes},
            {"device_vectors", run.device_vector_bytes}, {"host_rows", run.host_row_scratch_bytes},
            {"stop", static_cast<int>(run.stop)}});
      }
#else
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
#endif
    }
    std::cout << result.dump() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
