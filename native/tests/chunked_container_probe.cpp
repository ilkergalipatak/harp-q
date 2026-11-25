#include "harpq/native/chunked_container_reader.hpp"
#include "nlohmann/json.hpp"
#include <iostream>
#ifdef HARPQ_CHUNK_GPU
#include "diagnostic_call_check.hpp"
#include "harpq/chunked_container_gemv.hpp"
#include "harpq/cuda_direct_packet_io.hpp"
#include <cuda_runtime_api.h>
#include <limits>
namespace harpq::native_runtime {
class CudaPacketDevicePoolTestAccess final {
 public:
  static void Fault(std::uint32_t mask, std::size_t after = 0) {
    CudaPacketDevicePool::InjectFaultsForTest(mask, after);
  }
};
class CudaPacketRingTestAccess final {
 public:
  static void RegistrationFailure() { CudaPacketRing::InjectFaultsForTest(1); }
};
}
#endif

using namespace harpq::native_runtime;
using Json = nlohmann::json;
int main(int argc, char** argv) {
  if (argc==2 && std::string(argv[1])=="--pack-hash") {
    std::cout << ChunkedContainerReader::EagerPackHashBackend() << '\n';
    return 0;
  }
  if (argc == 5 && std::string(argv[2]) == "--sample") {
    try {
      std::optional<std::string> pin;
      if (std::string(argv[3]) != "-") pin = argv[3];
      ChunkedContainerReader reader(argv[1], {}, pin);
      const auto prefix = std::stoul(argv[4]);
      const auto& matrix = reader.matrices().front();
      if (prefix > matrix.total_stage_count) return 2;
      for (std::size_t i=0; i<prefix; ++i) reader.ReadChunk(matrix.id,i,0);
      std::cout << reader.record_json().size() << " records, " << prefix << " packets consumed\n";
      return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  }
  if (argc != 2 && !(argc == 3 && (std::string(argv[2]) == "--gate" || std::string(argv[2]) == "--faults"))) { return 2; }
  try {
    ChunkedContainerReader reader(argv[1]);
    if (argc == 3 && std::string(argv[2]) == "--gate") {
      std::cout << "READY\n" << std::flush;
      std::string signal;
      if (!std::getline(std::cin, signal)) { throw ContainerError("test gate closed"); }
    }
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
      const auto cap = result["manifest"]["metadata"].value("runtime_cap", std::size_t{256 * 1024});
      if (argc == 3 && std::string(argv[2]) == "--faults") {
        const auto execute = [&] { return ObservedRun([&] { return RunChunkedContainerGemv(reader, matrix.id, input, 4, bias, cap); }); };
        const auto must_fail = [&] {
          bool failed = false;
          try { static_cast<void>(execute()); } catch (const std::exception&) { failed = true; }
          if (!failed) { throw std::runtime_error("injected GPU failure was swallowed"); }
        };
        CudaPacketRingTestAccess::RegistrationFailure();
        must_fail();
        CudaPacketDevicePoolTestAccess::Fault(1);
        must_fail();
        CudaPacketDevicePoolTestAccess::Fault(4, matrix.chunks.size() + 1);
        must_fail();  // Error after base and a successful residual chunk must remain fatal.
        CudaPacketDevicePoolTestAccess::Fault(1, 1);
        if (execute().effective_prefix != 4) { throw std::runtime_error("single-slot run failed"); }
        bool pending = false;
        try { CudaPacketDevicePool next_pool(1, 8192); }
        catch (const std::exception&) { pending = true; }
        if (!pending) { throw std::runtime_error("runtime used more than one packet allocation"); }
        CudaPacketDevicePoolTestAccess::Fault(0);
        if (execute().effective_prefix != 4) { throw std::runtime_error("retry after faults failed"); }
        out["fault_checks"] = 5;
      }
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
      for (const auto& invalid : {std::vector<float>(bias.size() + 1),
                                  std::vector<float>(bias.size(), std::numeric_limits<float>::quiet_NaN())}) {
        bool rejected = false;
        try { static_cast<void>(RunChunkedContainerGemv(reader, matrix.id, input, 1, invalid)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("invalid chunk bias accepted"); }
      }
      bool rejected = false;
      try { static_cast<void>(RunChunkedContainerGemv(reader, matrix.id, input, 1, bias, 4096)); }
      catch (const ContainerError&) { rejected = true; }
      if (!rejected) { throw std::runtime_error("undersized packet cap accepted"); }
      out["no_bias"] = RunChunkedContainerGemv(reader, matrix.id, input, 1, {}, cap).output;
      out["services"] = Json::array();
      for (std::size_t prefix = 1; prefix <= matrix.total_stage_count; ++prefix) {
        const auto run = ObservedRun([&] { return RunChunkedContainerGemv(reader, matrix.id, input, prefix, bias, cap); });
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
