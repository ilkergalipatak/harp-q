// Linked ONLY into the disposable test process. Production has no fault switches.
#include "harpq/device_projection.hpp"
#include "../src/cached_chunk_session_internal.hpp"
#include "../src/serial_gemv_internal.hpp"
#include <filesystem>
#include <chrono>
#include <iostream>
#include <limits>

using namespace harpq::native_runtime;
namespace harpq::native_runtime {
class CachedChunkSessionTestAccess {
 public:
  static auto& State(CachedChunkSession& s) { return *s.impl_; }
};
}
namespace {
int malloc_after = -1, status_after = -1;
std::filesystem::path fixture_pack;
void Require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*,const void*,std::size_t,cudaMemcpyKind,cudaStream_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t n) {
  if (malloc_after >= 0 && malloc_after-- == 0) return cudaErrorMemoryAllocation;
  return __real_cudaMalloc(p,n);
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst,const void* src,std::size_t n,
                                            cudaMemcpyKind kind,cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost && n == sizeof(std::uint32_t) &&
      status_after >= 0 && status_after-- == 0) return cudaErrorUnknown;
  return __real_cudaMemcpyAsync(dst,src,n,kind,stream);
}
void CheckProjectionFault(const std::string& directory, const std::string& mode) {
  CachedChunkSession session(directory, {8192, 0, mode == "ram_crc" ? 16384U : 0U});
  auto& state = CachedChunkSessionTestAccess::State(session);
  const auto& matrix = state.reader.matrix("z");
  const auto rows = matrix.geometry.original_rows, cols = matrix.geometry.original_columns;
  detail::DeviceFloats x(cols), y(rows);
  const std::vector<float> input(cols, mode == "arithmetic" ? std::numeric_limits<float>::max() : 0.5F);
  const std::vector<float> sentinel(rows, 19.0F);
  detail::Check(cudaMemcpy(x.data,input.data(),cols*sizeof(float),cudaMemcpyHostToDevice));
  const ProgressiveGemvIoDeviceView io{x.data,cols,nullptr,0,y.data,rows};
  auto run = [&]{ return RunDeviceProjection(session,"z",io,1,nullptr); };
  if (mode == "ram_crc") {
    (void)run();
    const CacheKey key{"z",0,0};
    Require(state.ram_policy->Contains(key),"RAM fault failed to prime actual packet");
    const auto slot = state.ram_policy->Plan(key).slot().value();
    state.ram_payload[slot * state.config.packet_capacity_bytes + 20] ^= 1;
  } else if (mode == "identity") {
    fixture_pack = std::filesystem::path(directory) / "base.pack";
    state.before_return_for_test = []{
      const auto m = std::filesystem::last_write_time(fixture_pack);
      std::filesystem::last_write_time(fixture_pack, m + std::chrono::seconds(2));
    };
  }
  detail::Check(cudaMemcpy(y.data,sentinel.data(),rows*sizeof(float),cudaMemcpyHostToDevice));
  // After the flag is allocated / after the input status read: exercise partial
  // allocation cleanup and a consumer with an already-enqueued real GEMV.
  if (mode == "allocation") malloc_after = 1;
  if (mode == "status_copy") status_after = 1;
  bool matched = false;
  try { (void)run(); }
  catch (const RequiredPacketLoadError& e) {
    matched = mode == "base_crc" && e.failure().code == PacketIoErrorCode::kChecksumMismatch;
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    matched = (mode == "base_codec" && what == "stage payload magic is invalid") ||
              (mode == "ram_crc" && what == "cached RAM CRC mismatch") ||
              (mode == "identity" && what == "file changed after validation") ||
              (mode == "arithmetic" && what == "nonfinite session arithmetic") ||
              (mode == "allocation" && what == cudaGetErrorString(cudaErrorMemoryAllocation)) ||
              (mode == "status_copy" && what == cudaGetErrorString(cudaErrorUnknown));
    if (!matched) throw;
  }
  Require(matched && session.Stats().poisoned, "did not reject and poison for the injected cause");
  Require(malloc_after == -1 && status_after == -1, "injection was not reached");
  for (int action = 0; action < 2; ++action) {
    bool rejected = false;
    try { if (action == 0) (void)run(); else session.ClearWeights(); }
    catch (const std::logic_error& e) { rejected = std::string(e.what()) == "session is poisoned"; }
    Require(rejected, "poisoned session accepted retry or clear");
  }
  std::vector<float> out(rows);
  detail::Check(cudaMemcpy(out.data(),y.data,rows*sizeof(float),cudaMemcpyDeviceToHost));
  Require(out == sentinel, "prepublication fault changed output");
  std::cout << mode << ": poisoned, retry rejected\n";
}
