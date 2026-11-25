// Private, synchronous ctypes boundary. All borrowed pointers expire at return.
#include "harpq/device_projection.hpp"
#include "harpq/native/stage_codec.hpp"
#include <array>
#include <algorithm>
#include <cstdio>
#include <exception>

using namespace harpq::native_runtime;
extern "C" std::uint32_t hq_crc32c(const unsigned char* bytes, std::size_t size) noexcept {
  return Crc32c(bytes, size);
}
namespace {
template<class F> const char* guarded(F f) noexcept {
  static thread_local char message[512];
  try { f(); return nullptr; }
  catch (const std::exception& e) { std::snprintf(message,sizeof(message),"%s",e.what()); return message; }
  catch (...) { return "unknown native exception"; }
}
}
extern "C" const char* hq_open(const char* directory, std::uint64_t gpu, std::uint64_t ram,
                              void** handle) noexcept {
  return guarded([&] {
    *handle = new CachedChunkSession(directory, WeightCacheConfig{262144,gpu,ram});
  });
}
extern "C" void hq_close(void* session) noexcept {
  delete static_cast<CachedChunkSession*>(session);
}
extern "C" const char* hq_occupied(void* handle, std::uint64_t* gpu, std::uint64_t* ram) noexcept {
  return guarded([&] {
    if (!handle || !gpu || !ram) throw std::invalid_argument("invalid occupancy arguments");
    const auto m=static_cast<CachedChunkSession*>(handle)->Stats().memory;
    *gpu=m.gpu_occupied_bytes; *ram=m.ram_occupied_bytes;
  });
}
extern "C" const char* hq_open_selective_base(const char* directory, std::uint64_t gpu,
                                             std::uint64_t ram, void** handle) noexcept {
  return guarded([&] {
    *handle = new CachedChunkSession(directory, WeightCacheConfig{262144,gpu,ram,true});
  });
}
extern "C" const char* hq_open_compact_base(const char* directory, std::uint64_t gpu,
                                            std::uint64_t ram, void** handle) noexcept {
  return guarded([&] {
    *handle = new CachedChunkSession(directory, WeightCacheConfig{262144,gpu,ram,true,true});
  });
}
static const char* project(void* handle, const char* id, const float* x,
    std::uint64_t nx, float* y, std::uint64_t ny, unsigned prefix, unsigned tokens, cudaStream_t stream,
    std::uint64_t* out, std::size_t count) noexcept {
  return guarded([&] {
    if (!handle || !id || !out || count != 22) throw std::invalid_argument("invalid bridge arguments");
    const auto r = RunPrefillProjection(*static_cast<CachedChunkSession*>(handle), id,
                                      {x,nx,nullptr,0,y,ny},prefix,tokens,stream);
    const auto& c=r.counters; const auto& m=r.memory;
    const std::array<std::uint64_t,22> fields={r.effective_prefix,static_cast<unsigned>(r.stop),
      c.requests,c.gpu_hits,c.ram_hits,c.ssd_logical_bytes,c.ssd_physical_bytes,c.weight_h2d_bytes,
      r.status_d2h_bytes,c.gpu.evictions,c.ram.evictions,m.gpu_reserved_bytes,m.ram_reserved_bytes,
      m.registered_host_bytes,m.streaming_device_bytes,m.device_vector_bytes,m.host_metadata_peak_bytes,
      r.activation_h2d_bytes,r.activation_d2h_bytes,c.computed_chunks,c.discarded_chunks,m.bookkeeping_bytes};
    std::copy(fields.begin(),fields.end(),out);
  });
}
extern "C" const char* hq_project(void* h, const char* id, const float* x,
    std::uint64_t nx, float* y, std::uint64_t ny, unsigned p, cudaStream_t s,
    std::uint64_t* out, std::size_t n) noexcept {
  return project(h,id,x,nx,y,ny,p,1,s,out,n);
}
extern "C" const char* hq_project_rows(void* h, const char* id, const float* x,
    std::uint64_t nx, float* y, std::uint64_t ny, unsigned p, unsigned tokens, cudaStream_t s,
    std::uint64_t* out, std::size_t n) noexcept {
  return project(h,id,x,nx,y,ny,p,tokens,s,out,n);
}
