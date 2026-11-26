// Private, synchronous ctypes boundary. All borrowed pointers expire at return.
#include "harpq/device_projection.hpp"
#include "harpq/native/stage_codec.hpp"
#include "cache_diagnostics_internal.hpp"
#include <array>
#include <algorithm>
#include <cstdio>
#include <exception>

using namespace harpq::native_runtime;
extern "C" const char* hq_eager_pack_hash() noexcept {
  return ChunkedContainerReader::EagerPackHashBackend();
}
extern "C" std::uint32_t hq_crc32c(const unsigned char* bytes, std::size_t size) noexcept {
  return Crc32c(bytes, size);
}
namespace {
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
// Diagnostic library only. A call overwrites any unread observation on this thread.
thread_local diagnostics::Observation latest;
thread_local void* latest_owner = nullptr;
#endif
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
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  if (latest_owner == session) latest_owner = nullptr;
#endif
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
extern "C" const char* hq_open_stage_source(const char* directory, std::uint64_t gpu, std::uint64_t ram,
                                            unsigned layout, void** handle) noexcept {
  return guarded([&] {
    if (!directory || !handle || layout > 2) throw std::invalid_argument("invalid stage source configuration");
    *handle = new CachedChunkSession(directory, WeightCacheConfig{262144,gpu,ram,layout!=0,layout==2,true});
  });
}
extern "C" const char* hq_direct_sources(void* session, std::uint64_t* count) noexcept {
  return guarded([&] {
    if (!session || !count) throw std::invalid_argument("invalid source count query");
    *count=static_cast<CachedChunkSession*>(session)->Stats().counters.direct_source_opens;
  });
}
// Same single-slot reads and general GPU/RAM LRU as the unpinned stage source.
// The reader binds every packet to the externally trusted table before use.
extern "C" const char* hq_open_demand_stage_source(const char* directory, std::uint64_t gpu, std::uint64_t ram,
                                                   unsigned layout, const char* pin, void** handle) noexcept {
  return guarded([&] {
    if (!directory || !handle || !pin || layout != 0) throw std::invalid_argument("invalid demand stage configuration");
    *handle = new CachedChunkSession(directory, WeightCacheConfig{262144,gpu,ram,false,false,true},
                                     {},std::string(pin));
  });
}
extern "C" const char* hq_open_extent_source(const char* directory, std::uint64_t gpu, std::uint64_t ram,
                                             unsigned layout, void** handle) noexcept {
  return guarded([&] {
    if (!directory || !handle || layout>2) throw std::invalid_argument("invalid extent configuration");
    *handle=new CachedChunkSession(directory,WeightCacheConfig{262144,gpu,ram,layout!=0,layout==2,true,true});
  });
}
extern "C" const char* hq_open_demand_extent_source(const char* directory, std::uint64_t gpu, std::uint64_t ram,
                                                    unsigned layout, const char* pin, void** handle) noexcept {
  return guarded([&] {
    if (!directory || !handle || !pin || layout>3) throw std::invalid_argument("invalid demand configuration");
    *handle=new CachedChunkSession(directory,WeightCacheConfig{262144,gpu,ram,layout!=0,layout>=2,true,true,layout==3},
                                   {},std::string(pin));
  });
}
extern "C" const char* hq_extent_groups(void* session,std::uint64_t* count) noexcept {
  return guarded([&] {
    if (!session || !count) throw std::invalid_argument("invalid extent group query");
    *count=static_cast<CachedChunkSession*>(session)->Stats().counters.direct_extent_groups;
  });
}
extern "C" const char* hq_parallel_auth_groups(void* session,std::uint64_t* count) noexcept {
  return guarded([&] {
    if (!session || !count) throw std::invalid_argument("invalid parallel authentication query");
    *count=static_cast<CachedChunkSession*>(session)->Stats().counters.parallel_auth_groups;
  });
}
extern "C" const char* hq_read_quotes(void* handle,std::uint64_t* out,std::size_t cap,std::size_t* count) noexcept {
  return guarded([&]{
    if (!handle || !out || cap!=4 || !count) throw std::invalid_argument("invalid read quote arguments");
    const auto quotes=static_cast<CachedChunkSession*>(handle)->AlignedReadQuotes();
    std::copy(quotes.begin(),quotes.end(),out); *count=quotes.size();
  });
}
extern "C" const char* hq_begin_read_limit(void* handle,std::uint64_t limit) noexcept {
  return guarded([&]{
    if (!handle) throw std::invalid_argument("null read limit session");
    static_cast<CachedChunkSession*>(handle)->BeginReadLimit(limit);
  });
}
extern "C" const char* hq_end_read_limit(void* handle,std::uint64_t* used) noexcept {
  return guarded([&]{
    if (!handle || !used) throw std::invalid_argument("invalid read limit result");
    *used=static_cast<CachedChunkSession*>(handle)->EndReadLimit();
  });
}
static const char* project(void* handle, const char* id, const float* x,
    std::uint64_t nx, float* y, std::uint64_t ny, unsigned prefix, unsigned tokens, cudaStream_t stream,
    std::uint64_t* out, std::size_t count) noexcept {
  return guarded([&] {
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
    latest_owner = nullptr;
    diagnostics::Collector observation;
    diagnostics::Binding binding(observation);
#endif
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
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
    latest = observation.result();
    if (!latest.available || !latest.valid || !latest.closed || latest.exception)
      throw std::runtime_error("incomplete native phase observation");
    latest_owner = handle;
#endif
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
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
extern "C" const char* hq_phase_name_v1(std::size_t i) noexcept {
  return i < diagnostics::names.size() ? diagnostics::names[i] : nullptr;
}
extern "C" const char* hq_peek_extent_clocks_v1(void* handle, std::uint64_t* out, std::size_t n) noexcept {
  return guarded([&] {
    if (!handle || handle != latest_owner || !out || n != 3)
      throw std::invalid_argument("no matching unread extent clocks");
    out[0]=latest.extent_groups; out[1]=latest.extent_read_ns; out[2]=latest.extent_crc_ns;
  });
}
extern "C" const char* hq_take_phases_v1(void* handle, std::uint64_t* out, std::size_t n) noexcept {
  return guarded([&] {
    const auto width = diagnostics::names.size();
    if (!handle || handle != latest_owner || !out || n != 1 + 2*width)
      throw std::invalid_argument("no matching unread projection or invalid diagnostic buffer");
    out[0] = latest.total_ns;
    for (std::size_t i=0; i<width; ++i) {
      out[1+i]=latest.phases[i].ns;
      out[1+width+i]=latest.phases[i].count;
    }
    latest_owner=nullptr;
  });
}
#endif
