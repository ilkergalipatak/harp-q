#include "device_projection_ledger.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <thread>

namespace pt = harpq::projection_test;
using namespace harpq::native_runtime;
// Implemented by the separate fault suite; they never set a CUDA context error.
bool FailProjectionMalloc();
bool FailProjectionCopy(cudaMemcpyKind kind, std::size_t bytes, cudaStream_t stream);
bool FaultWorkPending();
const void* ProjectionRamPayload(CachedChunkSession&);
namespace {
enum class Kind { Weight, Registered, Workspace, Array };
struct Entry { const void* ptr{}; std::size_t n{}; Kind kind{}; };
std::array<Entry,256> entries{};
bool reserve = false, active = false, delay = false, bad = false;
std::size_t live(Kind k) {
  std::size_t n = 0; for (auto e : entries) if (e.ptr && e.kind == k) n += e.n; return n;
}
const Entry* entry(const void* ptr, std::size_t n, Kind k) {
  const auto p = reinterpret_cast<std::uintptr_t>(ptr);
  for (const auto& e : entries) {
    auto b = reinterpret_cast<std::uintptr_t>(e.ptr);
    if (e.ptr && e.kind == k && p >= b && n <= e.n && p-b <= e.n-n) return &e;
  }
  return nullptr;
}
void add(const void* p, std::size_t n, Kind k) {
  for (auto& e : entries) if (!e.ptr) { e = {p,n,k}; return; }
  std::abort();
}
void forget(const void* p) {
  if (p) for (auto& e : entries) if (e.ptr == p) { e = {}; return; }
}
pt::Ledger tally;
ProgressiveGemvIoDeviceView io;
cudaStream_t caller;
const void *flag = nullptr, *host_status = nullptr;
std::uintptr_t watch_lo{}, watch_hi{};
std::size_t watched_reads{};
cudaEvent_t seed_event{};
bool seed_pending = false;
bool missing_wait = false;
std::array<cudaStream_t,32> waited{};
void pause_on(cudaStream_t s) {
  if (cudaLaunchHostFunc(s, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); },
                         nullptr) != cudaSuccess) std::abort();
}
void copy(void* dst,const void* src,std::size_t n,cudaMemcpyKind k,cudaStream_t st) {
  auto b=reinterpret_cast<std::uintptr_t>(src);
  if (watch_hi && (k==cudaMemcpyDeviceToHost || k==cudaMemcpyDefault) &&
      b<watch_hi && (b>=watch_lo || n>watch_lo-b)) ++watched_reads;
  if (!active) return;
  if (k == cudaMemcpyHostToDevice) {
    if (entry(src,n,Kind::Registered) && entry(dst,n,Kind::Weight)) tally.weights += n;
    else tally.activation_h2d += n;
  } else if (k == cudaMemcpyDeviceToHost) {
    if (n == sizeof(std::uint32_t) && src == flag && entry(src,n,Kind::Workspace) &&
        (!host_status || host_status == dst)) {
      host_status = dst; tally.status += n;
    } else tally.activation_d2h += n;
  } else if (k == cudaMemcpyDeviceToDevice) {
    if (dst == io.output && entry(src,n,Kind::Workspace)) tally.publication_bytes += n;
    if (entry(src,n,Kind::Workspace) && entry(dst,n,Kind::Workspace)) {
      if (st==caller) { seed_pending=true; seed_event=nullptr; waited.fill(nullptr); }
      else if (!seed_event || std::find(waited.begin(),waited.end(),st)==waited.end()) missing_wait=true;
    }
  } else bad = true;  // cudaMemcpyDefault would hide the requested direction.
}
}
namespace harpq::projection_test {
void WatchIntermediate(const float* p,std::size_t count) {
  watch_lo=reinterpret_cast<std::uintptr_t>(p); watch_hi=watch_lo+count*sizeof(float); watched_reads=0;
}
std::size_t FinishWatching() { watch_lo=watch_hi=0; return watched_reads; }
std::unique_ptr<CachedChunkSession> Open(const std::string& path, WeightCacheConfig config) {
  const auto w = live(Kind::Weight), h = live(Kind::Registered);
  reserve = true;
  struct Reset { ~Reset() { reserve = false; } } reset;
  auto s = std::make_unique<CachedChunkSession>(path,config);
  const auto* ram = ProjectionRamPayload(*s);
  const auto* a = ram ? entry(ram,config.ram_cache_bytes,Kind::Array) : nullptr;
  if (live(Kind::Weight)-w != config.packet_capacity_bytes + config.gpu_cache_bytes ||
      live(Kind::Registered)-h != config.packet_capacity_bytes ||
      (config.ram_cache_bytes ? (!a || a->ptr != ram || a->n != config.ram_cache_bytes) : ram != nullptr))
    throw std::runtime_error("reservation ledger differs from G/R/C");
  return s;
}
void Begin(const ProgressiveGemvIoDeviceView& view, cudaStream_t s, bool delayed) {
  if (active || live(Kind::Workspace) || bad) throw std::runtime_error("dirty projection ledger");
  io=view; caller=s; delay=delayed; flag=nullptr; host_status=nullptr; tally={};
  seed_event=nullptr; seed_pending=false; missing_wait=false; waited.fill(nullptr); active=true;
}
Ledger End() {
  active=false; delay=false;
  if (missing_wait) throw std::runtime_error("consumer missing stage seed dependency");
  if (bad || live(Kind::Workspace) || cudaStreamQuery(caller) != cudaSuccess)
    throw std::runtime_error("projection left live workspace, pending work or unclassified copies");
  return tally;
}
void VerifyEmpty() {
  if (active || bad || std::any_of(entries.begin(),entries.end(),[](auto e){return e.ptr != nullptr;}))
    throw std::runtime_error("projection payload survived session destruction or was released too early");
}
}
extern "C" {
cudaError_t __real_cudaMalloc(void**,std::size_t);
cudaError_t __wrap_cudaMalloc(void** dst,std::size_t n) {
  if (FailProjectionMalloc()) return cudaErrorMemoryAllocation;
  auto s=__real_cudaMalloc(dst,n);
  if (s==cudaSuccess && (reserve || active)) {
    add(*dst,n,reserve ? Kind::Weight : Kind::Workspace);
    if (active) {
      if (!flag && n==sizeof(std::uint32_t)) flag=*dst;
      tally.workspace_peak=std::max(tally.workspace_peak,live(Kind::Workspace));
    }
  }
  return s;
}
cudaError_t __real_cudaFree(void*);
cudaError_t __wrap_cudaFree(void* p) {
  if (p && FaultWorkPending()) bad=true;
  auto s=__real_cudaFree(p); if (s==cudaSuccess) forget(p); return s;
}
cudaError_t __real_cudaHostRegister(void*,std::size_t,unsigned);
cudaError_t __wrap_cudaHostRegister(void* p,std::size_t n,unsigned f) {
  auto s=__real_cudaHostRegister(p,n,f); if (reserve && s==cudaSuccess) add(p,n,Kind::Registered); return s;
}
cudaError_t __real_cudaHostUnregister(void*);
cudaError_t __wrap_cudaHostUnregister(void* p) {
  auto s=__real_cudaHostUnregister(p); if (s==cudaSuccess) forget(p); return s;
}
void* __real__Znam(std::size_t);
void* __wrap__Znam(std::size_t n) {
  auto* p=__real__Znam(n); if (reserve) add(p,n,Kind::Array); return p;
}
void __real__ZdaPv(void*);
void __wrap__ZdaPv(void* p) { forget(p); __real__ZdaPv(p); }
void __real__ZdaPvm(void*,std::size_t);
void __wrap__ZdaPvm(void* p,std::size_t n) { forget(p); __real__ZdaPvm(p,n); }
cudaError_t __real_cudaMemcpy(void*,const void*,std::size_t,cudaMemcpyKind);
cudaError_t __wrap_cudaMemcpy(void* dst,const void* src,std::size_t n,cudaMemcpyKind k) {
  auto s=__real_cudaMemcpy(dst,src,n,k); if (s==cudaSuccess) copy(dst,src,n,k,nullptr); return s;
}
cudaError_t __real_cudaMemcpyAsync(void*,const void*,std::size_t,cudaMemcpyKind,cudaStream_t);
cudaError_t __wrap_cudaMemcpyAsync(void* dst,const void* src,std::size_t n,cudaMemcpyKind k,cudaStream_t st) {
  if (FailProjectionCopy(k,n,st)) return cudaErrorUnknown;
  if (active && delay && st==caller && k==cudaMemcpyDeviceToDevice) {
    pause_on(st); ++tally.delayed_copies;
  }
  auto s=__real_cudaMemcpyAsync(dst,src,n,k,st); if (s==cudaSuccess) copy(dst,src,n,k,st); return s;
}
cudaError_t __real_cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t __real_cudaMemcpy2DAsync(void*,std::size_t,const void*,std::size_t,std::size_t,
                                    std::size_t,cudaMemcpyKind,cudaStream_t);
cudaError_t __wrap_cudaMemcpy2DAsync(void* dst,std::size_t dp,const void* src,std::size_t sp,
                                    std::size_t w,std::size_t h,cudaMemcpyKind k,cudaStream_t st) {
  const auto status=__real_cudaMemcpy2DAsync(dst,dp,src,sp,w,h,k,st);
  if (status==cudaSuccess && active) {
    if (k==cudaMemcpyDeviceToDevice) ++tally.pitched_device_copies;
    for (std::size_t i=0;i<h;++i)
      copy(static_cast<unsigned char*>(dst)+i*dp,static_cast<const unsigned char*>(src)+i*sp,w,k,st);
  }
  return status;
}
cudaError_t __wrap_cudaEventRecord(cudaEvent_t e,cudaStream_t st) {
  auto s=__real_cudaEventRecord(e,st);
  if (s==cudaSuccess && active && st==caller && seed_pending) { seed_event=e; seed_pending=false; }
  return s;
}
cudaError_t __real_cudaStreamWaitEvent(cudaStream_t,cudaEvent_t,unsigned);
cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t st,cudaEvent_t e,unsigned flags) {
  auto s=__real_cudaStreamWaitEvent(st,e,flags);
  if (s==cudaSuccess && active && e==seed_event && st!=caller &&
      std::find(waited.begin(),waited.end(),st)==waited.end()) {
    auto pos=std::find(waited.begin(),waited.end(),nullptr);
    if (pos==waited.end()) std::abort();
    *pos=st;
  }
  return s;
}
}
