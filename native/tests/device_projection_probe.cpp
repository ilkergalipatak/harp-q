// Test harness only: uploads and oracle readbacks bracket the measured operator.
#include "harpq/device_projection.hpp"
#include "nlohmann/json.hpp"
#include "../src/serial_gemv_internal.hpp"
#include "device_projection_ledger.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>
#include <chrono>

using namespace harpq::native_runtime;
using Json = nlohmann::json;
void CheckProjectionFault(const std::string& directory, const std::string& mode);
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
// Value fields only (never compare struct padding or intentionally different
// host/device activation workspace high-waters).
auto Counts(const WeightCacheCounters& c) {
  return std::array<std::uint64_t, 26>{
      c.requests, c.gpu_hits, c.ram_hits, c.ssd_attempts, c.gpu_hit_logical_bytes,
      c.ram_hit_logical_bytes, c.ssd_logical_bytes, c.ssd_physical_bytes,
      c.weight_h2d_bytes, c.ram_staging_copy_bytes, c.committed_logical_bytes,
      c.computed_chunks, c.discarded_chunks, c.discarded_logical_bytes,
      c.discarded_physical_bytes, c.discarded_h2d_bytes,
      c.gpu.admissions, c.gpu.dependency_bypasses, c.gpu.capacity_bypasses, c.gpu.evictions,
      c.gpu.cascade_victims, c.ram.admissions, c.ram.dependency_bypasses,
      c.ram.capacity_bypasses, c.ram.evictions, c.ram.cascade_victims};
}
auto CacheMemory(const WeightCacheMemory& m) {
  return std::array<std::uint64_t, 8>{m.gpu_reserved_bytes, m.gpu_occupied_bytes, m.gpu_high_water_bytes,
      m.ram_reserved_bytes, m.ram_occupied_bytes, m.ram_high_water_bytes,
      m.streaming_device_bytes, m.registered_host_bytes};
}
void Prefill(const std::string& path) {
  namespace pt = harpq::projection_test;
  Json request; std::cin >> request;
  const auto x = request.at("x").get<std::vector<float>>();
  const auto tokens = request.at("tokens").get<unsigned>();
  const auto prefix = request.at("prefix").get<unsigned>();
  const auto b = request.at("bias").get<std::vector<float>>();
  if (tokens < 1 || tokens > 8 || x.size() != tokens*257 || b.size()!=tokens*129) throw std::runtime_error("bad test input");
  auto owned = pt::Open(path, {8192,0,0});
  detail::DeviceFloats input(x.size()), bias(b.size()), output(tokens*129);
  cudaStream_t stream{};
  detail::Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Upload(input.data, x, stream);
  Upload(bias.data, b, stream);
  const auto scalar = RunDeviceProjection(*owned,"a/İ",{input.data,257,bias.data,129,output.data,129},prefix,stream);
  const ProgressiveGemvIoDeviceView io{input.data,x.size(),bias.data,b.size(),output.data,tokens*129};
  for (const auto n : {0U, 9U, 1U}) {
    try { (void)RunPrefillProjection(*owned,"a/İ",io,prefix,n,stream); }
    catch (const std::invalid_argument&) { continue; }
    throw std::runtime_error("invalid prefill count/extent accepted");
  }
  pt::Begin(io,stream);
  const auto r = RunPrefillProjection(*owned,"a/İ",io,prefix,tokens,stream);
  const auto ledger = pt::End();
  if (ledger.pitched_device_copies != r.counters.computed_chunks)
    throw std::runtime_error("expected one device-only strided write per consumed packet");
  const auto traffic = [](const DeviceProjectionResult& v) {
    return std::array<std::uint64_t,4>{v.counters.ssd_physical_bytes,v.counters.weight_h2d_bytes,
                                       v.status_d2h_bytes,v.counters.requests};
  };
  if (r.device_workspace_bytes != ledger.workspace_peak) throw std::runtime_error("workspace ledger mismatch");
  std::cout << Json({{"y",Read(output.data,tokens*129)},{"actual",traffic(r)},{"scalar",traffic(scalar)},
    {"discarded",r.counters.discarded_chunks},{"effective",r.effective_prefix},{"stop",static_cast<int>(r.stop)},
    {"workspace",ledger.workspace_peak},{"ledger",{ledger.activation_h2d,ledger.activation_d2h,
      ledger.weights,ledger.status,ledger.publication_bytes}}}).dump() << '\n';
  detail::Check(cudaStreamDestroy(stream));
  owned.reset(); pt::VerifyEmpty();
}
void Chain(const std::string& path) {
  namespace pt = harpq::projection_test;
  Json request; std::cin >> request;
  const auto x = request.get<std::vector<float>>();
  if (x.size()!=257) throw std::runtime_error("chain input fixture size");
  auto session=pt::Open(path,{8192,16384,16384});
  detail::DeviceFloats first(257), mid(129), last(3);
  cudaStream_t a{}, b{};
  detail::Check(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking));
  detail::Check(cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking));
  void* pinned=nullptr;
  detail::Check(cudaMallocHost(&pinned,x.size()*sizeof(float)));
  std::memcpy(pinned,x.data(),x.size()*sizeof(float));
  detail::Check(cudaMemset(first.data,0,x.size()*sizeof(float)));
  detail::Check(cudaStreamSynchronize(nullptr));
  detail::Check(cudaLaunchHostFunc(a,[](void*){ std::this_thread::sleep_for(std::chrono::milliseconds(20)); },nullptr));
  detail::Check(cudaMemcpyAsync(first.data,pinned,x.size()*sizeof(float),cudaMemcpyHostToDevice,a));
  pt::WatchIntermediate(mid.data,129);
  std::size_t delayed=0;
  const auto step=[&](const char* id,ProgressiveGemvIoDeviceView io,std::size_t prefix,cudaStream_t stream){
    pt::Begin(io,stream,true);
    const auto r=RunDeviceProjection(*session,id,io,prefix,stream);
    const auto l=pt::End();
    if (r.effective_prefix!=prefix || l.activation_h2d || l.activation_d2h ||
        l.status!=4*(1+r.counters.computed_chunks) || l.weights!=r.counters.weight_h2d_bytes ||
        l.publication_bytes!=io.output_count*sizeof(float))
      throw std::runtime_error("chain traffic or prefix mismatch");
    delayed+=l.delayed_copies;
  };
  step("a/İ",{first.data,257,nullptr,0,mid.data,129},2,a);
  step("z",{mid.data,129,nullptr,0,last.data,3},3,b);
  auto result=Read(last.data,3);
  const auto reads=pt::FinishWatching();
  detail::Check(cudaFreeHost(pinned));
  detail::Check(cudaStreamDestroy(b)); detail::Check(cudaStreamDestroy(a));
  session->ClearWeights(); session.reset(); pt::VerifyEmpty();
  std::cout << Json({{"output",result},{"intermediate_readbacks",reads},{"delayed_copies",delayed}}).dump() << '\n';
}
}
int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[2]) == "--prefill") { Prefill(argv[1]); return 0; }
    if (argc == 3 && std::string(argv[2]) == "--test-chain") { Chain(argv[1]); return 0; }
    if (argc == 4 && std::string(argv[2]) == "--test-fault") {
      CheckProjectionFault(argv[1], argv[3]); harpq::projection_test::VerifyEmpty(); return 0;
    }
    if (argc != 2) return 2;
    Json request; std::cin >> request;
    WeightCacheConfig config{request.at("cap"), request.value("gpu", 0U), request.value("ram", 0U)};
    CachedChunkSession host(argv[1], config);
    auto owned = harpq::projection_test::Open(argv[1], config);
    auto& device = *owned;
    cudaStream_t producer{};
    detail::Check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    Json observations = Json::array();
    for (const auto& item : request.at("calls")) {
      const auto id = item.at("id").get<std::string>();
      const auto prefix = item.at("prefix").get<std::size_t>();
      const auto x = item.at("x").get<std::vector<float>>();
      const auto b = item.at("bias").get<std::vector<float>>();
      const auto stream = item.value("default", false) ? nullptr : producer;
      if (item.value("clear", false)) {
        host.ClearWeights(); device.ClearWeights();
        const auto m = device.Stats().memory;
        if (m.gpu_occupied_bytes || m.ram_occupied_bytes) throw std::runtime_error("clear retained packets");
      }
      if (item.value("host_warm", false)) {
        const auto h = host.Run(id, x, prefix, b), d = device.Run(id, x, prefix, b);
        if (!Same(h.computation.output, d.computation.output) || Counts(h.counters) != Counts(d.counters))
          throw std::runtime_error("host call on mixed session diverged");
      }
      const auto expected = host.Run(id, x, prefix, b);
      const auto rows = expected.computation.output.size();
      detail::DeviceFloats input(x.size()), output(rows);
      std::optional<detail::DeviceFloats> bias;
      Upload(input.data, x, stream);
      if (!b.empty()) { bias.emplace(b.size()); Upload(bias->data, b, stream); }
      const ProgressiveGemvIoDeviceView io{input.data, x.size(), bias ? bias->data : nullptr,
                                          b.size(), output.data, rows};
      if (item.contains("bad_value")) {
        const bool bad_bias = item.at("bad_value") == "bias_inf";
        const auto before = device.Stats();
        const std::vector<float> bad{bad_bias ? std::numeric_limits<float>::infinity()
                                               : std::numeric_limits<float>::quiet_NaN()};
        const std::vector<float> sentinel(rows, 123.0F);
        Upload(output.data, sentinel, stream);
        Upload(bad_bias ? bias.value().data : input.data, bad, stream);
        bool rejected = false;
        try { (void)RunDeviceProjection(device, id, io, prefix, stream); }
        catch (const std::invalid_argument&) { rejected = true; }
        const auto after = device.Stats();
        if (!rejected || after.poisoned || Counts(before.counters) != Counts(after.counters) ||
            CacheMemory(before.memory) != CacheMemory(after.memory) || !Same(Read(output.data, rows), sentinel))
          throw std::runtime_error("invalid input changed session/output or not rejected");
        if (bad_bias) Upload(bias->data, b, stream); else Upload(input.data, x, stream);
      }
      harpq::projection_test::Begin(io,stream,item.value("delay",false));
      const auto actual = RunDeviceProjection(device, id, io, prefix, stream);
      const auto ledger = harpq::projection_test::End();
      const auto y = Read(output.data, rows);
      if (!Same(y, expected.computation.output) || !Same(x, Read(input.data, x.size())) ||
          (bias && !Same(b, Read(bias->data, b.size()))) ||
          actual.effective_prefix != expected.computation.effective_prefix ||
          actual.stop != expected.computation.stop || Counts(actual.counters) != Counts(expected.counters) ||
          Counts(device.Stats().counters) != Counts(host.Stats().counters) ||
          CacheMemory(actual.memory) != CacheMemory(expected.memory))
        throw std::runtime_error("host/device bitwise or metadata parity failure: "+id);
      observations.push_back({{"output",y},{"prefix",actual.effective_prefix},
        {"matrix",id},{"requested",prefix},{"gpu_reserved",actual.memory.gpu_reserved_bytes},
        {"ram_reserved",actual.memory.ram_reserved_bytes},{"packet_capacity",actual.memory.streaming_device_bytes},
        {"ledger",{{"weights",ledger.weights},{"status",ledger.status},
          {"activation_h2d",ledger.activation_h2d},{"activation_d2h",ledger.activation_d2h},
          {"workspace",ledger.workspace_peak},{"published",ledger.publication_bytes}}},
        {"stop",static_cast<int>(actual.stop)},{"chunks",actual.counters.computed_chunks},
        {"ssd",actual.counters.ssd_physical_bytes},{"weights",actual.counters.weight_h2d_bytes},
        {"gpu_hits",actual.counters.gpu_hits},{"ram_hits",actual.counters.ram_hits},
        {"evictions",actual.counters.gpu.evictions+actual.counters.ram.evictions},
        {"bypasses",actual.counters.gpu.dependency_bypasses+actual.counters.ram.dependency_bypasses},
        {"discarded",actual.counters.discarded_chunks},
        {"activation_h2d",actual.activation_h2d_bytes},{"activation_d2h",actual.activation_d2h_bytes},
        {"workspace",actual.device_workspace_bytes},{"status",actual.status_d2h_bytes},
        {"host_status",actual.host_status_bytes},{"input_bytes",actual.caller_input_bytes},
        {"bias_bytes",actual.caller_bias_bytes},{"output_bytes",actual.caller_output_bytes}});
    }
    detail::Check(cudaStreamDestroy(producer));
    owned.reset(); harpq::projection_test::VerifyEmpty();
    std::cout << observations.dump() << '\n';
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
