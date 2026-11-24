#include "../src/device_projection_validation.hpp"
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace harpq::native_runtime;
namespace {
void Check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<typename F> void Reject(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid projection view accepted");
}
void Run() {
  int device;
  Check(cudaGetDevice(&device));
  float *p, *managed, *pinned, *mapped;
  cudaStream_t stream;
  Check(cudaMalloc(&p, 16 * sizeof(float)));
  Check(cudaMallocManaged(&managed, 16 * sizeof(float)));
  Check(cudaHostAlloc(&pinned, 16 * sizeof(float), cudaHostAllocMapped));
  Check(cudaHostGetDevicePointer(&mapped, pinned, 0));
  Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::array<float,16> sentinel;
  sentinel.fill(42);
  Check(cudaMemcpy(p, sentinel.data(), sizeof(sentinel), cudaMemcpyHostToDevice));
  ProgressiveGemvIoDeviceView good{p, 4, p+1, 3, p+4, 3}; // Read/read overlap is legal.
  auto validate = [&](auto io, std::size_t prefix, cudaStream_t s) {
    detail::ValidateProjectionView(io, 3, 4, prefix, 4, device, s);
  };
  for (auto s : {cudaStream_t{}, stream}) {
    for (unsigned k = 1; k <= 4; ++k) validate(good,k,s);
    auto no_bias = good; no_bias.bias = nullptr; no_bias.bias_count = 0;
    validate(no_bias,1,s);
    Reject([&]{validate(good,0,s);});
    Reject([&]{validate(good,5,s);});
    Reject([&]{detail::ValidateProjectionView(good,3,4,4,3,device,s);});
    for (auto ptr : {sentinel.data(), managed, pinned, mapped}) {
      auto bad = good; bad.input = ptr; Reject([&]{validate(bad,1,s);});
      bad = good; bad.output = ptr; Reject([&]{validate(bad,1,s);});
      bad = good; bad.bias = ptr; Reject([&]{validate(bad,1,s);});
    }
    auto bad = good; bad.output = p+3; Reject([&]{validate(bad,1,s);});
    bad = good; bad.bias = p+6; Reject([&]{validate(bad,1,s);});
    bad = good; bad.input = reinterpret_cast<float*>(reinterpret_cast<char*>(p)+1);
    Reject([&]{validate(bad,1,s);});
    bad = good; bad.output_count = 2; Reject([&]{validate(bad,1,s);});
    bad = good; bad.input_count = 2; Reject([&]{validate(bad,1,s);});
    bad = good; bad.bias_count = 0; Reject([&]{validate(bad,1,s);});
    bad = good; bad.bias = nullptr; Reject([&]{validate(bad,1,s);});
    bad = good; bad.input_count = std::numeric_limits<std::uint64_t>::max();
    Reject([&]{detail::ValidateProjectionView(bad,3,bad.input_count,1,4,device,s);});
    Reject([&]{detail::ValidateProjectionView(good,3,4,1,4,device+1,s);});
  }
  Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  Reject([&]{validate(good,1,stream);});
  cudaGraph_t graph;
  Check(cudaStreamEndCapture(stream,&graph));
  Check(cudaGraphDestroy(graph));
  // Same ordinal, foreign context, with all ranges genuinely owned by it.
  CUcontext custom{};
  CUdeviceptr storage{};
  if (cuCtxCreate(&custom, 0, device) != CUDA_SUCCESS ||
      cuMemAlloc(&storage, sizeof(sentinel)) != CUDA_SUCCESS)
    throw std::runtime_error("custom context fixture failed");
  float* foreign = reinterpret_cast<float*>(storage);
  Reject([&]{ validate(ProgressiveGemvIoDeviceView{foreign, 4, nullptr, 0, foreign + 4, 3}, 1, nullptr); });
  if (cuMemFree(storage) != CUDA_SUCCESS || cuCtxDestroy(custom) != CUDA_SUCCESS)
    throw std::runtime_error("custom context teardown failed");
  std::array<float,16> after;
  Check(cudaMemcpy(after.data(), p, sizeof(after), cudaMemcpyDeviceToHost));
  if (after != sentinel) throw std::runtime_error("validation changed payload");
  Check(cudaStreamDestroy(stream)); Check(cudaFree(p)); Check(cudaFree(managed)); Check(cudaFreeHost(pinned));
}
}
int main() {
  try { Run(); std::cout << "projection view validation passed\n"; return 0; }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
