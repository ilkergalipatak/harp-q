#include "../src/device_finite.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using harpq::native_runtime::detail::LaunchFiniteCheck;
void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
void Require(bool condition, const char* reason) {
  if (!condition) { throw std::runtime_error(reason); }
}
template<class T> struct Device final {
  explicit Device(std::size_t count) { Check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))); }
  ~Device() { if (cudaFree(data) != cudaSuccess) { std::abort(); } }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* data = nullptr;
};
struct Stream final {
  Stream() { Check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() {
    if (cudaStreamSynchronize(value) != cudaSuccess || cudaStreamDestroy(value) != cudaSuccess) { std::abort(); }
  }
  cudaStream_t value = nullptr;
};
std::size_t cases = 0;
void Evaluate(const std::vector<float>& input, const std::vector<float>& bias,
              Device<float>& x, Device<float>& b, Device<std::uint32_t>& flag, cudaStream_t stream) {
  if (!input.empty()) { Check(cudaMemcpyAsync(x.data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream)); }
  if (!bias.empty()) { Check(cudaMemcpyAsync(b.data, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream)); }
  // A dirty flag makes missing reset detectable even on the first finite case.
  Check(cudaMemsetAsync(flag.data, 0x7f, sizeof(std::uint32_t), stream));
  Check(LaunchFiniteCheck(input.empty() ? nullptr : x.data, input.size(),
      bias.empty() ? nullptr : b.data, bias.size(), flag.data, stream));
  std::uint32_t actual = 99;
  Check(cudaMemcpyAsync(&actual, flag.data, sizeof(actual), cudaMemcpyDeviceToHost, stream));
  Check(cudaStreamSynchronize(stream));
  const auto finite = [](const auto& values) {
    return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
  };
  Require(actual == (finite(input) && finite(bias) ? 0U : 1U), "finite flag disagrees with CPU oracle");
  // Fixture-only readback proves that scanning did not modify either input view.
  for (const auto& pair : {std::make_pair(&input, x.data), std::make_pair(&bias, b.data)}) {
    if (pair.first->empty()) { continue; }
    std::vector<float> copy(pair.first->size());
    Check(cudaMemcpy(copy.data(), pair.second, copy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Require(std::memcmp(copy.data(), pair.first->data(), copy.size() * sizeof(float)) == 0, "finite check changed input bits");
  }
  ++cases;
}
void Run(cudaStream_t stream) {
  constexpr std::size_t capacity = 262147;  // Beyond the bounded kernel grid and not block-aligned.
  Device<float> x(capacity), bias(capacity);
  Device<std::uint32_t> flag(1);
  for (const auto count : {std::size_t{0}, std::size_t{1}, std::size_t{127}, std::size_t{128},
                           std::size_t{129}, std::size_t{255}, std::size_t{256}, std::size_t{257}, capacity}) {
    std::vector<float> input(count, -0.0F), b(count ? 129 : 0, std::numeric_limits<float>::denorm_min());
    Evaluate(input, b, x, bias, flag, stream);
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
      if (!input.empty()) {
        for (const auto pos : {std::size_t{0}, count / 2, count - 1}) {
          input[pos] = invalid; Evaluate(input, b, x, bias, flag, stream);
          input[pos] = std::numeric_limits<float>::max(); Evaluate(input, b, x, bias, flag, stream);
        }
      }
      if (!b.empty()) {
        b.back() = invalid; Evaluate(input, b, x, bias, flag, stream);
        b.back() = 0; Evaluate(input, b, x, bias, flag, stream);
      }
    }
  }
  Evaluate({}, {std::numeric_limits<float>::infinity()}, x, bias, flag, stream);
  Evaluate({1.0F}, {}, x, bias, flag, stream);
  const auto invalid = cudaErrorInvalidValue;
  Require(LaunchFiniteCheck(nullptr, 1, nullptr, 0, flag.data, stream) == invalid, "accepted missing input");
  Require(LaunchFiniteCheck(x.data, 1, nullptr, 1, flag.data, stream) == invalid, "accepted missing bias");
  Require(LaunchFiniteCheck(x.data, 1, nullptr, 0, nullptr, stream) == invalid, "accepted missing flag");
  Require(LaunchFiniteCheck(x.data, std::numeric_limits<std::size_t>::max(), nullptr, 0, flag.data, stream) == invalid,
          "accepted unaddressable input extent");
  Require(LaunchFiniteCheck(nullptr, 0, bias.data, std::numeric_limits<std::size_t>::max(), flag.data, stream) == invalid,
          "accepted unaddressable bias extent");
  Check(cudaStreamSynchronize(stream));
}
}
int main() {
  try {
    int device = 0;
    Check(cudaGetDevice(&device));  // Required CUDA test: unavailable is failure, not skip.
    cudaDeviceProp properties{};
    Check(cudaGetDeviceProperties(&properties, device));
    Run(nullptr);
    { Stream stream; Run(stream.value); }
    std::cout << cases << " finite checks + 10 invalid-view checks on " << properties.name
              << ": default/nonblocking streams, reset, tails, NaN/Inf, input bits pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "device finite test failed: " << error.what() << '\n';
    return 1;
  }
}
