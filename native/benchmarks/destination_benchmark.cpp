#include "harpq/cuda_packet_ring.hpp"
#include "harpq/native/stage_codec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace harpq::native_runtime;
using Clock = std::chrono::steady_clock;

void Require(bool condition, const char* message) {
  if (!condition) { throw std::runtime_error(message); }
}
void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}
double Us(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::micro>(end - begin).count();
}

class Destination final {
 public:
  Destination() = default;
  ~Destination() { Free(); }
  Destination(const Destination&) = delete;
  Destination& operator=(const Destination&) = delete;
  void Allocate(std::size_t bytes) {
    Require(data_ == nullptr, "destination already allocated");
    CheckCuda(cudaMalloc(&data_, bytes), "cudaMalloc destination");
  }
  void Free() noexcept {
    if (data_ != nullptr && cudaFree(data_) != cudaSuccess) { std::abort(); }
    data_ = nullptr;
  }
  void* data() const noexcept { return data_; }
 private:
  void* data_ = nullptr;
};

struct Sample {
  double transaction_us = 0, allocation_us = 0, copy_wait_us = 0, free_us = 0;
  std::size_t allocations = 0, frees = 0;
};

Sample Transfer(CudaPacketRing& ring, Destination* reusable,
                const std::vector<std::uint8_t>& expected, std::uint32_t crc,
                bool verify, std::vector<std::uint8_t>& observed) {
  auto filling = ring.TryAcquireFilling();
  Require(filling.has_value(), "completed slot was not recycled");
  std::memcpy(filling->bytes().data, expected.data(), expected.size());
  Require(Crc32c(filling->bytes().data, expected.size()) == crc, "host CRC mismatch");
  auto ready = std::move(*filling).Publish({"destination", expected.size(), expected.size(), crc});

  // Declared before the in-flight lease: unwinding proves DMA completion before device free.
  Destination fresh;
  Sample sample;
  const auto begin = Clock::now();
  if (reusable == nullptr) { fresh.Allocate(expected.size()); sample.allocations = 1; }
  const auto allocated_at = Clock::now();
  void* destination = reusable == nullptr ? fresh.data() : reusable->data();
  if (verify) {
    CheckCuda(cudaMemset(destination, 0xA5, expected.size()), "poison destination");
    // Default-stream memset must finish before the ring's nonblocking copy stream starts.
    CheckCuda(cudaDeviceSynchronize(), "wait for poison");
  }
  auto flight = std::move(ready).EnqueueH2d(destination, expected.size());
  Require(flight.WaitAndRecycle() == CompletionState::kComplete, "H2D completion failed");
  const auto copied_at = Clock::now();
  if (verify) {
    CheckCuda(cudaMemcpy(observed.data(), destination, expected.size(), cudaMemcpyDeviceToHost),
              "verify full D2H payload");
    Require(observed == expected, "D2H payload mismatch");
  }
  const auto free_begin = Clock::now();
  if (reusable == nullptr) { fresh.Free(); sample.frees = 1; }
  const auto end = Clock::now();
  sample.transaction_us = Us(begin, end);
  sample.allocation_us = reusable == nullptr ? Us(begin, allocated_at) : 0;
  sample.copy_wait_us = Us(allocated_at, copied_at);
  sample.free_us = reusable == nullptr ? Us(free_begin, end) : 0;
  return sample;
}

void Run(std::size_t bytes, bool reuse, int repeat, bool smoke) {
  CudaPacketRing ring({1, bytes, 4096});
  Destination reusable;
  if (reuse) { reusable.Allocate(bytes); }
  std::array<std::vector<std::uint8_t>, 2> patterns{
      std::vector<std::uint8_t>(bytes), std::vector<std::uint8_t>(bytes)};
  for (std::size_t i = 0; i < bytes; ++i) {
    patterns[0][i] = static_cast<std::uint8_t>(i);
    patterns[1][i] = static_cast<std::uint8_t>(i + 37U);
  }
  const std::array<std::uint32_t, 2> crcs{Crc32c(patterns[0]), Crc32c(patterns[1])};
  std::vector<std::uint8_t> observed(bytes);
  const auto transfer = [&](std::size_t index, bool verify = false) {
    return Transfer(ring, reuse ? &reusable : nullptr, patterns[index % 2], crcs[index % 2],
                    verify, observed);
  };
  const std::size_t warmup = smoke ? 1 : 16777216 / bytes;
  const std::size_t iterations = smoke ? 2 : 268435456 / bytes;
  transfer(0, true);
  for (std::size_t i = 0; i < warmup; ++i) { transfer(i); }
  std::vector<double> latency;
  latency.reserve(iterations);
  Sample total;
  for (std::size_t i = 0; i < iterations; ++i) {
    const auto sample = transfer(i);
    Require(std::isfinite(sample.transaction_us) && sample.transaction_us > 0,
            "invalid transaction clock");
    latency.push_back(sample.transaction_us);
    total.transaction_us += sample.transaction_us;
    total.allocation_us += sample.allocation_us;
    total.copy_wait_us += sample.copy_wait_us;
    total.free_us += sample.free_us;
    total.allocations += sample.allocations;
    total.frees += sample.frees;
  }
  transfer(1, true);
  Require(total.allocations == (reuse ? 0 : iterations) && total.frees == total.allocations,
          "allocation accounting mismatch");
  Require(ring.Snapshot()[0].state == PacketSlotState::kFree, "slot still in use");
  std::sort(latency.begin(), latency.end());
  std::cout << "{\"mode\":\"" << (reuse ? "reuse" : "fresh") << "\",\"repeat\":" << repeat
            << ",\"payload_bytes\":" << bytes << ",\"iterations\":" << iterations
            << ",\"warmup\":" << warmup << ",\"verified_bytes\":" << 2 * bytes
            << ",\"timed_allocations\":" << total.allocations << ",\"timed_frees\":" << total.frees
            << ",\"mean_transaction_us\":" << total.transaction_us / iterations
            << ",\"p50_transaction_us\":" << latency[(iterations - 1) / 2]
            << ",\"p95_transaction_us\":" << latency[static_cast<std::size_t>(std::ceil(0.95 * iterations)) - 1]
            << ",\"mean_allocation_us\":" << total.allocation_us / iterations
            << ",\"mean_copy_wait_us\":" << total.copy_wait_us / iterations
            << ",\"mean_free_us\":" << total.free_us / iterations << '}';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
      throw std::invalid_argument("usage: harpq_destination_benchmark [--smoke]");
    }
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
      std::cerr << "CUDA device unavailable: " << cudaGetErrorString(status) << '\n';
      std::cout << "{\"status\":\"skipped\",\"reason\":\"CUDA device unavailable\"}\n";
      return 77;
    }
    CheckCuda(cudaSetDevice(0), "select device");
    std::cout << std::setprecision(17)
              << "{\"status\":\"ok\",\"scope\":\"serial destination diagnostic; no SSD or compute\","
              << "\"acceptance_evidence\":false,\"smoke\":" << (smoke ? "true" : "false")
              << ",\"results\":[";
    bool first = true;
    std::vector<std::size_t> sizes = smoke ? std::vector<std::size_t>{65536}
                                         : std::vector<std::size_t>{65536, 262144, 1048576};
    for (int repeat = 0; repeat < (smoke ? 1 : 5); ++repeat) {
      for (const auto size : sizes) {
        for (int order = 0; order < 2; ++order) {
          if (!first) { std::cout << ','; }
          first = false;
          Run(size, (order + repeat) % 2 != 0, repeat, smoke);
        }
      }
      std::reverse(sizes.begin(), sizes.end());
    }
    std::cout << "],\"verified\":true}\n";
  } catch (const std::exception& error) {
    std::cerr << "destination benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
