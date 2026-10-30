#include "harpq/native/stage_codec.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using harpq::native_runtime::Crc32c;

std::uint32_t Bitwise(const std::vector<std::uint8_t>& data) {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (auto byte : data) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1U) ^ ((crc & 1U) ? 0x82F63B78U : 0U);
    }
  }
  return crc ^ 0xFFFFFFFFU;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) { throw std::invalid_argument("usage: harpq_crc32c_benchmark [--smoke]"); }
    std::cout << std::setprecision(17)
              << "{\"scope\":\"hot-buffer CPU CRC32C only\",\"acceptance_evidence\":false,\"results\":[";
    bool first = true;
    volatile std::uint32_t sink = 0;
    for (std::size_t bytes : {65536U, 262144U, 1048576U}) {
      std::vector<std::uint8_t> data(bytes);
      for (std::size_t i = 0; i < bytes; ++i) { data[i] = static_cast<std::uint8_t>(i); }
      if (Crc32c(data) != Bitwise(data)) { throw std::runtime_error("CRC bitwise oracle mismatch"); }
      const std::size_t warmup = smoke ? 1 : 16777216 / bytes;
      const std::size_t iterations = smoke ? 4 : 268435456 / bytes;
      for (int repeat = 0; repeat < (smoke ? 1 : 5); ++repeat) {
        for (std::size_t i = 0; i < warmup; ++i) { sink = Crc32c(data, sink); }
        const auto cpu_begin = std::clock();
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
          // A changing seed and observable result prevent hoisting or dead-code removal.
          sink = Crc32c(data, sink);
        }
        const double elapsed_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - begin).count();
        const auto cpu_end = std::clock();
        if (cpu_begin == static_cast<std::clock_t>(-1) ||
            cpu_end == static_cast<std::clock_t>(-1) || cpu_end < cpu_begin) {
          throw std::runtime_error("process CPU clock unavailable or wrapped");
        }
        const double cpu_us = 1e6 * (cpu_end - cpu_begin) / CLOCKS_PER_SEC;
        if (!std::isfinite(elapsed_us) || elapsed_us <= 0) { throw std::runtime_error("invalid clock duration"); }
        if (!first) { std::cout << ','; }
        first = false;
        std::cout << "{\"payload_bytes\":" << bytes << ",\"warmup\":" << warmup
                  << ",\"iterations\":" << iterations << ",\"repeat\":" << repeat
                  << ",\"elapsed_us\":" << elapsed_us << ",\"process_cpu_us\":" << cpu_us
                  << ",\"bandwidth_bytes_per_second\":" << bytes * iterations * 1e6 / elapsed_us
                  << ",\"us_per_packet\":" << elapsed_us / iterations
                  << ",\"checksum\":" << sink << '}';
      }
    }
    std::cout << "],\"verified\":true}\n";
  } catch (const std::exception& error) {
    std::cerr << "CRC benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
