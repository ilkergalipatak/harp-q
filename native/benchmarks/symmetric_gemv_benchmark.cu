#include "harpq/progressive_gemv.hpp"
#include "harpq/symmetric_progressive_gemv.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace harpq::native_runtime;

struct Options {
  std::size_t rows = 14336;
  std::size_t columns = 4096;
  std::size_t prefix = 2;
  int warmup = 10;
  int iterations = 100;
  int repeats = 5;
  bool rotated = true;
  bool nested = true;
  bool json = false;
  bool smoke = false;
};

void CheckCuda(cudaError_t st, const char* op) {
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(st));
  }
}

Options ParseArgs(int argc, char** argv) {
  Options o{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--rows") o.rows = std::stoull(next_val());
    else if (arg == "--columns") o.columns = std::stoull(next_val());
    else if (arg == "--prefix") o.prefix = std::stoull(next_val());
    else if (arg == "--warmup") o.warmup = std::stoi(next_val());
    else if (arg == "--iterations") o.iterations = std::stoi(next_val());
    else if (arg == "--repeats") o.repeats = std::stoi(next_val());
    else if (arg == "--no-rotate") o.rotated = false;
    else if (arg == "--clipped") o.nested = false;
    else if (arg == "--json") o.json = true;
    else if (arg == "--smoke") {
      o.smoke = true;
      o.rows = 256;
      o.columns = 512;
      o.prefix = 2;
      o.warmup = 2;
      o.iterations = 10;
      o.repeats = 3;
      o.json = true;
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }
  if (o.prefix < 1 || o.prefix > 4) {
    throw std::invalid_argument("prefix must be in [1, 4]");
  }
  return o;
}

double Percentile(std::vector<double> vals, double q) {
  std::sort(vals.begin(), vals.end());
  const double pos = q * static_cast<double>(vals.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

template <typename LaunchFn>
double TimeKernelUs(cudaStream_t stream, int warmup, int iterations, LaunchFn&& fn) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  CheckCuda(cudaStreamSynchronize(stream), "warmup sync");
  cudaEvent_t start = nullptr, stop = nullptr;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");
  CheckCuda(cudaEventRecord(start, stream), "cudaEventRecord(start)");
  for (int i = 0; i < iterations; ++i) {
    fn();
  }
  CheckCuda(cudaEventRecord(stop, stream), "cudaEventRecord(stop)");
  CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
  float ms = 0.0F;
  CheckCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = ParseArgs(argc, argv);

    int device = 0;
    CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    std::size_t free_before = 0, total_mem = 0;
    CheckCuda(cudaMemGetInfo(&free_before, &total_mem), "cudaMemGetInfo");
    const std::size_t used_before_mib = (total_mem - free_before) / (1024ULL * 1024ULL);
    const bool exclusive_idle_guard = (used_before_mib <= 768ULL);

    const std::size_t pad_r = ((o.rows + 127ULL) / 128ULL) * 128ULL;
    const std::size_t pad_c = ((o.columns + 127ULL) / 128ULL) * 128ULL;
    const std::size_t code_bytes = (pad_r * pad_c) / 4ULL;
    const std::size_t scale_count = (pad_r * pad_c) / 128ULL;

    std::mt19937 rng(20261208);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> norm_dist(0.0F, 1.0F);
    std::vector<float> h_x(o.columns);
    for (float& v : h_x) v = norm_dist(rng);

    auto h_signs = GenerateRht128Signs(pad_c, 20261207ULL);
    std::vector<std::uint8_t> h_codes(code_bytes);
    for (auto& b : h_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
    std::vector<std::uint16_t> h_scales(scale_count, FloatToFp16Bits(0.02F));

    // Device allocations for Symmetric Progressive + Legacy Progressive + cuBLAS FP32 baseline
    float *d_x = nullptr, *d_scratch = nullptr, *d_out_sym = nullptr, *d_out_leg = nullptr;
    std::int8_t* d_signs = nullptr;
    std::uint8_t* d_codes[4] = {nullptr, nullptr, nullptr, nullptr};
    std::uint16_t* d_scales[4] = {nullptr, nullptr, nullptr, nullptr};

    CheckCuda(cudaMalloc(&d_x, o.columns * sizeof(float)), "malloc d_x");
    CheckCuda(cudaMalloc(&d_scratch, pad_c * sizeof(float)), "malloc d_scratch");
    CheckCuda(cudaMalloc(&d_out_sym, o.rows * sizeof(float)), "malloc d_out_sym");
    CheckCuda(cudaMalloc(&d_out_leg, o.rows * sizeof(float)), "malloc d_out_leg");
    CheckCuda(cudaMalloc(&d_signs, pad_c * sizeof(std::int8_t)), "malloc d_signs");
    CheckCuda(cudaMemcpy(d_x, h_x.data(), o.columns * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    CheckCuda(cudaMemcpy(d_signs, h_signs.data(), pad_c * sizeof(std::int8_t), cudaMemcpyHostToDevice), "h2d signs");

    SymmetricGemvDeviceView sym_dev{};
    sym_dev.original_rows = o.rows;
    sym_dev.original_columns = o.columns;
    sym_dev.padded_rows = pad_r;
    sym_dev.padded_columns = pad_c;
    sym_dev.rotated = o.rotated;
    sym_dev.rht_signs = d_signs;
    sym_dev.stage_count = o.prefix;

    ProgressiveGemvDeviceView leg_dev{};
    leg_dev.geometry = {o.rows, o.columns, pad_r, pad_c, 128, 128, 128};
    leg_dev.stage_count = o.prefix;

    std::size_t sym_weight_bytes = 0;
    std::size_t leg_weight_bytes = 0;
    for (std::size_t s = 0; s < o.prefix; ++s) {
      CheckCuda(cudaMalloc(&d_codes[s], code_bytes), "malloc d_codes");
      CheckCuda(cudaMemcpy(d_codes[s], h_codes.data(), code_bytes, cudaMemcpyHostToDevice), "h2d codes");
      CheckCuda(cudaMalloc(&d_scales[s], scale_count * sizeof(std::uint16_t)), "malloc d_scales");
      CheckCuda(cudaMemcpy(d_scales[s], h_scales.data(), scale_count * sizeof(std::uint16_t),
                           cudaMemcpyHostToDevice),
                "h2d scales");

      sym_dev.stages[s].packed_codes = d_codes[s];
      sym_dev.stages[s].packed_code_bytes = code_bytes;
      const bool sym_has_scale = (s == 0) || (!o.nested && s >= 2);
      if (sym_has_scale) {
        sym_dev.stages[s].scale_fp16_bits = d_scales[s];
        sym_dev.stages[s].scale_count = scale_count;
        sym_weight_bytes += code_bytes + scale_count * sizeof(std::uint16_t);
      } else {
        sym_dev.stages[s].scale_fp16_bits = nullptr;
        sym_dev.stages[s].scale_count = 0;
        sym_weight_bytes += code_bytes;
      }

      leg_dev.stages[s].packed_codes = d_codes[s];
      leg_dev.stages[s].packed_code_bytes = code_bytes;
      leg_dev.stages[s].scale_fp16_bits = d_scales[s];
      leg_dev.stages[s].scale_count = scale_count;
      leg_weight_bytes += code_bytes + scale_count * sizeof(std::uint16_t);
    }

    SymmetricGemvIoDeviceView sym_io{d_x, d_scratch, nullptr, d_out_sym};
    ProgressiveGemvIoDeviceView leg_io{d_x, o.columns, nullptr, 0, d_out_leg, o.rows};

    cudaStream_t stream = nullptr;
    CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    // ABBA interleaved repeats across Symmetric+RHT128 vs Legacy Progressive GEMV
    std::vector<double> sym_us, leg_us;
    sym_us.reserve(static_cast<std::size_t>(o.repeats));
    leg_us.reserve(static_cast<std::size_t>(o.repeats));
    for (int rep = 0; rep < o.repeats; ++rep) {
      auto run_sym = [&]() {
        CheckCuda(LaunchSymmetricProgressiveGemv(sym_io, sym_dev, o.prefix, stream), "launch sym");
      };
      auto run_leg = [&]() {
        CheckCuda(LaunchProgressiveGemv(leg_io, leg_dev, o.prefix, stream), "launch leg");
      };
      if ((rep % 2) == 0) {
        sym_us.push_back(TimeKernelUs(stream, o.warmup, o.iterations, run_sym));
        leg_us.push_back(TimeKernelUs(stream, o.warmup, o.iterations, run_leg));
      } else {
        leg_us.push_back(TimeKernelUs(stream, o.warmup, o.iterations, run_leg));
        sym_us.push_back(TimeKernelUs(stream, o.warmup, o.iterations, run_sym));
      }
    }

    // Verify outputs are finite
    std::vector<float> h_out_sym(o.rows), h_out_leg(o.rows);
    CheckCuda(cudaMemcpy(h_out_sym.data(), d_out_sym, o.rows * sizeof(float), cudaMemcpyDeviceToHost), "d2h sym");
    CheckCuda(cudaMemcpy(h_out_leg.data(), d_out_leg, o.rows * sizeof(float), cudaMemcpyDeviceToHost), "d2h leg");
    for (std::size_t r = 0; r < o.rows; ++r) {
      if (!std::isfinite(h_out_sym[r]) || !std::isfinite(h_out_leg[r])) {
        throw std::runtime_error("non-finite GEMV output detected");
      }
    }

    const double sym_med = Percentile(sym_us, 0.50);
    const double sym_p95 = Percentile(sym_us, 0.95);
    const double leg_med = Percentile(leg_us, 0.50);
    const double leg_p95 = Percentile(leg_us, 0.95);
    const double sym_gbps = (static_cast<double>(sym_weight_bytes) / 1e9) / (sym_med / 1e6);
    const double leg_gbps = (static_cast<double>(leg_weight_bytes) / 1e9) / (leg_med / 1e6);

    if (o.json) {
      std::cout << std::fixed << std::setprecision(3)
                << "{\n"
                << "  \"device\": \"" << prop.name << "\",\n"
                << "  \"sm\": \"" << prop.major << prop.minor << "\",\n"
                << "  \"used_before_mib\": " << used_before_mib << ",\n"
                << "  \"exclusive_gpu_verified\": " << (exclusive_idle_guard ? "true" : "false") << ",\n"
                << "  \"smoke\": " << (o.smoke ? "true" : "false") << ",\n"
                << "  \"rows\": " << o.rows << ",\n"
                << "  \"columns\": " << o.columns << ",\n"
                << "  \"prefix\": " << o.prefix << ",\n"
                << "  \"rotated\": " << (o.rotated ? "true" : "false") << ",\n"
                << "  \"nested\": " << (o.nested ? "true" : "false") << ",\n"
                << "  \"sym_weight_bytes\": " << sym_weight_bytes << ",\n"
                << "  \"legacy_weight_bytes\": " << leg_weight_bytes << ",\n"
                << "  \"sym_median_us\": " << sym_med << ",\n"
                << "  \"sym_p95_us\": " << sym_p95 << ",\n"
                << "  \"sym_effective_gbps\": " << sym_gbps << ",\n"
                << "  \"legacy_median_us\": " << leg_med << ",\n"
                << "  \"legacy_p95_us\": " << leg_p95 << ",\n"
                << "  \"legacy_effective_gbps\": " << leg_gbps << ",\n"
                << "  \"speedup_sym_vs_legacy\": " << (leg_med / sym_med) << "\n"
                << "}\n";
    } else {
      std::cout << "Device: " << prop.name << " (sm_" << prop.major << prop.minor << ") "
                << "exclusive_gpu=" << (exclusive_idle_guard ? "YES" : "NO_SHARED")
                << " | sym=" << sym_med << " us (" << sym_gbps << " GB/s)"
                << " vs legacy=" << leg_med << " us (" << leg_gbps << " GB/s)"
                << " | speedup=" << (leg_med / sym_med) << "x\n";
    }

    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_scratch);
    cudaFree(d_out_sym);
    cudaFree(d_out_leg);
    cudaFree(d_signs);
    for (std::size_t s = 0; s < o.prefix; ++s) {
      cudaFree(d_codes[s]);
      cudaFree(d_scales[s]);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "symmetric_gemv_benchmark error: " << ex.what() << '\n';
    return 1;
  }
}
