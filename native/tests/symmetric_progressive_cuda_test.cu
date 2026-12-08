#include "harpq/symmetric_progressive_gemv.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace harpq::native_runtime;

void Require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("symmetric_progressive_cuda_test failed: ") + msg);
  }
}

SymmetricProgressiveMatrix MakeMatrix(std::size_t rows,
                                      std::size_t cols,
                                      bool rotated,
                                      bool nested,
                                      std::uint64_t seed) {
  const std::size_t pad_r = ((rows + 127U) / 128U) * 128U;
  const std::size_t pad_c = ((cols + 127U) / 128U) * 128U;
  const std::size_t code_bytes = (pad_r * pad_c) / 4U;
  const std::size_t scale_count = (pad_r * pad_c) / 128U;

  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.004F, 0.04F);

  SymmetricProgressiveMatrix mat{};
  mat.geometry = {rows, cols, pad_r, pad_c, 128U, 128U, 128U};
  mat.mode = nested ? SymmetricMode::kNested : SymmetricMode::kClippedNested;
  mat.rotated = rotated;
  mat.seed = seed;
  mat.stages.resize(4);

  for (std::size_t s = 0; s < 4; ++s) {
    mat.stages[s].stage_index = static_cast<std::uint16_t>(s);
    mat.stages[s].packed_codes.resize(code_bytes);
    for (std::size_t i = 0; i < code_bytes; ++i) {
      mat.stages[s].packed_codes[i] = static_cast<std::uint8_t>(byte_dist(rng));
    }
    const bool keep_scale = (s == 0) || (!nested && s >= 2);
    if (keep_scale) {
      mat.stages[s].scale_fp16_bits.resize(scale_count);
      const float factor = std::pow(0.25F, static_cast<float>(s));
      for (std::size_t i = 0; i < scale_count; ++i) {
        mat.stages[s].scale_fp16_bits[i] = FloatToFp16Bits(scale_dist(rng) * factor);
      }
    }
  }
  return mat;
}

}  // namespace

int main() {
  try {
    struct Case {
      std::size_t rows;
      std::size_t cols;
      bool rotated;
      bool nested;
    };
    const Case cases[] = {
        {128, 256, false, true},
        {128, 256, true, true},
        {130, 150, true, true},
        {256, 512, true, false},
        // Realistic Mistral-7B MLP shape (subset rows + full 4096 input dim)
        {1024, 4096, true, true},
    };

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0F, 1.0F);

    for (const auto& tc : cases) {
      auto mat = MakeMatrix(tc.rows, tc.cols, tc.rotated, tc.nested, 20261207ULL);
      std::vector<float> x(tc.cols);
      std::vector<float> bias(tc.rows);
      for (float& v : x) v = dist(rng);
      for (float& v : bias) v = dist(rng) * 0.2F;

      for (std::size_t prefix = 0; prefix <= 4; ++prefix) {
        auto cpu = SymmetricLinearFused(x.data(), 1, mat, prefix, nullptr, bias.data());
        auto gpu = SymmetricProgressiveGemvCuda(x, mat, prefix, nullptr, bias);
        Require(cpu.size() == gpu.size(), "output length match");
        float max_diff = 0.0F;
        for (std::size_t r = 0; r < tc.rows; ++r) {
          max_diff = std::max(max_diff, std::fabs(cpu[r] - gpu[r]));
        }
        if (max_diff >= 1e-3F) {
          std::cerr << "CUDA mismatch rows=" << tc.rows << " cols=" << tc.cols
                    << " prefix=" << prefix << " max_diff=" << max_diff << '\n';
          return 1;
        }
      }
    }

    // G54: Verify FP16 RHT-128, FP16 GEMV, Fused Gate+Up+SiLU F16, and Fused QKV F16 (incl. mixed prefixes).
    {
      const std::size_t cols = 1024;
      const std::size_t q_rows = 256, k_rows = 128, v_rows = 128, mlp_rows = 512;
      auto qm = MakeMatrix(q_rows, cols, true, true, 101ULL);
      auto km = MakeMatrix(k_rows, cols, true, true, 101ULL);
      auto vm = MakeMatrix(v_rows, cols, true, true, 101ULL);
      auto gm = MakeMatrix(mlp_rows, cols, true, true, 101ULL);
      auto um = MakeMatrix(mlp_rows, cols, true, true, 101ULL);
      auto signs = GenerateRht128Signs(cols, 101ULL);

      std::vector<float> x_f32(cols);
      std::vector<std::uint16_t> x_f16(cols);
      for (std::size_t i = 0; i < cols; ++i) {
        x_f32[i] = dist(rng) * 0.5F;
        x_f16[i] = FloatToFp16Bits(x_f32[i]);
        x_f32[i] = Fp16BitsToFloat(x_f16[i]);  // exact FP16 input for reference
      }

      auto upload_mat = [&](const SymmetricProgressiveMatrix& m,
                            std::vector<void*>& allocs) -> SymmetricGemvDeviceView {
        SymmetricGemvDeviceView dv{};
        dv.original_rows = m.geometry.original_rows;
        dv.original_columns = m.geometry.original_columns;
        dv.padded_rows = m.geometry.padded_rows;
        dv.padded_columns = m.geometry.padded_columns;
        dv.rotated = m.rotated;
        dv.stage_count = m.stages.size();
        for (std::size_t s = 0; s < m.stages.size(); ++s) {
          std::uint8_t* dc = nullptr;
          Require(cudaMalloc(&dc, m.stages[s].packed_codes.size()) == cudaSuccess, "malloc dc");
          Require(cudaMemcpy(dc, m.stages[s].packed_codes.data(), m.stages[s].packed_codes.size(),
                             cudaMemcpyHostToDevice) == cudaSuccess, "h2d dc");
          allocs.push_back(dc);
          dv.stages[s].packed_codes = dc;
          dv.stages[s].packed_code_bytes = m.stages[s].packed_codes.size();
          if (!m.stages[s].scale_fp16_bits.empty()) {
            std::uint16_t* ds = nullptr;
            const std::size_t sb = m.stages[s].scale_fp16_bits.size() * sizeof(std::uint16_t);
            Require(cudaMalloc(&ds, sb) == cudaSuccess, "malloc ds");
            Require(cudaMemcpy(ds, m.stages[s].scale_fp16_bits.data(), sb,
                               cudaMemcpyHostToDevice) == cudaSuccess, "h2d ds");
            allocs.push_back(ds);
            dv.stages[s].scale_fp16_bits = ds;
            dv.stages[s].scale_count = m.stages[s].scale_fp16_bits.size();
          }
        }
        return dv;
      };

      std::vector<void*> allocs;
      std::uint16_t *d_x = nullptr, *d_xrot = nullptr;
      std::uint16_t *d_oq = nullptr, *d_ok = nullptr, *d_ov = nullptr, *d_omlp = nullptr;
      std::int8_t* d_signs = nullptr;
      Require(cudaMalloc(&d_x, cols * 2) == cudaSuccess, "malloc d_x");
      Require(cudaMalloc(&d_xrot, cols * 2) == cudaSuccess, "malloc d_xrot");
      Require(cudaMalloc(&d_oq, q_rows * 2) == cudaSuccess, "malloc d_oq");
      Require(cudaMalloc(&d_ok, k_rows * 2) == cudaSuccess, "malloc d_ok");
      Require(cudaMalloc(&d_ov, v_rows * 2) == cudaSuccess, "malloc d_ov");
      Require(cudaMalloc(&d_omlp, mlp_rows * 2) == cudaSuccess, "malloc d_omlp");
      Require(cudaMalloc(&d_signs, cols) == cudaSuccess, "malloc d_signs");
      allocs.insert(allocs.end(), {d_x, d_xrot, d_oq, d_ok, d_ov, d_omlp, d_signs});

      Require(cudaMemcpy(d_x, x_f16.data(), cols * 2, cudaMemcpyHostToDevice) == cudaSuccess, "h2d x");
      Require(cudaMemcpy(d_signs, signs.data(), cols, cudaMemcpyHostToDevice) == cudaSuccess, "h2d signs");
      auto dq = upload_mat(qm, allocs);
      auto dk = upload_mat(km, allocs);
      auto dv = upload_mat(vm, allocs);
      auto dg = upload_mat(gm, allocs);
      auto du = upload_mat(um, allocs);

      Require(LaunchRht128InputBatchF16(d_x, d_signs, d_xrot, 1, cols, cols, true, nullptr) == cudaSuccess,
              "LaunchRht128InputBatchF16");

      // Test Fused QKV with mixed q4tier prefixes (2,2,3) and uniform (1,1,1), (2,2,2), (3,3,3)
      const std::size_t qkv_combos[4][3] = {{1, 1, 1}, {2, 2, 2}, {2, 2, 3}, {3, 3, 3}};
      for (const auto& c : qkv_combos) {
        Require(LaunchSymmetricProgressiveFusedQkvF16(
                    d_xrot, d_oq, d_ok, d_ov, 1, dq, c[0], dk, c[1], dv, c[2], nullptr) == cudaSuccess,
                "LaunchSymmetricProgressiveFusedQkvF16");
        Require(cudaDeviceSynchronize() == cudaSuccess, "sync qkv");
        std::vector<std::uint16_t> hq(q_rows), hk(k_rows), hv(v_rows);
        cudaMemcpy(hq.data(), d_oq, q_rows * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hk.data(), d_ok, k_rows * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hv.data(), d_ov, v_rows * 2, cudaMemcpyDeviceToHost);
        auto rq = SymmetricLinearFused(x_f32.data(), 1, qm, c[0], signs.data());
        auto rk = SymmetricLinearFused(x_f32.data(), 1, km, c[1], signs.data());
        auto rv = SymmetricLinearFused(x_f32.data(), 1, vm, c[2], signs.data());
        for (std::size_t r = 0; r < q_rows; ++r)
          Require(std::fabs(Fp16BitsToFloat(hq[r]) - rq[r]) < 2.5e-2F, "fused Q f16 parity");
        for (std::size_t r = 0; r < k_rows; ++r)
          Require(std::fabs(Fp16BitsToFloat(hk[r]) - rk[r]) < 2.5e-2F, "fused K f16 parity");
        for (std::size_t r = 0; r < v_rows; ++r)
          Require(std::fabs(Fp16BitsToFloat(hv[r]) - rv[r]) < 2.5e-2F, "fused V f16 parity");
      }

      // Test Fused Gate+Up+SiLU with uniform and mixed prefixes
      const std::size_t gu_combos[4][2] = {{1, 1}, {2, 2}, {2, 3}, {3, 3}};
      for (const auto& c : gu_combos) {
        Require(LaunchSymmetricProgressiveFusedGateUpSiluF16(
                    d_xrot, d_omlp, 1, dg, c[0], du, c[1], nullptr) == cudaSuccess,
                "LaunchSymmetricProgressiveFusedGateUpSiluF16");
        Require(cudaDeviceSynchronize() == cudaSuccess, "sync gate+up");
        std::vector<std::uint16_t> hm(mlp_rows);
        cudaMemcpy(hm.data(), d_omlp, mlp_rows * 2, cudaMemcpyDeviceToHost);
        auto rg = SymmetricLinearFused(x_f32.data(), 1, gm, c[0], signs.data());
        auto ru = SymmetricLinearFused(x_f32.data(), 1, um, c[1], signs.data());
        for (std::size_t r = 0; r < mlp_rows; ++r) {
          const float ref = (rg[r] / (1.0F + std::exp(-rg[r]))) * ru[r];
          Require(std::fabs(Fp16BitsToFloat(hm[r]) - ref) < 3.5e-2F, "fused Gate+Up+SiLU f16 parity");
        }
      }
      for (void* ptr : allocs) cudaFree(ptr);
    }

    std::cout << "symmetric_progressive_cuda_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
