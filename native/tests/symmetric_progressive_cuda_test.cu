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
                                      std::uint64_t seed,
                                      std::size_t group_size = 128U) {
  const std::size_t pad_r = ((rows + 127U) / 128U) * 128U;
  const std::size_t pad_c = ((cols + 127U) / 128U) * 128U;
  const std::size_t code_bytes = (pad_r * pad_c) / 4U;
  const std::size_t scale_count = (pad_r * pad_c) / group_size;

  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.004F, 0.04F);

  SymmetricProgressiveMatrix mat{};
  mat.geometry = {rows, cols, pad_r, pad_c, 128U, 128U, group_size};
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

      // G64/G76: Verify Multi-Token Register-Reuse GEMM (B=4, 5) and Ada sm_89 Pipelined MMA GEMM
      // (B=17, 64, 131, 256 -> covers sub-tile, single BN=128 tile, non-multiple tail, and multi-tile!)
      // across GemvPreRotatedF16 (+ non-null bias_f16), FusedQkvF16 (incl. (2,2,3)), and FusedGateUpSiluF16!
      const std::size_t test_batches[6] = {4, 5, 17, 64, 131, 256};
      std::vector<float> q_bias_f32(q_rows);
      std::vector<std::uint16_t> q_bias_f16(q_rows);
      for (std::size_t r = 0; r < q_rows; ++r) {
        q_bias_f32[r] = dist(rng) * 0.3F;
        q_bias_f16[r] = FloatToFp16Bits(q_bias_f32[r]);
        q_bias_f32[r] = Fp16BitsToFloat(q_bias_f16[r]);
      }
      std::uint16_t* d_qbias = nullptr;
      Require(cudaMalloc(&d_qbias, q_rows * 2) == cudaSuccess, "malloc d_qbias");
      Require(cudaMemcpy(d_qbias, q_bias_f16.data(), q_rows * 2, cudaMemcpyHostToDevice) == cudaSuccess, "h2d qbias");
      allocs.push_back(d_qbias);

      for (std::size_t B : test_batches) {
        std::vector<float> xb_f32(B * cols);
        std::vector<std::uint16_t> xb_f16(B * cols);
        for (std::size_t i = 0; i < B * cols; ++i) {
          xb_f32[i] = dist(rng) * 0.4F;
          xb_f16[i] = FloatToFp16Bits(xb_f32[i]);
          xb_f32[i] = Fp16BitsToFloat(xb_f16[i]);
        }
        std::uint16_t *d_xb = nullptr, *d_xb_rot = nullptr;
        std::uint16_t *d_bq = nullptr, *d_bk = nullptr, *d_bv = nullptr, *d_bmlp = nullptr;
        Require(cudaMalloc(&d_xb, B * cols * 2) == cudaSuccess, "malloc d_xb");
        Require(cudaMalloc(&d_xb_rot, B * cols * 2) == cudaSuccess, "malloc d_xb_rot");
        Require(cudaMalloc(&d_bq, B * q_rows * 2) == cudaSuccess, "malloc d_bq");
        Require(cudaMalloc(&d_bk, B * k_rows * 2) == cudaSuccess, "malloc d_bk");
        Require(cudaMalloc(&d_bv, B * v_rows * 2) == cudaSuccess, "malloc d_bv");
        Require(cudaMalloc(&d_bmlp, B * mlp_rows * 2) == cudaSuccess, "malloc d_bmlp");
        Require(cudaMemcpy(d_xb, xb_f16.data(), B * cols * 2, cudaMemcpyHostToDevice) == cudaSuccess, "h2d xb");
        Require(LaunchRht128InputBatchF16(d_xb, d_signs, d_xb_rot, B, cols, cols, true, nullptr) == cudaSuccess,
                "LaunchRht128InputBatchF16(B)");

        // 1. PreRotated GEMM with non-null bias_f16 across p1..p4
        for (std::size_t pref = 1; pref <= 4; ++pref) {
          Require(LaunchSymmetricProgressiveGemvPreRotatedF16(
                      d_xb_rot, d_qbias, d_bq, B, dq, pref, nullptr) == cudaSuccess,
                  "LaunchSymmetricProgressiveGemvPreRotatedF16(B, bias)");
          Require(cudaDeviceSynchronize() == cudaSuccess, "sync batched gemm");
          std::vector<std::uint16_t> hq(B * q_rows);
          cudaMemcpy(hq.data(), d_bq, B * q_rows * 2, cudaMemcpyDeviceToHost);
          auto rq = SymmetricLinearFused(xb_f32.data(), B, qm, pref, signs.data(), q_bias_f32.data());
          for (std::size_t idx = 0; idx < B * q_rows; ++idx) {
            const float diff = std::fabs(Fp16BitsToFloat(hq[idx]) - rq[idx]);
            if (diff >= 3.5e-2F) {
              std::cerr << "Batched GEMM f16 mismatch B=" << B << " pref=" << pref
                        << " idx=" << idx << " diff=" << diff << '\n';
              return 1;
            }
          }
        }

        // 2. Fused QKV with mixed (2,2,3) and uniform (3,3,3)
        const std::size_t bqkv[2][3] = {{2, 2, 3}, {3, 3, 3}};
        for (const auto& c : bqkv) {
          Require(LaunchSymmetricProgressiveFusedQkvF16(
                      d_xb_rot, d_bq, d_bk, d_bv, B, dq, c[0], dk, c[1], dv, c[2], nullptr) == cudaSuccess,
                  "LaunchSymmetricProgressiveFusedQkvF16(B)");
          Require(cudaDeviceSynchronize() == cudaSuccess, "sync batched qkv");
          std::vector<std::uint16_t> hq(B * q_rows), hk(B * k_rows), hv(B * v_rows);
          cudaMemcpy(hq.data(), d_bq, B * q_rows * 2, cudaMemcpyDeviceToHost);
          cudaMemcpy(hk.data(), d_bk, B * k_rows * 2, cudaMemcpyDeviceToHost);
          cudaMemcpy(hv.data(), d_bv, B * v_rows * 2, cudaMemcpyDeviceToHost);
          auto rq = SymmetricLinearFused(xb_f32.data(), B, qm, c[0], signs.data());
          auto rk = SymmetricLinearFused(xb_f32.data(), B, km, c[1], signs.data());
          auto rv = SymmetricLinearFused(xb_f32.data(), B, vm, c[2], signs.data());
          for (std::size_t i = 0; i < B * q_rows; ++i)
            Require(std::fabs(Fp16BitsToFloat(hq[i]) - rq[i]) < 3.5e-2F, "batched Q f16 parity");
          for (std::size_t i = 0; i < B * k_rows; ++i)
            Require(std::fabs(Fp16BitsToFloat(hk[i]) - rk[i]) < 3.5e-2F, "batched K f16 parity");
          for (std::size_t i = 0; i < B * v_rows; ++i)
            Require(std::fabs(Fp16BitsToFloat(hv[i]) - rv[i]) < 3.5e-2F, "batched V f16 parity");
        }

        // 3. Fused Gate+Up+SiLU with (2,2), (2,3), and (3,3)
        const std::size_t bgu[3][2] = {{2, 2}, {2, 3}, {3, 3}};
        for (const auto& c : bgu) {
          Require(LaunchSymmetricProgressiveFusedGateUpSiluF16(
                      d_xb_rot, d_bmlp, B, dg, c[0], du, c[1], nullptr) == cudaSuccess,
                  "LaunchSymmetricProgressiveFusedGateUpSiluF16(B)");
          Require(cudaDeviceSynchronize() == cudaSuccess, "sync batched gate+up");
          std::vector<std::uint16_t> hm(B * mlp_rows);
          cudaMemcpy(hm.data(), d_bmlp, B * mlp_rows * 2, cudaMemcpyDeviceToHost);
          auto rg = SymmetricLinearFused(xb_f32.data(), B, gm, c[0], signs.data());
          auto ru = SymmetricLinearFused(xb_f32.data(), B, um, c[1], signs.data());
          for (std::size_t i = 0; i < B * mlp_rows; ++i) {
            const float ref = (rg[i] / (1.0F + std::exp(-rg[i]))) * ru[i];
            if (std::fabs(Fp16BitsToFloat(hm[i]) - ref) >= 4.5e-2F) {
              std::cerr << "Batched GateUpSiLU mismatch B=" << B << " c=(" << c[0] << "," << c[1]
                        << ") i=" << i << " got=" << Fp16BitsToFloat(hm[i]) << " ref=" << ref << '\n';
              return 1;
            }
          }
        }

        cudaFree(d_xb);
        cudaFree(d_xb_rot);
        cudaFree(d_bq);
        cudaFree(d_bk);
        cudaFree(d_bv);
        cudaFree(d_bmlp);
      }

      // Edge-padding non-multiple & odd row counts (131 x 256) with MMA (B=19, 133) & Multi-Token (B=5)
      {
        auto em = MakeMatrix(131, 256, true, true, 777ULL);
        auto esigns = GenerateRht128Signs(256, 777ULL);
        std::vector<void*> eallocs;
        auto de = upload_mat(em, eallocs);
        std::int8_t* d_es = nullptr;
        Require(cudaMalloc(&d_es, 256) == cudaSuccess, "malloc d_es");
        Require(cudaMemcpy(d_es, esigns.data(), 256, cudaMemcpyHostToDevice) == cudaSuccess, "h2d es");
        eallocs.push_back(d_es);
        for (std::size_t B : {std::size_t{5}, std::size_t{19}, std::size_t{133}}) {
          std::vector<float> xf(B * 256);
          std::vector<std::uint16_t> xh(B * 256);
          for (std::size_t i = 0; i < B * 256; ++i) {
            xf[i] = dist(rng) * 0.3F;
            xh[i] = FloatToFp16Bits(xf[i]);
            xf[i] = Fp16BitsToFloat(xh[i]);
          }
          std::uint16_t *dx = nullptr, *dxr = nullptr, *dout = nullptr;
          Require(cudaMalloc(&dx, B * 256 * 2) == cudaSuccess, "dx");
          Require(cudaMalloc(&dxr, B * 256 * 2) == cudaSuccess, "dxr");
          Require(cudaMalloc(&dout, B * 131 * 2) == cudaSuccess, "dout");
          cudaMemcpy(dx, xh.data(), B * 256 * 2, cudaMemcpyHostToDevice);
          Require(LaunchRht128InputBatchF16(dx, d_es, dxr, B, 256, 256, true, nullptr) == cudaSuccess, "rht edge");
          Require(LaunchSymmetricProgressiveGemvPreRotatedF16(dxr, nullptr, dout, B, de, 3, nullptr) == cudaSuccess,
                  "edge gemm B");
          Require(cudaDeviceSynchronize() == cudaSuccess, "sync edge");
          std::vector<std::uint16_t> hout(B * 131);
          cudaMemcpy(hout.data(), dout, B * 131 * 2, cudaMemcpyDeviceToHost);
          auto ref = SymmetricLinearFused(xf.data(), B, em, 3, esigns.data());
          for (std::size_t i = 0; i < B * 131; ++i) {
            Require(std::fabs(Fp16BitsToFloat(hout[i]) - ref[i]) < 3.5e-2F, "edge 131x256 batched parity");
          }
          cudaFree(dx);
          cudaFree(dxr);
          cudaFree(dout);
        }
        for (void* p : eallocs) cudaFree(p);
      }

      // HQSP0002 matched-block RHT-32/64 + group_size=32/64 across B=1, B=5 (multi-token), B=32 (WMMA)!
      for (std::uint32_t gs : {std::uint32_t{32}, std::uint32_t{64}}) {
        auto gm = MakeMatrix(130, 512, true, true, 9000ULL + gs, gs);
        auto gsigns = GenerateRht128Signs(512, 9000ULL + gs);
        std::vector<void*> gallocs;
        auto dg = upload_mat(gm, gallocs);
        dg.group_size = gs;
        std::int8_t* d_gs = nullptr;
        Require(cudaMalloc(&d_gs, 512) == cudaSuccess, "malloc d_gs");
        Require(cudaMemcpy(d_gs, gsigns.data(), 512, cudaMemcpyHostToDevice) == cudaSuccess, "h2d gs");
        gallocs.push_back(d_gs);
        for (std::size_t B : {std::size_t{1}, std::size_t{5}, std::size_t{32}}) {
          std::vector<float> xf(B * 512);
          std::vector<std::uint16_t> xh(B * 512);
          for (std::size_t i = 0; i < B * 512; ++i) {
            xf[i] = dist(rng) * 0.25F;
            xh[i] = FloatToFp16Bits(xf[i]);
            xf[i] = Fp16BitsToFloat(xh[i]);
          }
          std::uint16_t *dx = nullptr, *dxr = nullptr, *dout = nullptr;
          Require(cudaMalloc(&dx, B * 512 * 2) == cudaSuccess, "g dx");
          Require(cudaMalloc(&dxr, B * 512 * 2) == cudaSuccess, "g dxr");
          Require(cudaMalloc(&dout, B * 130 * 2) == cudaSuccess, "g dout");
          cudaMemcpy(dx, xh.data(), B * 512 * 2, cudaMemcpyHostToDevice);
          Require(LaunchRhtBlockInputBatchF16(dx, d_gs, dxr, B, 512, 512, gs, true, nullptr) == cudaSuccess,
                  "rht block f16");
          for (std::size_t pref : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            Require(LaunchSymmetricProgressiveGemvPreRotatedF16(dxr, nullptr, dout, B, dg, pref, nullptr) == cudaSuccess,
                    "hqsp0002 gemm");
            Require(cudaDeviceSynchronize() == cudaSuccess, "sync hqsp0002");
            std::vector<std::uint16_t> hout(B * 130);
            cudaMemcpy(hout.data(), dout, B * 130 * 2, cudaMemcpyDeviceToHost);
            auto ref = SymmetricLinearFused(xf.data(), B, gm, pref, gsigns.data());
            for (std::size_t i = 0; i < B * 130; ++i) {
              Require(std::fabs(Fp16BitsToFloat(hout[i]) - ref[i]) < 4.5e-2F, "HQSP0002 g=32/64 CUDA parity");
            }
          }
          cudaFree(dx);
          cudaFree(dxr);
          cudaFree(dout);
        }
        // Also verify FP32 owning wrapper SymmetricProgressiveGemvCuda on HQSP0002 g=32/64!
        std::vector<float> x1(512);
        for (float& v : x1) v = dist(rng) * 0.25F;
        auto gpu_f32 = SymmetricProgressiveGemvCuda(x1, gm, 3, gsigns.data());
        auto cpu_f32 = SymmetricLinearFused(x1.data(), 1, gm, 3, gsigns.data());
        for (std::size_t r = 0; r < 130; ++r) {
          Require(std::fabs(gpu_f32[r] - cpu_f32[r]) < 5e-4F, "HQSP0002 FP32 CUDA parity");
        }
        for (void* p : gallocs) cudaFree(p);
      }

      // G77: Ada sm_89 INT8 Tensor Core (mma.m16n8k32.s8) + fused RHT-128 -> Q8_128 prefill parity!
      {
        auto qm = MakeMatrix(256, 512, true, true, 5101ULL);
        auto km = MakeMatrix(128, 512, true, true, 5102ULL);
        auto vm = MakeMatrix(128, 512, true, true, 5103ULL);
        auto gm = MakeMatrix(192, 512, true, true, 5104ULL);
        auto um = MakeMatrix(192, 512, true, true, 5105ULL);
        auto em = MakeMatrix(131, 256, true, true, 5106ULL);
        auto signs512 = GenerateRht128Signs(512, 5101ULL);
        auto signs256 = GenerateRht128Signs(256, 5106ULL);
        std::vector<void*> qallocs;
        auto dq = upload_mat(qm, qallocs);
        auto dk = upload_mat(km, qallocs);
        auto dv = upload_mat(vm, qallocs);
        auto dg = upload_mat(gm, qallocs);
        auto du = upload_mat(um, qallocs);
        auto de = upload_mat(em, qallocs);
        std::int8_t *d_s512 = nullptr, *d_s256 = nullptr;
        Require(cudaMalloc(&d_s512, 512) == cudaSuccess, "malloc d_s512");
        Require(cudaMalloc(&d_s256, 256) == cudaSuccess, "malloc d_s256");
        cudaMemcpy(d_s512, signs512.data(), 512, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s256, signs256.data(), 256, cudaMemcpyHostToDevice);
        qallocs.push_back(d_s512);
        qallocs.push_back(d_s256);

        auto check_cos_and_err = [&](const std::vector<std::uint16_t>& got_h,
                                     const std::vector<float>& ref,
                                     const char* tag) {
          Require(got_h.size() == ref.size(), tag);
          double dot = 0.0, ng = 0.0, nr = 0.0, max_e = 0.0;
          for (std::size_t i = 0; i < ref.size(); ++i) {
            const double gv = static_cast<double>(Fp16BitsToFloat(got_h[i]));
            const double rv = static_cast<double>(ref[i]);
            dot += gv * rv;
            ng += gv * gv;
            nr += rv * rv;
            max_e = std::max(max_e, std::fabs(gv - rv));
          }
          const double cos_sim = dot / (std::sqrt(ng * nr) + 1e-12);
          if (cos_sim < 0.9990 || max_e > 0.15) {
            std::cerr << "G77 INT8 parity FAIL [" << tag << "] cos=" << cos_sim << " max_e=" << max_e << '\n';
            std::exit(1);
          }
        };

        // 1. Standard 512-col GEMM, Fused QKV (uniform + mixed 2/2/3), and Fused GateUpSiLU (uniform + mixed 2/3)
        for (std::size_t B : {std::size_t{19}, std::size_t{133}}) {
          std::vector<float> xf(B * 512);
          std::vector<std::uint16_t> xh(B * 512);
          for (std::size_t i = 0; i < B * 512; ++i) {
            xf[i] = dist(rng) * 0.25F;
            xh[i] = FloatToFp16Bits(xf[i]);
            xf[i] = Fp16BitsToFloat(xh[i]);
          }
          std::uint16_t *dx = nullptr, *doq = nullptr, *dok = nullptr, *dov = nullptr, *dmlp = nullptr;
          std::int8_t* dxq8 = nullptr;
          float* dxs = nullptr;
          Require(cudaMalloc(&dx, B * 512 * 2) == cudaSuccess, "q8 dx");
          Require(cudaMalloc(&dxq8, B * 512) == cudaSuccess, "q8 dxq8");
          Require(cudaMalloc(&dxs, (512 / 128) * B * sizeof(float)) == cudaSuccess, "q8 dxs");
          Require(cudaMalloc(&doq, B * 256 * 2) == cudaSuccess, "q8 doq");
          Require(cudaMalloc(&dok, B * 128 * 2) == cudaSuccess, "q8 dok");
          Require(cudaMalloc(&dov, B * 128 * 2) == cudaSuccess, "q8 dov");
          Require(cudaMalloc(&dmlp, B * 192 * 2) == cudaSuccess, "q8 dmlp");
          cudaMemcpy(dx, xh.data(), B * 512 * 2, cudaMemcpyHostToDevice);
          Require(LaunchRht128InputBatchQ8(dx, d_s512, dxq8, dxs, B, 512, 512, true, nullptr) == cudaSuccess,
                  "LaunchRht128InputBatchQ8");

          // Single GEMM across p1, p2, p3
          for (std::size_t pref : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            Require(LaunchSymmetricProgressiveGemvPreRotatedQ8(dxq8, dxs, nullptr, doq, B, dq, pref, nullptr) ==
                        cudaSuccess,
                    "LaunchSymmetricProgressiveGemvPreRotatedQ8");
            Require(cudaDeviceSynchronize() == cudaSuccess, "sync q8 gemm");
            std::vector<std::uint16_t> hq(B * 256);
            cudaMemcpy(hq.data(), doq, B * 256 * 2, cudaMemcpyDeviceToHost);
            check_cos_and_err(hq, SymmetricLinearFused(xf.data(), B, qm, pref, signs512.data()), "q8_gemm");
          }

          // Fused QKV: (1,1,1), (2,2,2), (2,2,3), (3,3,3)
          const std::size_t qkv_cfgs[4][3] = {{1, 1, 1}, {2, 2, 2}, {2, 2, 3}, {3, 3, 3}};
          for (const auto& c : qkv_cfgs) {
            Require(LaunchSymmetricProgressiveFusedQkvQ8(dxq8, dxs, doq, dok, dov, B, dq, c[0], dk, c[1], dv, c[2],
                                                         nullptr) == cudaSuccess,
                    "LaunchSymmetricProgressiveFusedQkvQ8");
            Require(cudaDeviceSynchronize() == cudaSuccess, "sync q8 qkv");
            std::vector<std::uint16_t> hq(B * 256), hk(B * 128), hv(B * 128);
            cudaMemcpy(hq.data(), doq, B * 256 * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hk.data(), dok, B * 128 * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hv.data(), dov, B * 128 * 2, cudaMemcpyDeviceToHost);
            check_cos_and_err(hq, SymmetricLinearFused(xf.data(), B, qm, c[0], signs512.data()), "q8_qkv_q");
            check_cos_and_err(hk, SymmetricLinearFused(xf.data(), B, km, c[1], signs512.data()), "q8_qkv_k");
            check_cos_and_err(hv, SymmetricLinearFused(xf.data(), B, vm, c[2], signs512.data()), "q8_qkv_v");
          }

          // Fused GateUpSiLU: (1,1), (2,2), (2,3), (3,3)
          const std::size_t gu_cfgs[4][2] = {{1, 1}, {2, 2}, {2, 3}, {3, 3}};
          for (const auto& c : gu_cfgs) {
            Require(LaunchSymmetricProgressiveFusedGateUpSiluQ8(dxq8, dxs, dmlp, B, dg, c[0], du, c[1], nullptr) ==
                        cudaSuccess,
                    "LaunchSymmetricProgressiveFusedGateUpSiluQ8");
            Require(cudaDeviceSynchronize() == cudaSuccess, "sync q8 gateup");
            std::vector<std::uint16_t> hm(B * 192);
            cudaMemcpy(hm.data(), dmlp, B * 192 * 2, cudaMemcpyDeviceToHost);
            auto rg = SymmetricLinearFused(xf.data(), B, gm, c[0], signs512.data());
            auto ru = SymmetricLinearFused(xf.data(), B, um, c[1], signs512.data());
            std::vector<float> rmlp(B * 192);
            for (std::size_t i = 0; i < B * 192; ++i) {
              rmlp[i] = (rg[i] / (1.0F + std::exp(-rg[i]))) * ru[i];
            }
            check_cos_and_err(hm, rmlp, "q8_gate_up_silu");
          }

          cudaFree(dx);
          cudaFree(dxq8);
          cudaFree(dxs);
          cudaFree(doq);
          cudaFree(dok);
          cudaFree(dov);
          cudaFree(dmlp);
        }

        // 2. Odd edge rows (131 x 256) with B = 37
        {
          const std::size_t B = 37;
          std::vector<float> xf(B * 256);
          std::vector<std::uint16_t> xh(B * 256);
          for (std::size_t i = 0; i < B * 256; ++i) {
            xf[i] = dist(rng) * 0.25F;
            xh[i] = FloatToFp16Bits(xf[i]);
            xf[i] = Fp16BitsToFloat(xh[i]);
          }
          std::uint16_t *dx = nullptr, *dout = nullptr;
          std::int8_t* dxq8 = nullptr;
          float* dxs = nullptr;
          cudaMalloc(&dx, B * 256 * 2);
          cudaMalloc(&dxq8, B * 256);
          cudaMalloc(&dxs, (256 / 128) * B * sizeof(float));
          cudaMalloc(&dout, B * 131 * 2);
          cudaMemcpy(dx, xh.data(), B * 256 * 2, cudaMemcpyHostToDevice);
          Require(LaunchRht128InputBatchQ8(dx, d_s256, dxq8, dxs, B, 256, 256, true, nullptr) == cudaSuccess,
                  "q8 edge rht");
          Require(LaunchSymmetricProgressiveGemvPreRotatedQ8(dxq8, dxs, nullptr, dout, B, de, 3, nullptr) ==
                      cudaSuccess,
                  "q8 edge gemm");
          Require(cudaDeviceSynchronize() == cudaSuccess, "sync q8 edge");
          std::vector<std::uint16_t> hout(B * 131);
          cudaMemcpy(hout.data(), dout, B * 131 * 2, cudaMemcpyDeviceToHost);
          check_cos_and_err(hout, SymmetricLinearFused(xf.data(), B, em, 3, signs256.data()), "q8_edge_131x256");
          cudaFree(dx);
          cudaFree(dxq8);
          cudaFree(dxs);
          cudaFree(dout);
        }
        for (void* p : qallocs) cudaFree(p);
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
