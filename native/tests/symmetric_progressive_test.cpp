#include "harpq/native/symmetric_progressive.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace harpq::native_runtime;

void Require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("symmetric_progressive_test failed: ") + msg);
  }
}

void TestFp16RoundTrip() {
  const float samples[] = {0.0F, -0.0F, 1.0F, -1.0F, 0.25F, 0.0625F, 3.75F,
                           -15.5F, 1e-4F, 65504.0F};
  for (float v : samples) {
    const std::uint16_t bits = FloatToFp16Bits(v);
    const float back = Fp16BitsToFloat(bits);
    if (v == 0.0F) {
      Require(back == 0.0F, "zero fp16 round-trip");
    } else {
      const float rel = std::fabs(back - v) / std::fabs(v);
      Require(rel < 1e-3F, "fp16 round-trip relative tolerance");
    }
  }
}

void TestFwht128SelfInverseAndOrthonormality() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<float> a(256), b(256);
  for (std::size_t i = 0; i < 256; ++i) {
    a[i] = dist(rng);
    b[i] = dist(rng);
  }
  double dot_before = 0.0;
  for (std::size_t i = 0; i < 256; ++i) dot_before += static_cast<double>(a[i]) * b[i];

  auto signs = GenerateRht128Signs(256, 20261207ULL);
  auto ra = Rht128Forward(a.data(), 1, 256, signs.data(), 256);
  auto rb = Rht128Forward(b.data(), 1, 256, signs.data(), 256);
  double dot_after = 0.0;
  for (std::size_t i = 0; i < 256; ++i) dot_after += static_cast<double>(ra[i]) * rb[i];
  Require(std::fabs(dot_before - dot_after) < 1e-4, "RHT-128 preserves inner products");

  auto inv_a = Rht128Inverse(ra.data(), 1, 256, 256, signs.data());
  float max_err = 0.0F;
  for (std::size_t i = 0; i < 256; ++i) {
    max_err = std::max(max_err, std::fabs(inv_a[i] - a[i]));
  }
  Require(max_err < 1e-5F, "RHT-128 exact self-inverse");
}

SymmetricProgressiveMatrix MakeRandomMatrix(std::size_t rows,
                                            std::size_t cols,
                                            bool rotated,
                                            bool nested_scales,
                                            std::uint64_t seed) {
  const std::size_t pad_r = ((rows + 127U) / 128U) * 128U;
  const std::size_t pad_c = ((cols + 127U) / 128U) * 128U;
  const std::size_t code_bytes = (pad_r * pad_c) / 4U;
  const std::size_t scale_count = (pad_r * pad_c) / 128U;

  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.005F, 0.05F);

  SymmetricProgressiveMatrix mat{};
  mat.geometry = {rows, cols, pad_r, pad_c, 128U, 128U, 128U};
  mat.mode = nested_scales ? SymmetricMode::kNested : SymmetricMode::kAdaptive;
  mat.rotated = rotated;
  mat.seed = seed;
  mat.stages.resize(4);

  for (std::size_t s = 0; s < 4; ++s) {
    mat.stages[s].stage_index = static_cast<std::uint16_t>(s);
    mat.stages[s].packed_codes.resize(code_bytes);
    for (std::size_t i = 0; i < code_bytes; ++i) {
      mat.stages[s].packed_codes[i] = static_cast<std::uint8_t>(byte_dist(rng));
    }
    if (s == 0 || !nested_scales) {
      mat.stages[s].scale_fp16_bits.resize(scale_count);
      const float factor = (s == 0) ? 1.0F : std::pow(0.25F, static_cast<float>(s));
      for (std::size_t i = 0; i < scale_count; ++i) {
        mat.stages[s].scale_fp16_bits[i] = FloatToFp16Bits(scale_dist(rng) * factor);
      }
    }
  }
  return mat;
}

void TestFusedLinearMatchesExplicitDequantize() {
  struct Case {
    std::size_t rows;
    std::size_t cols;
    std::size_t batch;
    bool rotated;
    bool nested;
  };
  const Case cases[] = {
      {128, 256, 1, false, true},
      {128, 256, 2, true, true},
      {130, 150, 3, true, true},
      {130, 150, 2, true, false},
      {256, 512, 1, true, true},
  };

  std::mt19937 rng(99);
  std::normal_distribution<float> dist(0.0F, 1.0F);

  for (const auto& tc : cases) {
    auto mat = MakeRandomMatrix(tc.rows, tc.cols, tc.rotated, tc.nested, 20261207ULL);
    std::vector<float> x(tc.batch * tc.cols);
    std::vector<float> bias(tc.rows);
    for (float& v : x) v = dist(rng);
    for (float& v : bias) v = dist(rng) * 0.25F;

    for (std::size_t prefix = 0; prefix <= 4; ++prefix) {
      auto y_fused = SymmetricLinearFused(
          x.data(), tc.batch, mat, prefix, nullptr, bias.data());
      auto w_hat = SymmetricDequantizePrefix(mat, prefix, nullptr);

      float max_diff = 0.0F;
      for (std::size_t b = 0; b < tc.batch; ++b) {
        for (std::size_t r = 0; r < tc.rows; ++r) {
          double ref = static_cast<double>(bias[r]);
          for (std::size_t c = 0; c < tc.cols; ++c) {
            ref += static_cast<double>(x[b * tc.cols + c]) *
                   static_cast<double>(w_hat[r * tc.cols + c]);
          }
          const float diff = std::fabs(y_fused[b * tc.rows + r] - static_cast<float>(ref));
          max_diff = std::max(max_diff, diff);
        }
      }
      Require(max_diff < 5e-4F, "fused linear matches explicit dequantize + matmul");
    }
  }
}

// Binary cross-language parity fixture reader for Python <-> C++ golden check.
// Format:
//   uint64: rows, cols, pad_r, pad_c, rotated(0/1), stage_count, prefix
//   int8[pad_c] signs (if rotated)
//   for s in 0..stage_count-1:
//     uint64 code_bytes, uint8[code_bytes]
//     uint64 scale_count, uint16[scale_count]
//   float32[cols] input
//   float32[rows] expected_output
void RunBinaryParityFixture(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  Require(static_cast<bool>(in), "open binary fixture");

  auto read_u64 = [&]() -> std::uint64_t {
    std::uint64_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    Require(static_cast<bool>(in), "read u64");
    return v;
  };

  const std::size_t rows = static_cast<std::size_t>(read_u64());
  const std::size_t cols = static_cast<std::size_t>(read_u64());
  const std::size_t pad_r = static_cast<std::size_t>(read_u64());
  const std::size_t pad_c = static_cast<std::size_t>(read_u64());
  const bool rotated = (read_u64() != 0ULL);
  const std::size_t stage_count = static_cast<std::size_t>(read_u64());
  const std::size_t prefix = static_cast<std::size_t>(read_u64());
  const std::size_t group_size = static_cast<std::size_t>(read_u64());

  std::vector<std::int8_t> signs;
  if (rotated) {
    signs.resize(pad_c);
    in.read(reinterpret_cast<char*>(signs.data()), static_cast<std::streamsize>(pad_c));
    Require(static_cast<bool>(in), "read signs");
  }

  SymmetricProgressiveMatrix mat{};
  mat.geometry = {rows, cols, pad_r, pad_c, 128U, 128U, group_size};
  mat.rotated = rotated;
  mat.stages.resize(stage_count);
  for (std::size_t s = 0; s < stage_count; ++s) {
    mat.stages[s].stage_index = static_cast<std::uint16_t>(s);
    const std::size_t cb = static_cast<std::size_t>(read_u64());
    mat.stages[s].packed_codes.resize(cb);
    in.read(reinterpret_cast<char*>(mat.stages[s].packed_codes.data()),
            static_cast<std::streamsize>(cb));
    const std::size_t sc = static_cast<std::size_t>(read_u64());
    mat.stages[s].scale_fp16_bits.resize(sc);
    if (sc > 0) {
      in.read(reinterpret_cast<char*>(mat.stages[s].scale_fp16_bits.data()),
              static_cast<std::streamsize>(sc * sizeof(std::uint16_t)));
    }
    Require(static_cast<bool>(in), "read stage payload");
  }

  std::vector<float> x(cols), expected(rows);
  in.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(cols * sizeof(float)));
  in.read(reinterpret_cast<char*>(expected.data()),
          static_cast<std::streamsize>(rows * sizeof(float)));
  Require(static_cast<bool>(in), "read input/expected");

  auto got = SymmetricLinearFused(
      x.data(), 1, mat, prefix, rotated ? signs.data() : nullptr, nullptr);
  float max_abs = 0.0F;
  for (std::size_t r = 0; r < rows; ++r) {
    max_abs = std::max(max_abs, std::fabs(got[r] - expected[r]));
  }
  if (max_abs >= 5e-4F) {
    std::cerr << "Parity mismatch: max_abs=" << max_abs << '\n';
    throw std::runtime_error("Python <-> C++ symmetric progressive parity failed");
  }
  std::cout << "PARITY_OK prefix=" << prefix << " rotated=" << rotated
            << " max_abs=" << max_abs << '\n';
}

void TestHqsp0002GroupSizes32And64() {
  std::mt19937 rng(6502U);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.005F, 0.05F);
  std::uniform_real_distribution<float> x_dist(-1.0F, 1.0F);

  for (std::size_t gs : {std::size_t{32}, std::size_t{64}}) {
    for (bool rotated : {false, true}) {
      const std::size_t rows = 130, cols = 192, pad_r = 256, pad_c = 256;
      const std::size_t code_bytes = (pad_r * pad_c) / 4U;
      const std::size_t scale_count = (pad_r * pad_c) / gs;
      SymmetricProgressiveMatrix mat{};
      mat.geometry = {rows, cols, pad_r, pad_c, 128U, 128U, gs};
      mat.mode = SymmetricMode::kNested;
      mat.rotated = rotated;
      mat.seed = 20261207ULL + gs;
      mat.stages.resize(3);
      for (std::size_t s = 0; s < 3; ++s) {
        mat.stages[s].stage_index = static_cast<std::uint16_t>(s);
        mat.stages[s].packed_codes.resize(code_bytes);
        for (std::size_t i = 0; i < code_bytes; ++i) {
          mat.stages[s].packed_codes[i] = static_cast<std::uint8_t>(byte_dist(rng));
        }
        if (s == 0) {
          mat.stages[s].scale_fp16_bits.resize(scale_count);
          for (std::size_t i = 0; i < scale_count; ++i) {
            mat.stages[s].scale_fp16_bits[i] = FloatToFp16Bits(scale_dist(rng));
          }
        }
      }
      const auto signs = GenerateRht128Signs(pad_c, mat.seed);
      std::vector<float> x(2 * cols);
      for (float& v : x) v = x_dist(rng);
      for (std::size_t pref = 1; pref <= 3; ++pref) {
        const auto w_hat = SymmetricDequantizePrefix(mat, pref, signs.data());
        const auto y_fused = SymmetricLinearFused(x.data(), 2, mat, pref, signs.data());
        float max_diff = 0.0F;
        for (std::size_t b = 0; b < 2; ++b) {
          for (std::size_t r = 0; r < rows; ++r) {
            double ref = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
              ref += static_cast<double>(x[b * cols + c]) * static_cast<double>(w_hat[r * cols + c]);
            }
            max_diff = std::max(max_diff, std::fabs(y_fused[b * rows + r] - static_cast<float>(ref)));
          }
        }
        Require(max_diff < 5e-4F, "HQSP0002 g=32/64 fused linear matches dequantize + matmul");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--verify-fixture") {
      RunBinaryParityFixture(argv[2]);
      return 0;
    }
    TestFp16RoundTrip();
    TestFwht128SelfInverseAndOrthonormality();
    TestFusedLinearMatchesExplicitDequantize();
    TestHqsp0002GroupSizes32And64();
    std::cout << "symmetric_progressive_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
