// Stable C ABI wrapper around harpq::native_runtime symmetric mid-riser 2+2+2+2 + RHT-128 CUDA kernels
// so PyTorch/Python runtimes can execute live GPU projections with zero weight materialization.

#include "harpq/symmetric_progressive_gemv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>

#if defined(_WIN32)
#define HARPQ_API __declspec(dllexport)
#else
#define HARPQ_API __attribute__((visibility("default")))
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define HARPQ_CAPI_CRC32C_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <nmmintrin.h>
#endif

namespace {

constexpr std::uint32_t kCrc32cPoly = 0x82F63B78U;

std::array<std::uint32_t, 256> BuildCrc32cTable() noexcept {
  std::array<std::uint32_t, 256> tbl{};
  for (std::uint32_t i = 0; i < 256U; ++i) {
    std::uint32_t v = i;
    for (int b = 0; b < 8; ++b) {
      v = (v >> 1U) ^ ((v & 1U) ? kCrc32cPoly : 0U);
    }
    tbl[i] = v;
  }
  return tbl;
}

#if defined(HARPQ_CAPI_CRC32C_X86)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.2")))
#endif
std::uint32_t Crc32cSse42Host(const std::uint8_t* data, std::size_t size, std::uint32_t crc) noexcept {
  std::uint64_t val = static_cast<std::uint64_t>(crc ^ 0xFFFFFFFFU);
  while (size >= 8U) {
    std::uint64_t word = 0;
    std::memcpy(&word, data, sizeof(word));
    val = _mm_crc32_u64(val, word);
    data += 8U;
    size -= 8U;
  }
  std::uint32_t tail = static_cast<std::uint32_t>(val);
  while (size > 0U) {
    tail = _mm_crc32_u8(tail, *data++);
    --size;
  }
  return tail ^ 0xFFFFFFFFU;
}
#endif

}  // namespace

extern "C" {

HARPQ_API std::uint32_t harpq_crc32c(const std::uint8_t* data, std::size_t size, std::uint32_t crc) {
  if (data == nullptr || size == 0U) return crc;
#if defined(HARPQ_CAPI_CRC32C_X86)
  static const bool has_sse42 = []() noexcept -> bool {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 1);
    return (regs[2] & (1 << 20)) != 0;
#else
    return __builtin_cpu_supports("sse4.2") != 0;
#endif
  }();
  if (has_sse42) {
    return Crc32cSse42Host(data, size, crc);
  }
#endif
  static const std::array<std::uint32_t, 256> tbl = BuildCrc32cTable();
  std::uint32_t v = crc ^ 0xFFFFFFFFU;
  for (std::size_t i = 0; i < size; ++i) {
    v = tbl[(v ^ data[i]) & 0xFFU] ^ (v >> 8U);
  }
  return v ^ 0xFFFFFFFFU;
}

HARPQ_API int harpq_rht128_batch_cuda(const float* d_in,
                            const std::int8_t* d_signs,
                            float* d_out,
                            std::uint64_t batch_size,
                            std::uint64_t orig_cols,
                            std::uint64_t pad_cols,
                            int rotated,
                            void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const cudaError_t err = harpq::native_runtime::LaunchRht128InputBatch(
      d_in, d_signs, d_out, batch_size, orig_cols, pad_cols, rotated != 0, stream);
  return static_cast<int>(err);
}

HARPQ_API int harpq_sym_gemv_prerotated_batch_cuda(const float* d_x_prepared,
                                         const float* d_bias,
                                         float* d_out,
                                         std::uint64_t batch_size,
                                         std::uint64_t rows,
                                         std::uint64_t orig_cols,
                                         std::uint64_t pad_rows,
                                         std::uint64_t pad_cols,
                                         std::uint64_t prefix,
                                         const std::uint8_t* c0,
                                         const std::uint8_t* c1,
                                         const std::uint8_t* c2,
                                         const std::uint8_t* c3,
                                         const std::uint16_t* s0,
                                         const std::uint16_t* s1,
                                         const std::uint16_t* s2,
                                         const std::uint16_t* s3,
                                         void* stream_ptr) {
  harpq::native_runtime::SymmetricGemvDeviceView mat{};
  mat.original_rows = rows;
  mat.original_columns = orig_cols;
  mat.padded_rows = pad_rows;
  mat.padded_columns = pad_cols;
  mat.rotated = true;
  mat.stage_count = static_cast<std::size_t>(prefix);
  const std::uint8_t* codes[4] = {c0, c1, c2, c3};
  const std::uint16_t* scales[4] = {s0, s1, s2, s3};
  const std::uint64_t code_bytes = (pad_rows * pad_cols) / 4ULL;
  const std::uint64_t scale_count = (pad_rows * pad_cols) / 128ULL;
  for (std::size_t i = 0; i < 4; ++i) {
    mat.stages[i].packed_codes = codes[i];
    mat.stages[i].packed_code_bytes = (codes[i] != nullptr) ? code_bytes : 0ULL;
    mat.stages[i].scale_fp16_bits = scales[i];
    mat.stages[i].scale_count = (scales[i] != nullptr) ? scale_count : 0ULL;
  }
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const cudaError_t err = harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotated(
      d_x_prepared, d_bias, d_out, batch_size, mat, static_cast<std::size_t>(prefix), stream);
  return static_cast<int>(err);
}

HARPQ_API int harpq_rht128_batch_f16_cuda(const std::uint16_t* d_in_f16,
                                const std::int8_t* d_signs,
                                std::uint16_t* d_out_f16,
                                std::uint64_t batch_size,
                                std::uint64_t orig_cols,
                                std::uint64_t pad_cols,
                                int rotated,
                                void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  return static_cast<int>(harpq::native_runtime::LaunchRht128InputBatchF16(
      d_in_f16, d_signs, d_out_f16, batch_size, orig_cols, pad_cols, rotated != 0, stream));
}

static harpq::native_runtime::SymmetricGemvDeviceView MakeDeviceView(
    std::uint64_t rows,
    std::uint64_t orig_cols,
    std::uint64_t pad_rows,
    std::uint64_t pad_cols,
    std::uint64_t prefix,
    const std::uint8_t* c0,
    const std::uint8_t* c1,
    const std::uint8_t* c2,
    const std::uint8_t* c3,
    const std::uint16_t* s0,
    const std::uint16_t* s1,
    const std::uint16_t* s2,
    const std::uint16_t* s3,
    std::uint32_t group_size = 128U) noexcept {
  harpq::native_runtime::SymmetricGemvDeviceView mat{};
  mat.original_rows = rows;
  mat.original_columns = orig_cols;
  mat.padded_rows = pad_rows;
  mat.padded_columns = pad_cols;
  mat.group_size = group_size;
  mat.rotated = true;
  mat.stage_count = static_cast<std::size_t>(prefix);
  const std::uint8_t* codes[4] = {c0, c1, c2, c3};
  const std::uint16_t* scales[4] = {s0, s1, s2, s3};
  const std::uint64_t code_bytes = (pad_rows * pad_cols) / 4ULL;
  const std::uint64_t scale_count = (pad_rows * pad_cols) / static_cast<std::uint64_t>(group_size);
  for (std::size_t i = 0; i < 4; ++i) {
    mat.stages[i].packed_codes = codes[i];
    mat.stages[i].packed_code_bytes = (codes[i] != nullptr) ? code_bytes : 0ULL;
    mat.stages[i].scale_fp16_bits = scales[i];
    mat.stages[i].scale_count = (scales[i] != nullptr) ? scale_count : 0ULL;
  }
  return mat;
}

HARPQ_API int harpq_sym_gemv_prerotated_batch_f16_cuda(const std::uint16_t* d_x_f16,
                                             const std::uint16_t* d_bias_f16,
                                             std::uint16_t* d_out_f16,
                                             std::uint64_t batch_size,
                                             std::uint64_t rows,
                                             std::uint64_t orig_cols,
                                             std::uint64_t pad_rows,
                                             std::uint64_t pad_cols,
                                             std::uint64_t prefix,
                                             const std::uint8_t* c0,
                                             const std::uint8_t* c1,
                                             const std::uint8_t* c2,
                                             const std::uint8_t* c3,
                                             const std::uint16_t* s0,
                                             const std::uint16_t* s1,
                                             const std::uint16_t* s2,
                                             const std::uint16_t* s3,
                                             void* stream_ptr) {
  auto mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, prefix,
                            c0, c1, c2, c3, s0, s1, s2, s3);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedF16(
      d_x_f16, d_bias_f16, d_out_f16, batch_size, mat, static_cast<std::size_t>(prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_fused_gate_up_silu_f16_cuda(const std::uint16_t* d_x_f16,
                                          std::uint16_t* d_out_f16,
                                          std::uint64_t batch_size,
                                          std::uint64_t rows,
                                          std::uint64_t orig_cols,
                                          std::uint64_t pad_rows,
                                          std::uint64_t pad_cols,
                                          std::uint64_t gate_prefix,
                                          const std::uint8_t* g_c0,
                                          const std::uint8_t* g_c1,
                                          const std::uint8_t* g_c2,
                                          const std::uint8_t* g_c3,
                                          const std::uint16_t* g_s0,
                                          std::uint64_t up_prefix,
                                          const std::uint8_t* u_c0,
                                          const std::uint8_t* u_c1,
                                          const std::uint8_t* u_c2,
                                          const std::uint8_t* u_c3,
                                          const std::uint16_t* u_s0,
                                          void* stream_ptr) {
  auto g_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, gate_prefix,
                              g_c0, g_c1, g_c2, g_c3, g_s0, nullptr, nullptr, nullptr);
  auto u_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, up_prefix,
                              u_c0, u_c1, u_c2, u_c3, u_s0, nullptr, nullptr, nullptr);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluF16(
      d_x_f16, d_out_f16, batch_size,
      g_mat, static_cast<std::size_t>(gate_prefix),
      u_mat, static_cast<std::size_t>(up_prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_fused_qkv_f16_cuda(const std::uint16_t* d_x_f16,
                                 std::uint16_t* d_out_q_f16,
                                 std::uint16_t* d_out_k_f16,
                                 std::uint16_t* d_out_v_f16,
                                 std::uint64_t batch_size,
                                 std::uint64_t orig_cols,
                                 std::uint64_t pad_cols,
                                 std::uint64_t q_rows,
                                 std::uint64_t q_pad_rows,
                                 std::uint64_t q_prefix,
                                 const std::uint8_t* q_c0,
                                 const std::uint8_t* q_c1,
                                 const std::uint8_t* q_c2,
                                 const std::uint8_t* q_c3,
                                 const std::uint16_t* q_s0,
                                 std::uint64_t k_rows,
                                 std::uint64_t k_pad_rows,
                                 std::uint64_t k_prefix,
                                 const std::uint8_t* k_c0,
                                 const std::uint8_t* k_c1,
                                 const std::uint8_t* k_c2,
                                 const std::uint8_t* k_c3,
                                 const std::uint16_t* k_s0,
                                 std::uint64_t v_rows,
                                 std::uint64_t v_pad_rows,
                                 std::uint64_t v_prefix,
                                 const std::uint8_t* v_c0,
                                 const std::uint8_t* v_c1,
                                 const std::uint8_t* v_c2,
                                 const std::uint8_t* v_c3,
                                 const std::uint16_t* v_s0,
                                 void* stream_ptr) {
  auto q_mat = MakeDeviceView(q_rows, orig_cols, q_pad_rows, pad_cols, q_prefix,
                              q_c0, q_c1, q_c2, q_c3, q_s0, nullptr, nullptr, nullptr);
  auto k_mat = MakeDeviceView(k_rows, orig_cols, k_pad_rows, pad_cols, k_prefix,
                              k_c0, k_c1, k_c2, k_c3, k_s0, nullptr, nullptr, nullptr);
  auto v_mat = MakeDeviceView(v_rows, orig_cols, v_pad_rows, pad_cols, v_prefix,
                              v_c0, v_c1, v_c2, v_c3, v_s0, nullptr, nullptr, nullptr);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveFusedQkvF16(
      d_x_f16, d_out_q_f16, d_out_k_f16, d_out_v_f16, batch_size,
      q_mat, static_cast<std::size_t>(q_prefix),
      k_mat, static_cast<std::size_t>(k_prefix),
      v_mat, static_cast<std::size_t>(v_prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_rht_block_batch_f16_cuda(const std::uint16_t* d_in_f16,
                                   const std::int8_t* d_signs,
                                   std::uint16_t* d_out_f16,
                                   std::uint64_t batch_size,
                                   std::uint64_t orig_cols,
                                   std::uint64_t pad_cols,
                                   std::uint64_t block_size,
                                   int rotated,
                                   void* stream_ptr) {
  return static_cast<int>(harpq::native_runtime::LaunchRhtBlockInputBatchF16(
      d_in_f16, d_signs, d_out_f16, batch_size, orig_cols, pad_cols,
      static_cast<std::uint32_t>(block_size), rotated != 0,
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_gemv_prerotated_batch_g_f16_cuda(const std::uint16_t* d_x_f16,
                                               const std::uint16_t* d_bias_f16,
                                               std::uint16_t* d_out_f16,
                                               std::uint64_t batch_size,
                                               std::uint64_t rows,
                                               std::uint64_t orig_cols,
                                               std::uint64_t pad_rows,
                                               std::uint64_t pad_cols,
                                               std::uint64_t group_size,
                                               std::uint64_t prefix,
                                               const std::uint8_t* c0,
                                               const std::uint8_t* c1,
                                               const std::uint8_t* c2,
                                               const std::uint8_t* c3,
                                               const std::uint16_t* s0,
                                               const std::uint16_t* s1,
                                               const std::uint16_t* s2,
                                               const std::uint16_t* s3,
                                               void* stream_ptr) {
  auto mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, prefix,
                            c0, c1, c2, c3, s0, s1, s2, s3,
                            static_cast<std::uint32_t>(group_size));
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedF16(
      d_x_f16, d_bias_f16, d_out_f16, batch_size, mat, static_cast<std::size_t>(prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_fused_gate_up_silu_g_f16_cuda(const std::uint16_t* d_x_f16,
                                            std::uint16_t* d_out_f16,
                                            std::uint64_t batch_size,
                                            std::uint64_t rows,
                                            std::uint64_t orig_cols,
                                            std::uint64_t pad_rows,
                                            std::uint64_t pad_cols,
                                            std::uint64_t group_size,
                                            std::uint64_t gate_prefix,
                                            const std::uint8_t* g_c0,
                                            const std::uint8_t* g_c1,
                                            const std::uint8_t* g_c2,
                                            const std::uint8_t* g_c3,
                                            const std::uint16_t* g_s0,
                                            std::uint64_t up_prefix,
                                            const std::uint8_t* u_c0,
                                            const std::uint8_t* u_c1,
                                            const std::uint8_t* u_c2,
                                            const std::uint8_t* u_c3,
                                            const std::uint16_t* u_s0,
                                            void* stream_ptr) {
  const auto gs = static_cast<std::uint32_t>(group_size);
  auto g_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, gate_prefix,
                              g_c0, g_c1, g_c2, g_c3, g_s0, nullptr, nullptr, nullptr, gs);
  auto u_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, up_prefix,
                              u_c0, u_c1, u_c2, u_c3, u_s0, nullptr, nullptr, nullptr, gs);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluF16(
      d_x_f16, d_out_f16, batch_size,
      g_mat, static_cast<std::size_t>(gate_prefix),
      u_mat, static_cast<std::size_t>(up_prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_rht128_batch_q8_cuda(const std::uint16_t* d_in_f16,
                                         const std::int8_t* d_signs,
                                         std::int8_t* d_out_q8,
                                         float* d_out_scales,
                                         std::uint64_t batch_size,
                                         std::uint64_t orig_cols,
                                         std::uint64_t pad_cols,
                                         int rotated,
                                         void* stream_ptr) {
  return static_cast<int>(harpq::native_runtime::LaunchRht128InputBatchQ8(
      d_in_f16, d_signs, d_out_q8, d_out_scales, batch_size, orig_cols, pad_cols,
      rotated != 0, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_gemv_prerotated_batch_q8_cuda(const std::int8_t* d_x_q8,
                                                      const float* d_x_scales,
                                                      const std::uint16_t* d_bias_f16,
                                                      std::uint16_t* d_out_f16,
                                                      std::uint64_t batch_size,
                                                      std::uint64_t rows,
                                                      std::uint64_t orig_cols,
                                                      std::uint64_t pad_rows,
                                                      std::uint64_t pad_cols,
                                                      std::uint64_t prefix,
                                                      const std::uint8_t* c0,
                                                      const std::uint8_t* c1,
                                                      const std::uint8_t* c2,
                                                      const std::uint16_t* s0,
                                                      void* stream_ptr) {
  auto mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, prefix,
                            c0, c1, c2, nullptr, s0, nullptr, nullptr, nullptr, 128U);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedQ8(
      d_x_q8, d_x_scales, d_bias_f16, d_out_f16, batch_size, mat,
      static_cast<std::size_t>(prefix), reinterpret_cast<cudaStream_t>(stream_ptr)));
}

HARPQ_API int harpq_sym_fused_gate_up_silu_q8_cuda(const std::int8_t* d_x_q8,
                                                   const float* d_x_scales,
                                                   std::uint16_t* d_out_f16,
                                                   std::uint64_t batch_size,
                                                   std::uint64_t rows,
                                                   std::uint64_t orig_cols,
                                                   std::uint64_t pad_rows,
                                                   std::uint64_t pad_cols,
                                                   std::uint64_t gate_prefix,
                                                   const std::uint8_t* g_c0,
                                                   const std::uint8_t* g_c1,
                                                   const std::uint8_t* g_c2,
                                                   const std::uint16_t* g_s0,
                                                   std::uint64_t up_prefix,
                                                   const std::uint8_t* u_c0,
                                                   const std::uint8_t* u_c1,
                                                   const std::uint8_t* u_c2,
                                                   const std::uint16_t* u_s0,
                                                   void* stream_ptr) {
  auto g_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, gate_prefix,
                              g_c0, g_c1, g_c2, nullptr, g_s0, nullptr, nullptr, nullptr, 128U);
  auto u_mat = MakeDeviceView(rows, orig_cols, pad_rows, pad_cols, up_prefix,
                              u_c0, u_c1, u_c2, nullptr, u_s0, nullptr, nullptr, nullptr, 128U);
  return static_cast<int>(harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluQ8(
      d_x_q8, d_x_scales, d_out_f16, batch_size,
      g_mat, static_cast<std::size_t>(gate_prefix),
      u_mat, static_cast<std::size_t>(up_prefix),
      reinterpret_cast<cudaStream_t>(stream_ptr)));
}

}  // extern "C"
