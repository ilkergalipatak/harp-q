// HARP-Q Pure C++17/CUDA Double-Buffered O_DIRECT Dense Layer-Streaming Runtime (harpq_run_dense_stream)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Features:
//   - On-disk O_DIRECT demand-read token_embd (ZERO VRAM & ZERO Host RAM for 2.0 GB 70B embeddings)
//   - Per-layer 4096B-aligned progressive bit-planes (layers_s0.bin p1, layers_s1.bin p2) + SSE4.2 CRC32C
//   - Hybrid residency (--resident-layers N) + overlapped 2-slot double-buffered O_DIRECT streaming
//   - G70 Batched Multi-Token Forward (B=1..256 in ONE single O_DIRECT pass!) for fast prefill,
//     1-pass WikiText PPL evaluation (--eval-ppl-ids), and 100% LOSSLESS zero-extra-VRAM
//     Speculative Verification (--spec-mode lookup --spec-k K)
//   - G71 Diagnostic MLP Sparsity & HARP-Q 2-bit gate_s0 Scout Probe (--mlp-scout-mode, --mlp-keep-frac,
//     --perm-file, --dump-gate-act) to measure exact 70.6B dense-to-pseudo-MoE quality curves
//   - Exact Llama/Mistral interleaved RoPE with Llama-3 rope_freqs[] + Split-K GQA-4/GQA-8 FlashDecoding

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "harpq/platform_io.hpp"

#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "harpq/dflash2_dense.cuh"
#include "harpq/symmetric_progressive_gemv.hpp"

using harpq::native_runtime::LaunchRht128InputBatchF16;
using harpq::native_runtime::LaunchRht128InputBatchQ8;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluQ8;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedQkvF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedQkvQ8;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedF16;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedQ8;
using harpq::native_runtime::SymmetricGemvDeviceView;

namespace {

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    if (err__ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                        \
                   cudaGetErrorString(err__));                                                     \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

constexpr size_t kAlign = 4096;
constexpr int kSplits = 16;  // 8 KV heads * 16 splits = 128 blocks -> saturates all 128 SMs!

inline size_t AlignUp(size_t x, size_t a = kAlign) { return (x + a - 1) & ~(a - 1); }

uint32_t ComputeCrc32c(const void* data, size_t len) {
  uint32_t crc = ~0u;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (len >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = static_cast<uint32_t>(_mm_crc32_u64(crc, v));
    p += 8;
    len -= 8;
  }
  while (len >= 4) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    crc = _mm_crc32_u32(crc, v);
    p += 4;
    len -= 4;
  }
  while (len > 0) {
    crc = _mm_crc32_u8(crc, *p++);
    --len;
  }
  return ~crc;
}

// Exact GF(2) Castagnoli (0x82F63B78) CRC32C combine for zero-overhead parallel multi-thread verification!
uint32_t Gf2MatrixTimes(const uint32_t* mat, uint32_t vec) {
  uint32_t sum = 0;
  while (vec) {
    if (vec & 1u) sum ^= *mat;
    vec >>= 1;
    ++mat;
  }
  return sum;
}

void Gf2MatrixSquare(uint32_t* square, const uint32_t* mat) {
  for (int n = 0; n < 32; ++n) square[n] = Gf2MatrixTimes(mat, mat[n]);
}

uint32_t CombineCrc32c(uint32_t crc1, uint32_t crc2, size_t len2) {
  if (len2 == 0) return crc1;
  uint32_t even[32], odd[32];
  odd[0] = 0x82F63B78u;  // Reflected Castagnoli CRC32C polynomial
  uint32_t row = 1;
  for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
  Gf2MatrixSquare(even, odd);
  Gf2MatrixSquare(odd, even);
  do {
    Gf2MatrixSquare(even, odd);
    if (len2 & 1u) crc1 = Gf2MatrixTimes(even, crc1);
    len2 >>= 1;
    if (len2 == 0) break;
    Gf2MatrixSquare(odd, even);
    if (len2 & 1u) crc1 = Gf2MatrixTimes(odd, crc1);
    len2 >>= 1;
  } while (len2 != 0);
  return crc1 ^ crc2;
}

double ReadPeakRssGb() {
  return harpq::platform::ReadPeakRssGb();
}

void PreadAllAligned(harpq::platform::DirectFile fd, void* dst, size_t nbytes, uint64_t offset) {
  harpq::platform::PreadExactOrExit(fd, dst, nbytes, offset);
}

void PreadParallelAligned(harpq::platform::DirectFile fd, void* dst, size_t nbytes, uint64_t offset, int n_thr = 4) {
  if (nbytes < (4ULL << 20) || n_thr <= 1) {
    PreadAllAligned(fd, dst, nbytes, offset);
    return;
  }
  size_t chunk = AlignUp((nbytes + n_thr - 1) / n_thr, kAlign);
  std::vector<std::thread> ths;
  for (int t = 0; t < n_thr; ++t) {
    size_t st = static_cast<size_t>(t) * chunk;
    if (st >= nbytes) break;
    size_t sz = std::min(chunk, nbytes - st);
    ths.emplace_back([=]() {
      PreadAllAligned(fd, static_cast<uint8_t*>(dst) + st, sz, offset + static_cast<uint64_t>(st));
    });
  }
  for (auto& th : ths) th.join();
}

constexpr uint32_t kDenseFlagNormedEmbed     = 1u << 0;
constexpr uint32_t kDenseFlagPostAttnMlpNorm = 1u << 1;
constexpr uint32_t kDenseFlagQkNormNoScale   = 1u << 2;
constexpr uint32_t kDenseFlagAttnGateProj    = 1u << 3;
constexpr uint32_t kDenseFlagSlidingNope     = 1u << 4;
constexpr uint32_t kDenseFlagLogitSoftcap    = 1u << 5;
constexpr size_t   kDenseExtV2Offset         = 72;

#pragma pack(push, 1)
struct DenseTrunkHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t hidden;
  uint32_t inter;
  uint32_t q_dim;
  uint32_t kv_dim;
  uint32_t head_dim;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t vocab;
  float rms_eps;
  float rope_theta;
  uint32_t layer_s0_pkt;
  uint32_t layer_s1_pkt;
  uint32_t n_sections;
};

struct DenseTrunkExtV2 {
  uint32_t arch_flags;
  uint32_t vocab_padded;
  uint32_t emb_row_align;
  uint32_t sliding_window;
  uint32_t global_layer_period;
  uint32_t global_layer_offset;
  float post_norm_eps;
  float qk_scale_factor;
  float output_multiplier;
  float logit_softcap;
  uint32_t reserved[4];
};

struct SectionEntry {
  uint64_t offset;
  uint64_t nbytes;
  uint32_t crc32c;
  uint32_t pad;
};

struct LayerPktHeader {
  char magic[4];
  uint32_t layer;
  uint32_t stage;
  uint32_t payload_bytes;
  uint32_t crc32c;
};
#pragma pack(pop)

static_assert(sizeof(DenseTrunkHeader) == 68, "DenseTrunkHeader must be 68 bytes");
static_assert(sizeof(DenseTrunkExtV2) == 56, "DenseTrunkExtV2 must be 56 bytes (offset 72..128)");

// ========================== CUDA KERNELS (BATCH-AWARE) ==========================

__device__ __forceinline__ float WarpReduceSum(float val) {
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
  return val;
}

__global__ void RmsNormBatchF16Kernel(const __half* __restrict__ hidden,
                                      const __half* __restrict__ weight,
                                      __half* __restrict__ out_norm,
                                      int dim, float eps) {
  int b = blockIdx.x;
  const __half* h = hidden + static_cast<size_t>(b) * dim;
  __half* o = out_norm + static_cast<size_t>(b) * dim;
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(h[i]);
    sum_sq += v * v;
  }
  sum_sq = WarpReduceSum(sum_sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int i = tid; i < dim; i += blockDim.x) {
    o[i] = __float2half(__half2float(h[i]) * inv * __half2float(weight[i]));
  }
}

__global__ void ResidualAddBatchF16Kernel(__half* __restrict__ hidden,
                                          const __half* __restrict__ add,
                                          int total_elems) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total_elems) {
    hidden[i] = __float2half(__half2float(hidden[i]) + __half2float(add[i]));
  }
}

__global__ void ResidualAddRmsNormBatchF16Kernel(__half* __restrict__ hidden,
                                                 const __half* __restrict__ add,
                                                 const __half* __restrict__ weight,
                                                 __half* __restrict__ out_norm,
                                                 int dim, float eps) {
  int b = blockIdx.x;
  __half* h = hidden + static_cast<size_t>(b) * dim;
  const __half* a = add + static_cast<size_t>(b) * dim;
  __half* o = out_norm + static_cast<size_t>(b) * dim;
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(h[i]) + __half2float(a[i]);
    h[i] = __float2half(v);
    sum_sq += v * v;
  }
  sum_sq = WarpReduceSum(sum_sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int i = tid; i < dim; i += blockDim.x) {
    o[i] = __float2half(__half2float(h[i]) * inv * __half2float(weight[i]));
  }
}

__global__ void WeightlessRmsNormInPlaceBatchF16Kernel(__half* hidden, int dim, float eps) {
  int b = blockIdx.x;
  __half* h = hidden + static_cast<size_t>(b) * dim;
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(h[i]);
    sum_sq += v * v;
  }
  sum_sq = WarpReduceSum(sum_sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int i = tid; i < dim; i += blockDim.x) {
    h[i] = __float2half(__half2float(h[i]) * inv);
  }
}

__global__ void PostNormResidualAddBatchF16Kernel(__half* __restrict__ hidden,
                                                  const __half* __restrict__ sub_out,
                                                  const __half* __restrict__ post_weight,
                                                  int dim, float post_eps) {
  int b = blockIdx.x;
  __half* h = hidden + static_cast<size_t>(b) * dim;
  const __half* sub = sub_out + static_cast<size_t>(b) * dim;
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(sub[i]);
    sum_sq += v * v;
  }
  sum_sq = WarpReduceSum(sum_sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(dim) + post_eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int i = tid; i < dim; i += blockDim.x) {
    float normed = __half2float(sub[i]) * inv * __half2float(post_weight[i]);
    h[i] = __float2half(__half2float(h[i]) + normed);
  }
}

__global__ void QkNormNoScaleBatchF16Kernel(__half* __restrict__ q_buf,
                                            __half* __restrict__ k_buf,
                                            int n_heads, int n_kv_heads, int head_dim,
                                            float eps, float qk_scale_factor) {
  int h_idx = blockIdx.x;
  int b = blockIdx.y;
  int lane = threadIdx.x;
  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);
  __half* ptr = is_q
                    ? (q_buf + (static_cast<size_t>(b) * n_heads + head) * head_dim)
                    : (k_buf + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim);
  float sum_sq = 0.0f;
  for (int i = lane; i < head_dim; i += 32) {
    float v = __half2float(ptr[i]);
    sum_sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  float inv = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
  float mult = is_q ? (inv * qk_scale_factor) : inv;
  for (int i = lane; i < head_dim; i += 32) {
    ptr[i] = __float2half(__half2float(ptr[i]) * mult);
  }
}

__global__ void SigmoidMulBatchF16Kernel(__half* __restrict__ attn_out,
                                         const __half* __restrict__ attn_gate,
                                         int total_elems) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total_elems) {
    float g = __half2float(attn_gate[i]);
    float sig = 1.0f / (1.0f + expf(-g));
    attn_out[i] = __float2half(__half2float(attn_out[i]) * sig);
  }
}

__global__ void LogitSoftcapBatchF16Kernel(__half* logits, int total_elems, float inv_scale, float softcap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total_elems) {
    float x = __half2float(logits[i]);
    logits[i] = __float2half(softcap * tanhf(x * inv_scale));
  }
}

// Interleaved RoPE (or NoPE copy when apply_rope == 0) + ring-buffered KV Cache write for either:
//   - single-sequence batch (n_streams == 1): batch row b -> stream 0, position pos0 + b
//   - parallel multi-stream (n_streams == B): batch row b -> stream b, position pos0
__global__ void InterleavedRopeWriteKvBatchF16Kernel(__half* __restrict__ q_buf,
                                                     const __half* __restrict__ k_in,
                                                     const __half* __restrict__ v_in,
                                                     const float* __restrict__ rope_freqs,
                                                     __half* __restrict__ k_cache_layer,
                                                     __half* __restrict__ v_cache_layer,
                                                     int n_heads, int n_kv_heads, int head_dim,
                                                     int kv_cap, int pos0, int parallel_streams,
                                                     float rope_theta, int apply_rope) {
  int h_idx = blockIdx.x;
  int b = blockIdx.y;
  int i = threadIdx.x;
  int stream_id = (parallel_streams > 1) ? b : 0;
  int pos = (parallel_streams > 1) ? pos0 : (pos0 + b);
  int slot_pos = (pos < kv_cap) ? pos : (pos % kv_cap);
  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);

  if (apply_rope == 0) {
    if (!is_q) {
      const __half* kp = k_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
      const __half* vp = v_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
      size_t kv_base = ((static_cast<size_t>(stream_id) * n_kv_heads + head) * kv_cap + slot_pos) * head_dim;
      k_cache_layer[kv_base + 2 * i]     = kp[2 * i];
      k_cache_layer[kv_base + 2 * i + 1] = kp[2 * i + 1];
      v_cache_layer[kv_base + 2 * i]     = vp[2 * i];
      v_cache_layer[kv_base + 2 * i + 1] = vp[2 * i + 1];
    }
    return;
  }

  float base_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
  float freq = base_freq / rope_freqs[i];
  float angle = static_cast<float>(pos) * freq;
  float c, s;
  __sincosf(angle, &s, &c);

  if (is_q) {
    __half* qp = q_buf + (static_cast<size_t>(b) * n_heads + head) * head_dim;
    float x0 = __half2float(qp[2 * i]);
    float x1 = __half2float(qp[2 * i + 1]);
    qp[2 * i]     = __float2half(x0 * c - x1 * s);
    qp[2 * i + 1] = __float2half(x0 * s + x1 * c);
  } else {
    const __half* kp = k_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
    const __half* vp = v_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
    float x0 = __half2float(kp[2 * i]);
    float x1 = __half2float(kp[2 * i + 1]);
    size_t kv_base = ((static_cast<size_t>(stream_id) * n_kv_heads + head) * kv_cap + slot_pos) * head_dim;
    k_cache_layer[kv_base + 2 * i]     = __float2half(x0 * c - x1 * s);
    k_cache_layer[kv_base + 2 * i + 1] = __float2half(x0 * s + x1 * c);
    v_cache_layer[kv_base + 2 * i]     = vp[2 * i];
    v_cache_layer[kv_base + 2 * i + 1] = vp[2 * i + 1];
  }
}

// Exact Split-K GQA FlashDecoding for B=1 (supports head_dim=64/128, full & sliding-window ring KV)
template <int kHeadDim>
__global__ void FlashGqaSplitKDecodeF16Kernel(const __half* __restrict__ q_buf,
                                              const __half* __restrict__ k_cache,
                                              const __half* __restrict__ v_cache,
                                              float* __restrict__ part_out,
                                              float* __restrict__ part_lse,
                                              int gqa_ratio, int kv_cap, int t_begin, int seq_len, float scale) {
  constexpr int kE = kHeadDim / 32;      // 2 for head_dim=64, 4 for head_dim=128
  constexpr int kVecs = kHeadDim / 8;    // 8 for head_dim=64, 16 for head_dim=128
  int kv_h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;
  int q_local = tid >> 5;
  int lane = tid & 31;
  int q_h = kv_h * gqa_ratio + q_local;

  int win_len = seq_len - t_begin;
  int chunk = (win_len + kSplits - 1) / kSplits;
  int t_start = t_begin + split * chunk;
  int t_end = min(seq_len, t_start + chunk);

  if (t_start >= t_end) {
    if (lane == 0) part_lse[q_h * kSplits + split] = -1e30f;
    return;
  }

  const __half* q_ptr = q_buf + q_h * kHeadDim + lane * kE;
  float qv[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) qv[i] = __half2float(q_ptr[i]) * scale;

  __shared__ __half s_k[kHeadDim];
  __shared__ __half s_v[kHeadDim];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float ov[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) ov[i] = 0.0f;

  const __half* k_base = k_cache + static_cast<size_t>(kv_h) * kv_cap * kHeadDim;
  const __half* v_base = v_cache + static_cast<size_t>(kv_h) * kv_cap * kHeadDim;

  for (int t = t_start; t < t_end; ++t) {
    int slot = (t < kv_cap) ? t : (t % kv_cap);
    if (tid < kVecs) {
      reinterpret_cast<uint4*>(s_k)[tid] = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(slot) * kHeadDim)[tid];
      reinterpret_cast<uint4*>(s_v)[tid] = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(slot) * kHeadDim)[tid];
    }
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) dot += qv[i] * __half2float(s_k[lane * kE + i]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
#pragma unroll
    for (int i = 0; i < kE; ++i) ov[i] = ov[i] * alpha + p * __half2float(s_v[lane * kE + i]);
    m_i = m_new;
    __syncthreads();
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float* po = part_out + (q_h * kSplits + split) * kHeadDim + lane * kE;
#pragma unroll
  for (int i = 0; i < kE; ++i) po[i] = ov[i] * inv_l;
  if (lane == 0) {
    part_lse[q_h * kSplits + split] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
  }
}

template <int kHeadDim>
__global__ void FlashGqaSplitKReduceF16Kernel(const float* __restrict__ part_out,
                                              const float* __restrict__ part_lse,
                                              __half* __restrict__ attn_out) {
  int q_h = blockIdx.x;
  int d = threadIdx.x;
  __shared__ float s_lse[kSplits];
  __shared__ float s_w[kSplits];

  if (d < kSplits) s_lse[d] = part_lse[q_h * kSplits + d];
  __syncthreads();

  if (d == 0) {
    float mx = -1e30f;
    for (int s = 0; s < kSplits; ++s) mx = fmaxf(mx, s_lse[s]);
    float sum_w = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
      float w = (s_lse[s] > -1e20f) ? expf(s_lse[s] - mx) : 0.0f;
      s_w[s] = w;
      sum_w += w;
    }
    float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (int s = 0; s < kSplits; ++s) s_w[s] *= inv;
  }
  __syncthreads();

  float acc = 0.0f;
  for (int s = 0; s < kSplits; ++s) {
    if (s_w[s] > 0.0f) acc += s_w[s] * part_out[(q_h * kSplits + s) * kHeadDim + d];
  }
  attn_out[q_h * kHeadDim + d] = __float2half(acc);
}

// Exact Causal Multi-Token GQA FlashAttention for B > 1 (single-sequence OR parallel multi-stream, full & SWA ring!)
template <int kHeadDim>
__global__ void CausalFlashGqaBatchF16Kernel(const __half* __restrict__ q_buf,
                                             const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache,
                                             __half* __restrict__ attn_out,
                                             int n_heads, int n_kv_heads, int gqa_ratio,
                                             int kv_cap, int pos0, int parallel_streams,
                                             int sliding_window, float scale) {
  constexpr int kE = kHeadDim / 32;
  int q_h = blockIdx.x;
  int b = blockIdx.y;
  int lane = threadIdx.x;
  int kv_h = q_h / gqa_ratio;
  int stream_id = (parallel_streams > 1) ? b : 0;
  int seq_len = (parallel_streams > 1) ? (pos0 + 1) : (pos0 + b + 1);
  int t_begin = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

  const __half* q_ptr = q_buf + (static_cast<size_t>(b) * n_heads + q_h) * kHeadDim + lane * kE;
  float qv[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) qv[i] = __half2float(q_ptr[i]) * scale;

  const __half* k_base = k_cache + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kHeadDim;
  const __half* v_base = v_cache + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kHeadDim;

  float m_i = -1e30f;
  float l_i = 0.0f;
  float ov[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) ov[i] = 0.0f;

  for (int t = t_begin; t < seq_len; ++t) {
    int slot = (t < kv_cap) ? t : (t % kv_cap);
    const __half* kp = k_base + static_cast<size_t>(slot) * kHeadDim + lane * kE;
    const __half* vp = v_base + static_cast<size_t>(slot) * kHeadDim + lane * kE;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) dot += qv[i] * __half2float(kp[i]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
#pragma unroll
    for (int i = 0; i < kE; ++i) ov[i] = ov[i] * alpha + p * __half2float(vp[i]);
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __half* op = attn_out + (static_cast<size_t>(b) * n_heads + q_h) * kHeadDim + lane * kE;
#pragma unroll
  for (int i = 0; i < kE; ++i) op[i] = __float2half(ov[i] * inv_l);
}

// Interleaved RoPE (or NoPE when apply_rope == 0) + warp-local Q8_0 KV cache write (1.882x VRAM savings, 0 SMEM!)
// Layout per (stream, kv_head, slot_pos): k_q8/v_q8 [head_dim int8] + k_sc/v_sc [head_dim/32 fp16 scales].
__global__ void InterleavedRopeWriteKvQ8BatchF16Kernel(__half* __restrict__ q_buf,
                                                       const __half* __restrict__ k_in,
                                                       const __half* __restrict__ v_in,
                                                       const float* __restrict__ rope_freqs,
                                                       int8_t* __restrict__ k_q8_layer,
                                                       int8_t* __restrict__ v_q8_layer,
                                                       __half* __restrict__ k_sc_layer,
                                                       __half* __restrict__ v_sc_layer,
                                                       int n_heads, int n_kv_heads, int head_dim,
                                                       int kv_cap, int pos0, int parallel_streams,
                                                       float rope_theta, int apply_rope) {
  int h_idx = blockIdx.x;
  int b = blockIdx.y;
  int t = threadIdx.x;  // 0 .. head_dim - 1 (64 or 128 => 2 or 4 full warps)
  int stream_id = (parallel_streams > 1) ? b : 0;
  int pos = (parallel_streams > 1) ? pos0 : (pos0 + b);
  int slot_pos = (pos < kv_cap) ? pos : (pos % kv_cap);
  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);

  if (is_q) {
    if (apply_rope == 0 || t >= (head_dim >> 1)) return;
    float base_freq = powf(rope_theta, -2.0f * static_cast<float>(t) / static_cast<float>(head_dim));
    float freq = base_freq / rope_freqs[t];
    float angle = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(angle, &s, &c);
    __half* qp = q_buf + (static_cast<size_t>(b) * n_heads + head) * head_dim;
    float x0 = __half2float(qp[2 * t]);
    float x1 = __half2float(qp[2 * t + 1]);
    qp[2 * t]     = __float2half(x0 * c - x1 * s);
    qp[2 * t + 1] = __float2half(x0 * s + x1 * c);
    return;
  }

  const __half* kp = k_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
  const __half* vp = v_in + (static_cast<size_t>(b) * n_kv_heads + head) * head_dim;
  float kval;
  if (apply_rope == 0) {
    kval = __half2float(kp[t]);
  } else {
    int pair_i = t >> 1;
    float x0 = __half2float(kp[2 * pair_i]);
    float x1 = __half2float(kp[2 * pair_i + 1]);
    float base_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(head_dim));
    float freq = base_freq / rope_freqs[pair_i];
    float angle = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(angle, &s, &c);
    kval = ((t & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
  }
  float vval = __half2float(vp[t]);

  // 1 warp == 1 exact 32-element Q8_0 block
  int warp = t >> 5;
  int lane = t & 31;
  float ka = fabsf(kval);
  float va = fabsf(vval);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, off));
    va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, off));
  }
  __half k_sc_f16 = __float2half(ka * (1.0f / 127.0f));
  __half v_sc_f16 = __float2half(va * (1.0f / 127.0f));
  float k_sc_eff = __half2float(k_sc_f16);
  float v_sc_eff = __half2float(v_sc_f16);
  float k_inv = (k_sc_eff > 0.0f) ? (1.0f / k_sc_eff) : 0.0f;
  float v_inv = (v_sc_eff > 0.0f) ? (1.0f / v_sc_eff) : 0.0f;
  int kq = max(-127, min(127, __float2int_rn(kval * k_inv)));
  int vq = max(-127, min(127, __float2int_rn(vval * v_inv)));

  size_t kv_base = ((static_cast<size_t>(stream_id) * n_kv_heads + head) * kv_cap + slot_pos) * head_dim;
  k_q8_layer[kv_base + t] = static_cast<int8_t>(kq);
  v_q8_layer[kv_base + t] = static_cast<int8_t>(vq);
  if (lane == 0) {
    size_t sc_base = kv_base >> 5;
    k_sc_layer[sc_base + warp] = k_sc_f16;
    v_sc_layer[sc_base + warp] = v_sc_f16;
  }
}

// Exact Split-K GQA FlashDecoding for B=1 over Q8_0 KV cache (reuses FlashGqaSplitKReduceF16Kernel!)
template <int kHeadDim>
__global__ void FlashGqaSplitKDecodeQ8Kernel(const __half* __restrict__ q_buf,
                                             const int8_t* __restrict__ k_q8,
                                             const int8_t* __restrict__ v_q8,
                                             const __half* __restrict__ k_sc,
                                             const __half* __restrict__ v_sc,
                                             float* __restrict__ part_out,
                                             float* __restrict__ part_lse,
                                             int gqa_ratio, int kv_cap, int t_begin, int seq_len, float scale) {
  constexpr int kE = kHeadDim / 32;        // 2 for head_dim=64, 4 for head_dim=128
  constexpr int kVecs = kHeadDim / 16;     // 4 int4 loads for head_dim=64, 8 for head_dim=128
  constexpr int kScBlocks = kHeadDim / 32; // 2 for head_dim=64, 4 for head_dim=128
  int kv_h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;
  int q_local = tid >> 5;
  int lane = tid & 31;
  int q_h = kv_h * gqa_ratio + q_local;
  const int sb = (lane * kE) >> 5;

  int win_len = seq_len - t_begin;
  int chunk = (win_len + kSplits - 1) / kSplits;
  int t_start = t_begin + split * chunk;
  int t_end = min(seq_len, t_start + chunk);

  if (t_start >= t_end) {
    if (lane == 0) part_lse[q_h * kSplits + split] = -1e30f;
    return;
  }

  const __half* q_ptr = q_buf + q_h * kHeadDim + lane * kE;
  float qv[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) qv[i] = __half2float(q_ptr[i]) * scale;

  __shared__ __align__(16) int8_t s_kq[kHeadDim];
  __shared__ __align__(16) int8_t s_vq[kHeadDim];
  __shared__ float s_ks[kScBlocks];
  __shared__ float s_vs[kScBlocks];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float ov[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) ov[i] = 0.0f;

  const int8_t* k_base  = k_q8 + static_cast<size_t>(kv_h) * kv_cap * kHeadDim;
  const int8_t* v_base  = v_q8 + static_cast<size_t>(kv_h) * kv_cap * kHeadDim;
  const __half* ks_base = k_sc + static_cast<size_t>(kv_h) * kv_cap * kScBlocks;
  const __half* vs_base = v_sc + static_cast<size_t>(kv_h) * kv_cap * kScBlocks;

  for (int t = t_start; t < t_end; ++t) {
    int slot = (t < kv_cap) ? t : (t % kv_cap);
    if (tid < kVecs) {
      reinterpret_cast<int4*>(s_kq)[tid] = reinterpret_cast<const int4*>(k_base + static_cast<size_t>(slot) * kHeadDim)[tid];
      reinterpret_cast<int4*>(s_vq)[tid] = reinterpret_cast<const int4*>(v_base + static_cast<size_t>(slot) * kHeadDim)[tid];
    }
    if (tid < kScBlocks) {
      s_ks[tid] = __half2float(ks_base[static_cast<size_t>(slot) * kScBlocks + tid]);
      s_vs[tid] = __half2float(vs_base[static_cast<size_t>(slot) * kScBlocks + tid]);
    }
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) dot += qv[i] * static_cast<float>(s_kq[lane * kE + i]);
    dot *= s_ks[sb];
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
    float pv = p * s_vs[sb];
#pragma unroll
    for (int i = 0; i < kE; ++i) ov[i] = ov[i] * alpha + pv * static_cast<float>(s_vq[lane * kE + i]);
    m_i = m_new;
    __syncthreads();
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float* po = part_out + (q_h * kSplits + split) * kHeadDim + lane * kE;
#pragma unroll
  for (int i = 0; i < kE; ++i) po[i] = ov[i] * inv_l;
  if (lane == 0) {
    part_lse[q_h * kSplits + split] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
  }
}

// Exact Causal Multi-Token GQA FlashAttention for B > 1 over Q8_0 KV cache (single-seq or multi-stream, full & SWA ring!)
template <int kHeadDim>
__global__ void CausalFlashGqaBatchQ8Kernel(const __half* __restrict__ q_buf,
                                            const int8_t* __restrict__ k_q8,
                                            const int8_t* __restrict__ v_q8,
                                            const __half* __restrict__ k_sc,
                                            const __half* __restrict__ v_sc,
                                            __half* __restrict__ attn_out,
                                            int n_heads, int n_kv_heads, int gqa_ratio,
                                            int kv_cap, int pos0, int parallel_streams,
                                            int sliding_window, float scale) {
  constexpr int kE = kHeadDim / 32;
  constexpr int kScBlocks = kHeadDim / 32;
  int q_h = blockIdx.x;
  int b = blockIdx.y;
  int lane = threadIdx.x;
  int kv_h = q_h / gqa_ratio;
  const int sb = (lane * kE) >> 5;
  int stream_id = (parallel_streams > 1) ? b : 0;
  int seq_len = (parallel_streams > 1) ? (pos0 + 1) : (pos0 + b + 1);
  int t_begin = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

  const __half* q_ptr = q_buf + (static_cast<size_t>(b) * n_heads + q_h) * kHeadDim + lane * kE;
  float qv[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) qv[i] = __half2float(q_ptr[i]) * scale;

  const int8_t* k_base  = k_q8 + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kHeadDim;
  const int8_t* v_base  = v_q8 + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kHeadDim;
  const __half* ks_base = k_sc + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kScBlocks;
  const __half* vs_base = v_sc + (static_cast<size_t>(stream_id) * n_kv_heads + kv_h) * kv_cap * kScBlocks;

  float m_i = -1e30f;
  float l_i = 0.0f;
  float ov[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) ov[i] = 0.0f;

  for (int t = t_begin; t < seq_len; ++t) {
    int slot = (t < kv_cap) ? t : (t % kv_cap);
    const int8_t* kp = k_base + static_cast<size_t>(slot) * kHeadDim + lane * kE;
    const int8_t* vp = v_base + static_cast<size_t>(slot) * kHeadDim + lane * kE;
    float ksc = __half2float(ks_base[static_cast<size_t>(slot) * kScBlocks + sb]);
    float vsc = __half2float(vs_base[static_cast<size_t>(slot) * kScBlocks + sb]);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) dot += qv[i] * static_cast<float>(kp[i]);
    dot *= ksc;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
    float pv = p * vsc;
#pragma unroll
    for (int i = 0; i < kE; ++i) ov[i] = ov[i] * alpha + pv * static_cast<float>(vp[i]);
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __half* op = attn_out + (static_cast<size_t>(b) * n_heads + q_h) * kHeadDim + lane * kE;
#pragma unroll
  for (int i = 0; i < kE; ++i) op[i] = __float2half(ov[i] * inv_l);
}

__global__ void ArgmaxBatchF16Kernel(const __half* __restrict__ logits, int vocab, int* __restrict__ out_toks) {
  int b = blockIdx.x;
  const __half* row = logits + static_cast<size_t>(b) * vocab;
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = threadIdx.x;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = tid; i < vocab; i += blockDim.x) {
    float v = __half2float(row[i]);
    if (v > best_v) { best_v = v; best_i = i; }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s && s_val[tid + s] > s_val[tid]) {
      s_val[tid] = s_val[tid + s];
      s_idx[tid] = s_idx[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) out_toks[b] = s_idx[0];
}

// Exact FP32 cross-entropy NLL per token row for 1-pass PPL audit
__global__ void CrossEntropyBatchF16Kernel(const __half* __restrict__ logits,
                                           const int* __restrict__ target_ids,
                                           float* __restrict__ out_nll,
                                           int vocab) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const __half* row = logits + static_cast<size_t>(b) * vocab;
  __shared__ float s_buf[256];

  float local_max = -1e30f;
  for (int i = tid; i < vocab; i += blockDim.x) {
    local_max = fmaxf(local_max, __half2float(row[i]));
  }
  s_buf[tid] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
    __syncthreads();
  }
  float mx = s_buf[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += blockDim.x) {
    local_sum += expf(__half2float(row[i]) - mx);
  }
  s_buf[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_buf[tid] += s_buf[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    int tgt = target_ids[b];
    float t_val = __half2float(row[tgt]);
    out_nll[b] = (mx + logf(s_buf[0])) - t_val;
  }
}

// Compute |SiLU(gate_scout)| for sparsity diagnosis & activation dumping
__global__ void AbsSiluF16Kernel(const __half* __restrict__ gate, __half* __restrict__ out_abs_silu, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = __half2float(gate[i]);
    float s = g / (1.0f + expf(-g));
    out_abs_silu[i] = __float2half(fabsf(s));
  }
}

// Apply 0/1 mask [B, I] to d_mlp_mid [B, I]
__global__ void ApplyMaskF16Kernel(__half* __restrict__ mlp_mid, const uint8_t* __restrict__ mask, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && mask[i] == 0) {
    mlp_mid[i] = __float2half(0.0f);
  }
}

constexpr uint8_t kMatBitQ        = 1u << 0;
constexpr uint8_t kMatBitK        = 1u << 1;
constexpr uint8_t kMatBitV        = 1u << 2;
constexpr uint8_t kMatBitO        = 1u << 3;
constexpr uint8_t kMatBitGate     = 1u << 4;
constexpr uint8_t kMatBitUp       = 1u << 5;
constexpr uint8_t kMatBitDown     = 1u << 6;
constexpr uint8_t kMatBitAttnGate = 1u << 7;

struct LayerDeviceViews {
  SymmetricGemvDeviceView q, k, v, o, gate, up, down, attn_gate;
  int active_prefix = 1;
  uint8_t p2_mask = 0;
  int p_q = 1, p_k = 1, p_v = 1, p_o = 1;
  int p_gate = 1, p_up = 1, p_down = 1, p_attn_gate = 1;
};

LayerDeviceViews BuildLayerViews(const DenseTrunkHeader& th, const int8_t* d_signs,
                                 const uint8_t* d_s0, const uint8_t* d_s1, int active_prefix,
                                 bool has_attn_gate = false, uint8_t p2_mask = 0xFF) {
  LayerDeviceViews lv{};
  lv.active_prefix = active_prefix;
  uint8_t eff_mask = (active_prefix >= 2 && d_s1 != nullptr) ? p2_mask : 0u;
  lv.p2_mask = eff_mask;
  size_t off0 = 0, off1 = 0;

  auto bind = [&](SymmetricGemvDeviceView& mv, int& out_p, uint8_t bit, uint64_t R, uint64_t C) {
    mv = {};
    mv.original_rows = R;
    mv.original_columns = C;
    mv.padded_rows = R;
    mv.padded_columns = C;
    mv.group_size = 128;
    mv.rotated = true;
    mv.rht_signs = d_signs;
    const bool use_p2 = (eff_mask & bit) != 0;
    out_p = use_p2 ? 2 : 1;
    mv.stage_count = static_cast<size_t>(out_p);

    size_t sc_cnt = R * (C / 128);
    size_t sc_bytes = sc_cnt * 2;
    size_t st_bytes = R * (C / 4);

    mv.stages[0].scale_fp16_bits = reinterpret_cast<const uint16_t*>(d_s0 + off0);
    mv.stages[0].scale_count = sc_cnt;
    off0 += sc_bytes;
    mv.stages[0].packed_codes = d_s0 + off0;
    mv.stages[0].packed_code_bytes = st_bytes;
    off0 += st_bytes;

    if (use_p2) {
      mv.stages[1].packed_codes = d_s1 + off1;
      mv.stages[1].packed_code_bytes = st_bytes;
      mv.stages[1].scale_fp16_bits = nullptr;
      mv.stages[1].scale_count = 0;
      off1 += st_bytes;
    }
  };

  bind(lv.q,    lv.p_q,    kMatBitQ,    th.q_dim,  th.hidden);
  bind(lv.k,    lv.p_k,    kMatBitK,    th.kv_dim, th.hidden);
  bind(lv.v,    lv.p_v,    kMatBitV,    th.kv_dim, th.hidden);
  bind(lv.o,    lv.p_o,    kMatBitO,    th.hidden, th.q_dim);
  bind(lv.gate, lv.p_gate, kMatBitGate, th.inter,  th.hidden);
  bind(lv.up,   lv.p_up,   kMatBitUp,   th.inter,  th.hidden);
  bind(lv.down, lv.p_down, kMatBitDown, th.hidden, th.inter);
  if (has_attn_gate) {
    bind(lv.attn_gate, lv.p_attn_gate, kMatBitAttnGate, th.q_dim, th.hidden);
  }
  return lv;
}

// Parse optional sensitivity.json (`{"L0.v": 12.4, ...}` or `{"matrices": {"L0.v": 12.4, ...}}`) without external JSON libs.
std::unordered_map<std::string, double> LoadSensitivityMap(const std::string& path) {
  std::unordered_map<std::string, double> out;
  std::ifstream f(path);
  if (!f.is_open()) return out;
  std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t pos = 0;
  while ((pos = txt.find("\"L", pos)) != std::string::npos) {
    size_t qend = txt.find('"', pos + 1);
    if (qend == std::string::npos) break;
    std::string key = txt.substr(pos + 1, qend - pos - 1);
    pos = qend + 1;
    if (key.find('.') == std::string::npos) continue;
    size_t colon = txt.find(':', pos);
    if (colon == std::string::npos) break;
    size_t vs = colon + 1;
    while (vs < txt.size() && (txt[vs] == ' ' || txt[vs] == '\t' || txt[vs] == '\r' || txt[vs] == '\n')) vs++;
    if (vs >= txt.size()) break;
    char* endp = nullptr;
    double val = std::strtod(txt.c_str() + vs, &endp);
    if (endp != txt.c_str() + vs && std::isfinite(val) && val > 0.0) {
      out[key] = val;
    }
  }
  return out;
}

// Zero-extra-VRAM N-gram Prompt Lookup Drafter (matches G64 lossless spec algorithm)
std::vector<int> LookupDraft(const std::vector<int>& history, int max_k) {
  std::vector<int> draft;
  int n = static_cast<int>(history.size());
  if (n < 2 || max_k <= 0) return draft;
  for (int gram = std::min(4, n - 1); gram >= 1; --gram) {
    // Search most recent occurrence before the tail
    for (int i = n - gram - 1; i >= 0; --i) {
      bool match = true;
      for (int g = 0; g < gram; ++g) {
        if (history[i + g] != history[n - gram + g]) {
          match = false;
          break;
        }
      }
      if (match) {
        int start = i + gram;
        for (int k = 0; k < max_k && start + k < n; ++k) {
          draft.push_back(history[start + k]);
        }
        return draft;
      }
    }
  }
  return draft;
}

std::vector<int> ParseCsvIds(const std::string& csv) {
  std::vector<int> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  int prefix = 2;
  int resident_layers = -1;
  int max_seq = 512;
  int gen_tokens = 16;
  int warmup_tokens = 2;
  bool test_tamper = false;
  std::string prompt_csv = "1";
  std::string eval_ppl_csv;
  std::string spec_mode = "none";  // none | lookup
  int spec_k = 12;
  int parallel_batch = 1;          // G70-C: parallel independent sequences sharing 1 O_DIRECT pass!
  std::string io_mode = "pipelined";  // serial | pipelined (concurrent s0+s1 + GF(2) parallel CRC32C)
  std::string mlp_scout_mode = "none";  // none | neuron | stripe
  int mlp_scout_prefix = 1;             // 1 (2-bit s0) or 2 (4-bit p2)
  int mlp_block_size = 128;             // 1, 16, 32, 64, 128
  int mlp_protect_ends = 0;             // keep first E and last E layers 100% dense
  bool mixed_mlp_p1 = false;            // test HARP-Q native p1 gate/up on middle layers!
  float mlp_keep_frac = 1.0f;
  std::string perm_file;
  std::string dump_gate_act_file;
  std::string out_json;
  std::string peer_gpus_csv;
  size_t peer_vram_mb = 21504;
  int64_t s1_budget_mb = -1;            // >=0: RCO per-matrix selective s1 VRAM budget (zero-repack 8GB/12GB/16GB!)
  int lm_head_prefix_arg = 2;           // 1 (2-bit s0, saves 336 MB on 30B) or 2 (4-bit p2)
  int prefill_batch_arg = 0;            // 0 = auto (128), or explicit (e.g. 32 on 8 GB GPUs)
  std::string sensitivity_file;         // optional per-matrix sensitivity.json for RCO ordering
  std::string calibrate_out;            // optional: measure exact per-(layer,matrix) Delta-NLL -> sensitivity.json
  std::string dflash2_dir;              // optional native DFlash-2 drafter directory (config.json + model.safetensors)
  bool use_cuda_graph = true;
  bool df_norm_embed = false;           // default false: matches SGLang target.get_input_embeddings() raw embed_tokens
  bool df_apply_softcap = false;        // default false: matches SGLang dflash_config (no softcap unless set in draft config)
  int q8_mma_min_b = 5;                 // use zero-SMEM 128B-coalesced __dp4a Tile-8 (B<=8) / INT8 MMA (B>8)
  int df_max_verify_k = 7;              // default 7 -> B=8 zero-spill verify (28ms!) + B=7 lm_head (1.8x faster than k=15!)
  std::string kv_quant = "fp16";        // fp16 | q8_0 (1.882x smaller KV cache with near-identical PPL)
  bool serve_stdio = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (a == "--prefix" && i + 1 < argc) prefix = std::stoi(argv[++i]);
    else if (a == "--resident-layers" && i + 1 < argc) resident_layers = std::stoi(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--warmup-tokens" && i + 1 < argc) warmup_tokens = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
    else if (a == "--eval-ppl-ids" && i + 1 < argc) eval_ppl_csv = argv[++i];
    else if (a == "--spec-mode" && i + 1 < argc) spec_mode = argv[++i];
    else if (a == "--spec-k" && i + 1 < argc) spec_k = std::stoi(argv[++i]);
    else if (a == "--parallel-batch" && i + 1 < argc) parallel_batch = std::stoi(argv[++i]);
    else if (a == "--io-mode" && i + 1 < argc) io_mode = argv[++i];
    else if (a == "--mlp-scout-mode" && i + 1 < argc) mlp_scout_mode = argv[++i];
    else if (a == "--mlp-scout-prefix" && i + 1 < argc) mlp_scout_prefix = std::stoi(argv[++i]);
    else if (a == "--mlp-block-size" && i + 1 < argc) mlp_block_size = std::stoi(argv[++i]);
    else if (a == "--mlp-protect-ends" && i + 1 < argc) mlp_protect_ends = std::stoi(argv[++i]);
    else if (a == "--mixed-mlp-p1") mixed_mlp_p1 = true;
    else if (a == "--mlp-keep-frac" && i + 1 < argc) mlp_keep_frac = std::stof(argv[++i]);
    else if (a == "--perm-file" && i + 1 < argc) perm_file = argv[++i];
    else if (a == "--dump-gate-act" && i + 1 < argc) dump_gate_act_file = argv[++i];
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--peer-gpus" && i + 1 < argc) peer_gpus_csv = argv[++i];
    else if (a == "--peer-vram-mb" && i + 1 < argc) peer_vram_mb = std::stoull(argv[++i]);
    else if (a == "--s1-budget-mb" && i + 1 < argc) s1_budget_mb = std::stoll(argv[++i]);
    else if (a == "--lm-head-prefix" && i + 1 < argc) lm_head_prefix_arg = std::stoi(argv[++i]);
    else if (a == "--prefill-batch" && i + 1 < argc) prefill_batch_arg = std::stoi(argv[++i]);
    else if (a == "--sensitivity-file" && i + 1 < argc) sensitivity_file = argv[++i];
    else if (a == "--calibrate-out" && i + 1 < argc) calibrate_out = argv[++i];
    else if (a == "--dflash2-dir" && i + 1 < argc) dflash2_dir = argv[++i];
    else if (a == "--no-cuda-graph") use_cuda_graph = false;
    else if (a == "--dflash2-norm-embed") df_norm_embed = true;
    else if (a == "--dflash2-raw-embed") df_norm_embed = false;
    else if (a == "--dflash2-softcap") df_apply_softcap = true;
    else if (a == "--dflash2-no-softcap") df_apply_softcap = false;
    else if (a == "--q8-mma-min-b" && i + 1 < argc) q8_mma_min_b = std::stoi(argv[++i]);
    else if (a == "--dflash2-verify-k" && i + 1 < argc) df_max_verify_k = std::stoi(argv[++i]);
    else if (a == "--kv-quant" && i + 1 < argc) kv_quant = argv[++i];
    else if (a == "--test-tamper") test_tamper = true;
    else if (a == "--serve-stdio") serve_stdio = true;
  }
  if (kv_quant != "fp16" && kv_quant != "q8_0") {
    std::fprintf(stderr, "Unsupported --kv-quant '%s' (choose fp16 or q8_0)\n", kv_quant.c_str());
    return 1;
  }
  const bool use_q8_kv = (kv_quant == "q8_0");
  if (pack_dir.empty() || (prefix != 1 && prefix != 2)) {
    std::fprintf(stderr, "Usage: harpq_run_dense_stream --pack-dir DIR --prefix 1|2 --resident-layers N ...\n");
    return 1;
  }

  std::vector<int> prompt_ids = ParseCsvIds(prompt_csv);
  std::vector<int> eval_ppl_ids = eval_ppl_csv.empty() ? std::vector<int>{} : ParseCsvIds(eval_ppl_csv);

  auto t_boot0 = std::chrono::steady_clock::now();

  harpq::platform::DirectFile fd_trunk = harpq::platform::OpenDirectReadOnly(pack_dir + "/trunk_dense.bin");
  harpq::platform::DirectFile fd_emb   = harpq::platform::OpenDirectReadOnly(pack_dir + "/token_embd_f16.bin");
  harpq::platform::DirectFile fd_s0    = harpq::platform::OpenDirectReadOnly(pack_dir + "/layers_s0.bin");
  harpq::platform::DirectFile fd_s1    = (prefix >= 2) ? harpq::platform::OpenDirectReadOnly(pack_dir + "/layers_s1.bin")
                                                       : harpq::platform::InvalidDirectFile();
  if (!harpq::platform::IsValidDirectFile(fd_trunk) || !harpq::platform::IsValidDirectFile(fd_emb) ||
      !harpq::platform::IsValidDirectFile(fd_s0) || (prefix >= 2 && !harpq::platform::IsValidDirectFile(fd_s1))) {
    std::fprintf(stderr, "Failed to open HQDN0001 Direct I/O files in %s (err=%d)\n",
                 pack_dir.c_str(), harpq::platform::LastIoErrorCode());
    return 1;
  }

  void* hdr_raw = harpq::platform::AlignedAlloc(kAlign, kAlign);
  if (!hdr_raw) return 1;
  PreadAllAligned(fd_trunk, hdr_raw, kAlign, 0);
  DenseTrunkHeader th;
  std::memcpy(&th, hdr_raw, sizeof(th));
  if (std::memcmp(th.magic, "HQDN0001", 8) != 0) {
    std::fprintf(stderr, "Bad HQDN0001 magic!\n");
    return 1;
  }
  DenseTrunkExtV2 ext{};
  if (th.version >= 2) {
    std::memcpy(&ext, static_cast<uint8_t*>(hdr_raw) + kDenseExtV2Offset, sizeof(ext));
  }
  const uint32_t arch_flags = (th.version >= 2) ? ext.arch_flags : 0u;
  const bool flag_normed_embed = (arch_flags & kDenseFlagNormedEmbed) != 0;
  const bool flag_post_norms   = (arch_flags & kDenseFlagPostAttnMlpNorm) != 0;
  const bool flag_qk_norm      = (arch_flags & kDenseFlagQkNormNoScale) != 0;
  const bool flag_attn_gate    = (arch_flags & kDenseFlagAttnGateProj) != 0;
  const bool flag_sliding_nope = (arch_flags & kDenseFlagSlidingNope) != 0;
  const bool flag_logit_softcap = (arch_flags & kDenseFlagLogitSoftcap) != 0;
  const float post_norm_eps = (flag_post_norms && ext.post_norm_eps > 0.0f) ? ext.post_norm_eps : th.rms_eps;
  const float qk_scale_factor = (flag_qk_norm && ext.qk_scale_factor > 0.0f) ? ext.qk_scale_factor : 1.0f;

  std::vector<SectionEntry> secs(th.n_sections);
  std::memcpy(secs.data(), static_cast<uint8_t*>(hdr_raw) + 128, sizeof(SectionEntry) * th.n_sections);
  harpq::platform::AlignedFree(hdr_raw);

  const int L = th.n_layers;
  const int H = th.hidden;
  const int I = th.inter;
  const int Q = th.q_dim;
  const int KV = th.kv_dim;
  const int V = th.vocab;
  const int V_pad = (th.version >= 2 && ext.vocab_padded >= static_cast<uint32_t>(V))
                        ? static_cast<int>(ext.vocab_padded) : V;
  const int gqa_ratio = th.n_heads / th.n_kv_heads;
  if (resident_layers < 0 || resident_layers > L) resident_layers = L;

  // Multi-GPU Full Layer-Pipeline stage partition (Device 0 + optional --peer-gpus 1,2,...)
  std::vector<int> pipe_devs = {0};
  if (!peer_gpus_csv.empty()) {
    int avail_devs = 0;
    CUDA_CHECK(cudaGetDeviceCount(&avail_devs));
    std::stringstream pss(peer_gpus_csv);
    std::string tok;
    while (std::getline(pss, tok, ',')) {
      if (tok.empty()) continue;
      int dev = std::stoi(tok);
      if (dev > 0 && dev < avail_devs &&
          std::find(pipe_devs.begin(), pipe_devs.end(), dev) == pipe_devs.end()) {
        pipe_devs.push_back(dev);
      }
    }
  }
  const int n_devs = static_cast<int>(pipe_devs.size());
  CUDA_CHECK(cudaSetDevice(0));

  // Partition [0, resident_layers) across all n_devs GPUs (balancing proportionally so GPU 0 keeps trunk + lm_head headroom)
  std::vector<int> stage_l0(n_devs, 0), stage_l1(n_devs, 0);
  std::vector<int> layer_to_stage(L, 0);
  if (n_devs == 1) {
    stage_l0[0] = 0;
    stage_l1[0] = resident_layers;
  } else {
    // Weight layer partition proportionally by each GPU's available VRAM budget (handles heterogeneous GPUs cleanly)
    size_t fv0 = 0, tv0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&fv0, &tv0));
    double gpu0_mb = std::max(512.0, static_cast<double>(fv0) / (1024.0 * 1024.0) - 2048.0);
    double peer_mb = std::max(512.0, static_cast<double>(peer_vram_mb));
    double tot_w = gpu0_mb + peer_mb * (n_devs - 1);
    int cur = 0;
    for (int s = 0; s < n_devs; ++s) {
      int rem = resident_layers - cur;
      int share = (s == n_devs - 1)
                      ? rem
                      : std::max(0, std::min(rem, static_cast<int>(std::round(resident_layers * ((s == 0 ? gpu0_mb : peer_mb) / tot_w)))));
      stage_l0[s] = cur;
      stage_l1[s] = cur + share;
      for (int l = stage_l0[s]; l < stage_l1[s]; ++l) layer_to_stage[l] = s;
      cur += share;
    }
  }

  // Optional neuron permutation table [L, I] int32 for clustered stripe-sparse testing
  std::vector<int32_t> h_perm;
  if (!perm_file.empty()) {
    std::ifstream pf(perm_file, std::ios::binary);
    h_perm.resize(static_cast<size_t>(L) * I);
    pf.read(reinterpret_cast<char*>(h_perm.data()), h_perm.size() * sizeof(int32_t));
    if (!pf) {
      std::fprintf(stderr, "Failed to read perm file %s\n", perm_file.c_str());
      return 1;
    }
  }

  std::vector<int8_t> h_signs_vec;
  int8_t* d_signs = nullptr;
  {
    std::ifstream sf(pack_dir + "/rht_signs_max.bin", std::ios::binary | std::ios::ate);
    size_t sz = static_cast<size_t>(sf.tellg());
    sf.seekg(0);
    h_signs_vec.resize(sz);
    sf.read(reinterpret_cast<char*>(h_signs_vec.data()), sz);
    CUDA_CHECK(cudaMalloc(&d_signs, sz));
    CUDA_CHECK(cudaMemcpy(d_signs, h_signs_vec.data(), sz, cudaMemcpyHostToDevice));
  }

  int lm_prefix = (lm_head_prefix_arg == 1) ? 1 : 2;
  std::vector<void*> d_secs(th.n_sections, nullptr);
  std::vector<std::vector<uint8_t>> h_small_secs(th.n_sections);  // Keep CPU copies of small norm/rope sections for peer GPUs
  size_t max_sec = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 6 && lm_prefix < 2) continue;
    if (s == 7 && lm_prefix < 3) continue;
    max_sec = std::max(max_sec, AlignUp(secs[s].nbytes, kAlign));
  }
  void* tmp_sec = harpq::platform::AlignedAlloc(kAlign, max_sec);
  if (!tmp_sec) return 1;
  uint64_t boot_crc_ok = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 6 && lm_prefix < 2) continue;
    if (s == 7 && lm_prefix < 3) continue;
    size_t rsz = AlignUp(secs[s].nbytes, kAlign);
    PreadAllAligned(fd_trunk, tmp_sec, rsz, static_cast<uint64_t>(secs[s].offset));
    if (ComputeCrc32c(tmp_sec, secs[s].nbytes) != secs[s].crc32c) {
      std::fprintf(stderr, "Trunk section %u CRC32C mismatch!\n", s);
      return 1;
    }
    boot_crc_ok++;
    if (n_devs > 1 && (s < 4 || s == 8 || s == 9)) {
      h_small_secs[s].assign(static_cast<uint8_t*>(tmp_sec),
                             static_cast<uint8_t*>(tmp_sec) + secs[s].nbytes);
    }
    CUDA_CHECK(cudaMalloc(&d_secs[s], secs[s].nbytes));
    CUDA_CHECK(cudaMemcpy(d_secs[s], tmp_sec, secs[s].nbytes, cudaMemcpyHostToDevice));
  }
  harpq::platform::AlignedFree(tmp_sec);
  harpq::platform::CloseDirectFile(fd_trunk);

  auto mat_s0_sz = [](size_t R, size_t C) { return R * (C / 128) * 2 + R * (C / 4); };
  auto mat_s1_sz = [](size_t R, size_t C) { return R * (C / 4); };
  size_t s0_pay = mat_s0_sz(Q, H) + 2 * mat_s0_sz(KV, H) + mat_s0_sz(H, Q) +
                  2 * mat_s0_sz(I, H) + mat_s0_sz(H, I) +
                  (flag_attn_gate ? mat_s0_sz(Q, H) : 0);
  size_t s1_pay = mat_s1_sz(Q, H) + 2 * mat_s1_sz(KV, H) + mat_s1_sz(H, Q) +
                  2 * mat_s1_sz(I, H) + mat_s1_sz(H, I) +
                  (flag_attn_gate ? mat_s1_sz(Q, H) : 0);

  // Self-verify exact GF(2) Castagnoli CRC32C combine before trusting parallel verification!
  {
    std::vector<uint8_t> tv(100003);
    for (size_t i = 0; i < tv.size(); ++i) tv[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    uint32_t full = ComputeCrc32c(tv.data(), tv.size());
    size_t sp = 37129;
    uint32_t comb = CombineCrc32c(ComputeCrc32c(tv.data(), sp),
                                  ComputeCrc32c(tv.data() + sp, tv.size() - sp),
                                  tv.size() - sp);
    if (full != comb) {
      std::fprintf(stderr, "FATAL: GF(2) CRC32C combine self-test failed (%08x != %08x)\n", full, comb);
      return 1;
    }
  }

  size_t s0_stage_bytes = AlignUp(th.layer_s0_pkt, kAlign);
  size_t s1_stage_bytes = AlignUp(th.layer_s1_pkt, kAlign);
  void *h_stage_s0 = harpq::platform::AlignedAlloc(kAlign, s0_stage_bytes);
  void *h_stage_s1 = nullptr;
  if (!h_stage_s0) return 1;
  CUDA_CHECK(cudaHostRegister(h_stage_s0, s0_stage_bytes, cudaHostRegisterPortable));
  if (io_mode == "pipelined" && prefix >= 2) {
    h_stage_s1 = harpq::platform::AlignedAlloc(kAlign, s1_stage_bytes);
    if (!h_stage_s1) return 1;
    CUDA_CHECK(cudaHostRegister(h_stage_s1, s1_stage_bytes, cudaHostRegisterPortable));
  } else {
    h_stage_s1 = h_stage_s0;
  }

  std::atomic<uint64_t> odirect_reads{0};
  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> emb_odirect_reads{0};
  std::atomic<uint64_t> emb_odirect_bytes{0};
  std::atomic<uint64_t> crc_verified{0};
  std::atomic<uint64_t> integrity_fallbacks{0};

  // Single-stage loader with parallel 4-thread Direct I/O + exact parallel GF(2) CRC32C combine!
  auto load_layer_stage = [&](harpq::platform::DirectFile fd, int l, int st, size_t pkt, size_t pay, void* h_buf,
                              uint8_t* d_dst, cudaStream_t cstream, bool flip_tamper, bool use_par_crc) -> bool {
    auto* raw = static_cast<uint8_t*>(h_buf);
    uint64_t base_off = static_cast<uint64_t>(l) * static_cast<uint64_t>(pkt);
    if (!use_par_crc || pkt < (4ULL << 20)) {
      PreadParallelAligned(fd, h_buf, pkt, base_off, 4);
      odirect_reads.fetch_add(1, std::memory_order_relaxed);
      odirect_bytes.fetch_add(pkt, std::memory_order_relaxed);
      if (flip_tamper) raw[64 + 31] ^= 0x01;
      LayerPktHeader lh;
      std::memcpy(&lh, raw, sizeof(lh));
      char exp_m[4] = {'H', 'Q', 'L', static_cast<char>('0' + st)};
      if (std::memcmp(lh.magic, exp_m, 4) != 0 || lh.layer != static_cast<uint32_t>(l) ||
          lh.payload_bytes != pay) return false;
      if (ComputeCrc32c(raw + 64, pay) != lh.crc32c) return false;
      crc_verified.fetch_add(1, std::memory_order_relaxed);
      CUDA_CHECK(cudaMemcpyAsync(d_dst, raw + 64, pay, cudaMemcpyHostToDevice, cstream));
      return true;
    }

    // Pipelined 4-thread O_DIRECT read + immediate L2/L3-hot per-slice SSE4.2 CRC32C!
    const int nt = 4;
    size_t chunk = AlignUp((pkt + nt - 1) / nt, kAlign);
    uint32_t part_crc[4] = {0, 0, 0, 0};
    size_t part_len[4] = {0, 0, 0, 0};
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) {
      size_t st_b = static_cast<size_t>(t) * chunk;
      if (st_b >= pkt) break;
      size_t sz_b = std::min(chunk, pkt - st_b);
      ths.emplace_back([&, t, st_b, sz_b]() {
        PreadAllAligned(fd, raw + st_b, sz_b, base_off + static_cast<uint64_t>(st_b));
        if (flip_tamper && t == 0) raw[64 + 31] ^= 0x01;
        // Payload lies in [64, 64 + pay)
        size_t p_lo = std::max<size_t>(st_b, 64);
        size_t p_hi = std::min<size_t>(st_b + sz_b, 64 + pay);
        if (p_hi > p_lo) {
          part_len[t] = p_hi - p_lo;
          part_crc[t] = ComputeCrc32c(raw + p_lo, part_len[t]);
        }
      });
    }
    for (auto& th : ths) th.join();
    odirect_reads.fetch_add(1, std::memory_order_relaxed);
    odirect_bytes.fetch_add(pkt, std::memory_order_relaxed);

    LayerPktHeader lh;
    std::memcpy(&lh, raw, sizeof(lh));
    char exp_m[4] = {'H', 'Q', 'L', static_cast<char>('0' + st)};
    if (std::memcmp(lh.magic, exp_m, 4) != 0 || lh.layer != static_cast<uint32_t>(l) ||
        lh.payload_bytes != pay) return false;
    uint32_t total_crc = part_crc[0];
    for (int t = 1; t < nt; ++t) {
      if (part_len[t] > 0) total_crc = CombineCrc32c(total_crc, part_crc[t], part_len[t]);
    }
    if (total_crc != lh.crc32c) return false;
    crc_verified.fetch_add(1, std::memory_order_relaxed);
    CUDA_CHECK(cudaMemcpyAsync(d_dst, raw + 64, pay, cudaMemcpyHostToDevice, cstream));
    return true;
  };

  cudaStream_t compute_stream, copy_stream;
  CUDA_CHECK(cudaStreamCreate(&compute_stream));
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));

  const int default_pb = (prefill_batch_arg > 0) ? prefill_batch_arg : (serve_stdio ? 128 : 32);
  const int df_min_b = dflash2_dir.empty() ? 1 : 16;
  const int max_batch = std::max<int>(std::max<int>(default_pb, df_min_b), std::max<int>(parallel_batch,
                                      std::max<int>(static_cast<int>(prompt_ids.size()),
                                      std::max<int>(static_cast<int>(eval_ppl_ids.size()), spec_k + 2))));
  if (!serve_stdio && max_seq < max_batch + gen_tokens + warmup_tokens + 32) {
    max_seq = max_batch + gen_tokens + warmup_tokens + 32;
  }
  auto layer_is_local = [&](int l) -> bool {
    if (!flag_sliding_nope || ext.sliding_window == 0 || ext.global_layer_period == 0) return false;
    return (l % static_cast<int>(ext.global_layer_period)) != static_cast<int>(ext.global_layer_offset);
  };
  auto layer_kv_cap = [&](int l) -> int {
    return layer_is_local(l) ? std::min<int>(max_seq, static_cast<int>(ext.sliding_window) + max_batch) : max_seq;
  };
  int n_local_layers = 0, n_global_layers = 0;
  for (int l = 0; l < L; ++l) {
    if (layer_is_local(l)) n_local_layers++;
    else n_global_layers++;
  }
  bool need_scout = (mlp_scout_mode != "none" || !dump_gate_act_file.empty());

  struct DenseStageCtx {
    int device_id = 0;
    int layer_start = 0;
    int layer_end = 0;
    int kv_layers = 0;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    int8_t* d_signs = nullptr;
    __half* d_attn_norms = nullptr;
    __half* d_ffn_norms = nullptr;
    __half* d_post_attn_norms = nullptr;
    __half* d_post_ffn_norms = nullptr;
    float* d_rope_freqs = nullptr;
    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
    int8_t* d_k_q8 = nullptr;
    int8_t* d_v_q8 = nullptr;
    __half* d_k_sc = nullptr;
    __half* d_v_sc = nullptr;
    std::vector<size_t> kv_slot_offsets;
    std::vector<int> kv_slot_caps;
    __half* d_hidden = nullptr;
    __half* d_norm = nullptr;
    __half* d_rot = nullptr;
    int8_t* d_rot_q8 = nullptr;
    float* d_rot_xsc = nullptr;
    __half* d_q = nullptr;
    __half* d_k = nullptr;
    __half* d_v = nullptr;
    __half* d_attn_gate = nullptr;
    __half* d_attn_out = nullptr;
    __half* d_attn_rot = nullptr;
    __half* d_o_out = nullptr;
    __half* d_mlp_mid = nullptr;
    __half* d_mlp_rot = nullptr;
    __half* d_down_out = nullptr;
    __half* d_gate_scout = nullptr;
    __half* d_abs_silu = nullptr;
    uint8_t* d_mlp_mask = nullptr;
    float* d_part_out = nullptr;
    float* d_part_lse = nullptr;
  };
  std::vector<DenseStageCtx> stages(n_devs);

  // Allocate device 0 KV cache (variable per-layer capacity: tiny ring for SWA local layers, full max_seq for global!)
  const int gpu0_kv_layers = (stage_l1[0] - stage_l0[0]) + (L - resident_layers);
  std::vector<size_t> gpu0_kv_offsets;
  std::vector<int> gpu0_kv_caps;
  size_t gpu0_kv_total_elems = 0;
  auto add_kv_slot = [&](std::vector<size_t>& offs, std::vector<int>& caps, size_t& tot, int l) {
    int cap = layer_kv_cap(l);
    offs.push_back(tot);
    caps.push_back(cap);
    tot += static_cast<size_t>(parallel_batch) * th.n_kv_heads * cap * th.head_dim;
  };
  for (int l = stage_l0[0]; l < stage_l1[0]; ++l) add_kv_slot(gpu0_kv_offsets, gpu0_kv_caps, gpu0_kv_total_elems, l);
  for (int l = resident_layers; l < L; ++l) add_kv_slot(gpu0_kv_offsets, gpu0_kv_caps, gpu0_kv_total_elems, l);
  if (gpu0_kv_total_elems == 0) gpu0_kv_total_elems = static_cast<size_t>(th.n_kv_heads) * th.head_dim;
  __half *d_k_cache = nullptr, *d_v_cache = nullptr;
  int8_t *d_k_q8 = nullptr, *d_v_q8 = nullptr;
  __half *d_k_sc = nullptr, *d_v_sc = nullptr;
  if (use_q8_kv) {
    CUDA_CHECK(cudaMalloc(&d_k_q8, gpu0_kv_total_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_v_q8, gpu0_kv_total_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_k_sc, (gpu0_kv_total_elems >> 5) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_v_sc, (gpu0_kv_total_elems >> 5) * sizeof(__half)));
  } else {
    CUDA_CHECK(cudaMalloc(&d_k_cache, gpu0_kv_total_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_v_cache, gpu0_kv_total_elems * sizeof(__half)));
  }

  __half *d_hidden = nullptr, *d_norm = nullptr, *d_rot = nullptr;
  int8_t* d_rot_q8 = nullptr;
  float* d_rot_xsc = nullptr;
  const size_t max_rot_cols = static_cast<size_t>(std::max(H, std::max(Q, I)));
  __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_gate = nullptr;
  __half *d_attn_out = nullptr, *d_attn_rot = nullptr, *d_o_out = nullptr;
  __half *d_mlp_mid = nullptr, *d_mlp_rot = nullptr, *d_down_out = nullptr, *d_logits = nullptr;
  __half *d_gate_scout = nullptr, *d_abs_silu = nullptr;
  uint8_t* d_mlp_mask = nullptr;
  float *d_part_out = nullptr, *d_part_lse = nullptr, *d_nll = nullptr;
  int *d_next_toks = nullptr, *d_targets = nullptr;

  CUDA_CHECK(cudaMalloc(&d_hidden,   static_cast<size_t>(max_batch) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_norm,     static_cast<size_t>(max_batch) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot,      static_cast<size_t>(max_batch) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot_q8,   static_cast<size_t>(max_batch) * max_rot_cols * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_rot_xsc,  static_cast<size_t>(max_batch) * (max_rot_cols / 128) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q,        static_cast<size_t>(max_batch) * Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_k,        static_cast<size_t>(max_batch) * KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v,        static_cast<size_t>(max_batch) * KV * sizeof(__half)));
  if (flag_attn_gate) {
    CUDA_CHECK(cudaMalloc(&d_attn_gate, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
  }
  CUDA_CHECK(cudaMalloc(&d_attn_out, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_rot, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_out,    static_cast<size_t>(max_batch) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_mlp_mid,  static_cast<size_t>(max_batch) * I * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_mlp_rot,  static_cast<size_t>(max_batch) * I * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_down_out, static_cast<size_t>(max_batch) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_logits,   static_cast<size_t>(max_batch) * V * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_part_out, th.n_heads * kSplits * th.head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, th.n_heads * kSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_next_toks, max_batch * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_targets,   max_batch * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_nll,       max_batch * sizeof(float)));
  if (need_scout) {
    CUDA_CHECK(cudaMalloc(&d_gate_scout, static_cast<size_t>(max_batch) * I * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_abs_silu,   static_cast<size_t>(max_batch) * I * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mlp_mask,   static_cast<size_t>(max_batch) * I));
  }

  stages[0].device_id = 0;
  stages[0].layer_start = stage_l0[0];
  stages[0].layer_end = stage_l1[0];
  stages[0].kv_layers = gpu0_kv_layers;
  stages[0].compute_stream = compute_stream;
  stages[0].copy_stream = copy_stream;
  stages[0].d_signs = d_signs;
  stages[0].d_attn_norms = static_cast<__half*>(d_secs[0]);
  stages[0].d_ffn_norms = static_cast<__half*>(d_secs[1]);
  stages[0].d_post_attn_norms = (flag_post_norms && th.n_sections > 8) ? static_cast<__half*>(d_secs[8]) : nullptr;
  stages[0].d_post_ffn_norms = (flag_post_norms && th.n_sections > 9) ? static_cast<__half*>(d_secs[9]) : nullptr;
  stages[0].d_rope_freqs = static_cast<float*>(d_secs[3]);
  stages[0].d_k_cache = d_k_cache;
  stages[0].d_v_cache = d_v_cache;
  stages[0].d_k_q8 = d_k_q8;
  stages[0].d_v_q8 = d_v_q8;
  stages[0].d_k_sc = d_k_sc;
  stages[0].d_v_sc = d_v_sc;
  stages[0].kv_slot_offsets = std::move(gpu0_kv_offsets);
  stages[0].kv_slot_caps = std::move(gpu0_kv_caps);
  stages[0].d_hidden = d_hidden;
  stages[0].d_norm = d_norm;
  stages[0].d_rot = d_rot;
  stages[0].d_rot_q8 = d_rot_q8;
  stages[0].d_rot_xsc = d_rot_xsc;
  stages[0].d_q = d_q;
  stages[0].d_k = d_k;
  stages[0].d_v = d_v;
  stages[0].d_attn_gate = d_attn_gate;
  stages[0].d_attn_out = d_attn_out;
  stages[0].d_attn_rot = d_attn_rot;
  stages[0].d_o_out = d_o_out;
  stages[0].d_mlp_mid = d_mlp_mid;
  stages[0].d_mlp_rot = d_mlp_rot;
  stages[0].d_down_out = d_down_out;
  stages[0].d_gate_scout = d_gate_scout;
  stages[0].d_abs_silu = d_abs_silu;
  stages[0].d_mlp_mask = d_mlp_mask;
  stages[0].d_part_out = d_part_out;
  stages[0].d_part_lse = d_part_lse;

  // Initialize peer GPU stage contexts (each owns its layers' KV cache, norms, signs, and scratch!)
  __half* h_handoff = nullptr;
  if (n_devs > 1) {
    CUDA_CHECK(cudaHostAlloc(&h_handoff, static_cast<size_t>(max_batch) * H * sizeof(__half), cudaHostAllocPortable));
    for (int s = 1; s < n_devs; ++s) {
      int dev = pipe_devs[s];
      CUDA_CHECK(cudaSetDevice(dev));
      DenseStageCtx& st = stages[s];
      st.device_id = dev;
      st.layer_start = stage_l0[s];
      st.layer_end = stage_l1[s];
      st.kv_layers = std::max(1, st.layer_end - st.layer_start);
      size_t peer_kv_elems = 0;
      for (int l = st.layer_start; l < st.layer_end; ++l) {
        add_kv_slot(st.kv_slot_offsets, st.kv_slot_caps, peer_kv_elems, l);
      }
      if (peer_kv_elems == 0) peer_kv_elems = static_cast<size_t>(th.n_kv_heads) * th.head_dim;
      CUDA_CHECK(cudaStreamCreate(&st.compute_stream));
      CUDA_CHECK(cudaStreamCreateWithFlags(&st.copy_stream, cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc(&st.d_signs, h_signs_vec.size()));
      CUDA_CHECK(cudaMemcpy(st.d_signs, h_signs_vec.data(), h_signs_vec.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&st.d_attn_norms, h_small_secs[0].size()));
      CUDA_CHECK(cudaMemcpy(st.d_attn_norms, h_small_secs[0].data(), h_small_secs[0].size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&st.d_ffn_norms, h_small_secs[1].size()));
      CUDA_CHECK(cudaMemcpy(st.d_ffn_norms, h_small_secs[1].data(), h_small_secs[1].size(), cudaMemcpyHostToDevice));
      if (flag_post_norms && th.n_sections > 9 && !h_small_secs[8].empty() && !h_small_secs[9].empty()) {
        CUDA_CHECK(cudaMalloc(&st.d_post_attn_norms, h_small_secs[8].size()));
        CUDA_CHECK(cudaMemcpy(st.d_post_attn_norms, h_small_secs[8].data(), h_small_secs[8].size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&st.d_post_ffn_norms, h_small_secs[9].size()));
        CUDA_CHECK(cudaMemcpy(st.d_post_ffn_norms, h_small_secs[9].data(), h_small_secs[9].size(), cudaMemcpyHostToDevice));
      }
      CUDA_CHECK(cudaMalloc(&st.d_rope_freqs, h_small_secs[3].size()));
      CUDA_CHECK(cudaMemcpy(st.d_rope_freqs, h_small_secs[3].data(), h_small_secs[3].size(), cudaMemcpyHostToDevice));
      if (use_q8_kv) {
        CUDA_CHECK(cudaMalloc(&st.d_k_q8, peer_kv_elems * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&st.d_v_q8, peer_kv_elems * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&st.d_k_sc, (peer_kv_elems >> 5) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st.d_v_sc, (peer_kv_elems >> 5) * sizeof(__half)));
      } else {
        CUDA_CHECK(cudaMalloc(&st.d_k_cache, peer_kv_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st.d_v_cache, peer_kv_elems * sizeof(__half)));
      }
      CUDA_CHECK(cudaMalloc(&st.d_hidden,   static_cast<size_t>(max_batch) * H * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_norm,     static_cast<size_t>(max_batch) * H * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_rot,      static_cast<size_t>(max_batch) * H * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_rot_q8,   static_cast<size_t>(max_batch) * max_rot_cols * sizeof(int8_t)));
      CUDA_CHECK(cudaMalloc(&st.d_rot_xsc,  static_cast<size_t>(max_batch) * (max_rot_cols / 128) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&st.d_q,        static_cast<size_t>(max_batch) * Q * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_k,        static_cast<size_t>(max_batch) * KV * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_v,        static_cast<size_t>(max_batch) * KV * sizeof(__half)));
      if (flag_attn_gate) {
        CUDA_CHECK(cudaMalloc(&st.d_attn_gate, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
      }
      CUDA_CHECK(cudaMalloc(&st.d_attn_out, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_attn_rot, static_cast<size_t>(max_batch) * Q * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_o_out,    static_cast<size_t>(max_batch) * H * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_mlp_mid,  static_cast<size_t>(max_batch) * I * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_mlp_rot,  static_cast<size_t>(max_batch) * I * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_down_out, static_cast<size_t>(max_batch) * H * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&st.d_part_out, th.n_heads * kSplits * th.head_dim * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&st.d_part_lse, th.n_heads * kSplits * sizeof(float)));
      if (need_scout) {
        CUDA_CHECK(cudaMalloc(&st.d_gate_scout, static_cast<size_t>(max_batch) * I * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st.d_abs_silu,   static_cast<size_t>(max_batch) * I * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st.d_mlp_mask,   static_cast<size_t>(max_batch) * I));
      }
    }
    CUDA_CHECK(cudaSetDevice(0));
    h_small_secs.clear();
  }
  h_signs_vec.clear();

  // Build per-layer 8-bit p2 bitmask for resident layers (supports zero-repack 8GB/12GB/16GB RCO mixed-precision!)
  const int n_mats = flag_attn_gate ? 8 : 7;
  const char* mat_names[8] = {"q", "k", "v", "o", "gate", "up", "down", "attn_gate"};
  const size_t mat_s1_bytes_arr[8] = {
      mat_s1_sz(Q, H), mat_s1_sz(KV, H), mat_s1_sz(KV, H), mat_s1_sz(H, Q),
      mat_s1_sz(I, H), mat_s1_sz(I, H), mat_s1_sz(H, I), flag_attn_gate ? mat_s1_sz(Q, H) : 0,
  };
  size_t mat_s1_pkt_off[8] = {0};
  {
    size_t acc_o = 0;
    for (int m = 0; m < n_mats; ++m) {
      mat_s1_pkt_off[m] = acc_o;
      acc_o += mat_s1_bytes_arr[m];
    }
  }

  std::vector<uint8_t> layer_p2_mask(L, (prefix >= 2) ? static_cast<uint8_t>((1u << n_mats) - 1u) : 0u);
  const bool use_mixed_s1 = (prefix >= 2 && s1_budget_mb >= 0);
  if (use_mixed_s1) {
    std::fill(layer_p2_mask.begin(), layer_p2_mask.end(), 0u);
    std::string sens_path = sensitivity_file.empty() ? (pack_dir + "/sensitivity.json") : sensitivity_file;
    auto sens_map = LoadSensitivityMap(sens_path);
    // Empirical RCO / G71 physics priors (attn_v/k ultra-high impact/byte, attn_o + end layers + global NoPE next!)
    const double base_prior[8] = {90.0, 600.0, 1000.0, 180.0, 45.0, 50.0, 65.0, 80.0};
    struct MatCand {
      int layer;
      int mat;
      size_t bytes;
      double density;
    };
    std::vector<MatCand> cands;
    cands.reserve(static_cast<size_t>(resident_layers) * n_mats);
    for (int l = 0; l < resident_layers; ++l) {
      const bool is_end = (l < 2 || l >= L - 2);
      const bool is_near_end = (l < 4 || l >= L - 4);
      const bool is_global = !layer_is_local(l);
      const double layer_mult = is_end ? 2.4 : (is_near_end ? 1.5 : (is_global ? 1.25 : 1.0));
      for (int m = 0; m < n_mats; ++m) {
        size_t mb = mat_s1_bytes_arr[m];
        if (mb == 0) continue;
        std::string key = "L" + std::to_string(l) + "." + mat_names[m];
        auto it = sens_map.find(key);
        double score = (it != sens_map.end()) ? it->second : (base_prior[m] * layer_mult);
        double dens = score / (static_cast<double>(mb) / (1024.0 * 1024.0));
        cands.push_back({l, m, mb, dens});
      }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const MatCand& a, const MatCand& b) {
      return a.density > b.density;
    });
    const uint64_t budget_bytes = static_cast<uint64_t>(std::max<int64_t>(0, s1_budget_mb)) * 1024ULL * 1024ULL;
    uint64_t used_bytes = 0;
    for (const auto& c : cands) {
      if (used_bytes + c.bytes <= budget_bytes) {
        layer_p2_mask[c.layer] |= static_cast<uint8_t>(1u << c.mat);
        used_bytes += c.bytes;
      }
    }
  }

  const bool use_pipelined = (io_mode == "pipelined");
  auto load_layer_s1_selective = [&](int l, uint8_t mask, uint8_t* d_dst, cudaStream_t cstream) -> bool {
    if (mask == 0u || d_dst == nullptr) return true;
    const uint8_t full_mask = static_cast<uint8_t>((1u << n_mats) - 1u);
    if (mask == full_mask) {
      return load_layer_stage(fd_s1, l, 1, th.layer_s1_pkt, s1_pay, h_stage_s1, d_dst, cstream, false, use_pipelined);
    }
    auto* raw = static_cast<uint8_t*>(h_stage_s1);
    const size_t pkt = th.layer_s1_pkt;
    const uint64_t base_off = static_cast<uint64_t>(l) * static_cast<uint64_t>(pkt);
    PreadParallelAligned(fd_s1, h_stage_s1, pkt, base_off, 4);
    odirect_reads.fetch_add(1, std::memory_order_relaxed);
    odirect_bytes.fetch_add(pkt, std::memory_order_relaxed);
    LayerPktHeader lh;
    std::memcpy(&lh, raw, sizeof(lh));
    if (std::memcmp(lh.magic, "HQL1", 4) != 0 || lh.layer != static_cast<uint32_t>(l) ||
        lh.payload_bytes != s1_pay) return false;
    if (ComputeCrc32c(raw + 64, s1_pay) != lh.crc32c) return false;
    crc_verified.fetch_add(1, std::memory_order_relaxed);
    size_t dst_off = 0;
    for (int m = 0; m < n_mats; ++m) {
      if ((mask & (1u << m)) == 0) continue;
      size_t mbytes = mat_s1_bytes_arr[m];
      CUDA_CHECK(cudaMemcpyAsync(d_dst + dst_off, raw + 64 + mat_s1_pkt_off[m], mbytes,
                                 cudaMemcpyHostToDevice, cstream));
      dst_off += mbytes;
    }
    return true;
  };

  std::vector<uint8_t*> d_res_s0(resident_layers, nullptr);
  std::vector<uint8_t*> d_res_s1(resident_layers, nullptr);
  std::vector<LayerDeviceViews> res_views(resident_layers);
  size_t total_s1_vram_bytes = 0;
  int total_p2_matrices = 0;
  int total_res_matrices = resident_layers * n_mats;
  for (int l = 0; l < resident_layers; ++l) {
    DenseStageCtx& st = stages[layer_to_stage[l]];
    if (n_devs > 1) CUDA_CHECK(cudaSetDevice(st.device_id));
    CUDA_CHECK(cudaMalloc(&d_res_s0[l], s0_pay));
    if (!load_layer_stage(fd_s0, l, 0, th.layer_s0_pkt, s0_pay, h_stage_s0, d_res_s0[l], st.copy_stream, false, use_pipelined)) {
      std::fprintf(stderr, "FATAL: base CRC32C error at resident layer %d\n", l);
      return 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(st.copy_stream));
    uint8_t lmask = (prefix >= 2) ? layer_p2_mask[l] : 0u;
    size_t compact_s1 = 0;
    for (int m = 0; m < n_mats; ++m) {
      if (lmask & (1u << m)) {
        compact_s1 += mat_s1_bytes_arr[m];
        total_p2_matrices++;
      }
    }
    if (compact_s1 > 0) {
      CUDA_CHECK(cudaMalloc(&d_res_s1[l], compact_s1));
      if (!load_layer_s1_selective(l, lmask, d_res_s1[l], st.copy_stream)) {
        std::fprintf(stderr, "FATAL: s1 CRC32C error at resident layer %d\n", l);
        return 1;
      }
      CUDA_CHECK(cudaStreamSynchronize(st.copy_stream));
      total_s1_vram_bytes += compact_s1;
    }
    res_views[l] = BuildLayerViews(th, st.d_signs, d_res_s0[l], d_res_s1[l],
                                   (compact_s1 > 0 ? 2 : 1), flag_attn_gate, lmask);
  }
  if (n_devs > 1) CUDA_CHECK(cudaSetDevice(0));
  const double effective_bpw =
      (resident_layers > 0 && s1_pay > 0)
          ? (2.0 + 2.0 * (static_cast<double>(total_s1_vram_bytes) / (static_cast<double>(resident_layers) * static_cast<double>(s1_pay))))
          : (prefix >= 2 ? 4.0 : 2.0);

  bool has_streaming = (resident_layers < L);
  uint8_t* d_slot_s0[2] = {nullptr, nullptr};
  uint8_t* d_slot_s1[2] = {nullptr, nullptr};
  if (has_streaming) {
    for (int sl = 0; sl < 2; ++sl) {
      CUDA_CHECK(cudaMalloc(&d_slot_s0[sl], s0_pay));
      if (prefix >= 2) CUDA_CHECK(cudaMalloc(&d_slot_s1[sl], s1_pay));
    }
  }

  const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(__half);
  const size_t emb_row_stride = (th.version >= 2 && ext.emb_row_align >= emb_row_bytes)
                                    ? static_cast<size_t>(ext.emb_row_align)
                                    : emb_row_bytes;
  void* h_emb_buf = harpq::platform::AlignedAlloc(kAlign, emb_row_stride * max_batch);
  if (!h_emb_buf) return 1;
  CUDA_CHECK(cudaHostRegister(h_emb_buf, emb_row_stride * max_batch, cudaHostRegisterDefault));

  std::vector<int> h_next_toks(max_batch, 0);
  std::vector<__half> h_abs_silu;
  std::vector<uint8_t> h_mlp_mask;
  std::ofstream dump_f;
  if (!dump_gate_act_file.empty()) {
    dump_f.open(dump_gate_act_file, std::ios::binary);
  }

  SymmetricGemvDeviceView lm_view{};
  lm_view.original_rows = V;     lm_view.original_columns = H;
  lm_view.padded_rows = V_pad;   lm_view.padded_columns = H;
  lm_view.group_size = 128;      lm_view.rotated = true; lm_view.rht_signs = d_signs;
  lm_view.stage_count = lm_prefix;
  lm_view.stages[0] = {static_cast<const uint8_t*>(d_secs[5]), static_cast<size_t>(V_pad) * (H / 4),
                       static_cast<const uint16_t*>(d_secs[4]), static_cast<size_t>(V_pad) * (H / 128)};
  if (lm_prefix >= 2 && d_secs[6] != nullptr) {
    lm_view.stages[1] = {static_cast<const uint8_t*>(d_secs[6]), static_cast<size_t>(V_pad) * (H / 4), nullptr, 0};
  }

  const bool use_dflash2 = !dflash2_dir.empty();
  harpq::dflash2_dense::DFlash2DenseModel df;
  std::vector<int> df_tap_idx(L, -1);
  if (use_dflash2) {
    df.Load(dflash2_dir, H, V, max_batch, fd_emb, emb_row_bytes, emb_row_stride, h_emb_buf,
            flag_normed_embed && df_norm_embed, th.rms_eps, compute_stream);
    for (int ti = 0; ti < df.n_taps; ++ti) {
      int l_id = df.target_layer_ids[ti];
      if (l_id < 0 || l_id >= L) {
        std::fprintf(stderr, "Invalid DFlash2 target_layer_id %d for L=%d\n", l_id, L);
        return 1;
      }
      df_tap_idx[l_id] = ti;
    }
    if (spec_mode == "none") spec_mode = "dflash2";
  }

  auto t_boot1 = std::chrono::steady_clock::now();
  double boot_ms = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();
  uint64_t boot_crc_total = boot_crc_ok + crc_verified.load();

  bool tamper_ok = false;
  if (test_tamper && has_streaming && prefix >= 2) {
    bool ok0 = load_layer_stage(fd_s0, resident_layers, 0, th.layer_s0_pkt, s0_pay, h_stage_s0, d_slot_s0[0], copy_stream, false, use_pipelined);
    bool ok1 = load_layer_stage(fd_s1, resident_layers, 1, th.layer_s1_pkt, s1_pay, h_stage_s1, d_slot_s1[0], copy_stream, true, use_pipelined);
    CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    tamper_ok = (ok0 && !ok1);
    if (!ok1) integrity_fallbacks.fetch_add(1);
    std::printf("  [Tamper Resilience Test] 1-bit flip on streamed layer %d refine-1: detected=%s, fallback_prefix=1, zero_crash=true\n",
                resident_layers, tamper_ok ? "true" : "false");
  }

  auto u16 = [](__half* p) { return reinterpret_cast<uint16_t*>(p); };
  auto cu16 = [](const __half* p) { return reinterpret_cast<const uint16_t*>(p); };
  float attn_scale = 1.0f / std::sqrt(static_cast<float>(th.head_dim));

  const __half* attn_norms = static_cast<const __half*>(d_secs[0]);
  const __half* ffn_norms  = static_cast<const __half*>(d_secs[1]);
  const __half* out_norm   = static_cast<const __half*>(d_secs[2]);
  const float*  rope_freqs = static_cast<const float*>(d_secs[3]);

  auto query_total_vram_gb = [&]() -> double {
    double sum = 0.0;
    for (int s = 0; s < n_devs; ++s) {
      if (n_devs > 1) CUDA_CHECK(cudaSetDevice(stages[s].device_id));
      size_t fv = 0, tv = 0;
      CUDA_CHECK(cudaMemGetInfo(&fv, &tv));
      sum += static_cast<double>(tv - fv) / (1024.0 * 1024.0 * 1024.0);
    }
    if (n_devs > 1) CUDA_CHECK(cudaSetDevice(0));
    return sum;
  };

  auto handoff_hidden = [&](const DenseStageCtx& src, const DenseStageCtx& dst, int B) {
    size_t bytes = static_cast<size_t>(B) * H * sizeof(__half);
    CUDA_CHECK(cudaSetDevice(src.device_id));
    CUDA_CHECK(cudaMemcpyAsync(h_handoff, src.d_hidden, bytes, cudaMemcpyDeviceToHost, src.compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(src.compute_stream));
    CUDA_CHECK(cudaSetDevice(dst.device_id));
    CUDA_CHECK(cudaMemcpyAsync(dst.d_hidden, h_handoff, bytes, cudaMemcpyHostToDevice, dst.compute_stream));
  };

  auto run_one_layer_batch = [&](DenseStageCtx& st, int l, int kv_slot, int pos0, int B, int p_streams,
                                 const LayerDeviceViews& lv, bool do_dump) {
    const bool use_q8_mma = (q8_mma_min_b > 0 && B >= q8_mma_min_b);
    RmsNormBatchF16Kernel<<<B, 256, 0, st.compute_stream>>>(
        st.d_hidden, st.d_attn_norms + static_cast<size_t>(l) * H, st.d_norm, H, th.rms_eps);
    if (use_q8_mma) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(st.d_norm), st.d_signs, st.d_rot_q8, st.d_rot_xsc, B, H, H, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvQ8(
          st.d_rot_q8, st.d_rot_xsc, u16(st.d_q), u16(st.d_k), u16(st.d_v), B,
          lv.q, lv.p_q, lv.k, lv.p_k, lv.v, lv.p_v, st.compute_stream));
      if (flag_attn_gate) {
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
            st.d_rot_q8, st.d_rot_xsc, nullptr, u16(st.d_attn_gate), B, lv.attn_gate, lv.p_attn_gate, st.compute_stream));
      }
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(st.d_norm), st.d_signs, u16(st.d_rot), B, H, H, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
          cu16(st.d_rot), u16(st.d_q), u16(st.d_k), u16(st.d_v), B,
          lv.q, lv.p_q, lv.k, lv.p_k, lv.v, lv.p_v, st.compute_stream));
      if (flag_attn_gate) {
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            cu16(st.d_rot), nullptr, u16(st.d_attn_gate), B, lv.attn_gate, lv.p_attn_gate, st.compute_stream));
      }
    }
    if (flag_qk_norm) {
      QkNormNoScaleBatchF16Kernel<<<dim3(th.n_heads + th.n_kv_heads, B), 32, 0, st.compute_stream>>>(
          st.d_q, st.d_k, th.n_heads, th.n_kv_heads, th.head_dim, th.rms_eps, qk_scale_factor);
    }

    const bool is_local = layer_is_local(l);
    const int kv_cap = st.kv_slot_caps[kv_slot];
    const int layer_sw = is_local ? static_cast<int>(ext.sliding_window) : 0;
    const int apply_rope = (flag_sliding_nope && !is_local) ? 0 : 1;
    const size_t kv_off = st.kv_slot_offsets[kv_slot];
    if (use_q8_kv) {
      int8_t* kq_l = st.d_k_q8 + kv_off;
      int8_t* vq_l = st.d_v_q8 + kv_off;
      __half* ks_l = st.d_k_sc + (kv_off >> 5);
      __half* vs_l = st.d_v_sc + (kv_off >> 5);
      InterleavedRopeWriteKvQ8BatchF16Kernel<<<dim3(th.n_heads + th.n_kv_heads, B), th.head_dim, 0, st.compute_stream>>>(
          st.d_q, st.d_k, st.d_v, st.d_rope_freqs, kq_l, vq_l, ks_l, vs_l, th.n_heads, th.n_kv_heads, th.head_dim,
          kv_cap, pos0, p_streams, th.rope_theta, apply_rope);
      if (B == 1) {
        const int cur_seq = pos0 + 1;
        const int t_begin = (layer_sw > 0 && cur_seq > layer_sw) ? (cur_seq - layer_sw) : 0;
        if (th.head_dim == 64) {
          FlashGqaSplitKDecodeQ8Kernel<64><<<dim3(th.n_kv_heads, kSplits), gqa_ratio * 32, 0, st.compute_stream>>>(
              st.d_q, kq_l, vq_l, ks_l, vs_l, st.d_part_out, st.d_part_lse, gqa_ratio, kv_cap, t_begin, cur_seq, attn_scale);
          FlashGqaSplitKReduceF16Kernel<64><<<th.n_heads, 64, 0, st.compute_stream>>>(
              st.d_part_out, st.d_part_lse, st.d_attn_out);
        } else {
          FlashGqaSplitKDecodeQ8Kernel<128><<<dim3(th.n_kv_heads, kSplits), gqa_ratio * 32, 0, st.compute_stream>>>(
              st.d_q, kq_l, vq_l, ks_l, vs_l, st.d_part_out, st.d_part_lse, gqa_ratio, kv_cap, t_begin, cur_seq, attn_scale);
          FlashGqaSplitKReduceF16Kernel<128><<<th.n_heads, 128, 0, st.compute_stream>>>(
              st.d_part_out, st.d_part_lse, st.d_attn_out);
        }
      } else {
        if (th.head_dim == 64) {
          CausalFlashGqaBatchQ8Kernel<64><<<dim3(th.n_heads, B), 32, 0, st.compute_stream>>>(
              st.d_q, kq_l, vq_l, ks_l, vs_l, st.d_attn_out, th.n_heads, th.n_kv_heads, gqa_ratio, kv_cap, pos0, p_streams, layer_sw, attn_scale);
        } else {
          CausalFlashGqaBatchQ8Kernel<128><<<dim3(th.n_heads, B), 32, 0, st.compute_stream>>>(
              st.d_q, kq_l, vq_l, ks_l, vs_l, st.d_attn_out, th.n_heads, th.n_kv_heads, gqa_ratio, kv_cap, pos0, p_streams, layer_sw, attn_scale);
        }
      }
    } else {
      __half* kc_l = st.d_k_cache + kv_off;
      __half* vc_l = st.d_v_cache + kv_off;
      InterleavedRopeWriteKvBatchF16Kernel<<<dim3(th.n_heads + th.n_kv_heads, B), th.head_dim / 2, 0, st.compute_stream>>>(
          st.d_q, st.d_k, st.d_v, st.d_rope_freqs, kc_l, vc_l, th.n_heads, th.n_kv_heads, th.head_dim,
          kv_cap, pos0, p_streams, th.rope_theta, apply_rope);

      if (B == 1) {
        const int cur_seq = pos0 + 1;
        const int t_begin = (layer_sw > 0 && cur_seq > layer_sw) ? (cur_seq - layer_sw) : 0;
        if (th.head_dim == 64) {
          FlashGqaSplitKDecodeF16Kernel<64><<<dim3(th.n_kv_heads, kSplits), gqa_ratio * 32, 0, st.compute_stream>>>(
              st.d_q, kc_l, vc_l, st.d_part_out, st.d_part_lse, gqa_ratio, kv_cap, t_begin, cur_seq, attn_scale);
          FlashGqaSplitKReduceF16Kernel<64><<<th.n_heads, 64, 0, st.compute_stream>>>(
              st.d_part_out, st.d_part_lse, st.d_attn_out);
        } else {
          FlashGqaSplitKDecodeF16Kernel<128><<<dim3(th.n_kv_heads, kSplits), gqa_ratio * 32, 0, st.compute_stream>>>(
              st.d_q, kc_l, vc_l, st.d_part_out, st.d_part_lse, gqa_ratio, kv_cap, t_begin, cur_seq, attn_scale);
          FlashGqaSplitKReduceF16Kernel<128><<<th.n_heads, 128, 0, st.compute_stream>>>(
              st.d_part_out, st.d_part_lse, st.d_attn_out);
        }
      } else {
        if (th.head_dim == 64) {
          CausalFlashGqaBatchF16Kernel<64><<<dim3(th.n_heads, B), 32, 0, st.compute_stream>>>(
              st.d_q, kc_l, vc_l, st.d_attn_out, th.n_heads, th.n_kv_heads, gqa_ratio, kv_cap, pos0, p_streams, layer_sw, attn_scale);
        } else {
          CausalFlashGqaBatchF16Kernel<128><<<dim3(th.n_heads, B), 32, 0, st.compute_stream>>>(
              st.d_q, kc_l, vc_l, st.d_attn_out, th.n_heads, th.n_kv_heads, gqa_ratio, kv_cap, pos0, p_streams, layer_sw, attn_scale);
        }
      }
    }

    if (flag_attn_gate) {
      int total_q = B * Q;
      SigmoidMulBatchF16Kernel<<<(total_q + 255) / 256, 256, 0, st.compute_stream>>>(
          st.d_attn_out, st.d_attn_gate, total_q);
    }

    if (use_q8_mma) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(st.d_attn_out), st.d_signs, st.d_rot_q8, st.d_rot_xsc, B, Q, Q, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
          st.d_rot_q8, st.d_rot_xsc, nullptr, u16(st.d_o_out), B, lv.o, lv.p_o, st.compute_stream));
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(st.d_attn_out), st.d_signs, u16(st.d_attn_rot), B, Q, Q, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(st.d_attn_rot), nullptr, u16(st.d_o_out), B, lv.o, lv.p_o, st.compute_stream));
    }

    if (flag_post_norms && st.d_post_attn_norms != nullptr) {
      PostNormResidualAddBatchF16Kernel<<<B, 256, 0, st.compute_stream>>>(
          st.d_hidden, st.d_o_out, st.d_post_attn_norms + static_cast<size_t>(l) * H, H, post_norm_eps);
      RmsNormBatchF16Kernel<<<B, 256, 0, st.compute_stream>>>(
          st.d_hidden, st.d_ffn_norms + static_cast<size_t>(l) * H, st.d_norm, H, th.rms_eps);
    } else {
      ResidualAddRmsNormBatchF16Kernel<<<B, 256, 0, st.compute_stream>>>(
          st.d_hidden, st.d_o_out, st.d_ffn_norms + static_cast<size_t>(l) * H, st.d_norm, H, th.rms_eps);
    }
    bool is_protected = (l < mlp_protect_ends || l >= L - mlp_protect_ends);
    int p_gate_eff = (mixed_mlp_p1 && !is_protected && lv.p_gate >= 2) ? 1 : lv.p_gate;
    int p_up_eff   = (mixed_mlp_p1 && !is_protected && lv.p_up >= 2) ? 1 : lv.p_up;
    if (use_q8_mma && !need_scout) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(st.d_norm), st.d_signs, st.d_rot_q8, st.d_rot_xsc, B, H, H, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluQ8(
          st.d_rot_q8, st.d_rot_xsc, u16(st.d_mlp_mid), B, lv.gate, p_gate_eff, lv.up, p_up_eff, st.compute_stream));
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(st.d_norm), st.d_signs, u16(st.d_rot), B, H, H, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
          cu16(st.d_rot), u16(st.d_mlp_mid), B, lv.gate, p_gate_eff, lv.up, p_up_eff, st.compute_stream));
    }

    if (need_scout && (!is_protected || do_dump)) {
      int scout_p = (mlp_scout_mode == "neuron_p2" || mlp_scout_prefix == 2) ? lv.p_gate : 1;
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(st.d_rot), nullptr, u16(st.d_gate_scout), B, lv.gate, scout_p, st.compute_stream));
      int total_i = B * I;
      AbsSiluF16Kernel<<<(total_i + 255) / 256, 256, 0, st.compute_stream>>>(st.d_gate_scout, st.d_abs_silu, total_i);
      h_abs_silu.resize(total_i);
      CUDA_CHECK(cudaMemcpyAsync(h_abs_silu.data(), st.d_abs_silu, total_i * sizeof(__half),
                                 cudaMemcpyDeviceToHost, st.compute_stream));
      CUDA_CHECK(cudaStreamSynchronize(st.compute_stream));

      if (do_dump && dump_f.is_open()) {
        dump_f.write(reinterpret_cast<const char*>(h_abs_silu.data()), total_i * sizeof(__half));
      }

      if (mlp_scout_mode != "none" && !is_protected && mlp_keep_frac < 0.9999f) {
        h_mlp_mask.assign(total_i, 0);
        const int blk = (mlp_scout_mode == "neuron" || mlp_scout_mode == "neuron_s0" || mlp_scout_mode == "neuron_p2")
                            ? 1
                            : mlp_block_size;
        const int n_stripes = I / blk;
        const int keep_stripes = std::max(1, std::min(n_stripes, static_cast<int>(std::round(n_stripes * mlp_keep_frac))));
        const int32_t* perm_l = h_perm.empty() ? nullptr : (h_perm.data() + static_cast<size_t>(l) * I);

        std::vector<std::pair<float, int>> scores(n_stripes);
        for (int b = 0; b < B; ++b) {
          const __half* act_b = h_abs_silu.data() + static_cast<size_t>(b) * I;
          uint8_t* m_b = h_mlp_mask.data() + static_cast<size_t>(b) * I;
          for (int s = 0; s < n_stripes; ++s) {
            float e2 = 0.0f;
            for (int j = 0; j < blk; ++j) {
              int idx = perm_l ? perm_l[s * blk + j] : (s * blk + j);
              float v = __half2float(act_b[idx]);
              e2 += v * v;
            }
            scores[s] = {e2, s};
          }
          std::nth_element(scores.begin(), scores.begin() + keep_stripes, scores.end(),
                           [](const auto& x, const auto& y) { return x.first > y.first; });
          for (int k = 0; k < keep_stripes; ++k) {
            int s = scores[k].second;
            for (int j = 0; j < blk; ++j) {
              int idx = perm_l ? perm_l[s * blk + j] : (s * blk + j);
              m_b[idx] = 1;
            }
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(st.d_mlp_mask, h_mlp_mask.data(), total_i, cudaMemcpyHostToDevice, st.compute_stream));
        ApplyMaskF16Kernel<<<(total_i + 255) / 256, 256, 0, st.compute_stream>>>(st.d_mlp_mid, st.d_mlp_mask, total_i);
      }
    }

    if (use_q8_mma) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(st.d_mlp_mid), st.d_signs, st.d_rot_q8, st.d_rot_xsc, B, I, I, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
          st.d_rot_q8, st.d_rot_xsc, nullptr, u16(st.d_down_out), B, lv.down, lv.p_down, st.compute_stream));
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(st.d_mlp_mid), st.d_signs, u16(st.d_mlp_rot), B, I, I, true, st.compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(st.d_mlp_rot), nullptr, u16(st.d_down_out), B, lv.down, lv.p_down, st.compute_stream));
    }
    if (flag_post_norms && st.d_post_ffn_norms != nullptr) {
      PostNormResidualAddBatchF16Kernel<<<B, 256, 0, st.compute_stream>>>(
          st.d_hidden, st.d_down_out, st.d_post_ffn_norms + static_cast<size_t>(l) * H, H, post_norm_eps);
    } else {
      ResidualAddBatchF16Kernel<<<(B * H + 255) / 256, 256, 0, st.compute_stream>>>(st.d_hidden, st.d_down_out, B * H);
    }
  };

  // Forward B tokens in ONE SINGLE double-buffered O_DIRECT streaming pass!
  auto step_batch = [&](const std::vector<int>& tok_ids, int pos0, int p_streams, bool need_logits_all,
                        bool need_last_logit_only, bool do_dump) -> std::vector<int> {
    const int B = static_cast<int>(tok_ids.size());
    for (int b = 0; b < B; ++b) {
      PreadAllAligned(fd_emb, static_cast<uint8_t*>(h_emb_buf) + static_cast<size_t>(b) * emb_row_stride,
                      emb_row_stride, static_cast<uint64_t>(tok_ids[b]) * static_cast<uint64_t>(emb_row_stride));
    }
    emb_odirect_reads.fetch_add(static_cast<uint64_t>(B), std::memory_order_relaxed);
    emb_odirect_bytes.fetch_add(static_cast<uint64_t>(B) * static_cast<uint64_t>(emb_row_stride),
                                std::memory_order_relaxed);
    if (emb_row_stride == emb_row_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(d_hidden, h_emb_buf, emb_row_bytes * B, cudaMemcpyHostToDevice, compute_stream));
    } else {
      CUDA_CHECK(cudaMemcpy2DAsync(d_hidden, emb_row_bytes, h_emb_buf, emb_row_stride, emb_row_bytes, B,
                                   cudaMemcpyHostToDevice, compute_stream));
    }
    if (flag_normed_embed) {
      WeightlessRmsNormInPlaceBatchF16Kernel<<<B, 256, 0, compute_stream>>>(d_hidden, H, th.rms_eps);
    }

    std::thread prefetch_thr;
    int prefetched_prefix[2] = {prefix, prefix};

    auto start_prefetch = [&](int target_l, int slot) {
      prefetch_thr = std::thread([&, target_l, slot]() {
        if (use_pipelined && prefix >= 2) {
          // CONCURRENT s0 + s1 O_DIRECT + parallel GF(2) CRC32C + immediate async H2D!
          bool ok0 = false, ok1 = false;
          std::thread t0([&]() {
            ok0 = load_layer_stage(fd_s0, target_l, 0, th.layer_s0_pkt, s0_pay,
                                   h_stage_s0, d_slot_s0[slot], copy_stream, false, true);
          });
          std::thread t1([&]() {
            ok1 = load_layer_stage(fd_s1, target_l, 1, th.layer_s1_pkt, s1_pay,
                                   h_stage_s1, d_slot_s1[slot], copy_stream, false, true);
          });
          t0.join();
          t1.join();
          if (!ok0) { std::fprintf(stderr, "FATAL: base CRC error layer %d\n", target_l); std::exit(1); }
          CUDA_CHECK(cudaStreamSynchronize(copy_stream));
          if (ok1) prefetched_prefix[slot] = 2;
          else { prefetched_prefix[slot] = 1; integrity_fallbacks.fetch_add(1, std::memory_order_relaxed); }
        } else {
          bool ok0 = load_layer_stage(fd_s0, target_l, 0, th.layer_s0_pkt, s0_pay,
                                      h_stage_s0, d_slot_s0[slot], copy_stream, false, use_pipelined);
          if (!ok0) { std::fprintf(stderr, "FATAL: base CRC error layer %d\n", target_l); std::exit(1); }
          CUDA_CHECK(cudaStreamSynchronize(copy_stream));
          int act_p = 1;
          if (prefix >= 2) {
            bool ok1 = load_layer_stage(fd_s1, target_l, 1, th.layer_s1_pkt, s1_pay,
                                        h_stage_s1, d_slot_s1[slot], copy_stream, false, use_pipelined);
            CUDA_CHECK(cudaStreamSynchronize(copy_stream));
            if (ok1) act_p = 2;
            else integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
          }
          prefetched_prefix[slot] = act_p;
        }
      });
    };

    if (has_streaming) start_prefetch(resident_layers, 0);

    auto capture_df_tap = [&](const DenseStageCtx& st, int l) {
      if (!use_dflash2 || df_tap_idx[l] < 0) return;
      if (st.device_id == 0) {
        harpq::dflash2_dense::DfCopyAuxTapKernel<<<B, 256, 0, compute_stream>>>(
            st.d_hidden, df.d_aux, df.n_taps, df_tap_idx[l], H);
      } else {
        size_t bytes = static_cast<size_t>(B) * H * sizeof(__half);
        CUDA_CHECK(cudaSetDevice(st.device_id));
        CUDA_CHECK(cudaMemcpyAsync(h_handoff, st.d_hidden, bytes, cudaMemcpyDeviceToHost, st.compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(st.compute_stream));
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpyAsync(stages[0].d_norm, h_handoff, bytes, cudaMemcpyHostToDevice, compute_stream));
        harpq::dflash2_dense::DfCopyAuxTapKernel<<<B, 256, 0, compute_stream>>>(
            stages[0].d_norm, df.d_aux, df.n_taps, df_tap_idx[l], H);
        CUDA_CHECK(cudaSetDevice(st.device_id));
      }
    };

    if (n_devs == 1) {
      for (int l = 0; l < resident_layers; ++l) {
        run_one_layer_batch(stages[0], l, l, pos0, B, p_streams, res_views[l], do_dump);
        capture_df_tap(stages[0], l);
      }
    } else {
      int last_active_stage = 0;
      for (int s = 0; s < n_devs; ++s) {
        if (stages[s].layer_end <= stages[s].layer_start) continue;
        if (s > 0) handoff_hidden(stages[last_active_stage], stages[s], B);
        CUDA_CHECK(cudaSetDevice(stages[s].device_id));
        for (int l = stages[s].layer_start; l < stages[s].layer_end; ++l) {
          run_one_layer_batch(stages[s], l, l - stages[s].layer_start, pos0, B, p_streams, res_views[l], do_dump);
          capture_df_tap(stages[s], l);
        }
        last_active_stage = s;
      }
      if (last_active_stage != 0) {
        handoff_hidden(stages[last_active_stage], stages[0], B);
      }
      CUDA_CHECK(cudaSetDevice(0));
    }

    if (has_streaming) {
      const int gpu0_res_cnt = stages[0].layer_end - stages[0].layer_start;
      for (int l = resident_layers; l < L; ++l) {
        int cur_slot = (l - resident_layers) & 1;
        if (prefetch_thr.joinable()) prefetch_thr.join();
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (l + 1 < L) start_prefetch(l + 1, cur_slot ^ 1);
        LayerDeviceViews lv = BuildLayerViews(th, d_signs, d_slot_s0[cur_slot], d_slot_s1[cur_slot],
                                              prefetched_prefix[cur_slot], flag_attn_gate);
        run_one_layer_batch(stages[0], l, gpu0_res_cnt + (l - resident_layers), pos0, B, p_streams, lv, do_dump);
        capture_df_tap(stages[0], l);
      }
      if (prefetch_thr.joinable()) prefetch_thr.join();
    }

    std::vector<int> out;
    if (need_logits_all) {
      RmsNormBatchF16Kernel<<<B, 256, 0, compute_stream>>>(d_hidden, out_norm, d_norm, H, th.rms_eps);
      if (q8_mma_min_b > 0 && B >= q8_mma_min_b) {
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_norm), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, compute_stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
            d_rot_q8, d_rot_xsc, nullptr, u16(d_logits), B, lm_view, lm_prefix, compute_stream));
      } else {
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), B, H, H, true, compute_stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            cu16(d_rot), nullptr, u16(d_logits), B, lm_view, lm_prefix, compute_stream));
      }
      if (flag_logit_softcap && ext.logit_softcap > 0.0f) {
        int n_el = B * V;
        LogitSoftcapBatchF16Kernel<<<(n_el + 255) / 256, 256, 0, compute_stream>>>(
            d_logits, n_el, ext.output_multiplier / ext.logit_softcap, ext.logit_softcap);
      }
      ArgmaxBatchF16Kernel<<<B, 256, 0, compute_stream>>>(d_logits, V, d_next_toks);
      CUDA_CHECK(cudaMemcpyAsync(h_next_toks.data(), d_next_toks, B * sizeof(int),
                                 cudaMemcpyDeviceToHost, compute_stream));
      CUDA_CHECK(cudaStreamSynchronize(compute_stream));
      out.assign(h_next_toks.begin(), h_next_toks.begin() + B);
    } else if (need_last_logit_only) {
      const __half* last_h = d_hidden + static_cast<size_t>(B - 1) * H;
      RmsNormBatchF16Kernel<<<1, 256, 0, compute_stream>>>(last_h, out_norm, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(d_rot), nullptr, u16(d_logits), 1, lm_view, lm_prefix, compute_stream));
      if (flag_logit_softcap && ext.logit_softcap > 0.0f) {
        LogitSoftcapBatchF16Kernel<<<(V + 255) / 256, 256, 0, compute_stream>>>(
            d_logits, V, ext.output_multiplier / ext.logit_softcap, ext.logit_softcap);
      }
      ArgmaxBatchF16Kernel<<<1, 256, 0, compute_stream>>>(d_logits, V, d_next_toks);
      CUDA_CHECK(cudaMemcpyAsync(h_next_toks.data(), d_next_toks, sizeof(int),
                                 cudaMemcpyDeviceToHost, compute_stream));
      CUDA_CHECK(cudaStreamSynchronize(compute_stream));
      out.push_back(h_next_toks[0]);
    } else {
      CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }
    return out;
  };

  // DFlash2 helper 1: Project committed target aux taps into DFlash2 sliding-window KV ring!
  auto dflash2_commit_ctx = [&](int pos0, int count, int aux_off) {
    if (!use_dflash2 || count <= 0) return;
    using namespace harpq::dflash2_dense;
    const __half* aux_src = df.d_aux + static_cast<size_t>(aux_off) * df.n_taps * H;
    const int fc_C = df.n_taps * H;
    DfQuantizeF16ToQ8_128Kernel<<<dim3(fc_C / 128, count), 32, 0, compute_stream>>>(
        aux_src, df.d_df_q8, df.d_df_xsc, fc_C);
    DfQ8GemmDp4aTile16Kernel<__half><<<dim3((H + 3) / 4, (count + 7) / 8), 128, 0, compute_stream>>>(
        df.fc_q8, df.fc_sc, df.d_df_q8, df.d_df_xsc, df.d_ctx_fc, count, H, fc_C);
    DfRmsNormF16Kernel<<<count, 256, 0, compute_stream>>>(
        df.d_ctx_fc, df.hidden_norm_w, df.d_ctx_h, H, df.rms_eps);
    DfQuantizeF16ToQ8_128Kernel<<<dim3(H / 128, count), 32, 0, compute_stream>>>(
        df.d_ctx_h, df.d_df_q8, df.d_df_xsc, H);
    for (int dl = 0; dl < df.n_layers; ++dl) {
      const auto& lw = df.layers[dl];
      DfQ8GemmDp4aTile16Kernel<__half><<<dim3((df.kv_dim + 3) / 4, (count + 7) / 8), 128, 0, compute_stream>>>(
          lw.k_q8, lw.k_sc, df.d_df_q8, df.d_df_xsc, df.d_ctx_k, count, df.kv_dim, H);
      DfQ8GemmDp4aTile16Kernel<__half><<<dim3((df.kv_dim + 3) / 4, (count + 7) / 8), 128, 0, compute_stream>>>(
          lw.v_q8, lw.v_sc, df.d_df_q8, df.d_df_xsc, df.d_ctx_v, count, df.kv_dim, H);
      DfCtxKvWriteRingKernel<<<dim3(df.n_kv_heads, count), df.head_dim, 0, compute_stream>>>(
          df.d_ctx_k, df.d_ctx_v, lw.k_norm, df.LayerKRing(dl), df.LayerVRing(dl),
          df.n_kv_heads, df.head_dim, df.sliding_window, pos0, df.rms_eps, df.rope_theta);
    }
  };

  // DFlash2 helper 2: 1-pass parallel block-diffusion draft (captured in ONE single CUDA Graph!)
  auto dflash2_draft = [&](int cur_tok, int pos, int want_k) -> std::vector<int> {
    using namespace harpq::dflash2_dense;
    const int blk = df.block_size;
    const int n_slots = blk - 1;
    PreadAllAligned(fd_emb, h_emb_buf, emb_row_stride,
                    static_cast<uint64_t>(cur_tok) * static_cast<uint64_t>(emb_row_stride));
    emb_odirect_reads.fetch_add(1, std::memory_order_relaxed);
    emb_odirect_bytes.fetch_add(emb_row_stride, std::memory_order_relaxed);
    CUDA_CHECK(cudaMemcpyAsync(df.d_anchor_emb, h_emb_buf, emb_row_bytes, cudaMemcpyHostToDevice, compute_stream));
    *df.h_pos0 = pos;
    *df.h_anchor_tok = cur_tok;
    CUDA_CHECK(cudaMemcpyAsync(df.d_pos0, df.h_pos0, sizeof(int), cudaMemcpyHostToDevice, compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(df.d_anchor_tok, df.h_anchor_tok, sizeof(int), cudaMemcpyHostToDevice, compute_stream));

    auto emit_df_draft = [&]() {
      const int tile_y = (blk + 7) / 8;
      DfInitBlockInputNormKernel<<<blk, 256, 0, compute_stream>>>(
          df.d_anchor_emb, df.d_mask_emb, df.layers[0].input_ln,
          df.d_blk_res, df.d_blk_hnorm, H, df.rms_eps,
          (flag_normed_embed && df_norm_embed) ? 1 : 0, th.rms_eps);
      for (int dl = 0; dl < df.n_layers; ++dl) {
        const auto& lw = df.layers[dl];
        DfQuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_hnorm, df.d_df_q8, df.d_df_xsc, H);
        DfQ8GemmDp4aTile16Kernel<float><<<dim3((4 * df.num_groups + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.attn_conv_q8, lw.attn_conv_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_coeff, blk, 4 * df.num_groups, H);
        DfGroupedConvPrepareKernel<<<blk, 256, 0, compute_stream>>>(
            df.d_blk_hnorm, lw.attn_conv_base, df.d_blk_coeff, df.d_blk_hin, H, blk, df.conv_group_size);
        DfQuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_hin, df.d_df_q8, df.d_df_xsc, H);
        DfQ8GemmDp4aTile16Kernel<__half><<<dim3((df.q_dim + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.q_q8, lw.q_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_q, blk, df.q_dim, H);
        DfQ8GemmDp4aTile16Kernel<__half><<<dim3((df.kv_dim + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.k_q8, lw.k_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_k, blk, df.kv_dim, H);
        DfQ8GemmDp4aTile16Kernel<__half><<<dim3((df.kv_dim + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.v_q8, lw.v_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_v, blk, df.kv_dim, H);
        DfQkNormRopeBlockKernel<<<dim3(df.n_heads + df.n_kv_heads, blk), df.head_dim, 0, compute_stream>>>(
            df.d_blk_q, df.d_blk_k, lw.q_norm, lw.k_norm,
            df.n_heads, df.n_kv_heads, df.head_dim, df.d_pos0, df.rms_eps, df.rope_theta);
        DfBlockNonCausalAttnKernel<<<dim3(df.n_heads, blk), 128, 0, compute_stream>>>(
            df.d_blk_q, df.d_blk_k, df.d_blk_v, df.LayerKRing(dl), df.LayerVRing(dl),
            df.d_blk_aout, df.n_heads, df.n_kv_heads, blk, df.sliding_window, df.d_pos0, df.attn_scale);
        DfQuantizeF16ToQ8_128Kernel<<<dim3(df.q_dim / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_aout, df.d_df_q8, df.d_df_xsc, df.q_dim);
        DfQ8GemmDp4aTile16Kernel<__half><<<dim3((H + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.o_q8, lw.o_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_sub, blk, H, df.q_dim);
        DfConvFinishAddRmsNormKernel<<<blk, 256, 0, compute_stream>>>(
            df.d_blk_sub, lw.attn_conv_base, df.d_blk_coeff, lw.post_ln,
            df.d_blk_res, df.d_blk_hnorm, H, blk, df.conv_group_size, df.rms_eps);

        DfQuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_hnorm, df.d_df_q8, df.d_df_xsc, H);
        DfQ8GemmDp4aTile16Kernel<float><<<dim3((4 * df.num_groups + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.mlp_conv_q8, lw.mlp_conv_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_coeff, blk, 4 * df.num_groups, H);
        DfGroupedConvPrepareKernel<<<blk, 256, 0, compute_stream>>>(
            df.d_blk_hnorm, lw.mlp_conv_base, df.d_blk_coeff, df.d_blk_hin, H, blk, df.conv_group_size);
        DfQuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_hin, df.d_df_q8, df.d_df_xsc, H);
        DfQ8FusedGateUpSiluDp4aTile16Kernel<<<dim3((df.inter + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.gate_q8, lw.gate_sc, lw.up_q8, lw.up_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_mlp_mid, blk, df.inter, H);
        DfQuantizeF16ToQ8_128Kernel<<<dim3(df.inter / 128, blk), 32, 0, compute_stream>>>(
            df.d_blk_mlp_mid, df.d_df_q8, df.d_df_xsc, df.inter);
        DfQ8GemmDp4aTile16Kernel<__half><<<dim3((H + 3) / 4, tile_y), 128, 0, compute_stream>>>(
            lw.down_q8, lw.down_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_sub, blk, H, df.inter);
        const float* next_ln = (dl + 1 < df.n_layers) ? df.layers[dl + 1].input_ln : df.final_norm_w;
        DfConvFinishAddRmsNormKernel<<<blk, 256, 0, compute_stream>>>(
            df.d_blk_sub, lw.mlp_conv_base, df.d_blk_coeff, next_ln,
            df.d_blk_res, df.d_blk_hnorm, H, blk, df.conv_group_size, df.rms_eps);
      }

      // Run target lm_head + Top-16 + Selector ONLY on active_slots (default 7 -> hits single-pass Tile-8!)
      const int active_slots = (df_max_verify_k > 0) ? std::min(df_max_verify_k, n_slots) : n_slots;
      const __half* pred_h = df.d_blk_hnorm + static_cast<size_t>(H);
      if (q8_mma_min_b > 0 && active_slots >= q8_mma_min_b) {
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(pred_h), d_signs, d_rot_q8, d_rot_xsc, active_slots, H, H, true, compute_stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
            d_rot_q8, d_rot_xsc, nullptr, u16(d_logits), active_slots, lm_view, lm_prefix, compute_stream));
      } else {
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(pred_h), d_signs, u16(d_rot), active_slots, H, H, true, compute_stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            cu16(d_rot), nullptr, u16(d_logits), active_slots, lm_view, lm_prefix, compute_stream));
      }
      if (flag_logit_softcap && df_apply_softcap && ext.logit_softcap > 0.0f) {
        int n_el = active_slots * V;
        LogitSoftcapBatchF16Kernel<<<(n_el + 255) / 256, 256, 0, compute_stream>>>(
            d_logits, n_el, ext.output_multiplier / ext.logit_softcap, ext.logit_softcap);
      }
      DfTop16BatchF16Kernel<<<active_slots, 256, 0, compute_stream>>>(
          d_logits, V, df.d_sel_cids, df.d_sel_ulogs);
      DfFp16GemmTile16VecKernel<float><<<dim3((df.sel_rank + 3) / 4, (active_slots + 15) / 16), 128, 0, compute_stream>>>(
          df.sel_hidden_proj, pred_h, df.d_sel_hp, active_slots, df.sel_rank, H);
      DfCandidateSelectorWalkKernel<<<1, 256, 0, compute_stream>>>(
          df.d_sel_cids, df.d_sel_ulogs, df.d_sel_hp, df.sel_pred_cb, df.sel_succ_cb,
          df.d_anchor_tok, df.d_drafts, active_slots, df.sel_top_k, df.sel_rank);
      CUDA_CHECK(cudaMemcpyAsync(df.h_drafts, df.d_drafts, active_slots * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
    };

    if (use_cuda_graph) {
      if (df.draft_graph == nullptr) {
        CUDA_CHECK(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal));
        emit_df_draft();
        cudaGraph_t dg = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(compute_stream, &dg));
        CUDA_CHECK(cudaGraphInstantiate(&df.draft_graph, dg, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(dg));
      }
      CUDA_CHECK(cudaGraphLaunch(df.draft_graph, compute_stream));
    } else {
      emit_df_draft();
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    int out_k = std::min(want_k, n_slots);
    std::vector<int> drafts(out_k);
    for (int k = 0; k < out_k; ++k) drafts[k] = df.h_drafts[k];
    return drafts;
  };

  if (serve_stdio) {
    double ready_vram = query_total_vram_gb();
    std::printf("{\"event\":\"ready\",\"runtime\":\"harpq_run_dense_stream\",\"prefix\":%d,"
                "\"lm_head_prefix\":%d,\"effective_bpw\":%.3f,\"s1_vram_gb\":%.4f,"
                "\"p2_matrices\":%d,\"total_matrices\":%d,\"kv_quant\":\"%s\","
                "\"dflash2_loaded\":%s,\"dflash2_vram_gb\":%.4f,\"dflash2_block_size\":%d,"
                "\"resident_layers\":%d,\"n_gpus\":%d,\"cold_boot_ms\":%.3f,\"gpu_vram_used_gb\":%.4f,"
                "\"host_peak_rss_gb\":%.4f,\"max_seq\":%d}\n",
                prefix, lm_prefix, effective_bpw, static_cast<double>(total_s1_vram_bytes) / 1e9,
                total_p2_matrices, total_res_matrices, kv_quant.c_str(),
                use_dflash2 ? "true" : "false", static_cast<double>(df.vram_bytes) / 1e9,
                use_dflash2 ? df.block_size : 0,
                resident_layers, n_devs, boot_ms, ready_vram, ReadPeakRssGb(), max_seq);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line == "QUIT") break;
      std::istringstream iss(line);
      std::string cmd;
      iss >> cmd;
      if (cmd == "VERIFY") {
        // VERIFY <req_id> <pos0> <dense_flag> <tok_csv>
        std::string req_id, tok_csv;
        int pos0 = 0, dense_flag = 0;
        iss >> req_id >> pos0 >> dense_flag >> tok_csv;
        (void)dense_flag;
        std::vector<int> toks = ParseCsvIds(tok_csv);
        if (toks.empty() || pos0 < 0 || pos0 + static_cast<int>(toks.size()) > max_seq) {
          std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"VERIFY range %d+%zu exceeds max_seq %d\"}\n",
                      req_id.c_str(), pos0, toks.size(), max_seq);
          std::fflush(stdout);
          continue;
        }
        odirect_reads.store(0); odirect_bytes.store(0); crc_verified.store(0);
        auto vt0 = std::chrono::steady_clock::now();
        std::vector<int> preds;
        if (static_cast<int>(toks.size()) <= max_batch) {
          preds = step_batch(toks, pos0, 1, /*need_logits_all=*/true, false, false);
        } else {
          int cur_p = pos0;
          for (size_t off = 0; off < toks.size(); off += static_cast<size_t>(max_batch)) {
            size_t len = std::min<size_t>(static_cast<size_t>(max_batch), toks.size() - off);
            bool is_last = (off + len == toks.size());
            std::vector<int> chunk(toks.begin() + off, toks.begin() + off + len);
            auto co = step_batch(chunk, cur_p, 1, false, is_last, false);
            cur_p += static_cast<int>(len);
            if (is_last) preds = co;
          }
        }
        double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vt0).count();
        double od_gb = static_cast<double>(odirect_bytes.load()) / 1e9;
        size_t fv = 0, tv = 0;
        CUDA_CHECK(cudaMemGetInfo(&fv, &tv));
        double cur_vram_gb = static_cast<double>(tv - fv) / (1024.0 * 1024.0 * 1024.0);
        std::printf("{\"event\":\"verify\",\"id\":\"%s\",\"pos0\":%d,\"pred_ids\":[", req_id.c_str(), pos0);
        for (size_t i = 0; i < preds.size(); ++i) { if (i) std::printf(","); std::printf("%d", preds[i]); }
        std::printf("],\"elapsed_ms\":%.3f,\"odirect_gb\":%.5f,\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f}\n",
                    el_ms, od_gb, cur_vram_gb, ReadPeakRssGb());
        std::fflush(stdout);
        continue;
      }
      if (cmd == "DRAFT") {
        // DRAFT <req_id> <pos0> <k> <stop_csv> <input_tok_csv>
        std::string req_id, stop_csv, in_csv;
        int pos0 = 0, k = 8;
        iss >> req_id >> pos0 >> k >> stop_csv >> in_csv;
        std::vector<int> in_toks = ParseCsvIds(in_csv);
        std::unordered_set<int> stop_set;
        if (stop_csv != "none" && !stop_csv.empty()) {
          for (int sid : ParseCsvIds(stop_csv)) stop_set.insert(sid);
        }
        if (in_toks.empty() || pos0 < 0 || pos0 + static_cast<int>(in_toks.size()) >= max_seq) {
          std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"DRAFT range exceeds max_seq\"}\n", req_id.c_str());
          std::fflush(stdout);
          continue;
        }
        auto dt0 = std::chrono::steady_clock::now();
        int cur_p = pos0;
        int nxt = 0;
        for (size_t off = 0; off < in_toks.size(); off += static_cast<size_t>(max_batch)) {
          size_t len = std::min<size_t>(static_cast<size_t>(max_batch), in_toks.size() - off);
          bool is_last = (off + len == in_toks.size());
          std::vector<int> chunk(in_toks.begin() + off, in_toks.begin() + off + len);
          auto co = step_batch(chunk, cur_p, 1, false, is_last, false);
          cur_p += static_cast<int>(len);
          if (is_last) nxt = co[0];
        }
        std::vector<int> drafted;
        if (k > 0) {
          drafted.push_back(nxt);
          while (static_cast<int>(drafted.size()) < k && cur_p < max_seq - 1 && !stop_set.count(nxt)) {
            nxt = step_batch({nxt}, cur_p++, 1, false, true, false)[0];
            drafted.push_back(nxt);
          }
        }
        double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
        size_t fv = 0, tv = 0;
        CUDA_CHECK(cudaMemGetInfo(&fv, &tv));
        double cur_vram_gb = static_cast<double>(tv - fv) / (1024.0 * 1024.0 * 1024.0);
        std::printf("{\"event\":\"draft\",\"id\":\"%s\",\"draft_ids\":[", req_id.c_str());
        for (size_t i = 0; i < drafted.size(); ++i) { if (i) std::printf(","); std::printf("%d", drafted[i]); }
        std::printf("],\"next_pos\":%d,\"elapsed_ms\":%.3f,\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f}\n",
                    cur_p, el_ms, cur_vram_gb, ReadPeakRssGb());
        std::fflush(stdout);
        continue;
      }
      std::string req_id, req_spec_mode, stop_csv, req_prompt_csv;
      int req_max_tokens = 128, req_spec_k = 12;
      iss >> req_id >> req_max_tokens >> req_spec_mode >> req_spec_k >> stop_csv >> req_prompt_csv;
      if (cmd != "REQ" || req_id.empty() || req_prompt_csv.empty()) {
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"invalid REQ line\"}\n", req_id.c_str());
        std::fflush(stdout);
        continue;
      }
      std::vector<int> req_prompt = ParseCsvIds(req_prompt_csv);
      std::unordered_set<int> stop_set;
      if (stop_csv != "none" && !stop_csv.empty()) {
        for (int sid : ParseCsvIds(stop_csv)) stop_set.insert(sid);
      }
      if (req_prompt.empty() || static_cast<int>(req_prompt.size()) >= max_seq) {
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"prompt length %zu exceeds max_seq %d\"}\n",
                    req_id.c_str(), req_prompt.size(), max_seq);
        std::fflush(stdout);
        continue;
      }
      std::string use_spec = (req_spec_mode == "default" || req_spec_mode.empty()) ? spec_mode : req_spec_mode;
      int use_spec_k = (req_spec_k > 0) ? std::min(req_spec_k, max_batch - 2) : std::min(spec_k, max_batch - 2);

      odirect_reads.store(0); odirect_bytes.store(0);
      emb_odirect_reads.store(0); emb_odirect_bytes.store(0);
      crc_verified.store(0);
      const size_t kv_bytes_per_layer_tok = use_q8_kv
          ? (static_cast<size_t>(2) * th.n_kv_heads * (th.head_dim + (th.head_dim / 32) * sizeof(__half)))
          : (static_cast<size_t>(2) * th.n_kv_heads * th.head_dim * sizeof(__half));
      const double dense_vram_hit_pct = (L > 0) ? (100.0 * static_cast<double>(resident_layers) / static_cast<double>(L)) : 100.0;
      const int streamed_layers = std::max(0, L - resident_layers);
      auto emit_dense_trace = [&](const char* phase, int trace_pos, int trace_tok,
                                  const char* drafter_name, int n_dr, int n_ac) {
        int local_toks = (flag_sliding_nope && ext.sliding_window > 0)
                             ? std::min<int>(trace_pos, static_cast<int>(ext.sliding_window))
                             : trace_pos;
        double kv_swa_mb = static_cast<double>(n_local_layers) * static_cast<double>(local_toks)
                           * static_cast<double>(kv_bytes_per_layer_tok) / 1e6;
        double kv_global_mb = static_cast<double>(n_global_layers) * static_cast<double>(trace_pos)
                              * static_cast<double>(kv_bytes_per_layer_tok) / 1e6;
        double kv_mb = kv_swa_mb + kv_global_mb;
        int kv_slabs = std::max(1, (trace_pos + 2047) / 2048);
        int swa_ring_pos = (ext.sliding_window > 0) ? (trace_pos % static_cast<int>(ext.sliding_window)) : 0;
        uint64_t evicts = (streamed_layers > 0) ? (odirect_reads.load() / static_cast<uint64_t>(std::max(1, prefix))) : 0;
        std::printf(
            "{\"event\":\"trace\",\"id\":\"%s\",\"arch\":\"dense\",\"format\":\"HQDN0001\","
            "\"phase\":\"%s\",\"pos\":%d,\"max_seq\":%d,\"token_id\":%d,"
            "\"emb_row_align\":%zu,\"emb_odirect_mb\":%.4f,\"emb_reads\":%llu,"
            "\"ssd_mb\":%.4f,\"evictions\":%llu,\"vram_hit_pct\":%.2f,\"crc_ok\":%llu,"
            "\"kv_mb\":%.2f,\"kv_swa_mb\":%.2f,\"kv_global_mb\":%.2f,\"kv_slabs\":%d,\"swa_ring_pos\":%d,\"kv_quant\":\"%s\","
            "\"n_layers\":%d,\"resident_layers\":%d,\"streamed_layers\":%d,"
            "\"n_local_layers\":%d,\"n_global_layers\":%d,\"sliding_window\":%u,"
            "\"prefix\":%d,\"arch_flags\":%u,\"drafter\":\"%s\",\"n_draft\":%d,\"n_acc\":%d}\n",
            req_id.c_str(), phase, trace_pos, max_seq, trace_tok,
            emb_row_stride,
            static_cast<double>(emb_odirect_bytes.load()) / 1e6,
            static_cast<unsigned long long>(emb_odirect_reads.load()),
            static_cast<double>(odirect_bytes.load()) / 1e6,
            static_cast<unsigned long long>(evicts),
            dense_vram_hit_pct,
            static_cast<unsigned long long>(boot_crc_total + crc_verified.load()),
            kv_mb, kv_swa_mb, kv_global_mb, kv_slabs, swa_ring_pos, kv_quant.c_str(),
            L, resident_layers, streamed_layers,
            n_local_layers, n_global_layers, ext.sliding_window,
            prefix, ext.arch_flags, drafter_name, n_dr, n_ac);
        std::fflush(stdout);
      };

      auto rt0 = std::chrono::steady_clock::now();
      int cur_tok = 0;
      int pos = 0;
      const int df_keep_start = use_dflash2
                                    ? std::max(0, static_cast<int>(req_prompt.size()) - df.sliding_window)
                                    : 0;
      for (size_t off = 0; off < req_prompt.size(); off += static_cast<size_t>(max_batch)) {
        size_t len = std::min<size_t>(static_cast<size_t>(max_batch), req_prompt.size() - off);
        bool is_last_chunk = (off + len == req_prompt.size());
        std::vector<int> chunk(req_prompt.begin() + off, req_prompt.begin() + off + len);
        auto p_out = step_batch(chunk, pos, 1, false, is_last_chunk, false);
        if (use_dflash2 && pos + static_cast<int>(len) > df_keep_start) {
          int sub_off = std::max(0, df_keep_start - pos);
          int sub_cnt = static_cast<int>(len) - sub_off;
          dflash2_commit_ctx(pos + sub_off, sub_cnt, sub_off);
        }
        pos += static_cast<int>(len);
        emit_dense_trace("prefill", pos, chunk.back(), "prefill", 0, 0);
        if (is_last_chunk) cur_tok = p_out[0];
      }
      double req_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();

      std::vector<int> hist = req_prompt;
      odirect_reads.store(0); odirect_bytes.store(0); crc_verified.store(0);
      auto rd0 = std::chrono::steady_clock::now();
      std::string finish_reason = "length";
      int emitted = 0;
      const bool req_use_dflash2 = use_dflash2 && (use_spec == "dflash2");
      int df_cur_k = (df_max_verify_k > 0) ? std::min(df_max_verify_k, df.block_size - 1) : std::min(7, df.block_size - 1);
      if (req_max_tokens > 0) {
        if (stop_set.count(cur_tok)) {
          finish_reason = "stop";
        } else {
          hist.push_back(cur_tok);
          std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                      req_id.c_str(), cur_tok, emitted);
          std::fflush(stdout);
          emit_dense_trace("decode", pos, cur_tok,
                           req_use_dflash2 ? "dflash2" : (use_spec == "lookup" ? "lookup" : "base"), 0, 0);
          emitted++;
          while (emitted < req_max_tokens && pos < max_seq - 1) {
            if (req_use_dflash2) {
              int rem = std::min(req_max_tokens - emitted, (max_seq - 1) - pos);
              int k_lim = std::min(df_cur_k, rem - 1);
              std::vector<int> draft = (k_lim > 0) ? dflash2_draft(cur_tok, pos, k_lim) : std::vector<int>{};
              std::vector<int> batch_in;
              batch_in.reserve(1 + draft.size());
              batch_in.push_back(cur_tok);
              for (int dt : draft) batch_in.push_back(dt);
              auto pred = step_batch(batch_in, pos, 1, true, false, false);
              int acc = 0;
              for (size_t j = 0; j < draft.size(); ++j) {
                if (pred[j] == draft[j]) acc++;
                else break;
              }
              if (df_max_verify_k <= 0 && !draft.empty()) {
                // Adaptive verify horizon: B=8 (27ms) on high-entropy prose, expands to B=16 on high-acceptance code!
                df_cur_k = (acc >= 5) ? (df.block_size - 1) : std::min(7, df.block_size - 1);
              }
              bool hit_stop = false;
              for (int j = 0; j <= acc; ++j) {
                int tok = pred[j];
                if (stop_set.count(tok)) {
                  finish_reason = "stop";
                  hit_stop = true;
                  break;
                }
                hist.push_back(tok);
                std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                            req_id.c_str(), tok, emitted);
                std::fflush(stdout);
                emitted++;
                cur_tok = tok;
              }
              if (!hit_stop && emitted < req_max_tokens && pos + acc + 1 < max_seq - 1) {
                dflash2_commit_ctx(pos, acc + 1, 0);
              }
              pos += (acc + 1);
              emit_dense_trace("decode", pos, cur_tok, "dflash2", static_cast<int>(draft.size()), acc);
              if (hit_stop) break;
            } else if (use_spec == "lookup" && use_spec_k > 0) {
              int rem = std::min(req_max_tokens - emitted, (max_seq - 1) - pos);
              int k_lim = std::min(use_spec_k, rem - 1);
              std::vector<int> draft = (k_lim > 0) ? LookupDraft(hist, k_lim) : std::vector<int>{};
              std::vector<int> batch_in;
              batch_in.reserve(1 + draft.size());
              batch_in.push_back(cur_tok);
              for (int dt : draft) batch_in.push_back(dt);
              auto pred = step_batch(batch_in, pos, 1, true, false, false);
              int acc = 0;
              for (size_t j = 0; j < draft.size(); ++j) {
                if (pred[j] == draft[j]) acc++;
                else break;
              }
              bool hit_stop = false;
              for (int j = 0; j <= acc; ++j) {
                int tok = pred[j];
                if (stop_set.count(tok)) {
                  finish_reason = "stop";
                  hit_stop = true;
                  break;
                }
                hist.push_back(tok);
                std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                            req_id.c_str(), tok, emitted);
                std::fflush(stdout);
                emitted++;
                cur_tok = tok;
              }
              pos += (acc + 1);
              emit_dense_trace("decode", pos, cur_tok, "lookup", static_cast<int>(draft.size()), acc);
              if (hit_stop) break;
            } else {
              cur_tok = step_batch({cur_tok}, pos++, 1, false, true, false)[0];
              if (stop_set.count(cur_tok)) {
                finish_reason = "stop";
                break;
              }
              hist.push_back(cur_tok);
              std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                          req_id.c_str(), cur_tok, emitted);
              std::fflush(stdout);
              if (emitted < 3 || (emitted % 4 == 0)) {
                emit_dense_trace("decode", pos, cur_tok, "base", 0, 0);
              }
              emitted++;
            }
          }
        }
      }
      double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd0).count();
      int decode_steps = std::max(0, emitted - 1);
      double req_tok_s = (decode_steps > 0 && dec_ms > 0.0)
                             ? (decode_steps * 1000.0 / dec_ms)
                             : ((emitted > 0 && req_ttft_ms > 0.0) ? (1000.0 / req_ttft_ms) : 0.0);
      double req_od_gb = static_cast<double>(odirect_bytes.load()) / 1e9;
      double req_od_gb_tok = (decode_steps > 0) ? (req_od_gb / decode_steps) : 0.0;
      int fin_local_toks = (flag_sliding_nope && ext.sliding_window > 0)
                               ? std::min<int>(pos, static_cast<int>(ext.sliding_window))
                               : pos;
      double fin_kv_gb = (static_cast<double>(n_local_layers) * static_cast<double>(fin_local_toks)
                          + static_cast<double>(n_global_layers) * static_cast<double>(pos))
                         * static_cast<double>(kv_bytes_per_layer_tok) / 1e9;
      size_t fv = 0, tv = 0;
      CUDA_CHECK(cudaMemGetInfo(&fv, &tv));
      double cur_vram_gb = static_cast<double>(tv - fv) / (1024.0 * 1024.0 * 1024.0);
      std::printf("{\"event\":\"done\",\"id\":\"%s\",\"finish_reason\":\"%s\","
                  "\"prompt_tokens\":%zu,\"gen_tokens\":%d,\"ttft_ms\":%.3f,\"steady_tok_s\":%.4f,"
                  "\"steady_odirect_gb_per_tok\":%.5f,\"emb_odirect_mb\":%.4f,\"kv_committed_gb\":%.4f,"
                  "\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f,\"vram_hit_pct\":%.2f}\n",
                  req_id.c_str(), finish_reason.c_str(), req_prompt.size(), emitted, req_ttft_ms,
                  req_tok_s, req_od_gb_tok,
                  static_cast<double>(emb_odirect_bytes.load()) / 1e6,
                  fin_kv_gb, cur_vram_gb, ReadPeakRssGb(), dense_vram_hit_pct);
      std::fflush(stdout);
    }
    for (int l = 0; l < resident_layers; ++l) {
      if (n_devs > 1) CUDA_CHECK(cudaSetDevice(stages[layer_to_stage[l]].device_id));
      if (d_res_s0[l]) cudaFree(d_res_s0[l]);
      if (d_res_s1[l]) cudaFree(d_res_s1[l]);
    }
    for (int s = 1; s < n_devs; ++s) {
      CUDA_CHECK(cudaSetDevice(stages[s].device_id));
      DenseStageCtx& st = stages[s];
      if (st.d_signs) cudaFree(st.d_signs);
      if (st.d_attn_norms) cudaFree(st.d_attn_norms);
      if (st.d_ffn_norms) cudaFree(st.d_ffn_norms);
      if (st.d_post_attn_norms) cudaFree(st.d_post_attn_norms);
      if (st.d_post_ffn_norms) cudaFree(st.d_post_ffn_norms);
      if (st.d_rope_freqs) cudaFree(st.d_rope_freqs);
      if (st.d_k_cache) cudaFree(st.d_k_cache);
      if (st.d_v_cache) cudaFree(st.d_v_cache);
      if (st.d_k_q8) cudaFree(st.d_k_q8);
      if (st.d_v_q8) cudaFree(st.d_v_q8);
      if (st.d_k_sc) cudaFree(st.d_k_sc);
      if (st.d_v_sc) cudaFree(st.d_v_sc);
      if (st.d_hidden) cudaFree(st.d_hidden);
      if (st.d_norm) cudaFree(st.d_norm);
      if (st.d_rot) cudaFree(st.d_rot);
      if (st.d_rot_q8) cudaFree(st.d_rot_q8);
      if (st.d_rot_xsc) cudaFree(st.d_rot_xsc);
      if (st.d_q) cudaFree(st.d_q);
      if (st.d_k) cudaFree(st.d_k);
      if (st.d_v) cudaFree(st.d_v);
      if (st.d_attn_gate) cudaFree(st.d_attn_gate);
      if (st.d_attn_out) cudaFree(st.d_attn_out);
      if (st.d_attn_rot) cudaFree(st.d_attn_rot);
      if (st.d_o_out) cudaFree(st.d_o_out);
      if (st.d_mlp_mid) cudaFree(st.d_mlp_mid);
      if (st.d_mlp_rot) cudaFree(st.d_mlp_rot);
      if (st.d_down_out) cudaFree(st.d_down_out);
      if (st.d_part_out) cudaFree(st.d_part_out);
      if (st.d_part_lse) cudaFree(st.d_part_lse);
      if (st.d_gate_scout) cudaFree(st.d_gate_scout);
      if (st.d_abs_silu) cudaFree(st.d_abs_silu);
      if (st.d_mlp_mask) cudaFree(st.d_mlp_mask);
      if (st.compute_stream) cudaStreamDestroy(st.compute_stream);
      if (st.copy_stream) cudaStreamDestroy(st.copy_stream);
    }
    if (n_devs > 1) CUDA_CHECK(cudaSetDevice(0));
    if (h_handoff) cudaFreeHost(h_handoff);
    for (int sl = 0; sl < 2; ++sl) {
      if (d_slot_s0[sl]) cudaFree(d_slot_s0[sl]);
      if (d_slot_s1[sl]) cudaFree(d_slot_s1[sl]);
    }
    cudaHostUnregister(h_stage_s0); harpq::platform::AlignedFree(h_stage_s0);
    if (h_stage_s1 && h_stage_s1 != h_stage_s0) { cudaHostUnregister(h_stage_s1); harpq::platform::AlignedFree(h_stage_s1); }
    cudaHostUnregister(h_emb_buf); harpq::platform::AlignedFree(h_emb_buf);
    cudaFree(d_signs);
    for (void* p : d_secs) if (p) cudaFree(p);
    if (d_k_cache) cudaFree(d_k_cache);
    if (d_v_cache) cudaFree(d_v_cache);
    if (d_k_q8) cudaFree(d_k_q8);
    if (d_v_q8) cudaFree(d_v_q8);
    if (d_k_sc) cudaFree(d_k_sc);
    if (d_v_sc) cudaFree(d_v_sc);
    cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_rot);
    if (d_rot_q8) cudaFree(d_rot_q8);
    if (d_rot_xsc) cudaFree(d_rot_xsc);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    if (d_attn_gate) cudaFree(d_attn_gate);
    cudaFree(d_attn_out); cudaFree(d_attn_rot); cudaFree(d_o_out);
    cudaFree(d_mlp_mid); cudaFree(d_mlp_rot); cudaFree(d_down_out);
    cudaFree(d_logits); cudaFree(d_part_out); cudaFree(d_part_lse);
    cudaFree(d_next_toks); cudaFree(d_targets); cudaFree(d_nll);
    if (d_gate_scout) cudaFree(d_gate_scout);
    if (d_abs_silu) cudaFree(d_abs_silu);
    if (d_mlp_mask) cudaFree(d_mlp_mask);
    cudaStreamDestroy(compute_stream); cudaStreamDestroy(copy_stream);
    df.Destroy();
    harpq::platform::CloseDirectFile(fd_emb);
    harpq::platform::CloseDirectFile(fd_s0);
    harpq::platform::CloseDirectFile(fd_s1);
    return 0;
  }

  // Optional 1-pass WikiText PPL evaluation mode!
  double eval_ppl = -1.0;
  double eval_mean_nll = -1.0;
  int eval_targets = 0;
  if (eval_ppl_ids.size() >= 2) {
    int N = static_cast<int>(eval_ppl_ids.size());
    std::vector<int> inp(eval_ppl_ids.begin(), eval_ppl_ids.end() - 1);
    std::vector<int> tgt(eval_ppl_ids.begin() + 1, eval_ppl_ids.end());
    int T = N - 1;
    step_batch(inp, 0, 1, /*need_logits_all=*/true, false, /*do_dump=*/!dump_gate_act_file.empty());
    CUDA_CHECK(cudaMemcpy(d_targets, tgt.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    CrossEntropyBatchF16Kernel<<<T, 256, 0, compute_stream>>>(d_logits, d_targets, d_nll, V);
    std::vector<float> h_nll(T);
    CUDA_CHECK(cudaMemcpyAsync(h_nll.data(), d_nll, T * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    double s = 0.0;
    for (float v : h_nll) s += static_cast<double>(v);
    eval_targets = T;
    eval_mean_nll = s / T;
    eval_ppl = std::exp(eval_mean_nll);
    std::printf("[PPL Audit L=%d p%d scout=%s keep=%.2f] targets=%d mean_nll=%.5f ppl=%.4f\n",
                L, prefix, mlp_scout_mode.c_str(), mlp_keep_frac, eval_targets, eval_mean_nll, eval_ppl);
    if (dump_f.is_open()) dump_f.close();

    // Exact Empirical RCO Sensitivity Calibration: ablate each (layer, matrix) p2->p1 in-place in VRAM (0 reloads!)
    if (!calibrate_out.empty() && prefix >= 2 && resident_layers == L) {
      auto t_cal0 = std::chrono::steady_clock::now();
      auto eval_nll_once = [&]() -> double {
        step_batch(inp, 0, 1, /*need_logits_all=*/true, false, false);
        CrossEntropyBatchF16Kernel<<<T, 256, 0, compute_stream>>>(d_logits, d_targets, d_nll, V);
        CUDA_CHECK(cudaMemcpyAsync(h_nll.data(), d_nll, T * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        double sum_v = 0.0;
        for (float v : h_nll) sum_v += static_cast<double>(v);
        return sum_v / T;
      };
      const double base_p2_nll = eval_mean_nll;
      double lm_delta = 0.0;
      if (lm_prefix >= 2) {
        lm_prefix = 1;
        lm_delta = std::max(1e-7, eval_nll_once() - base_p2_nll);
        lm_prefix = 2;
      }
      struct CalEntry {
        std::string key;
        int layer;
        int mat;
        double d_p2;   // loss when ablating p2 -> p1 from full p2
        double d_p1;   // gain when promoting p1 -> p2 from all p1
        double score;  // Empirical Bayes dual-endpoint RCO score
        size_t bytes;
      };
      std::vector<CalEntry> entries;
      entries.reserve(static_cast<size_t>(L) * n_mats);
      // Pass 1: p2 -> p1 single-matrix ablation from full 4-bit operating point
      for (int l = 0; l < L; ++l) {
        int* p_ptrs[8] = {
            &res_views[l].p_q, &res_views[l].p_k, &res_views[l].p_v, &res_views[l].p_o,
            &res_views[l].p_gate, &res_views[l].p_up, &res_views[l].p_down, &res_views[l].p_attn_gate
        };
        for (int m = 0; m < n_mats; ++m) {
          if (*p_ptrs[m] < 2) continue;
          *p_ptrs[m] = 1;
          double nll_ab = eval_nll_once();
          *p_ptrs[m] = 2;
          double dnll = std::max(0.0, nll_ab - base_p2_nll);
          entries.push_back({"L" + std::to_string(l) + "." + mat_names[m], l, m, dnll, 0.0, 0.0, mat_s1_bytes_arr[m]});
        }
        if (((l + 1) % 13 == 0) || (l + 1 == L)) {
          double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
          std::printf("  [Calibrate RCO p2->p1] Layer %2d/%2d done (%.1fs)\n", l + 1, L, el_s);
          std::fflush(stdout);
        }
      }
      // Pass 2: p1 -> p2 single-matrix promotion from all-2-bit operating point (exact low-VRAM gradient!)
      for (int l = 0; l < L; ++l) {
        res_views[l].p_q = res_views[l].p_k = res_views[l].p_v = res_views[l].p_o = 1;
        res_views[l].p_gate = res_views[l].p_up = res_views[l].p_down = res_views[l].p_attn_gate = 1;
      }
      const double base_p1_nll = eval_nll_once();
      size_t ei = 0;
      for (int l = 0; l < L; ++l) {
        int* p_ptrs[8] = {
            &res_views[l].p_q, &res_views[l].p_k, &res_views[l].p_v, &res_views[l].p_o,
            &res_views[l].p_gate, &res_views[l].p_up, &res_views[l].p_down, &res_views[l].p_attn_gate
        };
        for (int m = 0; m < n_mats; ++m) {
          if (ei >= entries.size() || entries[ei].layer != l || entries[ei].mat != m) continue;
          *p_ptrs[m] = 2;
          double nll_pr = eval_nll_once();
          *p_ptrs[m] = 1;
          entries[ei].d_p1 = std::max(0.0, base_p1_nll - nll_pr);
          ei++;
        }
        if (((l + 1) % 13 == 0) || (l + 1 == L)) {
          double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
          std::printf("  [Calibrate RCO p1->p2] Layer %2d/%2d done (%.1fs)\n", l + 1, L, el_s);
          std::fflush(stdout);
        }
      }
      // Restore full p2 views
      for (int l = 0; l < L; ++l) {
        res_views[l].p_q = res_views[l].p_k = res_views[l].p_v = res_views[l].p_o = 2;
        res_views[l].p_gate = res_views[l].p_up = res_views[l].p_down = 2;
        res_views[l].p_attn_gate = flag_attn_gate ? 2 : 1;
      }
      // Empirical Bayes shrinkage: combine normalized p1->p2 promotion + p2->p1 ablation + family mean
      // so finite-sample variance never drops critical tiny (0.41 MB) K/V matrices!
      double fam_p2[8] = {0}, fam_p1[8] = {0};
      int fam_cnt[8] = {0};
      double sum_p2 = 1e-9, sum_p1 = 1e-9;
      for (const auto& e : entries) {
        fam_p2[e.mat] += e.d_p2;
        fam_p1[e.mat] += e.d_p1;
        fam_cnt[e.mat]++;
        sum_p2 += e.d_p2;
        sum_p1 += e.d_p1;
      }
      for (int m = 0; m < 8; ++m) {
        if (fam_cnt[m] > 0) { fam_p2[m] /= fam_cnt[m]; fam_p1[m] /= fam_cnt[m]; }
      }
      const double scale_p1_to_p2 = sum_p2 / sum_p1;
      for (auto& e : entries) {
        double raw_dual = 0.50 * e.d_p2 + 0.50 * (e.d_p1 * scale_p1_to_p2);
        double fam_dual = 0.50 * fam_p2[e.mat] + 0.50 * (fam_p1[e.mat] * scale_p1_to_p2);
        e.score = std::max(1e-7, 0.55 * raw_dual + 0.45 * fam_dual);
      }
      double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
      const size_t lm_s1_b = static_cast<size_t>(V_pad) * (H / 4);
      std::ofstream cf(calibrate_out);
      cf << "{\n";
      cf << "  \"method\": \"empirical_dual_rco_eb\",\n";
      cf << "  \"n_layers\": " << L << ",\n";
      cf << "  \"n_matrices\": " << entries.size() << ",\n";
      cf << "  \"eval_targets\": " << T << ",\n";
      cf << "  \"baseline_p2_nll\": " << base_p2_nll << ",\n";
      cf << "  \"baseline_p2_ppl\": " << eval_ppl << ",\n";
      cf << "  \"baseline_p1_nll\": " << base_p1_nll << ",\n";
      cf << "  \"baseline_p1_ppl\": " << std::exp(base_p1_nll) << ",\n";
      cf << "  \"lm_head_delta_nll\": " << lm_delta << ",\n";
      cf << "  \"lm_head_s1_mb\": " << (static_cast<double>(lm_s1_b) / (1024.0 * 1024.0)) << ",\n";
      cf << "  \"lm_head_density\": " << (lm_delta / std::max(1e-6, static_cast<double>(lm_s1_b) / (1024.0 * 1024.0))) << ",\n";
      cf << "  \"elapsed_s\": " << cal_s << ",\n";
      cf << "  \"matrices\": {\n";
      for (size_t i = 0; i < entries.size(); ++i) {
        cf << "    \"" << entries[i].key << "\": " << entries[i].score
           << ((i + 1 < entries.size()) ? ",\n" : "\n");
      }
      cf << "  }\n}\n";
      std::printf("[Calibrate RCO] Wrote %zu dual-endpoint EB sensitivities to %s in %.1fs (p1 PPL=%.2f -> p2 PPL=%.2f, lm_head dNLL=%.5f)\n",
                  entries.size(), calibrate_out.c_str(), cal_s, std::exp(base_p1_nll), eval_ppl, lm_delta);
    }
  }

  // Batched prompt prefill!
  auto t_p0 = std::chrono::steady_clock::now();
  int cur_tok = 0;
  int pos = 0;
  std::vector<int> par_cur_toks(parallel_batch, 0);
  std::vector<int> history = prompt_ids;
  if (gen_tokens > 0 || warmup_tokens > 0) {
    if (parallel_batch > 1) {
      // Prefill parallel_batch independent streams token-by-token (shares 1 O_DIRECT pass across all B streams!)
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        bool last = (i + 1 == prompt_ids.size());
        std::vector<int> step_in(parallel_batch, prompt_ids[i]);
        auto p_out = step_batch(step_in, pos++, parallel_batch, last, false, false);
        if (last) { par_cur_toks = p_out; cur_tok = p_out[0]; }
      }
    } else {
      auto p_out = step_batch(prompt_ids, 0, 1, false, /*need_last_logit_only=*/true, false);
      if (use_dflash2) {
        int P = static_cast<int>(prompt_ids.size());
        int keep_s = std::max(0, P - df.sliding_window);
        dflash2_commit_ctx(keep_s, P - keep_s, keep_s);
      }
      cur_tok = p_out[0];
      pos = static_cast<int>(prompt_ids.size());
    }
  }
  double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

  std::vector<int> generated;
  if (gen_tokens > 0 || warmup_tokens > 0) {
    generated.push_back(cur_tok);
    history.push_back(cur_tok);
  }

  for (int i = 0; i < warmup_tokens; ++i) {
    if (parallel_batch > 1) {
      par_cur_toks = step_batch(par_cur_toks, pos++, parallel_batch, true, false, false);
      cur_tok = par_cur_toks[0];
    } else {
      auto o = step_batch({cur_tok}, pos, 1, false, true, false);
      if (use_dflash2) dflash2_commit_ctx(pos, 1, 0);
      pos++;
      cur_tok = o[0];
    }
    generated.push_back(cur_tok);
    history.push_back(cur_tok);
  }

  // Reset steady counters
  odirect_reads.store(0);
  odirect_bytes.store(0);
  crc_verified.store(0);

  std::vector<double> step_ms;
  int produced_steady = 0;
  int spec_passes = 0;
  int spec_drafted_total = 0;
  int spec_accepted_total = 0;

  auto t_d0 = std::chrono::steady_clock::now();
  if (parallel_batch > 1) {
    // G70-C: Parallel multi-branch batch decode (gen_tokens steps x parallel_batch streams = aggregate tokens!)
    for (int st = 0; st < gen_tokens; ++st) {
      auto ts0 = std::chrono::steady_clock::now();
      par_cur_toks = step_batch(par_cur_toks, pos++, parallel_batch, true, false, false);
      auto ts1 = std::chrono::steady_clock::now();
      step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
      cur_tok = par_cur_toks[0];
      generated.push_back(cur_tok);
      produced_steady += parallel_batch;
      spec_passes++;
    }
  } else {
    int df_cur_k = (df_max_verify_k > 0) ? std::min(df_max_verify_k, df.block_size - 1) : std::min(7, df.block_size - 1);
    while (produced_steady < gen_tokens) {
      auto ts0 = std::chrono::steady_clock::now();
      if (spec_mode == "dflash2" && use_dflash2) {
        int rem = gen_tokens - produced_steady;
        int k_lim = std::min(df_cur_k, rem - 1);
        std::vector<int> draft = (k_lim > 0) ? dflash2_draft(cur_tok, pos, k_lim) : std::vector<int>{};
        std::vector<int> batch_in;
        batch_in.reserve(1 + draft.size());
        batch_in.push_back(cur_tok);
        for (int dt : draft) batch_in.push_back(dt);

        auto pred = step_batch(batch_in, pos, 1, /*need_logits_all=*/true, false, false);
        spec_passes++;
        spec_drafted_total += static_cast<int>(draft.size());

        int accepted = 0;
        for (size_t j = 0; j < draft.size(); ++j) {
          if (pred[j] == draft[j]) {
            accepted++;
          } else {
            break;
          }
        }
        spec_accepted_total += accepted;
        if (df_max_verify_k <= 0 && !draft.empty()) {
          df_cur_k = (accepted >= 5) ? (df.block_size - 1) : std::min(7, df.block_size - 1);
        }

        for (int j = 0; j < accepted; ++j) {
          int tok = pred[j];
          generated.push_back(tok);
          history.push_back(tok);
          produced_steady++;
        }
        int bonus_tok = pred[accepted];
        generated.push_back(bonus_tok);
        history.push_back(bonus_tok);
        produced_steady++;
        if (produced_steady < gen_tokens) {
          dflash2_commit_ctx(pos, accepted + 1, 0);
        }
        cur_tok = bonus_tok;
        pos += (accepted + 1);
      } else if (spec_mode == "lookup") {
        int rem = gen_tokens - produced_steady;
        int k_lim = std::min(spec_k, rem - 1);
        std::vector<int> draft = (k_lim > 0) ? LookupDraft(history, k_lim) : std::vector<int>{};
        std::vector<int> batch_in;
        batch_in.reserve(1 + draft.size());
        batch_in.push_back(cur_tok);
        for (int dt : draft) batch_in.push_back(dt);

        auto pred = step_batch(batch_in, pos, 1, /*need_logits_all=*/true, false, false);
        spec_passes++;
        spec_drafted_total += static_cast<int>(draft.size());

        int accepted = 0;
        for (size_t j = 0; j < draft.size(); ++j) {
          if (pred[j] == draft[j]) {
            accepted++;
          } else {
            break;
          }
        }
        spec_accepted_total += accepted;

        for (int j = 0; j < accepted; ++j) {
          int tok = pred[j];
          generated.push_back(tok);
          history.push_back(tok);
          produced_steady++;
        }
        int bonus_tok = pred[accepted];
        generated.push_back(bonus_tok);
        history.push_back(bonus_tok);
        produced_steady++;
        cur_tok = bonus_tok;
        pos += (accepted + 1);
      } else {
        auto o = step_batch({cur_tok}, pos++, 1, false, true, false);
        cur_tok = o[0];
        generated.push_back(cur_tok);
        history.push_back(cur_tok);
        produced_steady++;
        spec_passes++;
      }
      auto ts1 = std::chrono::steady_clock::now();
      step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    }
  }
  double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
  double steady_tok_s = (produced_steady > 0 && dec_ms > 0.0) ? (produced_steady * 1000.0 / dec_ms) : 0.0;
  double p50_ms = 0.0, p99_ms = 0.0;
  if (!step_ms.empty()) {
    std::sort(step_ms.begin(), step_ms.end());
    p50_ms = step_ms[step_ms.size() / 2];
    p99_ms = step_ms[std::min(step_ms.size() - 1, static_cast<size_t>(step_ms.size() * 0.99))];
  }

  double vram_gb = query_total_vram_gb();
  double rss_gb = ReadPeakRssGb();
  double od_gb = static_cast<double>(odirect_bytes.load()) / 1e9;
  double od_gb_s = (dec_ms > 0.0) ? (od_gb / (dec_ms / 1000.0)) : 0.0;
  double od_gb_per_tok = (produced_steady > 0) ? (od_gb / produced_steady) : 0.0;
  double avg_tok_per_pass = (spec_passes > 0) ? (static_cast<double>(produced_steady) / spec_passes) : 0.0;

  std::printf(
      "[harpq_run_dense_stream L=%2d p%d(%.2fbpw lm=p%d kv=%s) res=%2d/%2d gpus=%d io=%s spec=%s parB=%d] steady=%6.2f tok/s (%.2f tok/pass, %.2f GB/tok) | "
      "VRAM=%.2f GB | HostRSS=%.3f GB (combined=%.2f GB) | O_DIRECT=%.2f GB (%.2f GB/s) | TTFT=%.2fs | boot=%.2fs\n",
      L, prefix, effective_bpw, lm_prefix, kv_quant.c_str(), resident_layers, L, n_devs, io_mode.c_str(), spec_mode.c_str(), parallel_batch, steady_tok_s, avg_tok_per_pass, od_gb_per_tok,
      vram_gb, rss_gb, vram_gb + rss_gb, od_gb, od_gb_s, ttft_ms / 1000.0, boot_ms / 1000.0);

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"runtime\": \"harpq_run_dense_stream_pure_cpp17_cuda_zero_python\",\n";
    jf << "  \"n_gpus\": " << n_devs << ",\n";
    jf << "  \"peer_gpu_count\": " << (n_devs - 1) << ",\n";
    jf << "  \"n_layers\": " << L << ",\n";
    jf << "  \"hidden\": " << H << ",\n";
    jf << "  \"inter\": " << I << ",\n";
    jf << "  \"prefix\": " << prefix << ",\n";
    jf << "  \"lm_head_prefix\": " << lm_prefix << ",\n";
    jf << "  \"kv_quant\": \"" << kv_quant << "\",\n";
    jf << "  \"s1_budget_mb\": " << s1_budget_mb << ",\n";
    jf << "  \"s1_vram_gb\": " << (static_cast<double>(total_s1_vram_bytes) / 1e9) << ",\n";
    jf << "  \"p2_matrices\": " << total_p2_matrices << ",\n";
    jf << "  \"total_matrices\": " << total_res_matrices << ",\n";
    jf << "  \"effective_bpw\": " << effective_bpw << ",\n";
    jf << "  \"resident_layers\": " << resident_layers << ",\n";
    jf << "  \"streamed_layers\": " << (L - resident_layers) << ",\n";
    jf << "  \"io_mode\": \"" << io_mode << "\",\n";
    jf << "  \"parallel_batch\": " << parallel_batch << ",\n";
    jf << "  \"spec_mode\": \"" << spec_mode << "\",\n";
    jf << "  \"spec_k\": " << spec_k << ",\n";
    jf << "  \"spec_passes\": " << spec_passes << ",\n";
    jf << "  \"spec_drafted_total\": " << spec_drafted_total << ",\n";
    jf << "  \"spec_accepted_total\": " << spec_accepted_total << ",\n";
    jf << "  \"dflash2_loaded\": " << (use_dflash2 ? "true" : "false") << ",\n";
    jf << "  \"dflash2_vram_gb\": " << (static_cast<double>(df.vram_bytes) / 1e9) << ",\n";
    jf << "  \"dflash2_block_size\": " << (use_dflash2 ? df.block_size : 0) << ",\n";
    jf << "  \"avg_tokens_per_pass\": " << avg_tok_per_pass << ",\n";
    jf << "  \"mlp_scout_mode\": \"" << mlp_scout_mode << "\",\n";
    jf << "  \"mlp_keep_frac\": " << mlp_keep_frac << ",\n";
    jf << "  \"eval_ppl_targets\": " << eval_targets << ",\n";
    jf << "  \"eval_ppl_mean_nll\": " << eval_mean_nll << ",\n";
    jf << "  \"eval_ppl\": " << eval_ppl << ",\n";
    jf << "  \"cold_boot_ms\": " << boot_ms << ",\n";
    jf << "  \"ttft_ms\": " << ttft_ms << ",\n";
    jf << "  \"gpu_vram_used_gb\": " << vram_gb << ",\n";
    jf << "  \"host_peak_rss_gb\": " << rss_gb << ",\n";
    jf << "  \"combined_vram_plus_ram_gb\": " << (vram_gb + rss_gb) << ",\n";
    jf << "  \"steady_gen_tokens\": " << produced_steady << ",\n";
    jf << "  \"steady_tok_s\": " << steady_tok_s << ",\n";
    jf << "  \"steady_p50_ms\": " << p50_ms << ",\n";
    jf << "  \"steady_p99_ms\": " << p99_ms << ",\n";
    jf << "  \"steady_odirect_gb\": " << od_gb << ",\n";
    jf << "  \"steady_odirect_gb_per_tok\": " << od_gb_per_tok << ",\n";
    jf << "  \"steady_odirect_gb_s\": " << od_gb_s << ",\n";
    jf << "  \"steady_crc32c_verified\": " << crc_verified.load() << ",\n";
    jf << "  \"boot_crc32c_verified\": " << boot_crc_total << ",\n";
    jf << "  \"tamper_resilience_ok\": " << (tamper_ok ? "true" : "false") << ",\n";
    jf << "  \"generated_token_ids\": [";
    for (size_t i = 0; i < generated.size(); ++i) {
      if (i) jf << ", ";
      jf << generated[i];
    }
    jf << "]\n}\n";
  }

  for (int l = 0; l < resident_layers; ++l) {
    if (n_devs > 1) CUDA_CHECK(cudaSetDevice(stages[layer_to_stage[l]].device_id));
    if (d_res_s0[l]) cudaFree(d_res_s0[l]);
    if (d_res_s1[l]) cudaFree(d_res_s1[l]);
  }
  for (int s = 1; s < n_devs; ++s) {
    CUDA_CHECK(cudaSetDevice(stages[s].device_id));
    DenseStageCtx& st = stages[s];
    if (st.d_signs) cudaFree(st.d_signs);
    if (st.d_attn_norms) cudaFree(st.d_attn_norms);
    if (st.d_ffn_norms) cudaFree(st.d_ffn_norms);
    if (st.d_post_attn_norms) cudaFree(st.d_post_attn_norms);
    if (st.d_post_ffn_norms) cudaFree(st.d_post_ffn_norms);
    if (st.d_rope_freqs) cudaFree(st.d_rope_freqs);
    if (st.d_k_cache) cudaFree(st.d_k_cache);
    if (st.d_v_cache) cudaFree(st.d_v_cache);
    if (st.d_k_q8) cudaFree(st.d_k_q8);
    if (st.d_v_q8) cudaFree(st.d_v_q8);
    if (st.d_k_sc) cudaFree(st.d_k_sc);
    if (st.d_v_sc) cudaFree(st.d_v_sc);
    if (st.d_hidden) cudaFree(st.d_hidden);
    if (st.d_norm) cudaFree(st.d_norm);
    if (st.d_rot) cudaFree(st.d_rot);
    if (st.d_rot_q8) cudaFree(st.d_rot_q8);
    if (st.d_rot_xsc) cudaFree(st.d_rot_xsc);
    if (st.d_q) cudaFree(st.d_q);
    if (st.d_k) cudaFree(st.d_k);
    if (st.d_v) cudaFree(st.d_v);
    if (st.d_attn_gate) cudaFree(st.d_attn_gate);
    if (st.d_attn_out) cudaFree(st.d_attn_out);
    if (st.d_attn_rot) cudaFree(st.d_attn_rot);
    if (st.d_o_out) cudaFree(st.d_o_out);
    if (st.d_mlp_mid) cudaFree(st.d_mlp_mid);
    if (st.d_mlp_rot) cudaFree(st.d_mlp_rot);
    if (st.d_down_out) cudaFree(st.d_down_out);
    if (st.d_part_out) cudaFree(st.d_part_out);
    if (st.d_part_lse) cudaFree(st.d_part_lse);
    if (st.d_gate_scout) cudaFree(st.d_gate_scout);
    if (st.d_abs_silu) cudaFree(st.d_abs_silu);
    if (st.d_mlp_mask) cudaFree(st.d_mlp_mask);
    if (st.compute_stream) cudaStreamDestroy(st.compute_stream);
    if (st.copy_stream) cudaStreamDestroy(st.copy_stream);
  }
  if (n_devs > 1) CUDA_CHECK(cudaSetDevice(0));
  if (h_handoff) cudaFreeHost(h_handoff);
  for (int sl = 0; sl < 2; ++sl) {
    if (d_slot_s0[sl]) cudaFree(d_slot_s0[sl]);
    if (d_slot_s1[sl]) cudaFree(d_slot_s1[sl]);
  }
  cudaHostUnregister(h_stage_s0); harpq::platform::AlignedFree(h_stage_s0);
  if (h_stage_s1 && h_stage_s1 != h_stage_s0) { cudaHostUnregister(h_stage_s1); harpq::platform::AlignedFree(h_stage_s1); }
  cudaHostUnregister(h_emb_buf); harpq::platform::AlignedFree(h_emb_buf);
  cudaFree(d_signs);
  for (void* p : d_secs) if (p) cudaFree(p);
  if (d_k_cache) cudaFree(d_k_cache);
  if (d_v_cache) cudaFree(d_v_cache);
  if (d_k_q8) cudaFree(d_k_q8);
  if (d_v_q8) cudaFree(d_v_q8);
  if (d_k_sc) cudaFree(d_k_sc);
  if (d_v_sc) cudaFree(d_v_sc);
  cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_rot);
  if (d_rot_q8) cudaFree(d_rot_q8);
  if (d_rot_xsc) cudaFree(d_rot_xsc);
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
  if (d_attn_gate) cudaFree(d_attn_gate);
  cudaFree(d_attn_out); cudaFree(d_attn_rot); cudaFree(d_o_out);
  cudaFree(d_mlp_mid); cudaFree(d_mlp_rot); cudaFree(d_down_out); cudaFree(d_logits);
  cudaFree(d_part_out); cudaFree(d_part_lse); cudaFree(d_next_toks); cudaFree(d_targets); cudaFree(d_nll);
  if (d_gate_scout) cudaFree(d_gate_scout);
  if (d_abs_silu) cudaFree(d_abs_silu);
  if (d_mlp_mask) cudaFree(d_mlp_mask);
  cudaStreamDestroy(compute_stream);
  cudaStreamDestroy(copy_stream);
  df.Destroy();
  harpq::platform::CloseDirectFile(fd_emb);
  harpq::platform::CloseDirectFile(fd_s0);
  harpq::platform::CloseDirectFile(fd_s1);
  return 0;
}
