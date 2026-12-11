// HARP-Q Pure C++17/CUDA Standalone Frontier MoE Runtime for OpenAI gpt-oss (20B & 120B)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Designed to execute OpenAI gpt-oss-20b (21B, 768 experts) and gpt-oss-120b (116.8B params,
// 4,608 experts, ~234 GB BF16 / 65.4 GB GGUF) inside tight consumer GPU VRAM (4 / 8 / 12 / 16 / 20 GB)
// AND tiny Host RAM (< 0.5 GB VmHWM) via:
//   - On-disk 8192B-sector demand-read token_embd_f16.bin (ZERO VRAM & ZERO Host RAM for 1.65 GB embeddings)
//   - Matched-block HQSP0002 (g=32, RHT-32 zero-SMEM warp butterflies) with ZERO expert padding (2880 = 90x32)
//   - Hardware SSE4.2 CRC32C verified Linux O_DIRECT progressive bit-planes (s0=p1 2.5bpw, s1=p2 4.5bpw)
//   - Exact gpt-oss math: FP32 residual stream, YaRN RoPE (attn_factor=1.34657), alternating SWA=128 / Full
//     attention, learned per-head attn_sinks, Top-4 post-topk softmax router + bias, clamped SwiGLU (1.702, 7.0)
//   - Six Small-PC operating modes:
//       resident_p2      : all experts at p2 in VRAM (20B: ~12 GB VRAM)
//       resident_p1      : all experts at p1 in VRAM (20B: ~7.5 GB VRAM)
//       prog_p1_hot_p2   : all s0 resident + async LFRU hot s1 pool (20B: 8-10 GB VRAM, 0 sync stalls)
//       paged_p2         : LFRU VRAM pool (--vram-expert-mb) + parallel O_DIRECT paging at p2 (120B: 4-20 GB VRAM!)
//       paged_p1         : LFRU VRAM pool + parallel O_DIRECT paging at p1 (1.8x more VRAM slots & 1.8x less SSD!)
//       paged_prog_p1_p2 : Split LFRU s0/s1 pools; Top-2 active experts run p2, cold rank 2-3 run p1 (0 extra s1 I/O!)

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
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "harpq/symmetric_progressive_gemv.hpp"

using harpq::native_runtime::LaunchRhtBlockInputBatch;
using harpq::native_runtime::LaunchRhtBlockInputBatchF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedQkvF16;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotated;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedF16;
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
constexpr size_t kEmbRowAlign = 8192;
constexpr int kTopK = 4;
constexpr int kGroupSize = 32;
constexpr int kSplits = 32;
constexpr int kGqaRatio = 8;
constexpr float kInvSqrt32 = 0.17677669529663689f;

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

double ReadPeakRssGb() {
  return harpq::platform::ReadPeakRssGb();
}

void PreadAllAligned(harpq::platform::DirectFile fd, void* dst, size_t nbytes, uint64_t offset) {
  harpq::platform::PreadExactOrExit(fd, dst, nbytes, offset);
}

#pragma pack(push, 1)
struct TrunkHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t hidden;
  uint32_t hidden_pad;
  uint32_t q_dim;
  uint32_t kv_dim;
  uint32_t head_dim;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t exp_inter;
  uint32_t vocab;
  uint32_t sliding_window;
  uint32_t rope_orig_ctx;
  float rms_eps;
  float rope_theta;
  float rope_factor;
  float swiglu_alpha;
  float swiglu_limit;
  uint32_t exp_s0_pkt;
  uint32_t exp_s1_pkt;
  uint32_t n_sections;
};

struct SectionEntry {
  uint64_t offset;
  uint64_t nbytes;
  uint32_t crc32c;
  uint32_t pad;
};

struct ExpertPktHeader {
  char magic[4];
  uint32_t gid;
  uint32_t layer;
  uint32_t expert;
  uint32_t stage;
  uint32_t payload_bytes;
  uint32_t crc32c;
};
#pragma pack(pop)

struct DevExpertDesc {
  const uint8_t* s0_pay;
  const uint8_t* s1_pay;
  int prefix;
  int pad;
};

// ========================== CUDA KERNELS ==========================

__device__ __forceinline__ float WarpReduceSum(float val) {
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  return val;
}

__global__ void F16ToF32Kernel(const __half* __restrict__ src, float* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void RmsNormF32ToF16Kernel(const float* __restrict__ hidden,
                                      const float* __restrict__ weight,
                                      __half* __restrict__ out_norm,
                                      int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = hidden[i];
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
    out_norm[i] = __float2half(hidden[i] * inv * weight[i]);
  }
}

__global__ void ResidualAddBiasRmsNormF32ToF16Kernel(float* __restrict__ hidden,
                                                     const float* __restrict__ add_f32,
                                                     const float* __restrict__ bias_f32,
                                                     const float* __restrict__ weight,
                                                     __half* __restrict__ out_norm,
                                                     int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = hidden[i] + add_f32[i] + bias_f32[i];
    hidden[i] = v;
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
    out_norm[i] = __float2half(hidden[i] * inv * weight[i]);
  }
}

// Zero-SMEM register-only RHT-32 for exact unpadded cols % 32 == 0 (e.g. 2880 = 90*32)
__global__ void Rht32ExactBatchF16Kernel(const __half* __restrict__ in_f16,
                                         const int8_t* __restrict__ signs,
                                         __half* __restrict__ out_f16,
                                         int cols) {
  int b = blockIdx.y;
  int lane = threadIdx.x & 31;
  int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  int col = blk * 32 + lane;
  if (col >= cols) return;
  float v = __half2float(in_f16[b * cols + col]) * static_cast<float>(__ldg(signs + col));
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  out_f16[b * cols + col] = __float2half(v * kInvSqrt32);
}

// Q/K/V bias add + NEOX half-split YaRN RoPE (cos/sin pre-multiplied by attn_factor) + KV cache write
// Grid: (n_heads + n_kv_heads) blocks, Block: half_d (32) threads
__global__ void BiasYarnRopeWriteKvF16Kernel(__half* __restrict__ q_buf,
                                             const __half* __restrict__ k_in,
                                             const __half* __restrict__ v_in,
                                             const float* __restrict__ q_bias,
                                             const float* __restrict__ k_bias,
                                             const float* __restrict__ v_bias,
                                             const float* __restrict__ rope_cos_pos,
                                             const float* __restrict__ rope_sin_pos,
                                             __half* __restrict__ k_cache_layer,
                                             __half* __restrict__ v_cache_layer,
                                             int n_heads, int head_dim, int max_seq, int pos) {
  int h_idx = blockIdx.x;
  int d = threadIdx.x;
  int half_d = head_dim >> 1;
  if (d >= half_d) return;

  float c = rope_cos_pos[d];
  float s = rope_sin_pos[d];

  if (h_idx < n_heads) {
    int base = h_idx * head_dim;
    float x0 = __half2float(q_buf[base + d]) + q_bias[base + d];
    float x1 = __half2float(q_buf[base + d + half_d]) + q_bias[base + d + half_d];
    q_buf[base + d] = __float2half(x0 * c - x1 * s);
    q_buf[base + d + half_d] = __float2half(x1 * c + x0 * s);
  } else {
    int kv_h = h_idx - n_heads;
    int base = kv_h * head_dim;
    float x0 = __half2float(k_in[base + d]) + k_bias[base + d];
    float x1 = __half2float(k_in[base + d + half_d]) + k_bias[base + d + half_d];
    size_t kv_off = (static_cast<size_t>(kv_h) * max_seq + pos) * head_dim;
    k_cache_layer[kv_off + d] = __float2half(x0 * c - x1 * s);
    k_cache_layer[kv_off + d + half_d] = __float2half(x1 * c + x0 * s);
    v_cache_layer[kv_off + d] = __float2half(__half2float(v_in[base + d]) + v_bias[base + d]);
    v_cache_layer[kv_off + d + half_d] =
        __float2half(__half2float(v_in[base + d + half_d]) + v_bias[base + d + half_d]);
  }
}

// Flash GQA-8 Split-K Decode for head_dim=64 with Sliding Window support (Grid: (n_kv_heads, kSplits), 256 threads)
__global__ void FlashGqa8D64SplitKDecodeF16Kernel(const __half* __restrict__ q_buf,
                                                  const __half* __restrict__ k_cache,
                                                  const __half* __restrict__ v_cache,
                                                  float* __restrict__ part_out,
                                                  float* __restrict__ part_lse,
                                                  int max_seq, int t_min, int seq_len, float scale) {
  int kv_h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;
  int q_local = tid >> 5;
  int lane = tid & 31;
  int q_h = kv_h * kGqaRatio + q_local;

  int span = seq_len - t_min;
  int chunk = (span + kSplits - 1) / kSplits;
  int t_start = t_min + split * chunk;
  int t_end = min(seq_len, t_start + chunk);

  if (t_start >= t_end) {
    if (lane == 0) part_lse[q_h * kSplits + split] = -1e30f;
    return;
  }

  const __half* q_ptr = q_buf + q_h * 64 + lane * 2;
  float q0 = __half2float(q_ptr[0]) * scale;
  float q1 = __half2float(q_ptr[1]) * scale;

  __shared__ __half s_k[64];
  __shared__ __half s_v[64];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  const __half* k_base = k_cache + static_cast<size_t>(kv_h) * max_seq * 64;
  const __half* v_base = v_cache + static_cast<size_t>(kv_h) * max_seq * 64;

  for (int t = t_start; t < t_end; ++t) {
    if (tid < 8) {
      reinterpret_cast<uint4*>(s_k)[tid] = reinterpret_cast<const uint4*>(k_base + t * 64)[tid];
      reinterpret_cast<uint4*>(s_v)[tid] = reinterpret_cast<const uint4*>(v_base + t * 64)[tid];
    }
    __syncthreads();

    float dot = q0 * __half2float(s_k[lane * 2 + 0]) + q1 * __half2float(s_k[lane * 2 + 1]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
    o0 = o0 * alpha + p * __half2float(s_v[lane * 2 + 0]);
    o1 = o1 * alpha + p * __half2float(s_v[lane * 2 + 1]);
    m_i = m_new;
    __syncthreads();
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float* po = part_out + (q_h * kSplits + split) * 64 + lane * 2;
  po[0] = o0 * inv_l;
  po[1] = o1 * inv_l;
  if (lane == 0) {
    part_lse[q_h * kSplits + split] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
  }
}

// Split-K Reduce with exact per-head learned attention sink (attn_sinks[q_h]) -> FP32 attn_out[n_heads * 64]
__global__ void FlashGqa8D64SinkReduceF32Kernel(const float* __restrict__ part_out,
                                                const float* __restrict__ part_lse,
                                                const float* __restrict__ attn_sinks,
                                                float* __restrict__ attn_out_f32) {
  int q_h = blockIdx.x;
  int d = threadIdx.x;
  __shared__ float s_lse[kSplits];
  __shared__ float s_w[kSplits];

  if (d < kSplits) s_lse[d] = part_lse[q_h * kSplits + d];
  __syncthreads();

  if (d == 0) {
    float sink = attn_sinks[q_h];
    float mx = sink;
    for (int s = 0; s < kSplits; ++s) mx = fmaxf(mx, s_lse[s]);
    float sum_w = expf(sink - mx);  // Sink absorbs probability mass, dropped from V sum!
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
    if (s_w[s] > 0.0f) {
      acc += s_w[s] * part_out[(q_h * kSplits + s) * 64 + d];
    }
  }
  attn_out_f32[q_h * 64 + d] = acc;
}

// GptOssTopKRouter: linear(x, W, b) -> Top-4 logits -> softmax(top4_logits)
__global__ void GptOssRouterTop4F16Kernel(const __half* __restrict__ h_norm,
                                          const __half* __restrict__ router_w,
                                          const float* __restrict__ router_b,
                                          int* __restrict__ out_ids,
                                          float* __restrict__ out_weights,
                                          int hidden, int n_experts) {
  __shared__ float s_x[3072];
  __shared__ float s_logits[128];

  int tid = threadIdx.x;
  for (int i = tid; i < hidden; i += blockDim.x) s_x[i] = __half2float(h_norm[i]);
  __syncthreads();

  int warp_id = tid >> 5;
  int lane = tid & 31;
  for (int e = warp_id; e < n_experts; e += 8) {
    const __half* w_row = router_w + static_cast<size_t>(e) * hidden;
    float acc = 0.0f;
    for (int i = lane * 4; i < hidden; i += 128) {
      acc += __half2float(w_row[i + 0]) * s_x[i + 0] +
             __half2float(w_row[i + 1]) * s_x[i + 1] +
             __half2float(w_row[i + 2]) * s_x[i + 2] +
             __half2float(w_row[i + 3]) * s_x[i + 3];
    }
    acc = WarpReduceSum(acc);
    if (lane == 0) s_logits[e] = acc + router_b[e];
  }
  __syncthreads();

  if (tid == 0) {
    int best_id[kTopK];
    float best_v[kTopK];
    for (int k = 0; k < kTopK; ++k) {
      int bi = 0;
      float bv = -1e30f;
      for (int e = 0; e < n_experts; ++e) {
        if (s_logits[e] > bv) {
          bv = s_logits[e];
          bi = e;
        }
      }
      best_id[k] = bi;
      best_v[k] = bv;
      s_logits[bi] = -1e35f;
    }
    float mx = best_v[0];
    for (int k = 1; k < kTopK; ++k) mx = fmaxf(mx, best_v[k]);
    float sum_e = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
      best_v[k] = expf(best_v[k] - mx);
      sum_e += best_v[k];
    }
    float inv_s = 1.0f / sum_e;
    for (int k = 0; k < kTopK; ++k) {
      out_ids[k] = best_id[k];
      out_weights[k] = best_v[k] * inv_s;
    }
  }
}

__device__ __forceinline__ float DecodeDot4U8P12(uint8_t b0, uint8_t b1, int prefix,
                                                 float x0, float x1, float x2, float x3) {
  if (prefix == 1) {
    float w0 = static_cast<float>((static_cast<int>((b0 >> 0) & 3) << 1) - 3);
    float w1 = static_cast<float>((static_cast<int>((b0 >> 2) & 3) << 1) - 3);
    float w2 = static_cast<float>((static_cast<int>((b0 >> 4) & 3) << 1) - 3);
    float w3 = static_cast<float>((static_cast<int>((b0 >> 6) & 3) << 1) - 3);
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
  } else {
    int c0 = ((static_cast<int>((b0 >> 0) & 3) << 2) | static_cast<int>((b1 >> 0) & 3)) * 2 - 15;
    int c1 = ((static_cast<int>((b0 >> 2) & 3) << 2) | static_cast<int>((b1 >> 2) & 3)) * 2 - 15;
    int c2 = ((static_cast<int>((b0 >> 4) & 3) << 2) | static_cast<int>((b1 >> 4) & 3)) * 2 - 15;
    int c3 = ((static_cast<int>((b0 >> 6) & 3) << 2) | static_cast<int>((b1 >> 6) & 3)) * 2 - 15;
    return 0.25f * (c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3);
  }
}

// Fused Top-4 g=32 Gate + b_gate + Up + b_up + Clamped SwiGLU:
//   g = min(gate_raw + b_gate, limit);  u = clamp(up_raw + b_up, -limit, limit);
//   out = (u + 1.0) * g * sigmoid(alpha * g)
__global__ void MoeTop4G32FusedGateUpClampedSwigluF16Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const int* __restrict__ d_top4_ids,
    const __half* __restrict__ x_rot,
    __half* __restrict__ exp_mid,
    int exp_inter, int hidden, float alpha, float limit) {
  int k = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  int eid = d_top4_ids[k];
  DevExpertDesc desc = exp_table[layer_base_gid + eid];
  int prefix = desc.prefix;
  int ng = hidden >> 5;         // 90 groups of 32
  int row_packed = hidden >> 2; // 720 bytes = 180 u32 words per row
  int row_u32 = hidden >> 4;    // 180

  size_t bias_bytes = static_cast<size_t>(2 * exp_inter + hidden) * 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * ng * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const __half* b_gate = reinterpret_cast<const __half*>(desc.s0_pay);
  const __half* b_up   = reinterpret_cast<const __half*>(desc.s0_pay + static_cast<size_t>(exp_inter) * 2);
  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + bias_bytes);
  const uint8_t*  g_s0 = desc.s0_pay + bias_bytes + g_sc_bytes;
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + bias_bytes + g_sc_bytes + g_st_bytes);
  const uint8_t*  u_s0 = desc.s0_pay + bias_bytes + 2 * g_sc_bytes + g_st_bytes;

  const uint8_t* g_s1 = (prefix >= 2) ? desc.s1_pay : nullptr;
  const uint8_t* u_s1 = (prefix >= 2) ? (desc.s1_pay + g_st_bytes) : nullptr;

  const uint32_t* gr0 = reinterpret_cast<const uint32_t*>(g_s0 + static_cast<size_t>(row) * row_packed);
  const uint32_t* ur0 = reinterpret_cast<const uint32_t*>(u_s0 + static_cast<size_t>(row) * row_packed);
  const uint32_t* gr1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(g_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* ur1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(u_s1 + static_cast<size_t>(row) * row_packed) : nullptr;

  float acc_g = 0.0f;
  float acc_u = 0.0f;

  // Each iteration covers 16 g=32 groups (512 weights = 32 uint32 words, 2 lanes per group)
  for (int g0 = 0; g0 < ng; g0 += 16) {
    float gs_lane = (lane < 16 && (g0 + lane) < ng)
                        ? __half2float(__ushort_as_half(__ldg(g_sc + static_cast<size_t>(row) * ng + g0 + lane)))
                        : 0.0f;
    float us_lane = (lane < 16 && (g0 + lane) < ng)
                        ? __half2float(__ushort_as_half(__ldg(u_sc + static_cast<size_t>(row) * ng + g0 + lane)))
                        : 0.0f;
    int sub_g = lane >> 1;
    float gs = __shfl_sync(0xffffffffu, gs_lane, sub_g);
    float us = __shfl_sync(0xffffffffu, us_lane, sub_g);

    int word_idx = g0 * 2 + lane;
    if (word_idx < row_u32) {
      uint32_t gw0 = __ldg(gr0 + word_idx);
      uint32_t uw0 = __ldg(ur0 + word_idx);
      uint32_t gw1 = (prefix >= 2) ? __ldg(gr1 + word_idx) : 0u;
      uint32_t uw1 = (prefix >= 2) ? __ldg(ur1 + word_idx) : 0u;
      const __half* xp = x_rot + word_idx * 16;
      float g_sum = 0.0f, u_sum = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __half2float(xp[j * 4 + 0]);
        float x1 = __half2float(xp[j * 4 + 1]);
        float x2 = __half2float(xp[j * 4 + 2]);
        float x3 = __half2float(xp[j * 4 + 3]);
        g_sum += DecodeDot4U8P12((gw0 >> (j * 8)) & 0xff, (gw1 >> (j * 8)) & 0xff, prefix, x0, x1, x2, x3);
        u_sum += DecodeDot4U8P12((uw0 >> (j * 8)) & 0xff, (uw1 >> (j * 8)) & 0xff, prefix, x0, x1, x2, x3);
      }
      acc_g += g_sum * gs;
      acc_u += u_sum * us;
    }
  }

  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    float g = fminf(acc_g + __half2float(b_gate[row]), limit);
    float u = fminf(fmaxf(acc_u + __half2float(b_up[row]), -limit), limit);
    float glu = g / (1.0f + expf(-alpha * g));
    exp_mid[k * exp_inter + row] = __float2half((u + 1.0f) * glu);
  }
}

// Fused Top-4 g=32 Down + b_down weighted sum accumulated directly into FP32 hidden_inout
__global__ void MoeTop4G32DownWeightedAccumF32Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const int* __restrict__ d_top4_ids,
    const float* __restrict__ d_top4_weights,
    const __half* __restrict__ exp_mid_rot,
    float* __restrict__ hidden_inout,
    int hidden, int exp_inter) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= hidden) return;

  int ng_g = hidden >> 5;
  int ng_d = exp_inter >> 5;
  int row_packed_d = exp_inter >> 2;
  int row_u32_d = exp_inter >> 4;
  size_t bias_bytes = static_cast<size_t>(2 * exp_inter + hidden) * 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * ng_g * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * ng_d * 2;
  size_t d_base_s0 = bias_bytes + 2 * (g_sc_bytes + g_st_bytes);

  float total_out = 0.0f;
  for (int k = 0; k < kTopK; ++k) {
    int eid = d_top4_ids[k];
    float w_k = d_top4_weights[k];
    DevExpertDesc desc = exp_table[layer_base_gid + eid];
    int prefix = desc.prefix;

    const __half* b_down = reinterpret_cast<const __half*>(desc.s0_pay + static_cast<size_t>(2 * exp_inter) * 2);
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + d_base_s0);
    const uint8_t*  d_s0 = desc.s0_pay + d_base_s0 + d_sc_bytes;
    const uint8_t*  d_s1 = (prefix >= 2) ? (desc.s1_pay + 2 * g_st_bytes) : nullptr;

    const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(d_s0 + static_cast<size_t>(row) * row_packed_d);
    const uint32_t* dr1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(d_s1 + static_cast<size_t>(row) * row_packed_d) : nullptr;
    const __half* xk = exp_mid_rot + k * exp_inter;

    float acc_k = 0.0f;
    for (int g0 = 0; g0 < ng_d; g0 += 16) {
      float ds_lane = (lane < 16 && (g0 + lane) < ng_d)
                          ? __half2float(__ushort_as_half(__ldg(d_sc + static_cast<size_t>(row) * ng_d + g0 + lane)))
                          : 0.0f;
      float ds = __shfl_sync(0xffffffffu, ds_lane, lane >> 1);
      int word_idx = g0 * 2 + lane;
      if (word_idx < row_u32_d) {
        uint32_t dw0 = __ldg(dr0 + word_idx);
        uint32_t dw1 = (prefix >= 2) ? __ldg(dr1 + word_idx) : 0u;
        const __half* xp = xk + word_idx * 16;
        float d_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float x0 = __half2float(xp[j * 4 + 0]);
          float x1 = __half2float(xp[j * 4 + 1]);
          float x2 = __half2float(xp[j * 4 + 2]);
          float x3 = __half2float(xp[j * 4 + 3]);
          d_sum += DecodeDot4U8P12((dw0 >> (j * 8)) & 0xff, (dw1 >> (j * 8)) & 0xff, prefix, x0, x1, x2, x3);
        }
        acc_k += d_sum * ds;
      }
    }
    acc_k = WarpReduceSum(acc_k);
    if (lane == 0) {
      total_out += w_k * (acc_k + __half2float(b_down[row]));
    }
  }

  if (lane == 0) {
    hidden_inout[row] += total_out;
  }
}

__global__ void ArgmaxF16Kernel(const __half* __restrict__ logits, int vocab, int* __restrict__ out_tok) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = threadIdx.x;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = tid; i < vocab; i += blockDim.x) {
    float v = __half2float(logits[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (s_val[tid + s] > s_val[tid]) {
        s_val[tid] = s_val[tid + s];
        s_idx[tid] = s_idx[tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_tok = s_idx[0];
}

__global__ void TargetNllF16Kernel(const __half* __restrict__ logits, int vocab, int target_id,
                                   float* __restrict__ out_nll) {
  __shared__ float s_buf[256];
  int tid = threadIdx.x;
  float mx = -1e30f;
  for (int i = tid; i < vocab; i += blockDim.x) {
    mx = fmaxf(mx, __half2float(logits[i]));
  }
  s_buf[tid] = mx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
    __syncthreads();
  }
  float g_max = s_buf[0];

  float sum_e = 0.0f;
  for (int i = tid; i < vocab; i += blockDim.x) {
    sum_e += expf(__half2float(logits[i]) - g_max);
  }
  s_buf[tid] = sum_e;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_buf[tid] += s_buf[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    float lse = g_max + logf(s_buf[0]);
    *out_nll = lse - __half2float(logits[target_id]);
  }
}

// ========================== LFRU EXPERT TIER MANAGER ==========================

struct LfruStats {
  uint64_t total_activations = 0;
  uint64_t vram_hits = 0;
  uint64_t vram_misses = 0;
  uint64_t sync_stalls = 0;
  uint64_t bg_promotions = 0;
  uint64_t evictions = 0;
  std::atomic<uint64_t> odirect_reads{0};
  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> crc32c_verified{0};
  std::atomic<uint64_t> integrity_fallbacks{0};
  uint64_t prefix_counts[4] = {0, 0, 0, 0};

  void Reset() {
    total_activations = vram_hits = vram_misses = sync_stalls = bg_promotions = evictions = 0;
    odirect_reads.store(0);
    odirect_bytes.store(0);
    crc32c_verified.store(0);
    integrity_fallbacks.store(0);
    for (int i = 0; i < 4; ++i) prefix_counts[i] = 0;
  }
};

struct BgReadyCommit {
  int gid;
  int slot;
  uint8_t* d_slot;
};

class SmallPcGptOssManager {
 public:
  std::string mode;
  int total_experts = 0;
  int prog_p2_ranks = 2;  // In paged_prog_p1_p2: ranks 0..prog_p2_ranks-1 require p2
  size_t s0_pkt = 0, s1_pkt = 0;
  size_t s0_pay = 0, s1_pay = 0;
  harpq::platform::DirectFile fd_s0 = harpq::platform::InvalidDirectFile();
  harpq::platform::DirectFile fd_s1 = harpq::platform::InvalidDirectFile();

  uint8_t* d_base_s0 = nullptr;
  uint8_t* d_base_s1 = nullptr;
  uint8_t* d_pool = nullptr;
  uint8_t* d_pool_s1 = nullptr;  // Used by paged_prog_p1_p2 split s0/s1 pools
  size_t slot_stride = 0;
  int max_slots = 0;
  int max_slots_s1 = 0;

  DevExpertDesc* h_table = nullptr;
  DevExpertDesc* d_table = nullptr;

  std::vector<int> exp_to_slot;
  std::vector<int> slot_to_exp;
  std::vector<int> exp_to_slot_s1;
  std::vector<int> slot_to_exp_s1;
  std::vector<uint32_t> freq;
  std::vector<uint64_t> last_seen;
  std::vector<uint8_t> slot_busy;
  uint64_t tick = 0;

  static constexpr int kWorkers = 4;  // Matches topK=4 -> 1 dedicated pinned worker per miss!
  uint8_t* stage_buf[kWorkers] = {nullptr};
  size_t stage_cap = 0;

  cudaStream_t bg_stream = nullptr;
  std::mutex bg_mu;
  std::vector<int> bg_queue;
  std::vector<BgReadyCommit> bg_commits;
  std::atomic<bool> bg_stop{false};
  std::thread bg_thread;

  int tamper_gid = -1;
  int tamper_stage = -1;

  LfruStats stats;
  size_t vram_bytes_allocated = 0;

  double LfruScore(int gid) const {
    double age = static_cast<double>(tick - last_seen[gid]);
    return static_cast<double>(freq[gid]) / (1.0 + 0.05 * age);
  }

  int PickBgVictimSlotLocked(int incoming_gid) {
    for (int s = 0; s < max_slots; ++s) {
      if (slot_to_exp[s] < 0 && !slot_busy[s]) return s;
    }
    int best_s = -1;
    double best_sc = 1e30;
    for (int s = 0; s < max_slots; ++s) {
      if (slot_busy[s]) continue;
      int cand = slot_to_exp[s];
      if (cand >= 0 && tick > last_seen[cand] + 2) {
        double sc = LfruScore(cand);
        if (sc < best_sc) {
          best_sc = sc;
          best_s = s;
        }
      }
    }
    if (best_s < 0) return -1;
    if (LfruScore(incoming_gid) <= best_sc) return -1;
    return best_s;
  }

  bool ReadVerifyExpertPacket(harpq::platform::DirectFile fd, int stage, int gid, size_t pkt_bytes, size_t pay_bytes,
                              uint8_t* aligned_buf) {
    uint64_t off = static_cast<uint64_t>(gid) * static_cast<uint64_t>(pkt_bytes);
    PreadAllAligned(fd, aligned_buf, pkt_bytes, off);
    stats.odirect_reads.fetch_add(1, std::memory_order_relaxed);
    stats.odirect_bytes.fetch_add(pkt_bytes, std::memory_order_relaxed);

    if (gid == tamper_gid && stage == tamper_stage) {
      aligned_buf[64 + 17] ^= 0x01;
    }

    ExpertPktHeader hdr;
    std::memcpy(&hdr, aligned_buf, sizeof(hdr));
    char exp_magic[4] = {'H', 'Q', 'E', static_cast<char>('0' + stage)};
    if (std::memcmp(hdr.magic, exp_magic, 4) != 0 || hdr.gid != static_cast<uint32_t>(gid) ||
        hdr.payload_bytes != pay_bytes) {
      return false;
    }
    uint32_t crc = ComputeCrc32c(aligned_buf + 64, pay_bytes);
    if (crc != hdr.crc32c) return false;
    stats.crc32c_verified.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  void Init(const std::string& pack_dir, const std::string& run_mode, size_t vram_expert_mb,
            int n_total, size_t pkt0, size_t pkt1, size_t pay0, size_t pay1, int p2_ranks) {
    mode = run_mode;
    total_experts = n_total;
    prog_p2_ranks = std::max(0, std::min(kTopK, p2_ranks));
    s0_pkt = pkt0; s1_pkt = pkt1;
    s0_pay = pay0; s1_pay = pay1;

    fd_s0 = harpq::platform::OpenDirectReadOnly(pack_dir + "/experts_s0.bin");
    if (!harpq::platform::IsValidDirectFile(fd_s0)) {
      std::fprintf(stderr, "Failed to open Direct I/O %s/experts_s0.bin (err=%d)\n",
                   pack_dir.c_str(), harpq::platform::LastIoErrorCode());
      std::exit(1);
    }
    bool need_s1 = (mode != "resident_p1" && mode != "paged_p1");
    fd_s1 = harpq::platform::OpenDirectReadOnly(pack_dir + "/experts_s1.bin");
    if (need_s1 && !harpq::platform::IsValidDirectFile(fd_s1)) {
      std::fprintf(stderr, "Failed to open Direct I/O %s/experts_s1.bin for mode=%s (err=%d)\n",
                   pack_dir.c_str(), mode.c_str(), harpq::platform::LastIoErrorCode());
      std::exit(1);
    }

    // Only 4 pinned staging buffers (~56 MB total -> keeps Host RSS tiny!)
    stage_cap = AlignUp(s0_pkt + s1_pkt, kAlign);
    for (int w = 0; w < kWorkers; ++w) {
      void* p = harpq::platform::AlignedAlloc(kAlign, stage_cap);
      if (!p) std::exit(1);
      CUDA_CHECK(cudaHostRegister(p, stage_cap, cudaHostRegisterDefault));
      stage_buf[w] = static_cast<uint8_t*>(p);
    }

    CUDA_CHECK(cudaHostAlloc(&h_table, sizeof(DevExpertDesc) * total_experts, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_table, sizeof(DevExpertDesc) * total_experts));
    vram_bytes_allocated += sizeof(DevExpertDesc) * total_experts;
    std::memset(h_table, 0, sizeof(DevExpertDesc) * total_experts);

    exp_to_slot.assign(total_experts, -1);
    exp_to_slot_s1.assign(total_experts, -1);
    freq.assign(total_experts, 0);
    last_seen.assign(total_experts, 0);

    auto load_all_stage_parallel = [&](harpq::platform::DirectFile fd, int stage, size_t pkt, size_t pay, uint8_t* d_dst) {
      std::atomic<int> next_gid{0};
      std::vector<std::thread> ths;
      for (int w = 0; w < kWorkers; ++w) {
        ths.emplace_back([&, w]() {
          cudaStream_t st;
          CUDA_CHECK(cudaStreamCreate(&st));
          uint8_t* buf = stage_buf[w];
          while (true) {
            int g = next_gid.fetch_add(1);
            if (g >= total_experts) break;
            if (!ReadVerifyExpertPacket(fd, stage, g, pkt, pay, buf)) {
              std::fprintf(stderr, "CRC32C mismatch at boot stage=%d gid=%d!\n", stage, g);
              std::exit(1);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(g) * pay, buf + 64, pay,
                                       cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
          }
          CUDA_CHECK(cudaStreamDestroy(st));
        });
      }
      for (auto& t : ths) t.join();
    };

    size_t budget_bytes = vram_expert_mb * 1024ULL * 1024ULL;
    size_t all_s0_bytes = static_cast<size_t>(total_experts) * s0_pay;
    size_t all_s1_bytes = static_cast<size_t>(total_experts) * s1_pay;

    if (mode == "resident_p1") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      vram_bytes_allocated += all_s0_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay, nullptr, 1, 0};
      }
    } else if (mode == "resident_p2") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      CUDA_CHECK(cudaMalloc(&d_base_s1, all_s1_bytes));
      vram_bytes_allocated += all_s0_bytes + all_s1_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      load_all_stage_parallel(fd_s1, 1, s1_pkt, s1_pay, d_base_s1);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay,
                      d_base_s1 + static_cast<size_t>(g) * s1_pay, 2, 0};
      }
    } else if (mode == "prog_p1_hot_p2") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      vram_bytes_allocated += all_s0_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      size_t rem = (budget_bytes > all_s0_bytes) ? (budget_bytes - all_s0_bytes) : (512ULL << 20);
      slot_stride = s1_pay;
      max_slots = std::min(total_experts, std::max(32, static_cast<int>(rem / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
      slot_busy.assign(max_slots, 0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay, nullptr, 1, 0};
      }
      CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream, cudaStreamNonBlocking));
      bg_thread = std::thread(&SmallPcGptOssManager::BgPromoteLoop, this);
    } else if (mode == "paged_p1" || mode == "paged_p2") {
      slot_stride = (mode == "paged_p1") ? s0_pay : (s0_pay + s1_pay);
      max_slots = std::min(total_experts, std::max(16, static_cast<int>(budget_bytes / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
    } else if (mode == "paged_prog_p1_p2") {
      // Split VRAM pool: 62% for s0 base experts, 38% for hot/top-rank s1 refinements!
      size_t b0 = static_cast<size_t>(budget_bytes * 0.62);
      size_t b1 = budget_bytes - b0;
      slot_stride = s0_pay;
      max_slots = std::min(total_experts, std::max(16, static_cast<int>(b0 / s0_pay)));
      max_slots_s1 = std::min(total_experts, std::max(16, static_cast<int>(b1 / s1_pay)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * s0_pay));
      CUDA_CHECK(cudaMalloc(&d_pool_s1, static_cast<size_t>(max_slots_s1) * s1_pay));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * s0_pay +
                              static_cast<size_t>(max_slots_s1) * s1_pay;
      slot_to_exp.assign(max_slots, -1);
      slot_to_exp_s1.assign(max_slots_s1, -1);
    } else {
      std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
      std::exit(1);
    }

    CUDA_CHECK(cudaMemcpy(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                          cudaMemcpyHostToDevice));
  }

  void BgPromoteLoop() {
    uint8_t* buf = stage_buf[kWorkers - 1];
    while (!bg_stop.load()) {
      int gid = -1, slot = -1;
      {
        std::lock_guard<std::mutex> lk(bg_mu);
        while (!bg_queue.empty()) {
          int cand = bg_queue.back();
          bg_queue.pop_back();
          if (exp_to_slot[cand] >= 0) continue;
          int s = PickBgVictimSlotLocked(cand);
          if (s >= 0) {
            gid = cand;
            slot = s;
            int prev = slot_to_exp[s];
            slot_busy[s] = 1;
            if (prev >= 0) {
              exp_to_slot[prev] = -1;
              slot_to_exp[s] = -1;
              h_table[prev].s1_pay = nullptr;
              h_table[prev].prefix = 1;
              stats.evictions++;
            }
            break;
          }
        }
      }
      if (gid < 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        continue;
      }
      if (!ReadVerifyExpertPacket(fd_s1, 1, gid, s1_pkt, s1_pay, buf)) {
        stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(bg_mu);
        slot_busy[slot] = 0;
        continue;
      }
      uint8_t* d_slot = d_pool + static_cast<size_t>(slot) * slot_stride;
      CUDA_CHECK(cudaMemcpyAsync(d_slot, buf + 64, s1_pay, cudaMemcpyHostToDevice, bg_stream));
      CUDA_CHECK(cudaStreamSynchronize(bg_stream));
      {
        std::lock_guard<std::mutex> lk(bg_mu);
        bg_commits.push_back({gid, slot, d_slot});
      }
    }
  }

  void ApplyReadyBgCommits(cudaStream_t stream) {
    std::vector<BgReadyCommit> local;
    {
      std::lock_guard<std::mutex> lk(bg_mu);
      if (bg_commits.empty()) return;
      local.swap(bg_commits);
      for (const auto& c : local) {
        slot_to_exp[c.slot] = c.gid;
        exp_to_slot[c.gid] = c.slot;
        slot_busy[c.slot] = 0;
        h_table[c.gid].s1_pay = c.d_slot;
        h_table[c.gid].prefix = 2;
        stats.bg_promotions++;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                               cudaMemcpyHostToDevice, stream));
  }

  int AllocLfruSlot(std::vector<int>& s2e, std::vector<int>& e2s, int n_slots,
                    int layer_base_gid, const int* top4_ids, bool is_s1_pool, cudaStream_t stream) {
    for (int s = 0; s < n_slots; ++s) {
      if (s2e[s] < 0) return s;
    }
    int slot = -1;
    double best_sc = 1e30;
    for (int s = 0; s < n_slots; ++s) {
      int cand = s2e[s];
      bool in_cur = false;
      for (int k = 0; k < kTopK; ++k) {
        if (cand == layer_base_gid + top4_ids[k]) { in_cur = true; break; }
      }
      if (in_cur) continue;
      double sc = LfruScore(cand);
      if (sc < best_sc) { best_sc = sc; slot = s; }
    }
    int prev = s2e[slot];
    e2s[prev] = -1;
    if (is_s1_pool) {
      h_table[prev].s1_pay = nullptr;
      if (h_table[prev].s0_pay != nullptr) h_table[prev].prefix = 1;
    } else {
      h_table[prev] = {nullptr, nullptr, 0, 0};
      // If prev also held an s1 slot in split mode, free that too so no orphan s1 remains!
      if (mode == "paged_prog_p1_p2" && exp_to_slot_s1[prev] >= 0) {
        slot_to_exp_s1[exp_to_slot_s1[prev]] = -1;
        exp_to_slot_s1[prev] = -1;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_table + prev, h_table + prev, sizeof(DevExpertDesc),
                               cudaMemcpyHostToDevice, stream));
    stats.evictions++;
    return slot;
  }

  void EnsureTop4Paged(int layer_base_gid, const int* top4_ids, cudaStream_t stream) {
    tick++;
    if (mode == "paged_prog_p1_p2") {
      EnsureTop4PagedProg(layer_base_gid, top4_ids, stream);
      return;
    }

    int misses[kTopK];
    int miss_slots[kTopK];
    int n_miss = 0;

    for (int k = 0; k < kTopK; ++k) {
      int gid = layer_base_gid + top4_ids[k];
      stats.total_activations++;
      freq[gid]++;
      last_seen[gid] = tick;
      if (exp_to_slot[gid] >= 0) {
        stats.vram_hits++;
        stats.prefix_counts[h_table[gid].prefix]++;
      } else {
        stats.vram_misses++;
        misses[n_miss++] = gid;
      }
    }
    if (n_miss == 0) return;

    stats.sync_stalls += n_miss;
    for (int m = 0; m < n_miss; ++m) {
      int gid = misses[m];
      int slot = AllocLfruSlot(slot_to_exp, exp_to_slot, max_slots, layer_base_gid, top4_ids, false, stream);
      slot_to_exp[slot] = gid;
      exp_to_slot[gid] = slot;
      miss_slots[m] = slot;
    }

    bool want_p2 = (mode == "paged_p2");
    int ok_s1[kTopK] = {0, 0, 0, 0};
    std::vector<std::thread> ths;
    for (int m = 0; m < n_miss; ++m) {
      ths.emplace_back([&, m]() {
        int gid = misses[m];
        uint8_t* b0 = stage_buf[m];
        if (!ReadVerifyExpertPacket(fd_s0, 0, gid, s0_pkt, s0_pay, b0)) {
          std::fprintf(stderr, "FATAL: base stage-0 CRC32C error on gid=%d!\n", gid);
          std::exit(1);
        }
        if (want_p2) {
          uint8_t* b1 = b0 + AlignUp(s0_pkt, kAlign);
          ok_s1[m] = ReadVerifyExpertPacket(fd_s1, 1, gid, s1_pkt, s1_pay, b1) ? 1 : 0;
        }
      });
    }
    for (auto& t : ths) t.join();

    for (int m = 0; m < n_miss; ++m) {
      int gid = misses[m];
      int slot = miss_slots[m];
      uint8_t* d_slot = d_pool + static_cast<size_t>(slot) * slot_stride;
      uint8_t* b0 = stage_buf[m];
      CUDA_CHECK(cudaMemcpyAsync(d_slot, b0 + 64, s0_pay, cudaMemcpyHostToDevice, stream));
      if (want_p2 && ok_s1[m]) {
        uint8_t* b1 = b0 + AlignUp(s0_pkt, kAlign);
        CUDA_CHECK(cudaMemcpyAsync(d_slot + s0_pay, b1 + 64, s1_pay, cudaMemcpyHostToDevice, stream));
        h_table[gid] = {d_slot, d_slot + s0_pay, 2, 0};
      } else {
        if (want_p2 && !ok_s1[m]) stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        h_table[gid] = {d_slot, nullptr, 1, 0};
      }
      stats.prefix_counts[h_table[gid].prefix]++;
      CUDA_CHECK(cudaMemcpyAsync(d_table + gid, h_table + gid, sizeof(DevExpertDesc),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  // Split-pool progressive paging: all active experts ensure s0; ranks < prog_p2_ranks also ensure s1!
  // Rank >= prog_p2_ranks execute at p2 for FREE if s1 is already hot in VRAM, else p1 with ZERO s1 I/O!
  void EnsureTop4PagedProg(int layer_base_gid, const int* top4_ids, cudaStream_t stream) {
    struct FetchJob {
      int gid;
      bool need_s0;
      bool need_s1;
      int slot_s0;
      int slot_s1;
    };
    FetchJob jobs[kTopK];
    int n_jobs = 0;

    for (int k = 0; k < kTopK; ++k) {
      int gid = layer_base_gid + top4_ids[k];
      stats.total_activations++;
      freq[gid]++;
      last_seen[gid] = tick;
      bool has_s0 = (exp_to_slot[gid] >= 0);
      bool has_s1 = (exp_to_slot_s1[gid] >= 0);
      bool want_s1 = (k < prog_p2_ranks);
      bool need_s0 = !has_s0;
      bool need_s1 = (want_s1 && !has_s1);
      if (!need_s0 && !need_s1) {
        stats.vram_hits++;
        stats.prefix_counts[h_table[gid].prefix]++;
      } else {
        stats.vram_misses++;
        jobs[n_jobs++] = {gid, need_s0, need_s1, exp_to_slot[gid], exp_to_slot_s1[gid]};
      }
    }
    if (n_jobs == 0) return;

    stats.sync_stalls += n_jobs;
    for (int m = 0; m < n_jobs; ++m) {
      int gid = jobs[m].gid;
      if (jobs[m].need_s0) {
        int s0 = AllocLfruSlot(slot_to_exp, exp_to_slot, max_slots, layer_base_gid, top4_ids, false, stream);
        slot_to_exp[s0] = gid;
        exp_to_slot[gid] = s0;
        jobs[m].slot_s0 = s0;
      }
      if (jobs[m].need_s1) {
        int s1 = AllocLfruSlot(slot_to_exp_s1, exp_to_slot_s1, max_slots_s1, layer_base_gid, top4_ids, true, stream);
        slot_to_exp_s1[s1] = gid;
        exp_to_slot_s1[gid] = s1;
        jobs[m].slot_s1 = s1;
      }
    }

    int ok_s1[kTopK] = {0, 0, 0, 0};
    std::vector<std::thread> ths;
    for (int m = 0; m < n_jobs; ++m) {
      ths.emplace_back([&, m]() {
        uint8_t* b0 = stage_buf[m];
        if (jobs[m].need_s0) {
          if (!ReadVerifyExpertPacket(fd_s0, 0, jobs[m].gid, s0_pkt, s0_pay, b0)) {
            std::fprintf(stderr, "FATAL: base stage-0 CRC32C error on gid=%d!\n", jobs[m].gid);
            std::exit(1);
          }
        }
        if (jobs[m].need_s1) {
          uint8_t* b1 = b0 + AlignUp(s0_pkt, kAlign);
          ok_s1[m] = ReadVerifyExpertPacket(fd_s1, 1, jobs[m].gid, s1_pkt, s1_pay, b1) ? 1 : 0;
        }
      });
    }
    for (auto& t : ths) t.join();

    for (int m = 0; m < n_jobs; ++m) {
      int gid = jobs[m].gid;
      uint8_t* b0 = stage_buf[m];
      if (jobs[m].need_s0) {
        uint8_t* d0 = d_pool + static_cast<size_t>(jobs[m].slot_s0) * s0_pay;
        CUDA_CHECK(cudaMemcpyAsync(d0, b0 + 64, s0_pay, cudaMemcpyHostToDevice, stream));
        h_table[gid].s0_pay = d0;
        if (h_table[gid].prefix == 0) h_table[gid].prefix = 1;
      }
      if (jobs[m].need_s1) {
        if (ok_s1[m]) {
          uint8_t* b1 = b0 + AlignUp(s0_pkt, kAlign);
          uint8_t* d1 = d_pool_s1 + static_cast<size_t>(jobs[m].slot_s1) * s1_pay;
          CUDA_CHECK(cudaMemcpyAsync(d1, b1 + 64, s1_pay, cudaMemcpyHostToDevice, stream));
          h_table[gid].s1_pay = d1;
          h_table[gid].prefix = 2;
        } else {
          stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
          slot_to_exp_s1[jobs[m].slot_s1] = -1;
          exp_to_slot_s1[gid] = -1;
          h_table[gid].s1_pay = nullptr;
          h_table[gid].prefix = 1;
        }
      }
      stats.prefix_counts[h_table[gid].prefix]++;
      CUDA_CHECK(cudaMemcpyAsync(d_table + gid, h_table + gid, sizeof(DevExpertDesc),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  void ObserveTokenTraceAsync(const int* all_layer_top4, int n_layers, int n_experts, cudaStream_t stream) {
    tick++;
    {
      std::lock_guard<std::mutex> lk(bg_mu);
      for (int l = 0; l < n_layers; ++l) {
        for (int k = 0; k < kTopK; ++k) {
          int gid = l * n_experts + all_layer_top4[l * kTopK + k];
          stats.total_activations++;
          freq[gid]++;
          last_seen[gid] = tick;
          int cur_p = h_table[gid].prefix;
          stats.prefix_counts[cur_p]++;
          if (cur_p == 2) {
            stats.vram_hits++;
          } else {
            stats.vram_misses++;
            if (bg_queue.size() < 4096) bg_queue.push_back(gid);
          }
        }
      }
    }
    ApplyReadyBgCommits(stream);
  }

  void DrainBgPromotions(cudaStream_t stream) {
    if (mode != "prog_p1_hot_p2") return;
    for (int iter = 0; iter < 5000; ++iter) {
      ApplyReadyBgCommits(stream);
      bool empty = false;
      {
        std::lock_guard<std::mutex> lk(bg_mu);
        empty = bg_queue.empty() && bg_commits.empty();
      }
      if (empty) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ApplyReadyBgCommits(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  void Shutdown() {
    bg_stop.store(true);
    if (bg_thread.joinable()) bg_thread.join();
    if (bg_stream) cudaStreamDestroy(bg_stream);
    if (d_base_s0) cudaFree(d_base_s0);
    if (d_base_s1) cudaFree(d_base_s1);
    if (d_pool) cudaFree(d_pool);
    if (d_pool_s1) cudaFree(d_pool_s1);
    if (d_table) cudaFree(d_table);
    if (h_table) cudaFreeHost(h_table);
    for (int w = 0; w < kWorkers; ++w) {
      if (stage_buf[w]) {
        cudaHostUnregister(stage_buf[w]);
        harpq::platform::AlignedFree(stage_buf[w]);
      }
    }
    harpq::platform::CloseDirectFile(fd_s0);
    harpq::platform::CloseDirectFile(fd_s1);
  }
};

SymmetricGemvDeviceView MakeViewG32(uint64_t orig_rows, uint64_t pad_rows,
                                    uint64_t orig_cols, uint64_t pad_cols,
                                    const int8_t* d_signs,
                                    const uint16_t* sc, const uint8_t* s0, const uint8_t* s1,
                                    const uint8_t* s2, size_t n_stages) {
  SymmetricGemvDeviceView v{};
  v.original_rows = orig_rows;
  v.original_columns = orig_cols;
  v.padded_rows = pad_rows;
  v.padded_columns = pad_cols;
  v.group_size = 32;
  v.rotated = true;
  v.rht_signs = d_signs;
  v.stage_count = n_stages;
  uint64_t sc_cnt = pad_rows * (pad_cols / 32);
  uint64_t st_bytes = pad_rows * (pad_cols / 4);
  v.stages[0] = {s0, st_bytes, sc, sc_cnt};
  if (n_stages >= 2) v.stages[1] = {s1, st_bytes, nullptr, 0};
  if (n_stages >= 3) v.stages[2] = {s2, st_bytes, nullptr, 0};
  return v;
}

void BuildYarnRopeTables(int max_seq, int head_dim, double rope_theta, double rope_factor,
                         int orig_ctx, std::vector<float>& cos_out, std::vector<float>& sin_out) {
  int half_d = head_dim / 2;
  double attn_factor = (rope_factor <= 1.0) ? 1.0 : (0.1 * std::log(rope_factor) + 1.0);
  auto find_corr = [&](double num_rot) {
    return (head_dim * std::log(static_cast<double>(orig_ctx) / (num_rot * 2.0 * M_PI))) /
           (2.0 * std::log(rope_theta));
  };
  double low = std::max(find_corr(32.0), 0.0);
  double high = std::min(find_corr(1.0), static_cast<double>(head_dim - 1));
  if (low == high) high += 0.001;

  std::vector<double> inv_freq(half_d);
  for (int i = 0; i < half_d; ++i) {
    double pos_freq = std::pow(rope_theta, (2.0 * i) / static_cast<double>(head_dim));
    double inv_extrap = 1.0 / pos_freq;
    double inv_interp = 1.0 / (rope_factor * pos_freq);
    double ramp = std::max(0.0, std::min(1.0, (static_cast<double>(i) - low) / (high - low)));
    double extrap_f = 1.0 - ramp;
    inv_freq[i] = inv_interp * (1.0 - extrap_f) + inv_extrap * extrap_f;
  }

  cos_out.resize(static_cast<size_t>(max_seq) * half_d);
  sin_out.resize(static_cast<size_t>(max_seq) * half_d);
  for (int pos = 0; pos < max_seq; ++pos) {
    for (int i = 0; i < half_d; ++i) {
      double angle = static_cast<double>(pos) * inv_freq[i];
      cos_out[static_cast<size_t>(pos) * half_d + i] = static_cast<float>(std::cos(angle) * attn_factor);
      sin_out[static_cast<size_t>(pos) * half_d + i] = static_cast<float>(std::sin(angle) * attn_factor);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  std::string mode = "paged_p2";
  size_t vram_expert_mb = 6000;
  int max_seq = 2048;
  int gen_tokens = 64;
  int warmup_tokens = 8;
  int prog_p2_ranks = 2;
  bool test_tamper = false;
  bool eval_ppl = false;
  bool serve_stdio = false;
  std::string ppl_csv;
  std::string prompt_csv = "976,9029,328,10128,382";  // "The capital of France is"
  std::string out_json;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--vram-expert-mb" && i + 1 < argc) vram_expert_mb = std::stoull(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--warmup-tokens" && i + 1 < argc) warmup_tokens = std::stoi(argv[++i]);
    else if (a == "--prog-p2-ranks" && i + 1 < argc) prog_p2_ranks = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
    else if (a == "--eval-ppl-ids" && i + 1 < argc) { eval_ppl = true; ppl_csv = argv[++i]; }
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--test-tamper") test_tamper = true;
    else if (a == "--serve-stdio") serve_stdio = true;
  }
  if (pack_dir.empty()) {
    std::fprintf(stderr, "Usage: harpq_run_gptoss --pack-dir DIR [--mode ...] [--vram-expert-mb MB]\n");
    return 1;
  }

  std::vector<int> prompt_ids;
  {
    std::stringstream ss(prompt_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) prompt_ids.push_back(std::stoi(item));
    }
  }

  auto t_boot0 = std::chrono::steady_clock::now();

  // 0. Load RHT sign vector (4096 int8)
  int8_t* d_signs = nullptr;
  {
    std::ifstream sf(pack_dir + "/rht_signs_4096.bin", std::ios::binary);
    if (!sf) {
      std::fprintf(stderr, "Missing %s/rht_signs_4096.bin\n", pack_dir.c_str());
      return 1;
    }
    std::vector<int8_t> h_signs(4096);
    sf.read(reinterpret_cast<char*>(h_signs.data()), 4096);
    CUDA_CHECK(cudaMalloc(&d_signs, 4096));
    CUDA_CHECK(cudaMemcpy(d_signs, h_signs.data(), 4096, cudaMemcpyHostToDevice));
  }

  // 1. Open trunk_gptoss.bin & token_embd_f16.bin via Direct I/O
  harpq::platform::DirectFile fd_trunk = harpq::platform::OpenDirectReadOnly(pack_dir + "/trunk_gptoss.bin");
  harpq::platform::DirectFile fd_emb   = harpq::platform::OpenDirectReadOnly(pack_dir + "/token_embd_f16.bin");
  if (!harpq::platform::IsValidDirectFile(fd_trunk) || !harpq::platform::IsValidDirectFile(fd_emb)) {
    std::fprintf(stderr, "Failed to open trunk_gptoss.bin / token_embd_f16.bin (err=%d)\n",
                 harpq::platform::LastIoErrorCode());
    return 1;
  }

  void* hdr_raw = harpq::platform::AlignedAlloc(kAlign, kAlign);
  if (!hdr_raw) return 1;
  PreadAllAligned(fd_trunk, hdr_raw, kAlign, 0);
  TrunkHeader th;
  std::memcpy(&th, hdr_raw, sizeof(th));
  if (std::memcmp(th.magic, "HQGOE001", 8) != 0) {
    std::fprintf(stderr, "Bad trunk magic (expected HQGOE001)!\n");
    return 1;
  }
  std::vector<SectionEntry> secs(th.n_sections);
  std::memcpy(secs.data(), static_cast<uint8_t*>(hdr_raw) + 128, sizeof(SectionEntry) * th.n_sections);
  harpq::platform::AlignedFree(hdr_raw);

  // Load all 30 trunk sections (p3 6.5 bpw g=32 for attention & lm_head -> ~1.3 GB total for 120B!)
  std::vector<void*> d_secs(th.n_sections, nullptr);
  size_t trunk_vram_bytes = 0;
  uint64_t trunk_crc_ok = 0;
  size_t max_sec_bytes = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    max_sec_bytes = std::max(max_sec_bytes, AlignUp(secs[s].nbytes, kAlign));
  }
  void* tmp_sec = harpq::platform::AlignedAlloc(kAlign, max_sec_bytes);
  if (!tmp_sec) return 1;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    size_t read_sz = AlignUp(secs[s].nbytes, kAlign);
    PreadAllAligned(fd_trunk, tmp_sec, read_sz, static_cast<uint64_t>(secs[s].offset));
    uint32_t crc = ComputeCrc32c(tmp_sec, secs[s].nbytes);
    if (crc != secs[s].crc32c) {
      std::fprintf(stderr, "Trunk section %u CRC32C mismatch!\n", s);
      return 1;
    }
    trunk_crc_ok++;
    CUDA_CHECK(cudaMalloc(&d_secs[s], secs[s].nbytes));
    CUDA_CHECK(cudaMemcpy(d_secs[s], tmp_sec, secs[s].nbytes, cudaMemcpyHostToDevice));
    trunk_vram_bytes += secs[s].nbytes;
  }
  harpq::platform::AlignedFree(tmp_sec);
  harpq::platform::CloseDirectFile(fd_trunk);

  const int L = th.n_layers;
  const int H = th.hidden;
  const int HP = th.hidden_pad;
  const int Q = th.q_dim;
  const int KV = th.kv_dim;
  const int HD = th.head_dim;
  const int E = th.n_experts;
  const int EI = th.exp_inter;
  const int V = th.vocab;

  size_t bias_bytes = static_cast<size_t>(2 * EI + H) * 2;
  size_t g_sc_bytes = static_cast<size_t>(EI) * (H / kGroupSize) * 2;
  size_t g_st_bytes = static_cast<size_t>(EI) * (H / 4);
  size_t d_sc_bytes = static_cast<size_t>(H) * (EI / kGroupSize) * 2;
  size_t d_st_bytes = static_cast<size_t>(H) * (EI / 4);
  size_t exp_s0_pay = bias_bytes + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes + d_st_bytes;
  size_t exp_s1_pay = 2 * g_st_bytes + d_st_bytes;

  SmallPcGptOssManager mgr;
  mgr.Init(pack_dir, mode, vram_expert_mb, L * E,
           th.exp_s0_pkt, th.exp_s1_pkt, exp_s0_pay, exp_s1_pay, prog_p2_ranks);

  // 2. Precompute exact YaRN RoPE cos/sin tables [max_seq, HD/2]
  std::vector<float> h_cos, h_sin;
  BuildYarnRopeTables(max_seq, HD, th.rope_theta, th.rope_factor, th.rope_orig_ctx, h_cos, h_sin);
  float *d_rope_cos = nullptr, *d_rope_sin = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rope_cos, h_cos.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rope_sin, h_sin.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_rope_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rope_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

  // 3. Allocate FP16 KV cache + FP32 residual stream + compact scratchpads
  size_t kv_layer_elems = static_cast<size_t>(th.n_kv_heads) * max_seq * HD;
  __half *d_k_cache = nullptr, *d_v_cache = nullptr;
  CUDA_CHECK(cudaMalloc(&d_k_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));

  float *d_hidden = nullptr, *d_attn_out_f32 = nullptr, *d_attn_rot_f32 = nullptr, *d_o_out_f32 = nullptr;
  __half *d_emb_f16 = nullptr, *d_norm = nullptr, *d_rot_pad = nullptr, *d_rot_exact = nullptr;
  __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  __half *d_exp_mid = nullptr, *d_exp_mid_rot = nullptr, *d_logits = nullptr;
  float *d_part_out = nullptr, *d_part_lse = nullptr, *d_top4_w = nullptr;
  int *d_top4_ids = nullptr, *d_all_top4 = nullptr, *d_next_tok = nullptr;

  CUDA_CHECK(cudaMalloc(&d_hidden, H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_attn_out_f32, Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_attn_rot_f32, Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_o_out_f32, H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_emb_f16, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_norm, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot_pad, HP * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot_exact, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_k, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid, kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_rot, kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_part_out, th.n_heads * kSplits * HD * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, th.n_heads * kSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_top4_ids, kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_top4_w, kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_all_top4, L * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

  void* h_emb_row = harpq::platform::AlignedAlloc(kAlign, kEmbRowAlign);
  if (!h_emb_row) return 1;
  CUDA_CHECK(cudaHostRegister(h_emb_row, kEmbRowAlign, cudaHostRegisterDefault));

  int* h_top4_pinned = nullptr;
  int* h_all_top4_pinned = nullptr;
  int* h_next_tok_pinned = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_top4_pinned, kTopK * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_all_top4_pinned, L * kTopK * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_next_tok_pinned, sizeof(int), cudaHostAllocDefault));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // Prebuild SymmetricGemvDeviceView structs (g=32, RHT-32, p3=6.5 bpw for all trunk matrices!)
  std::vector<SymmetricGemvDeviceView> q_views(L), k_views(L), v_views(L), o_views(L);
  for (int l = 0; l < L; ++l) {
    q_views[l] = MakeViewG32(
        Q, Q, H, HP, d_signs,
        static_cast<const uint16_t*>(d_secs[10]) + static_cast<size_t>(l) * Q * (HP / 32),
        static_cast<const uint8_t*>(d_secs[11]) + static_cast<size_t>(l) * Q * (HP / 4),
        static_cast<const uint8_t*>(d_secs[12]) + static_cast<size_t>(l) * Q * (HP / 4),
        static_cast<const uint8_t*>(d_secs[13]) + static_cast<size_t>(l) * Q * (HP / 4), 3);
    k_views[l] = MakeViewG32(
        KV, KV, H, HP, d_signs,
        static_cast<const uint16_t*>(d_secs[14]) + static_cast<size_t>(l) * KV * (HP / 32),
        static_cast<const uint8_t*>(d_secs[15]) + static_cast<size_t>(l) * KV * (HP / 4),
        static_cast<const uint8_t*>(d_secs[16]) + static_cast<size_t>(l) * KV * (HP / 4),
        static_cast<const uint8_t*>(d_secs[17]) + static_cast<size_t>(l) * KV * (HP / 4), 3);
    v_views[l] = MakeViewG32(
        KV, KV, H, HP, d_signs,
        static_cast<const uint16_t*>(d_secs[18]) + static_cast<size_t>(l) * KV * (HP / 32),
        static_cast<const uint8_t*>(d_secs[19]) + static_cast<size_t>(l) * KV * (HP / 4),
        static_cast<const uint8_t*>(d_secs[20]) + static_cast<size_t>(l) * KV * (HP / 4),
        static_cast<const uint8_t*>(d_secs[21]) + static_cast<size_t>(l) * KV * (HP / 4), 3);
    o_views[l] = MakeViewG32(
        H, HP, Q, Q, d_signs,
        static_cast<const uint16_t*>(d_secs[22]) + static_cast<size_t>(l) * HP * (Q / 32),
        static_cast<const uint8_t*>(d_secs[23]) + static_cast<size_t>(l) * HP * (Q / 4),
        static_cast<const uint8_t*>(d_secs[24]) + static_cast<size_t>(l) * HP * (Q / 4),
        static_cast<const uint8_t*>(d_secs[25]) + static_cast<size_t>(l) * HP * (Q / 4), 3);
  }
  SymmetricGemvDeviceView lm_view = MakeViewG32(
      V, V, H, HP, d_signs,
      static_cast<const uint16_t*>(d_secs[26]),
      static_cast<const uint8_t*>(d_secs[27]),
      static_cast<const uint8_t*>(d_secs[28]),
      static_cast<const uint8_t*>(d_secs[29]), 3);

  auto t_boot1 = std::chrono::steady_clock::now();
  double boot_ms = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

  size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double vram_used_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double boot_rss_gb = ReadPeakRssGb();

  bool is_paged = (mode == "paged_p1" || mode == "paged_p2" || mode == "paged_prog_p1_p2");
  bool is_prog  = (mode == "prog_p1_hot_p2");
  float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  int half_d = HD / 2;

  auto u16 = [](__half* p) { return reinterpret_cast<uint16_t*>(p); };
  auto cu16 = [](const __half* p) { return reinterpret_cast<const uint16_t*>(p); };

  const float* attn_norms  = static_cast<const float*>(d_secs[0]);
  const float* ffn_norms   = static_cast<const float*>(d_secs[1]);
  const float* out_norm    = static_cast<const float*>(d_secs[2]);
  const float* attn_q_bias = static_cast<const float*>(d_secs[3]);
  const float* attn_k_bias = static_cast<const float*>(d_secs[4]);
  const float* attn_v_bias = static_cast<const float*>(d_secs[5]);
  const float* attn_o_bias = static_cast<const float*>(d_secs[6]);
  const float* attn_sinks  = static_cast<const float*>(d_secs[7]);
  const __half* router_w   = static_cast<const __half*>(d_secs[8]);
  const float* router_b    = static_cast<const float*>(d_secs[9]);
  cudaEvent_t emb_done_ev;
  CUDA_CHECK(cudaEventCreateWithFlags(&emb_done_ev, cudaEventDisableTiming));
  bool emb_in_flight = false;

  auto step_token = [&](int tok_id, int pos, bool need_logits) -> int {
    // Demand-read exact 8192B (2x 4096B sector) FP16 embedding row -> convert to FP32 residual stream
    if (emb_in_flight) {
      CUDA_CHECK(cudaEventSynchronize(emb_done_ev));
    }
    PreadAllAligned(fd_emb, h_emb_row, kEmbRowAlign, static_cast<uint64_t>(tok_id) * static_cast<uint64_t>(kEmbRowAlign));
    CUDA_CHECK(cudaMemcpyAsync(d_emb_f16, h_emb_row, H * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(emb_done_ev, stream));
    emb_in_flight = true;
    F16ToF32Kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_emb_f16, d_hidden, H);

    const float* cos_pos = d_rope_cos + static_cast<size_t>(pos) * half_d;
    const float* sin_pos = d_rope_sin + static_cast<size_t>(pos) * half_d;

    for (int l = 0; l < L; ++l) {
      RmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(
          d_hidden, attn_norms + static_cast<size_t>(l) * H, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRhtBlockInputBatchF16(cu16(d_norm), d_signs, u16(d_rot_pad), 1, H, HP, 32, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
          cu16(d_rot_pad), u16(d_q), u16(d_k), u16(d_v), 1,
          q_views[l], 3, k_views[l], 3, v_views[l], 3, stream));

      __half* kc_l = d_k_cache + static_cast<size_t>(l) * kv_layer_elems;
      __half* vc_l = d_v_cache + static_cast<size_t>(l) * kv_layer_elems;
      BiasYarnRopeWriteKvF16Kernel<<<th.n_heads + th.n_kv_heads, half_d, 0, stream>>>(
          d_q, d_k, d_v,
          attn_q_bias + static_cast<size_t>(l) * Q,
          attn_k_bias + static_cast<size_t>(l) * KV,
          attn_v_bias + static_cast<size_t>(l) * KV,
          cos_pos, sin_pos, kc_l, vc_l, th.n_heads, HD, max_seq, pos);

      // Even layers (0, 2, 4, ...) use sliding window (128); odd layers use full causal attention
      int seq_len = pos + 1;
      int t_min = ((l & 1) == 0 && th.sliding_window > 0) ? std::max(0, seq_len - static_cast<int>(th.sliding_window)) : 0;
      FlashGqa8D64SplitKDecodeF16Kernel<<<dim3(th.n_kv_heads, kSplits), 256, 0, stream>>>(
          d_q, kc_l, vc_l, d_part_out, d_part_lse, max_seq, t_min, seq_len, attn_scale);
      FlashGqa8D64SinkReduceF32Kernel<<<th.n_heads, HD, 0, stream>>>(
          d_part_out, d_part_lse, attn_sinks + static_cast<size_t>(l) * th.n_heads, d_attn_out_f32);

      // FP32 RHT-32 + FP32 output projection -> zero FP16 overflow risk in residual stream!
      CUDA_CHECK(LaunchRhtBlockInputBatch(d_attn_out_f32, d_signs, d_attn_rot_f32, 1, Q, Q, 32, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotated(
          d_attn_rot_f32, nullptr, d_o_out_f32, 1, o_views[l], 3, stream));

      ResidualAddBiasRmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(
          d_hidden, d_o_out_f32,
          attn_o_bias + static_cast<size_t>(l) * H,
          ffn_norms + static_cast<size_t>(l) * H,
          d_norm, H, th.rms_eps);

      // Exact unpadded RHT-32 for 2880x2880 MoE experts
      dim3 rht_grid((H / 32 + 3) / 4, 1);
      Rht32ExactBatchF16Kernel<<<rht_grid, 128, 0, stream>>>(d_norm, d_signs, d_rot_exact, H);

      int* ids_dst = is_prog ? (d_all_top4 + l * kTopK) : d_top4_ids;
      GptOssRouterTop4F16Kernel<<<1, 256, 0, stream>>>(
          d_norm,
          router_w + static_cast<size_t>(l) * E * H,
          router_b + static_cast<size_t>(l) * E,
          ids_dst, d_top4_w, H, E);

      if (is_paged) {
        CUDA_CHECK(cudaMemcpyAsync(h_top4_pinned, ids_dst, kTopK * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        mgr.EnsureTop4Paged(l * E, h_top4_pinned, stream);
      }

      MoeTop4G32FusedGateUpClampedSwigluF16Kernel<<<dim3((EI + 3) / 4, kTopK), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_rot_exact, d_exp_mid, EI, H, th.swiglu_alpha, th.swiglu_limit);
      dim3 rht_mid_grid((EI / 32 + 3) / 4, kTopK);
      Rht32ExactBatchF16Kernel<<<rht_mid_grid, 128, 0, stream>>>(d_exp_mid, d_signs, d_exp_mid_rot, EI);
      MoeTop4G32DownWeightedAccumF32Kernel<<<(H + 3) / 4, 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_top4_w, d_exp_mid_rot, d_hidden, H, EI);
    }

    if (is_prog) {
      CUDA_CHECK(cudaMemcpyAsync(h_all_top4_pinned, d_all_top4, L * kTopK * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }

    int next_tok = 0;
    if (need_logits) {
      RmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(d_hidden, out_norm, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRhtBlockInputBatchF16(cu16(d_norm), d_signs, u16(d_rot_pad), 1, H, HP, 32, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(d_rot_pad), nullptr, u16(d_logits), 1, lm_view, 3, stream));
      ArgmaxF16Kernel<<<1, 256, 0, stream>>>(d_logits, V, d_next_tok);
      CUDA_CHECK(cudaMemcpyAsync(h_next_tok_pinned, d_next_tok, sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (is_prog) {
      mgr.ObserveTokenTraceAsync(h_all_top4_pinned, L, E, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (need_logits) next_tok = *h_next_tok_pinned;
    return next_tok;
  };

  // Warm persistent --serve-stdio JSONL mode (seamless harpq run / chat / serve integration!)
  if (serve_stdio) {
    std::printf("{\"event\":\"ready\",\"runtime\":\"harpq_run_gptoss\",\"mode\":\"%s\","
                "\"cold_boot_ms\":%.3f,\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f,\"max_seq\":%d}\n",
                mode.c_str(), boot_ms, vram_used_gb, boot_rss_gb, max_seq);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line == "QUIT") break;
      std::istringstream iss(line);
      std::string cmd, req_id, req_spec_mode, stop_csv, req_prompt_csv;
      int req_max_tokens = 128, req_spec_k = 0;
      iss >> cmd >> req_id >> req_max_tokens >> req_spec_mode >> req_spec_k >> stop_csv >> req_prompt_csv;
      if (cmd != "REQ" || req_id.empty() || req_prompt_csv.empty()) {
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"invalid REQ line\"}\n", req_id.c_str());
        std::fflush(stdout);
        continue;
      }
      std::vector<int> req_prompt;
      {
        std::stringstream ss(req_prompt_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) req_prompt.push_back(std::stoi(item));
        }
      }
      std::unordered_set<int> stop_set;
      if (stop_csv != "none" && !stop_csv.empty()) {
        std::stringstream ss(stop_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) stop_set.insert(std::stoi(item));
        }
      }
      if (req_prompt.empty() || static_cast<int>(req_prompt.size()) >= max_seq) {
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"prompt length %zu exceeds max_seq %d\"}\n",
                    req_id.c_str(), req_prompt.size(), max_seq);
        std::fflush(stdout);
        continue;
      }
      mgr.stats.Reset();
      auto rt0 = std::chrono::steady_clock::now();
      int cur_tok = req_prompt[0];
      int pos = 0;
      for (size_t i = 0; i < req_prompt.size(); ++i) {
        bool last = (i + 1 == req_prompt.size());
        int nxt = step_token(req_prompt[i], pos++, last);
        if (last) cur_tok = nxt;
      }
      double req_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();

      mgr.stats.Reset();
      auto rd0 = std::chrono::steady_clock::now();
      std::string finish_reason = "length";
      int emitted = 0;
      if (req_max_tokens > 0) {
        if (stop_set.count(cur_tok)) {
          finish_reason = "stop";
        } else {
          std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                      req_id.c_str(), cur_tok, emitted);
          std::fflush(stdout);
          emitted++;
          while (emitted < req_max_tokens && pos < max_seq - 1) {
            cur_tok = step_token(cur_tok, pos++, true);
            if (stop_set.count(cur_tok)) {
              finish_reason = "stop";
              break;
            }
            std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n",
                        req_id.c_str(), cur_tok, emitted);
            std::fflush(stdout);
            emitted++;
          }
        }
      }
      if (is_prog) mgr.DrainBgPromotions(stream);
      double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd0).count();
      int decode_steps = std::max(0, emitted - 1);
      double req_tok_s = (decode_steps > 0 && dec_ms > 0.0)
                             ? (decode_steps * 1000.0 / dec_ms)
                             : ((emitted > 0 && req_ttft_ms > 0.0) ? (1000.0 / req_ttft_ms) : 0.0);
      double req_od_gb = static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e9;
      double req_od_gb_tok = (decode_steps > 0) ? (req_od_gb / decode_steps) : 0.0;
      double req_hit_pct = (mgr.stats.total_activations > 0)
                               ? (100.0 * mgr.stats.vram_hits / mgr.stats.total_activations)
                               : 100.0;
      CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
      double cur_vram_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
      double cur_peak_rss = ReadPeakRssGb();
      std::printf("{\"event\":\"done\",\"id\":\"%s\",\"finish_reason\":\"%s\","
                  "\"prompt_tokens\":%zu,\"gen_tokens\":%d,\"ttft_ms\":%.3f,\"steady_tok_s\":%.4f,"
                  "\"steady_odirect_gb_per_tok\":%.5f,\"gpu_vram_used_gb\":%.4f,"
                  "\"host_peak_rss_gb\":%.4f,\"vram_hit_pct\":%.2f}\n",
                  req_id.c_str(), finish_reason.c_str(), req_prompt.size(), emitted, req_ttft_ms,
                  req_tok_s, req_od_gb_tok, cur_vram_gb, cur_peak_rss, req_hit_pct);
      std::fflush(stdout);
    }
    mgr.Shutdown();
    harpq::platform::CloseDirectFile(fd_emb);
    cudaHostUnregister(h_emb_row); harpq::platform::AlignedFree(h_emb_row);
    cudaFreeHost(h_top4_pinned); cudaFreeHost(h_all_top4_pinned); cudaFreeHost(h_next_tok_pinned);
    cudaFree(d_signs); cudaFree(d_rope_cos); cudaFree(d_rope_sin);
    for (void* p : d_secs) if (p) cudaFree(p);
    cudaFree(d_k_cache); cudaFree(d_v_cache);
    cudaFree(d_hidden); cudaFree(d_attn_out_f32); cudaFree(d_attn_rot_f32); cudaFree(d_o_out_f32);
    cudaFree(d_emb_f16); cudaFree(d_norm); cudaFree(d_rot_pad); cudaFree(d_rot_exact);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
    cudaFree(d_part_out); cudaFree(d_part_lse);
    cudaFree(d_top4_ids); cudaFree(d_top4_w); cudaFree(d_all_top4); cudaFree(d_next_tok);
    cudaEventDestroy(emb_done_ev);
    cudaStreamDestroy(stream);
    return 0;
  }

  // Optional 1-bit CRC32C tamper resilience check
  bool tamper_ok = false;
  if (test_tamper && (mode == "paged_p2" || mode == "paged_prog_p1_p2")) {
    mgr.tamper_gid = 0;
    mgr.tamper_stage = 1;
    int test_ids[4] = {0, 1, 2, 3};
    mgr.EnsureTop4Paged(0, test_ids, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tamper_ok = (mgr.stats.integrity_fallbacks.load() >= 1 && mgr.h_table[0].prefix == 1 &&
                 mgr.h_table[1].prefix == 2);
    mgr.tamper_gid = -1;
    mgr.tamper_stage = -1;
    for (int e = 0; e < 4; ++e) {
      int s0 = mgr.exp_to_slot[e];
      if (s0 >= 0) { mgr.slot_to_exp[s0] = -1; mgr.exp_to_slot[e] = -1; }
      int s1 = mgr.exp_to_slot_s1[e];
      if (s1 >= 0) { mgr.slot_to_exp_s1[s1] = -1; mgr.exp_to_slot_s1[e] = -1; }
      mgr.h_table[e] = {nullptr, nullptr, 0, 0};
    }
    CUDA_CHECK(cudaMemcpy(mgr.d_table, mgr.h_table, sizeof(DevExpertDesc) * 4, cudaMemcpyHostToDevice));
    mgr.stats.Reset();
    std::printf("  [Tamper Resilience Test] 1-bit flip on expert (0,0) refine-1: detected=%s, fallback_prefix=1, zero_crash=true\n",
                tamper_ok ? "true" : "false");
  }

  // Optional teacher-forced Perplexity evaluation
  double eval_nll_mean = -1.0;
  double eval_ppl_val = -1.0;
  int eval_targets = 0;
  if (eval_ppl) {
    std::vector<int> ppl_ids;
    std::stringstream pss(ppl_csv);
    std::string item;
    while (std::getline(pss, item, ',')) {
      if (!item.empty()) ppl_ids.push_back(std::stoi(item));
    }
    float* d_nll = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nll, sizeof(float)));
    double sum_nll = 0.0;
    for (size_t i = 0; i + 1 < ppl_ids.size(); ++i) {
      step_token(ppl_ids[i], static_cast<int>(i), /*need_logits=*/true);
      TargetNllF16Kernel<<<1, 256, 0, stream>>>(d_logits, V, ppl_ids[i + 1], d_nll);
      float h_nll = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(&h_nll, d_nll, sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      sum_nll += static_cast<double>(h_nll);
      eval_targets++;
    }
    cudaFree(d_nll);
    if (eval_targets > 0) {
      eval_nll_mean = sum_nll / static_cast<double>(eval_targets);
      eval_ppl_val = std::exp(eval_nll_mean);
    }
    std::printf("  [PPL Eval %-16s] targets=%d mean_nll=%.5f ppl=%.4f\n",
                mode.c_str(), eval_targets, eval_nll_mean, eval_ppl_val);
    if (is_prog) mgr.DrainBgPromotions(stream);
    mgr.stats.Reset();
  }

  // Prefill prompt tokens
  auto t_pref0 = std::chrono::steady_clock::now();
  int cur_tok = prompt_ids[0];
  int pos = 0;
  for (size_t i = 0; i < prompt_ids.size(); ++i) {
    bool is_last = (i + 1 == prompt_ids.size());
    int nxt = step_token(prompt_ids[i], pos++, is_last);
    if (is_last) cur_tok = nxt;
  }
  auto t_pref1 = std::chrono::steady_clock::now();
  double ttft_ms = std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();

  // Warmup tokens
  std::vector<int> generated;
  generated.push_back(cur_tok);
  for (int w = 0; w < warmup_tokens; ++w) {
    cur_tok = step_token(cur_tok, pos++, true);
    generated.push_back(cur_tok);
  }
  if (is_prog) mgr.DrainBgPromotions(stream);

  // Timed steady-state generation
  mgr.stats.Reset();
  std::vector<double> step_ms;
  step_ms.reserve(gen_tokens);
  auto t_gen0 = std::chrono::steady_clock::now();
  for (int g = 0; g < gen_tokens; ++g) {
    auto ts0 = std::chrono::steady_clock::now();
    cur_tok = step_token(cur_tok, pos++, true);
    auto ts1 = std::chrono::steady_clock::now();
    step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    generated.push_back(cur_tok);
  }
  auto t_gen1 = std::chrono::steady_clock::now();
  if (is_prog) mgr.DrainBgPromotions(stream);

  double gen_wall_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();
  double steady_tok_s = (gen_tokens * 1000.0) / gen_wall_ms;
  std::vector<double> sorted_ms = step_ms;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  double p50_ms = sorted_ms[sorted_ms.size() / 2];
  double p99_ms = sorted_ms[std::min(sorted_ms.size() - 1, (sorted_ms.size() * 99) / 100)];

  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double peak_vram_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double peak_rss_gb = ReadPeakRssGb();
  double hit_pct = (mgr.stats.total_activations > 0)
                       ? (100.0 * mgr.stats.vram_hits / mgr.stats.total_activations)
                       : 100.0;
  double od_gb = static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e9;
  double od_gb_per_tok = (gen_tokens > 0) ? (od_gb / gen_tokens) : 0.0;
  double p1_pct = (mgr.stats.total_activations > 0)
                      ? (100.0 * mgr.stats.prefix_counts[1] / mgr.stats.total_activations)
                      : 0.0;
  double p2_pct = (mgr.stats.total_activations > 0)
                      ? (100.0 * mgr.stats.prefix_counts[2] / mgr.stats.total_activations)
                      : 0.0;

  std::printf(
      "[HQGOE001 %-16s] VRAM=%.2f GB | HostRSS=%.3f GB (sum=%.2f GB) | slots=%d/%d | "
      "steady=%.2f tok/s | p50=%.2f ms | p99=%.2f ms | TTFT=%.1f ms | "
      "hit=%.1f%% | O_DIRECT=%.3f GB/tok | p1=%.1f%% p2=%.1f%% | crc_ok=%llu\n",
      mode.c_str(), peak_vram_gb, peak_rss_gb, peak_vram_gb + peak_rss_gb,
      mgr.max_slots, mgr.max_slots_s1, steady_tok_s, p50_ms, p99_ms, ttft_ms,
      hit_pct, od_gb_per_tok, p1_pct, p2_pct,
      static_cast<unsigned long long>(mgr.stats.crc32c_verified.load()));

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"format\": \"HQGOE001\",\n";
    jf << "  \"mode\": \"" << mode << "\",\n";
    jf << "  \"n_layers\": " << L << ",\n";
    jf << "  \"n_experts\": " << E << ",\n";
    jf << "  \"total_experts\": " << (L * E) << ",\n";
    jf << "  \"vram_expert_mb_budget\": " << vram_expert_mb << ",\n";
    jf << "  \"cache_slots_s0\": " << mgr.max_slots << ",\n";
    jf << "  \"cache_slots_s1\": " << mgr.max_slots_s1 << ",\n";
    jf << "  \"prog_p2_ranks\": " << prog_p2_ranks << ",\n";
    jf << "  \"trunk_vram_gb\": " << (static_cast<double>(trunk_vram_bytes) / 1e9) << ",\n";
    jf << "  \"expert_vram_gb\": " << (static_cast<double>(mgr.vram_bytes_allocated) / 1e9) << ",\n";
    jf << "  \"gpu_vram_used_gb\": " << peak_vram_gb << ",\n";
    jf << "  \"host_peak_rss_gb\": " << peak_rss_gb << ",\n";
    jf << "  \"combined_vram_plus_ram_gb\": " << (peak_vram_gb + peak_rss_gb) << ",\n";
    jf << "  \"cold_boot_ms\": " << boot_ms << ",\n";
    jf << "  \"ttft_ms\": " << ttft_ms << ",\n";
    jf << "  \"steady_tok_s\": " << steady_tok_s << ",\n";
    jf << "  \"p50_ms\": " << p50_ms << ",\n";
    jf << "  \"p99_ms\": " << p99_ms << ",\n";
    jf << "  \"vram_hit_pct\": " << hit_pct << ",\n";
    jf << "  \"steady_odirect_gb\": " << od_gb << ",\n";
    jf << "  \"steady_odirect_gb_per_tok\": " << od_gb_per_tok << ",\n";
    jf << "  \"sync_stalls\": " << mgr.stats.sync_stalls << ",\n";
    jf << "  \"evictions\": " << mgr.stats.evictions << ",\n";
    jf << "  \"bg_promotions\": " << mgr.stats.bg_promotions << ",\n";
    jf << "  \"p1_pct\": " << p1_pct << ",\n";
    jf << "  \"p2_pct\": " << p2_pct << ",\n";
    jf << "  \"trunk_crc_ok\": " << trunk_crc_ok << ",\n";
    jf << "  \"steady_crc32c_verified\": " << mgr.stats.crc32c_verified.load() << ",\n";
    jf << "  \"integrity_fallbacks\": " << mgr.stats.integrity_fallbacks.load() << ",\n";
    jf << "  \"tamper_resilience_ok\": " << (tamper_ok ? "true" : "false") << ",\n";
    jf << "  \"eval_ppl_targets\": " << eval_targets << ",\n";
    jf << "  \"eval_nll_mean\": " << eval_nll_mean << ",\n";
    jf << "  \"eval_ppl\": " << eval_ppl_val << ",\n";
    jf << "  \"generated_token_ids\": [";
    for (size_t i = 0; i < generated.size(); ++i) {
      if (i) jf << ", ";
      jf << generated[i];
    }
    jf << "]\n}\n";
  }

  mgr.Shutdown();
  harpq::platform::CloseDirectFile(fd_emb);
  cudaHostUnregister(h_emb_row); harpq::platform::AlignedFree(h_emb_row);
  cudaFreeHost(h_top4_pinned); cudaFreeHost(h_all_top4_pinned); cudaFreeHost(h_next_tok_pinned);
  cudaFree(d_signs); cudaFree(d_rope_cos); cudaFree(d_rope_sin);
  for (void* p : d_secs) if (p) cudaFree(p);
  cudaFree(d_k_cache); cudaFree(d_v_cache);
  cudaFree(d_hidden); cudaFree(d_attn_out_f32); cudaFree(d_attn_rot_f32); cudaFree(d_o_out_f32);
  cudaFree(d_emb_f16); cudaFree(d_norm); cudaFree(d_rot_pad); cudaFree(d_rot_exact);
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
  cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
  cudaFree(d_part_out); cudaFree(d_part_lse);
  cudaFree(d_top4_ids); cudaFree(d_top4_w); cudaFree(d_all_top4); cudaFree(d_next_tok);
  cudaEventDestroy(emb_done_ev);
  cudaStreamDestroy(stream);
  return 0;
}
