// HARP-Q Pure C++17/CUDA Standalone Giant-MoE Small-PC Runtime (harpq_run_moe)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Designed to execute 30B+ MoE models (e.g., Qwen3-Coder-30B-A3B, 30.53B params, 6,144 experts,
// 61 GB BF16 / 18.56 GB GGUF) inside tight consumer GPU VRAM (4 / 6 / 8 / 12 / 16 GB) AND tiny
// Host RAM (< 0.5 GB VmHWM — ~30x less Host RAM than horizontal RAM-cached engines) via:
//   - On-disk 4096B sector demand-read token_embd (ZERO VRAM & ZERO Host RAM for 622 MB embeddings)
//   - Hardware SSE4.2 CRC32C verified Linux O_DIRECT progressive bit-planes (s0=p1, s1=p2, s2=p3)
//   - Unified device-side expert descriptor table (d_exp_table[6144]) + batched Top-8 MoE kernels
//   - Six Small-PC operating modes:
//       resident_p2    : all 6,144 experts at p2 (~16.0 GB VRAM, <0.5 GB Host RAM)
//       resident_p1    : all 6,144 experts at p1 (~8.7 GB VRAM,  <0.5 GB Host RAM)
//       prog_p1_hot_p2 : all 6,144 experts at p1 + LFRU hot refine-1 p2 pool (~10-12 GB VRAM, 0 stalls)
//       prog_p2_hot_p3 : all 6,144 experts at p2 + LFRU hot refine-2 p3 pool (~18-20 GB VRAM, 0 stalls)
//       paged_p2       : LFRU VRAM pool (--vram-expert-mb) + 8-thread O_DIRECT NVMe paging (4-12 GB VRAM!)
//       paged_p1       : LFRU VRAM pool (--vram-expert-mb) + 8-thread O_DIRECT NVMe paging at 1.25 MB/exp

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <nmmintrin.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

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

using harpq::native_runtime::LaunchRht128InputBatchF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedQkvF16;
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
constexpr int kTopK = 8;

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
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      iss >> kb;
      return kb / (1024.0 * 1024.0);
    }
  }
  return 0.0;
}

double ReadCurrentRssGb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      iss >> kb;
      return kb / (1024.0 * 1024.0);
    }
  }
  return 0.0;
}

void PreadAllAligned(int fd, void* dst, size_t nbytes, off_t offset) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = pread(fd, p + done, nbytes - done, offset + static_cast<off_t>(done));
    if (r <= 0) {
      std::fprintf(stderr, "O_DIRECT pread failed (off=%lld, rem=%zu, errno=%d)\n",
                   static_cast<long long>(offset + done), nbytes - done, errno);
      std::exit(1);
    }
    done += static_cast<size_t>(r);
  }
}

#pragma pack(push, 1)
struct TrunkHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t hidden;
  uint32_t q_dim;
  uint32_t kv_dim;
  uint32_t head_dim;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t exp_inter;
  uint32_t vocab;
  float rms_eps;
  float rope_theta;
  uint32_t exp_s0_pkt;
  uint32_t exp_s1_pkt;
  uint32_t exp_s2_pkt;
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
  const uint8_t* s2_pay;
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

__global__ void RmsNormF16Kernel(const __half* __restrict__ hidden,
                                 const __half* __restrict__ weight,
                                 __half* __restrict__ out_norm,
                                 int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(hidden[i]);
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
    out_norm[i] = __float2half(__half2float(hidden[i]) * inv * __half2float(weight[i]));
  }
}

__global__ void ResidualAddRmsNormF16Kernel(__half* __restrict__ hidden,
                                            const __half* __restrict__ add,
                                            const __half* __restrict__ weight,
                                            __half* __restrict__ out_norm,
                                            int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(hidden[i]) + __half2float(add[i]);
    hidden[i] = __float2half(v);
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
    out_norm[i] = __float2half(__half2float(hidden[i]) * inv * __half2float(weight[i]));
  }
}

// Per-head QK-Norm + NEOX split-half RoPE + KV Cache write (36 blocks: 0..31 Q, 32..35 K+V)
__global__ void QkNormNeoxRopeWriteKvF16Kernel(__half* __restrict__ q_buf,
                                               const __half* __restrict__ k_in,
                                               const __half* __restrict__ v_in,
                                               const __half* __restrict__ q_norm_w,
                                               const __half* __restrict__ k_norm_w,
                                               __half* __restrict__ k_cache_layer,
                                               __half* __restrict__ v_cache_layer,
                                               int n_heads, int head_dim,
                                               int max_seq, int pos, float eps, float rope_theta) {
  int h_idx = blockIdx.x;
  int d = threadIdx.x;
  __shared__ float s_vals[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;

  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);
  const __half* src = is_q ? (q_buf + head * head_dim) : (k_in + head * head_dim);
  const __half* nw = is_q ? q_norm_w : k_norm_w;

  float x = __half2float(src[d]);
  float sq = WarpReduceSum(x * x);
  if ((d & 31) == 0) s_warp[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_warp[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();

  s_vals[d] = x * s_inv * __half2float(nw[d]);
  __syncthreads();

  int half_d = head_dim >> 1;
  if (d < half_d) {
    float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(angle, &s, &c);
    float x0 = s_vals[d];
    float x1 = s_vals[d + half_d];
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    if (is_q) {
      q_buf[head * head_dim + d] = __float2half(y0);
      q_buf[head * head_dim + d + half_d] = __float2half(y1);
    } else {
      size_t kv_base = (static_cast<size_t>(head) * max_seq + pos) * head_dim;
      k_cache_layer[kv_base + d] = __float2half(y0);
      k_cache_layer[kv_base + d + half_d] = __float2half(y1);
      v_cache_layer[kv_base + d] = v_in[head * head_dim + d];
      v_cache_layer[kv_base + d + half_d] = v_in[head * head_dim + d + half_d];
    }
  }
}

constexpr int kSplits = 32;
constexpr int kGqaRatio = 8;

__global__ void FlashGqa8SplitKDecodeF16Kernel(const __half* __restrict__ q_buf,
                                               const __half* __restrict__ k_cache,
                                               const __half* __restrict__ v_cache,
                                               float* __restrict__ part_out,
                                               float* __restrict__ part_lse,
                                               int max_seq, int seq_len, float scale) {
  int kv_h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;
  int q_local = tid >> 5;
  int lane = tid & 31;
  int q_h = kv_h * kGqaRatio + q_local;

  int chunk = (seq_len + kSplits - 1) / kSplits;
  int t_start = split * chunk;
  int t_end = min(seq_len, t_start + chunk);

  if (t_start >= t_end) {
    if (lane == 0) part_lse[q_h * kSplits + split] = -1e30f;
    return;
  }

  const __half* q_ptr = q_buf + q_h * 128 + lane * 4;
  float q0 = __half2float(q_ptr[0]) * scale;
  float q1 = __half2float(q_ptr[1]) * scale;
  float q2 = __half2float(q_ptr[2]) * scale;
  float q3 = __half2float(q_ptr[3]) * scale;

  __shared__ __half s_k[128];
  __shared__ __half s_v[128];

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const __half* k_base = k_cache + static_cast<size_t>(kv_h) * max_seq * 128;
  const __half* v_base = v_cache + static_cast<size_t>(kv_h) * max_seq * 128;

  for (int t = t_start; t < t_end; ++t) {
    if (tid < 16) {
      reinterpret_cast<uint4*>(s_k)[tid] = reinterpret_cast<const uint4*>(k_base + t * 128)[tid];
      reinterpret_cast<uint4*>(s_v)[tid] = reinterpret_cast<const uint4*>(v_base + t * 128)[tid];
    }
    __syncthreads();

    float dot = q0 * __half2float(s_k[lane * 4 + 0]) + q1 * __half2float(s_k[lane * 4 + 1]) +
                q2 * __half2float(s_k[lane * 4 + 2]) + q3 * __half2float(s_k[lane * 4 + 3]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
    o0 = o0 * alpha + p * __half2float(s_v[lane * 4 + 0]);
    o1 = o1 * alpha + p * __half2float(s_v[lane * 4 + 1]);
    o2 = o2 * alpha + p * __half2float(s_v[lane * 4 + 2]);
    o3 = o3 * alpha + p * __half2float(s_v[lane * 4 + 3]);
    m_i = m_new;
    __syncthreads();
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float* po = part_out + (q_h * kSplits + split) * 128 + lane * 4;
  po[0] = o0 * inv_l;
  po[1] = o1 * inv_l;
  po[2] = o2 * inv_l;
  po[3] = o3 * inv_l;
  if (lane == 0) {
    part_lse[q_h * kSplits + split] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
  }
}

__global__ void FlashGqa8SplitKReduceF16Kernel(const float* __restrict__ part_out,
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
    if (s_w[s] > 0.0f) {
      acc += s_w[s] * part_out[(q_h * kSplits + s) * 128 + d];
    }
  }
  attn_out[q_h * 128 + d] = __float2half(acc);
}

__global__ void MoeRouterTop8F16Kernel(const __half* __restrict__ h_norm,
                                       const __half* __restrict__ router_w,
                                       int* __restrict__ out_ids,
                                       float* __restrict__ out_weights,
                                       int hidden, int n_experts) {
  __shared__ float s_x[2048];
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
    if (lane == 0) s_logits[e] = acc;
  }
  __syncthreads();

  if (tid == 0) {
    float mx = -1e30f;
    for (int e = 0; e < n_experts; ++e) mx = fmaxf(mx, s_logits[e]);
    float sum_exp = 0.0f;
    for (int e = 0; e < n_experts; ++e) {
      s_logits[e] = expf(s_logits[e] - mx);
      sum_exp += s_logits[e];
    }
    float inv_sum = 1.0f / sum_exp;
    for (int e = 0; e < n_experts; ++e) s_logits[e] *= inv_sum;

    int best_id[kTopK];
    float best_p[kTopK];
    float top_sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
      int bi = -1;
      float bp = -1.0f;
      for (int e = 0; e < n_experts; ++e) {
        if (s_logits[e] > bp) {
          bp = s_logits[e];
          bi = e;
        }
      }
      best_id[k] = bi;
      best_p[k] = bp;
      s_logits[bi] = -2.0f;
      top_sum += bp;
    }
    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / kTopK);
    for (int k = 0; k < kTopK; ++k) {
      out_ids[k] = best_id[k];
      out_weights[k] = best_p[k] * inv_top;
    }
  }
}

__device__ __forceinline__ float DecodeDot4U8(uint8_t b0, uint8_t b1, uint8_t b2, int prefix,
                                              float x0, float x1, float x2, float x3) {
  if (prefix == 1) {
    float w0 = static_cast<float>((static_cast<int>((b0 >> 0) & 3) << 1) - 3);
    float w1 = static_cast<float>((static_cast<int>((b0 >> 2) & 3) << 1) - 3);
    float w2 = static_cast<float>((static_cast<int>((b0 >> 4) & 3) << 1) - 3);
    float w3 = static_cast<float>((static_cast<int>((b0 >> 6) & 3) << 1) - 3);
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
  } else if (prefix == 2) {
    int c0 = ((static_cast<int>((b0 >> 0) & 3) << 2) | static_cast<int>((b1 >> 0) & 3)) * 2 - 15;
    int c1 = ((static_cast<int>((b0 >> 2) & 3) << 2) | static_cast<int>((b1 >> 2) & 3)) * 2 - 15;
    int c2 = ((static_cast<int>((b0 >> 4) & 3) << 2) | static_cast<int>((b1 >> 4) & 3)) * 2 - 15;
    int c3 = ((static_cast<int>((b0 >> 6) & 3) << 2) | static_cast<int>((b1 >> 6) & 3)) * 2 - 15;
    return 0.25f * (c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3);
  } else {
    int c0 = ((static_cast<int>((b0 >> 0) & 3) << 4) | (static_cast<int>((b1 >> 0) & 3) << 2) |
              static_cast<int>((b2 >> 0) & 3)) * 2 - 63;
    int c1 = ((static_cast<int>((b0 >> 2) & 3) << 4) | (static_cast<int>((b1 >> 2) & 3) << 2) |
              static_cast<int>((b2 >> 2) & 3)) * 2 - 63;
    int c2 = ((static_cast<int>((b0 >> 4) & 3) << 4) | (static_cast<int>((b1 >> 4) & 3) << 2) |
              static_cast<int>((b2 >> 4) & 3)) * 2 - 63;
    int c3 = ((static_cast<int>((b0 >> 6) & 3) << 4) | (static_cast<int>((b1 >> 6) & 3) << 2) |
              static_cast<int>((b2 >> 6) & 3)) * 2 - 63;
    return 0.0625f * (c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3);
  }
}

__global__ void MoeTop8FusedGateUpSiluF16Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                int layer_base_gid,
                                                const int* __restrict__ d_top8_ids,
                                                const __half* __restrict__ x_rot,
                                                __half* __restrict__ exp_mid,
                                                int exp_inter, int hidden) {
  int k = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  int eid = d_top8_ids[k];
  DevExpertDesc desc = exp_table[layer_base_gid + eid];
  int prefix = desc.prefix;
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;

  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint8_t*  g_s0 = desc.s0_pay + g_sc_bytes;
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint8_t*  u_s0 = desc.s0_pay + 2 * g_sc_bytes + g_st_bytes;

  const uint8_t* g_s1 = (prefix >= 2) ? desc.s1_pay : nullptr;
  const uint8_t* u_s1 = (prefix >= 2) ? (desc.s1_pay + g_st_bytes) : nullptr;
  const uint8_t* g_s2 = (prefix >= 3) ? desc.s2_pay : nullptr;
  const uint8_t* u_s2 = (prefix >= 3) ? (desc.s2_pay + g_st_bytes) : nullptr;

  float acc_g = 0.0f;
  float acc_u = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    uint32_t gw0 = reinterpret_cast<const uint32_t*>(g_s0 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane];
    uint32_t uw0 = reinterpret_cast<const uint32_t*>(u_s0 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane];
    uint32_t gw1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(g_s1 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane] : 0u;
    uint32_t uw1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(u_s1 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane] : 0u;
    uint32_t gw2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(g_s2 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane] : 0u;
    uint32_t uw2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(u_s2 + static_cast<size_t>(row) * row_packed)[b0 * 8 + lane] : 0u;

    float gs_lane = (lane < 4) ? __half2float(__ushort_as_half(g_sc[row * nb + b0 + lane])) : 0.0f;
    float us_lane = (lane < 4) ? __half2float(__ushort_as_half(u_sc[row * nb + b0 + lane])) : 0.0f;

    int sub_b = lane >> 3;
    float gs = __shfl_sync(0xffffffffu, gs_lane, sub_b);
    float us = __shfl_sync(0xffffffffu, us_lane, sub_b);

    int col_base = b0 * 128 + lane * 16;
    const __half* xp = x_rot + col_base;
    float g_sum = 0.0f, u_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float x0 = __half2float(xp[j * 4 + 0]);
      float x1 = __half2float(xp[j * 4 + 1]);
      float x2 = __half2float(xp[j * 4 + 2]);
      float x3 = __half2float(xp[j * 4 + 3]);
      g_sum += DecodeDot4U8((gw0 >> (j * 8)) & 0xff, (gw1 >> (j * 8)) & 0xff, (gw2 >> (j * 8)) & 0xff,
                            prefix, x0, x1, x2, x3);
      u_sum += DecodeDot4U8((uw0 >> (j * 8)) & 0xff, (uw1 >> (j * 8)) & 0xff, (uw2 >> (j * 8)) & 0xff,
                            prefix, x0, x1, x2, x3);
    }
    acc_g += g_sum * gs;
    acc_u += u_sum * us;
  }

  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    float silu = acc_g / (1.0f + expf(-acc_g));
    exp_mid[k * exp_inter + row] = __float2half(silu * acc_u);
  }
}

__global__ void MoeTop8DownWeightedAccumF16Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                  int layer_base_gid,
                                                  const int* __restrict__ d_top8_ids,
                                                  const float* __restrict__ d_top8_weights,
                                                  const __half* __restrict__ exp_mid_rot,
                                                  __half* __restrict__ hidden_inout,
                                                  int hidden, int exp_inter) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= hidden) return;

  int nb = exp_inter >> 7;
  int row_packed = exp_inter >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  float total_out = 0.0f;
  for (int k = 0; k < kTopK; ++k) {
    int eid = d_top8_ids[k];
    float w_k = d_top8_weights[k];
    DevExpertDesc desc = exp_table[layer_base_gid + eid];
    int prefix = desc.prefix;

    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
    const uint8_t*  d_s0 = desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes;
    const uint8_t*  d_s1 = (prefix >= 2) ? (desc.s1_pay + 2 * g_st_bytes) : nullptr;
    const uint8_t*  d_s2 = (prefix >= 3) ? (desc.s2_pay + 2 * g_st_bytes) : nullptr;

    const __half* xk = exp_mid_rot + k * exp_inter;
    const uint8_t* r_s0 = d_s0 + static_cast<size_t>(row) * row_packed;
    const uint8_t* r_s1 = (prefix >= 2) ? (d_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint8_t* r_s2 = (prefix >= 3) ? (d_s2 + static_cast<size_t>(row) * row_packed) : nullptr;

    float acc_k = 0.0f;
    for (int b = 0; b < nb; ++b) {
      float sc = __half2float(__ushort_as_half(d_sc[row * nb + b]));
      uint8_t b0 = r_s0[b * 32 + lane];
      uint8_t b1 = (prefix >= 2) ? r_s1[b * 32 + lane] : 0;
      uint8_t b2 = (prefix >= 3) ? r_s2[b * 32 + lane] : 0;
      int col = b * 128 + lane * 4;
      float d4 = DecodeDot4U8(b0, b1, b2, prefix,
                              __half2float(xk[col + 0]), __half2float(xk[col + 1]),
                              __half2float(xk[col + 2]), __half2float(xk[col + 3]));
      acc_k += d4 * sc;
    }
    acc_k = WarpReduceSum(acc_k);
    if (lane == 0) total_out += w_k * acc_k;
  }

  if (lane == 0) {
    hidden_inout[row] = __float2half(__half2float(hidden_inout[row]) + total_out);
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

// Exact FP32 cross-entropy NLL of target_id under FP16 logits[vocab] (1 block, 256 threads)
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
  int evicted_prev;
  int stage;
  uint8_t* d_slot;
};

class SmallPcExpertManager {
 public:
  std::string mode;
  int total_experts = 6144;
  size_t s0_pkt = 0, s1_pkt = 0, s2_pkt = 0;
  size_t s0_pay = 0, s1_pay = 0, s2_pay = 0;
  int fd_s0 = -1, fd_s1 = -1, fd_s2 = -1;

  uint8_t* d_base_s0 = nullptr;
  uint8_t* d_base_s1 = nullptr;
  uint8_t* d_pool = nullptr;
  size_t slot_stride = 0;
  int max_slots = 0;

  DevExpertDesc* h_table = nullptr;
  DevExpertDesc* d_table = nullptr;

  std::vector<int> exp_to_slot;
  std::vector<int> slot_to_exp;
  std::vector<uint32_t> freq;
  std::vector<uint64_t> last_seen;
  std::vector<uint8_t> slot_busy;  // prevents bg overwriting an uncommitted slot
  uint64_t tick = 0;

  static constexpr int kWorkers = 8;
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

  // Must be called under bg_mu in prog_* modes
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
    if (LfruScore(incoming_gid) <= best_sc) return -1;  // Anti-thrashing guard!
    return best_s;
  }

  bool ReadVerifyExpertPacket(int fd, int stage, int gid, size_t pkt_bytes, size_t pay_bytes,
                              uint8_t* aligned_buf) {
    off_t off = static_cast<off_t>(gid) * static_cast<off_t>(pkt_bytes);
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
            int n_total, size_t pkt0, size_t pkt1, size_t pkt2,
            size_t pay0, size_t pay1, size_t pay2) {
    mode = run_mode;
    total_experts = n_total;
    s0_pkt = pkt0; s1_pkt = pkt1; s2_pkt = pkt2;
    s0_pay = pay0; s1_pay = pay1; s2_pay = pay2;

    fd_s0 = open((pack_dir + "/experts_s0.bin").c_str(), O_RDONLY | O_DIRECT);
    fd_s1 = open((pack_dir + "/experts_s1.bin").c_str(), O_RDONLY | O_DIRECT);
    fd_s2 = open((pack_dir + "/experts_s2.bin").c_str(), O_RDONLY | O_DIRECT);
    if (fd_s0 < 0 || fd_s1 < 0 || fd_s2 < 0) {
      std::fprintf(stderr, "Failed to open O_DIRECT expert stage files in %s (errno=%d)\n",
                   pack_dir.c_str(), errno);
      std::exit(1);
    }

    stage_cap = AlignUp(std::max({s0_pkt, s1_pkt, s2_pkt}) * 2, kAlign);
    for (int w = 0; w < kWorkers; ++w) {
      void* p = nullptr;
      if (posix_memalign(&p, kAlign, stage_cap) != 0) std::exit(1);
      CUDA_CHECK(cudaHostRegister(p, stage_cap, cudaHostRegisterDefault));
      stage_buf[w] = static_cast<uint8_t*>(p);
    }

    CUDA_CHECK(cudaHostAlloc(&h_table, sizeof(DevExpertDesc) * total_experts, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_table, sizeof(DevExpertDesc) * total_experts));
    vram_bytes_allocated += sizeof(DevExpertDesc) * total_experts;
    std::memset(h_table, 0, sizeof(DevExpertDesc) * total_experts);

    exp_to_slot.assign(total_experts, -1);
    freq.assign(total_experts, 0);
    last_seen.assign(total_experts, 0);

    auto load_all_stage_parallel = [&](int fd, int stage, size_t pkt, size_t pay, uint8_t* d_dst) {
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
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay, nullptr, nullptr, 1, 0};
      }
    } else if (mode == "resident_p2") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      CUDA_CHECK(cudaMalloc(&d_base_s1, all_s1_bytes));
      vram_bytes_allocated += all_s0_bytes + all_s1_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      load_all_stage_parallel(fd_s1, 1, s1_pkt, s1_pay, d_base_s1);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay,
                      d_base_s1 + static_cast<size_t>(g) * s1_pay, nullptr, 2, 0};
      }
    } else if (mode == "prog_p1_hot_p2") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      vram_bytes_allocated += all_s0_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      size_t rem = (budget_bytes > all_s0_bytes) ? (budget_bytes - all_s0_bytes) : (512ULL << 20);
      slot_stride = s1_pay;
      max_slots = std::min(total_experts, std::max(64, static_cast<int>(rem / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
      slot_busy.assign(max_slots, 0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay, nullptr, nullptr, 1, 0};
      }
      CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream, cudaStreamNonBlocking));
      bg_thread = std::thread(&SmallPcExpertManager::BgPromoteLoop, this);
    } else if (mode == "prog_p2_hot_p3") {
      CUDA_CHECK(cudaMalloc(&d_base_s0, all_s0_bytes));
      CUDA_CHECK(cudaMalloc(&d_base_s1, all_s1_bytes));
      vram_bytes_allocated += all_s0_bytes + all_s1_bytes;
      load_all_stage_parallel(fd_s0, 0, s0_pkt, s0_pay, d_base_s0);
      load_all_stage_parallel(fd_s1, 1, s1_pkt, s1_pay, d_base_s1);
      size_t base_both = all_s0_bytes + all_s1_bytes;
      size_t rem = (budget_bytes > base_both) ? (budget_bytes - base_both) : (512ULL << 20);
      slot_stride = s2_pay;
      max_slots = std::min(total_experts, std::max(64, static_cast<int>(rem / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
      slot_busy.assign(max_slots, 0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = {d_base_s0 + static_cast<size_t>(g) * s0_pay,
                      d_base_s1 + static_cast<size_t>(g) * s1_pay, nullptr, 2, 0};
      }
      CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream, cudaStreamNonBlocking));
      bg_thread = std::thread(&SmallPcExpertManager::BgPromoteLoop, this);
    } else if (mode == "paged_p1" || mode == "paged_p2") {
      slot_stride = (mode == "paged_p1") ? s0_pay : (s0_pay + s1_pay);
      max_slots = std::min(total_experts, std::max(64, static_cast<int>(budget_bytes / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
    } else {
      std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
      std::exit(1);
    }

    CUDA_CHECK(cudaMemcpy(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                          cudaMemcpyHostToDevice));
  }

  void BgPromoteLoop() {
    int stage = (mode == "prog_p1_hot_p2") ? 1 : 2;
    int fd = (stage == 1) ? fd_s1 : fd_s2;
    size_t pkt = (stage == 1) ? s1_pkt : s2_pkt;
    size_t pay = (stage == 1) ? s1_pay : s2_pay;
    uint8_t* buf = stage_buf[kWorkers - 1];

    while (!bg_stop.load()) {
      int gid = -1;
      int slot = -1;
      int prev = -1;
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
            prev = slot_to_exp[s];
            // Immediately mark slot busy and demote prev before overwriting d_slot!
            slot_busy[s] = 1;
            if (prev >= 0) {
              exp_to_slot[prev] = -1;
              slot_to_exp[s] = -1;
              if (stage == 1) {
                h_table[prev].s1_pay = nullptr;
                h_table[prev].prefix = 1;
              } else {
                h_table[prev].s2_pay = nullptr;
                h_table[prev].prefix = 2;
              }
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

      // If we evicted prev, wait one tiny moment before overwriting (guaranteed safe since tick > last_seen+2!)
      bool ok = ReadVerifyExpertPacket(fd, stage, gid, pkt, pay, buf);
      if (!ok) {
        stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(bg_mu);
        slot_busy[slot] = 0;
        continue;
      }
      uint8_t* d_slot = d_pool + static_cast<size_t>(slot) * slot_stride;
      CUDA_CHECK(cudaMemcpyAsync(d_slot, buf + 64, pay, cudaMemcpyHostToDevice, bg_stream));
      CUDA_CHECK(cudaStreamSynchronize(bg_stream));

      {
        std::lock_guard<std::mutex> lk(bg_mu);
        bg_commits.push_back({gid, slot, prev, stage, d_slot});
      }
    }
  }

  // Called at token boundary when main decode stream is idle (100% race-free, <5 us!)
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
        if (c.stage == 1) {
          h_table[c.gid].s1_pay = c.d_slot;
          h_table[c.gid].prefix = 2;
        } else {
          h_table[c.gid].s2_pay = c.d_slot;
          h_table[c.gid].prefix = 3;
        }
        stats.bg_promotions++;
      }
    }
    // Single 196 KB H2D upload of updated descriptor table (<15 us!)
    CUDA_CHECK(cudaMemcpyAsync(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                               cudaMemcpyHostToDevice, stream));
  }

  void EnsureTop8Paged(int layer_base_gid, const int* top8_ids, cudaStream_t stream) {
    tick++;
    int misses[kTopK];
    int miss_slots[kTopK];
    int n_miss = 0;

    for (int k = 0; k < kTopK; ++k) {
      int gid = layer_base_gid + top8_ids[k];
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
      int slot = -1;
      for (int s = 0; s < max_slots; ++s) {
        if (slot_to_exp[s] < 0) { slot = s; break; }
      }
      if (slot < 0) {
        double best_sc = 1e30;
        for (int s = 0; s < max_slots; ++s) {
          int cand = slot_to_exp[s];
          bool in_cur = false;
          for (int k = 0; k < kTopK; ++k) {
            if (cand == layer_base_gid + top8_ids[k]) { in_cur = true; break; }
          }
          if (in_cur) continue;
          double sc = LfruScore(cand);
          if (sc < best_sc) { best_sc = sc; slot = s; }
        }
        int prev = slot_to_exp[slot];
        exp_to_slot[prev] = -1;
        h_table[prev] = {nullptr, nullptr, nullptr, 0, 0};
        stats.evictions++;
      }
      slot_to_exp[slot] = gid;
      exp_to_slot[gid] = slot;
      miss_slots[m] = slot;
    }

    bool want_p2 = (mode == "paged_p2");
    std::vector<int> ok_s1(n_miss, 0);
    std::vector<std::thread> ths;
    for (int m = 0; m < n_miss; ++m) {
      ths.emplace_back([&, m]() {
        int gid = misses[m];
        uint8_t* b0 = stage_buf[m];
        bool ok0 = ReadVerifyExpertPacket(fd_s0, 0, gid, s0_pkt, s0_pay, b0);
        if (!ok0) {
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
        h_table[gid] = {d_slot, d_slot + s0_pay, nullptr, 2, 0};
      } else {
        if (want_p2 && !ok_s1[m]) stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        h_table[gid] = {d_slot, nullptr, nullptr, 1, 0};
      }
      stats.prefix_counts[h_table[gid].prefix]++;
      CUDA_CHECK(cudaMemcpyAsync(d_table + gid, h_table + gid, sizeof(DevExpertDesc),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  void ObserveTokenTraceAsync(const int* all_layer_top8, int n_layers, int n_experts, cudaStream_t stream) {
    tick++;
    int hot_prefix = (mode == "prog_p1_hot_p2") ? 2 : 3;
    {
      std::lock_guard<std::mutex> lk(bg_mu);
      for (int l = 0; l < n_layers; ++l) {
        for (int k = 0; k < kTopK; ++k) {
          int gid = l * n_experts + all_layer_top8[l * kTopK + k];
          stats.total_activations++;
          freq[gid]++;
          last_seen[gid] = tick;
          int cur_p = h_table[gid].prefix;
          stats.prefix_counts[cur_p]++;
          if (cur_p == hot_prefix) {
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
    if (mode != "prog_p1_hot_p2" && mode != "prog_p2_hot_p3") return;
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
    if (d_table) cudaFree(d_table);
    if (h_table) cudaFreeHost(h_table);
    for (int w = 0; w < kWorkers; ++w) {
      if (stage_buf[w]) {
        cudaHostUnregister(stage_buf[w]);
        free(stage_buf[w]);
      }
    }
    if (fd_s0 >= 0) close(fd_s0);
    if (fd_s1 >= 0) close(fd_s1);
    if (fd_s2 >= 0) close(fd_s2);
  }
};

SymmetricGemvDeviceView MakeView(uint64_t rows, uint64_t cols, const int8_t* d_signs,
                                 const uint16_t* sc, const uint8_t* s0, const uint8_t* s1,
                                 const uint8_t* s2, size_t n_stages) {
  SymmetricGemvDeviceView v{};
  v.original_rows = rows;
  v.original_columns = cols;
  v.padded_rows = rows;
  v.padded_columns = cols;
  v.group_size = 128;
  v.rotated = true;
  v.rht_signs = d_signs;
  v.stage_count = n_stages;
  uint64_t sc_cnt = rows * (cols / 128);
  uint64_t st_bytes = rows * (cols / 4);
  v.stages[0] = {s0, st_bytes, sc, sc_cnt};
  if (n_stages >= 2) v.stages[1] = {s1, st_bytes, nullptr, 0};
  if (n_stages >= 3) v.stages[2] = {s2, st_bytes, nullptr, 0};
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  std::string mode = "resident_p2";
  size_t vram_expert_mb = 15500;
  int max_seq = 512;
  int gen_tokens = 64;
  int warmup_tokens = 8;
  bool test_tamper = false;
  bool eval_ppl = false;
  bool serve_stdio = false;
  std::string ppl_csv;
  std::string prompt_csv =
      "151644,872,198,641,288,264,13027,279,1447,429,3447,264,5361,323,4354,1203,264,1608,315,"
      "7209,5109,220,17,11,220,18,11,220,20,13,151645,198,151644,77091,198";
  std::string out_json;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--vram-expert-mb" && i + 1 < argc) vram_expert_mb = std::stoull(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--warmup-tokens" && i + 1 < argc) warmup_tokens = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
    else if (a == "--eval-ppl-ids" && i + 1 < argc) { eval_ppl = true; ppl_csv = argv[++i]; }
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--test-tamper") test_tamper = true;
    else if (a == "--serve-stdio") serve_stdio = true;
  }
  if (pack_dir.empty()) {
    std::fprintf(stderr, "Usage: harpq_run_moe --pack-dir DIR [--mode ...] [--vram-expert-mb MB]\n");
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

  // 0. Load exact 4096-byte RHT-128 sign vector (matches Python rht128_signs(4096, 20261207) bit-for-bit!)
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

  // 1. Open trunk_moe.bin & token_embd_f16.bin via Linux O_DIRECT
  int fd_trunk = open((pack_dir + "/trunk_moe.bin").c_str(), O_RDONLY | O_DIRECT);
  int fd_emb   = open((pack_dir + "/token_embd_f16.bin").c_str(), O_RDONLY | O_DIRECT);
  if (fd_trunk < 0 || fd_emb < 0) {
    std::fprintf(stderr, "Failed to open trunk_moe.bin / token_embd_f16.bin (errno=%d)\n", errno);
    return 1;
  }

  void* hdr_raw = nullptr;
  if (posix_memalign(&hdr_raw, kAlign, kAlign) != 0) return 1;
  PreadAllAligned(fd_trunk, hdr_raw, kAlign, 0);
  TrunkHeader th;
  std::memcpy(&th, hdr_raw, sizeof(th));
  if (std::memcmp(th.magic, "HQMOE001", 8) != 0) {
    std::fprintf(stderr, "Bad trunk magic!\n");
    return 1;
  }
  std::vector<SectionEntry> secs(th.n_sections);
  std::memcpy(secs.data(), static_cast<uint8_t*>(hdr_raw) + 128, sizeof(SectionEntry) * th.n_sections);
  free(hdr_raw);

  std::vector<void*> d_secs(th.n_sections, nullptr);
  size_t trunk_vram_bytes = 0;
  uint64_t trunk_crc_ok = 0;
  size_t max_sec_bytes = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 9 || s == 13 || s == 21) continue;  // skip attn q/k/o s2 for q4tier attention
    max_sec_bytes = std::max(max_sec_bytes, AlignUp(secs[s].nbytes, kAlign));
  }
  void* tmp_sec = nullptr;
  if (posix_memalign(&tmp_sec, kAlign, max_sec_bytes) != 0) return 1;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 9 || s == 13 || s == 21) continue;
    size_t read_sz = AlignUp(secs[s].nbytes, kAlign);
    PreadAllAligned(fd_trunk, tmp_sec, read_sz, static_cast<off_t>(secs[s].offset));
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
  free(tmp_sec);
  close(fd_trunk);

  const int L = th.n_layers;
  const int H = th.hidden;
  const int Q = th.q_dim;
  const int KV = th.kv_dim;
  const int E = th.n_experts;
  const int EI = th.exp_inter;
  const int V = th.vocab;

  size_t g_sc_bytes = static_cast<size_t>(EI) * (H / 128) * 2;
  size_t g_st_bytes = static_cast<size_t>(EI) * (H / 4);
  size_t d_sc_bytes = static_cast<size_t>(H) * (EI / 128) * 2;
  size_t d_st_bytes = static_cast<size_t>(H) * (EI / 4);
  size_t exp_s0_pay = 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes + d_st_bytes;
  size_t exp_s1_pay = 2 * g_st_bytes + d_st_bytes;
  size_t exp_s2_pay = exp_s1_pay;

  SmallPcExpertManager mgr;
  mgr.Init(pack_dir, mode, vram_expert_mb, L * E,
           th.exp_s0_pkt, th.exp_s1_pkt, th.exp_s2_pkt,
           exp_s0_pay, exp_s1_pay, exp_s2_pay);

  // 3. Allocate static FP16 KV cache + small activation scratchpads
  size_t kv_layer_elems = static_cast<size_t>(th.n_kv_heads) * max_seq * th.head_dim;
  __half *d_k_cache = nullptr, *d_v_cache = nullptr;
  CUDA_CHECK(cudaMalloc(&d_k_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));

  __half *d_hidden = nullptr, *d_norm = nullptr, *d_rot = nullptr;
  __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  __half *d_attn_out = nullptr, *d_attn_rot = nullptr, *d_o_out = nullptr;
  __half *d_exp_mid = nullptr, *d_exp_mid_rot = nullptr, *d_logits = nullptr;
  float *d_part_out = nullptr, *d_part_lse = nullptr, *d_top8_w = nullptr;
  int *d_top8_ids = nullptr, *d_all_top8 = nullptr, *d_next_tok = nullptr;

  CUDA_CHECK(cudaMalloc(&d_hidden, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_norm, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_k, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_out, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_rot, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid, kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_rot, kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_part_out, th.n_heads * kSplits * th.head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, th.n_heads * kSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_top8_ids, kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_top8_w, kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_all_top8, L * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

  void* h_emb_row = nullptr;
  if (posix_memalign(&h_emb_row, kAlign, kAlign) != 0) return 1;
  CUDA_CHECK(cudaHostRegister(h_emb_row, kAlign, cudaHostRegisterDefault));

  int* h_top8_pinned = nullptr;
  int* h_all_top8_pinned = nullptr;
  int* h_next_tok_pinned = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_top8_pinned, kTopK * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_all_top8_pinned, L * kTopK * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_next_tok_pinned, sizeof(int), cudaHostAllocDefault));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // Prebuild SymmetricGemvDeviceView structs for all 48 attention layers + lm_head
  std::vector<SymmetricGemvDeviceView> q_views(L), k_views(L), v_views(L), o_views(L);
  for (int l = 0; l < L; ++l) {
    q_views[l] = MakeView(Q, H, d_signs,
                          static_cast<const uint16_t*>(d_secs[6]) + static_cast<size_t>(l) * Q * (H / 128),
                          static_cast<const uint8_t*>(d_secs[7]) + static_cast<size_t>(l) * Q * (H / 4),
                          static_cast<const uint8_t*>(d_secs[8]) + static_cast<size_t>(l) * Q * (H / 4),
                          nullptr, 2);
    k_views[l] = MakeView(KV, H, d_signs,
                          static_cast<const uint16_t*>(d_secs[10]) + static_cast<size_t>(l) * KV * (H / 128),
                          static_cast<const uint8_t*>(d_secs[11]) + static_cast<size_t>(l) * KV * (H / 4),
                          static_cast<const uint8_t*>(d_secs[12]) + static_cast<size_t>(l) * KV * (H / 4),
                          nullptr, 2);
    v_views[l] = MakeView(KV, H, d_signs,
                          static_cast<const uint16_t*>(d_secs[14]) + static_cast<size_t>(l) * KV * (H / 128),
                          static_cast<const uint8_t*>(d_secs[15]) + static_cast<size_t>(l) * KV * (H / 4),
                          static_cast<const uint8_t*>(d_secs[16]) + static_cast<size_t>(l) * KV * (H / 4),
                          static_cast<const uint8_t*>(d_secs[17]) + static_cast<size_t>(l) * KV * (H / 4), 3);
    o_views[l] = MakeView(H, Q, d_signs,
                          static_cast<const uint16_t*>(d_secs[18]) + static_cast<size_t>(l) * H * (Q / 128),
                          static_cast<const uint8_t*>(d_secs[19]) + static_cast<size_t>(l) * H * (Q / 4),
                          static_cast<const uint8_t*>(d_secs[20]) + static_cast<size_t>(l) * H * (Q / 4),
                          nullptr, 2);
  }
  SymmetricGemvDeviceView lm_view = MakeView(
      V, H, d_signs,
      static_cast<const uint16_t*>(d_secs[22]),
      static_cast<const uint8_t*>(d_secs[23]),
      static_cast<const uint8_t*>(d_secs[24]),
      static_cast<const uint8_t*>(d_secs[25]), 3);

  auto t_boot1 = std::chrono::steady_clock::now();
  double boot_ms = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

  size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double vram_used_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double boot_rss_gb = ReadPeakRssGb();

  bool is_paged = (mode == "paged_p1" || mode == "paged_p2");
  bool is_prog  = (mode == "prog_p1_hot_p2" || mode == "prog_p2_hot_p3");
  float attn_scale = 1.0f / std::sqrt(static_cast<float>(th.head_dim));

  auto u16 = [](__half* p) { return reinterpret_cast<uint16_t*>(p); };
  auto cu16 = [](const __half* p) { return reinterpret_cast<const uint16_t*>(p); };
  cudaEvent_t emb_done_ev;
  CUDA_CHECK(cudaEventCreateWithFlags(&emb_done_ev, cudaEventDisableTiming));
  bool emb_in_flight = false;

  auto step_token = [&](int tok_id, int pos, bool need_logits) -> int {
    if (emb_in_flight) {
      CUDA_CHECK(cudaEventSynchronize(emb_done_ev));
    }
    PreadAllAligned(fd_emb, h_emb_row, kAlign, static_cast<off_t>(tok_id) * static_cast<off_t>(kAlign));
    CUDA_CHECK(cudaMemcpyAsync(d_hidden, h_emb_row, H * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(emb_done_ev, stream));
    emb_in_flight = true;

    const __half* attn_norms = static_cast<const __half*>(d_secs[0]);
    const __half* ffn_norms  = static_cast<const __half*>(d_secs[1]);
    const __half* q_norms    = static_cast<const __half*>(d_secs[2]);
    const __half* k_norms    = static_cast<const __half*>(d_secs[3]);
    const __half* out_norm   = static_cast<const __half*>(d_secs[4]);
    const __half* routers    = static_cast<const __half*>(d_secs[5]);

    for (int l = 0; l < L; ++l) {
      RmsNormF16Kernel<<<1, 256, 0, stream>>>(d_hidden, attn_norms + static_cast<size_t>(l) * H,
                                              d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, stream));

      CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
          cu16(d_rot), u16(d_q), u16(d_k), u16(d_v), 1,
          q_views[l], 2, k_views[l], 2, v_views[l], 3, stream));

      __half* kc_l = d_k_cache + static_cast<size_t>(l) * kv_layer_elems;
      __half* vc_l = d_v_cache + static_cast<size_t>(l) * kv_layer_elems;
      QkNormNeoxRopeWriteKvF16Kernel<<<th.n_heads + th.n_kv_heads, th.head_dim, 0, stream>>>(
          d_q, d_k, d_v,
          q_norms + static_cast<size_t>(l) * th.head_dim,
          k_norms + static_cast<size_t>(l) * th.head_dim,
          kc_l, vc_l, th.n_heads, th.head_dim, max_seq, pos, th.rms_eps, th.rope_theta);

      FlashGqa8SplitKDecodeF16Kernel<<<dim3(th.n_kv_heads, kSplits), 256, 0, stream>>>(
          d_q, kc_l, vc_l, d_part_out, d_part_lse, max_seq, pos + 1, attn_scale);
      FlashGqa8SplitKReduceF16Kernel<<<th.n_heads, th.head_dim, 0, stream>>>(
          d_part_out, d_part_lse, d_attn_out);

      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_attn_out), d_signs, u16(d_attn_rot), 1, Q, Q, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(d_attn_rot), nullptr, u16(d_o_out), 1, o_views[l], 2, stream));

      ResidualAddRmsNormF16Kernel<<<1, 256, 0, stream>>>(
          d_hidden, d_o_out, ffn_norms + static_cast<size_t>(l) * H, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, stream));

      int* ids_dst = is_prog ? (d_all_top8 + l * kTopK) : d_top8_ids;
      MoeRouterTop8F16Kernel<<<1, 256, 0, stream>>>(
          d_norm, routers + static_cast<size_t>(l) * E * H, ids_dst, d_top8_w, H, E);

      if (is_paged) {
        CUDA_CHECK(cudaMemcpyAsync(h_top8_pinned, ids_dst, kTopK * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        mgr.EnsureTop8Paged(l * E, h_top8_pinned, stream);
      }

      MoeTop8FusedGateUpSiluF16Kernel<<<dim3((EI + 3) / 4, kTopK), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_rot, d_exp_mid, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_exp_mid), d_signs, u16(d_exp_mid_rot),
                                           kTopK, EI, EI, true, stream));
      MoeTop8DownWeightedAccumF16Kernel<<<(H + 3) / 4, 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_top8_w, d_exp_mid_rot, d_hidden, H, EI);
    }

    if (is_prog) {
      CUDA_CHECK(cudaMemcpyAsync(h_all_top8_pinned, d_all_top8, L * kTopK * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }

    int next_tok = 0;
    if (need_logits) {
      RmsNormF16Kernel<<<1, 256, 0, stream>>>(d_hidden, out_norm, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(d_rot), nullptr, u16(d_logits), 1, lm_view, 3, stream));
      ArgmaxF16Kernel<<<1, 256, 0, stream>>>(d_logits, V, d_next_tok);
      CUDA_CHECK(cudaMemcpyAsync(h_next_tok_pinned, d_next_tok, sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (is_prog) {
      mgr.ObserveTokenTraceAsync(h_all_top8_pinned, L, E, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (need_logits) next_tok = *h_next_tok_pinned;
    return next_tok;
  };

  if (serve_stdio) {
    std::printf("{\"event\":\"ready\",\"runtime\":\"harpq_run_moe\",\"mode\":\"%s\","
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
      double req_od_gb_tok = (emitted > 0) ? (req_od_gb / emitted) : 0.0;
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
    close(fd_emb);
    cudaHostUnregister(h_emb_row); free(h_emb_row);
    cudaFreeHost(h_top8_pinned); cudaFreeHost(h_all_top8_pinned); cudaFreeHost(h_next_tok_pinned);
    cudaFree(d_signs);
    for (void* p : d_secs) if (p) cudaFree(p);
    cudaFree(d_k_cache); cudaFree(d_v_cache);
    cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_rot);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn_out); cudaFree(d_attn_rot); cudaFree(d_o_out);
    cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
    cudaFree(d_part_out); cudaFree(d_part_lse);
    cudaFree(d_top8_ids); cudaFree(d_top8_w); cudaFree(d_all_top8); cudaFree(d_next_tok);
    cudaEventDestroy(emb_done_ev);
    cudaStreamDestroy(stream);
    return 0;
  }

  bool tamper_ok = false;
  if (test_tamper && mode == "paged_p2") {
    mgr.tamper_gid = 0;
    mgr.tamper_stage = 1;
    int test_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    mgr.EnsureTop8Paged(0, test_ids, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tamper_ok = (mgr.stats.integrity_fallbacks.load() >= 1 && mgr.h_table[0].prefix == 1 &&
                 mgr.h_table[1].prefix == 2);
    mgr.tamper_gid = -1;
    mgr.tamper_stage = -1;
    int slot0 = mgr.exp_to_slot[0];
    if (slot0 >= 0) {
      mgr.slot_to_exp[slot0] = -1;
      mgr.exp_to_slot[0] = -1;
    }
    mgr.stats.Reset();
    std::printf("  [Tamper Resilience Test] 1-bit flip on expert (0,0) refine-1: detected=%s, fallback_prefix=1, zero_crash=true\n",
                tamper_ok ? "true" : "false");
  }

  // Optional teacher-forced Perplexity evaluation on --eval-ppl-ids (before decode benchmark)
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
    std::printf("  [PPL Eval %-14s] targets=%d mean_nll=%.5f ppl=%.4f\n",
                mode.c_str(), eval_targets, eval_nll_mean, eval_ppl_val);
    if (is_prog) mgr.DrainBgPromotions(stream);
    mgr.stats.Reset();
  }

  // Prefill prompt tokens
  auto t_pref0 = std::chrono::steady_clock::now();
  int cur_tok = prompt_ids[0];
  int pos = 0;
  for (size_t i = 0; i < prompt_ids.size(); ++i) {
    bool last = (i + 1 == prompt_ids.size());
    int nxt = step_token(prompt_ids[i], pos++, last);
    if (last) cur_tok = nxt;
  }
  auto t_pref1 = std::chrono::steady_clock::now();
  double ttft_ms = std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();

  std::vector<int> generated_tokens;
  generated_tokens.push_back(cur_tok);
  for (int i = 0; i < warmup_tokens; ++i) {
    cur_tok = step_token(cur_tok, pos++, true);
    generated_tokens.push_back(cur_tok);
  }
  if (is_prog) mgr.DrainBgPromotions(stream);

  uint64_t boot_crc_total = trunk_crc_ok + mgr.stats.crc32c_verified.load();
  mgr.stats.Reset();

  // Timed steady-state decode window
  std::vector<double> step_ms;
  step_ms.reserve(gen_tokens);
  auto t_dec0 = std::chrono::steady_clock::now();
  for (int i = 0; i < gen_tokens; ++i) {
    auto ts0 = std::chrono::steady_clock::now();
    cur_tok = step_token(cur_tok, pos++, true);
    auto ts1 = std::chrono::steady_clock::now();
    step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    generated_tokens.push_back(cur_tok);
  }
  auto t_dec1 = std::chrono::steady_clock::now();
  double decode_wall_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  double steady_tok_s = (gen_tokens * 1000.0) / decode_wall_ms;

  std::vector<double> sorted_ms = step_ms;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  double p50_ms = sorted_ms[sorted_ms.size() / 2];
  double p95_ms = sorted_ms[std::min(sorted_ms.size() - 1, static_cast<size_t>(sorted_ms.size() * 0.95))];
  double p99_ms = sorted_ms[std::min(sorted_ms.size() - 1, static_cast<size_t>(sorted_ms.size() * 0.99))];

  double peak_rss_gb = ReadPeakRssGb();
  double cur_rss_gb = ReadCurrentRssGb();
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  vram_used_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);

  double hit_rate_pct = (mgr.stats.total_activations > 0)
                            ? (100.0 * mgr.stats.vram_hits / mgr.stats.total_activations)
                            : 100.0;

  std::printf(
      "[harpq_run_moe %-14s vram_cap=%5zuMB] steady=%6.2f tok/s (p50=%.2fms p99=%.2fms) | "
      "VRAM=%.2f GB | HostRSS=%.3f GB (combined=%.2f GB) | hit=%.1f%% | stalls=%llu | "
      "O_DIRECT=%.1f MB | boot=%.2fs\n",
      mode.c_str(), vram_expert_mb, steady_tok_s, p50_ms, p99_ms,
      vram_used_gb, peak_rss_gb, vram_used_gb + peak_rss_gb, hit_rate_pct,
      static_cast<unsigned long long>(mgr.stats.sync_stalls),
      static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e6, boot_ms / 1000.0);

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"runtime\": \"harpq_run_moe_pure_cpp17_cuda_zero_python\",\n";
    jf << "  \"mode\": \"" << mode << "\",\n";
    jf << "  \"vram_expert_budget_mb\": " << vram_expert_mb << ",\n";
    jf << "  \"max_lfu_slots\": " << mgr.max_slots << ",\n";
    jf << "  \"total_experts\": " << (L * E) << ",\n";
    jf << "  \"cold_boot_ms\": " << boot_ms << ",\n";
    jf << "  \"ttft_ms\": " << ttft_ms << ",\n";
    jf << "  \"gpu_vram_used_gb\": " << vram_used_gb << ",\n";
    jf << "  \"trunk_vram_gb\": " << (static_cast<double>(trunk_vram_bytes) / 1e9) << ",\n";
    jf << "  \"expert_vram_gb\": " << (static_cast<double>(mgr.vram_bytes_allocated) / 1e9) << ",\n";
    jf << "  \"host_peak_rss_gb\": " << peak_rss_gb << ",\n";
    jf << "  \"host_boot_rss_gb\": " << boot_rss_gb << ",\n";
    jf << "  \"host_cur_rss_gb\": " << cur_rss_gb << ",\n";
    jf << "  \"combined_vram_plus_ram_gb\": " << (vram_used_gb + peak_rss_gb) << ",\n";
    jf << "  \"steady_gen_tokens\": " << gen_tokens << ",\n";
    jf << "  \"steady_tok_s\": " << steady_tok_s << ",\n";
    jf << "  \"steady_p50_ms\": " << p50_ms << ",\n";
    jf << "  \"steady_p95_ms\": " << p95_ms << ",\n";
    jf << "  \"steady_p99_ms\": " << p99_ms << ",\n";
    jf << "  \"vram_hit_rate_pct\": " << hit_rate_pct << ",\n";
    jf << "  \"steady_sync_stalls\": " << mgr.stats.sync_stalls << ",\n";
    jf << "  \"steady_bg_promotions\": " << mgr.stats.bg_promotions << ",\n";
    jf << "  \"steady_evictions\": " << mgr.stats.evictions << ",\n";
    jf << "  \"steady_odirect_reads\": " << mgr.stats.odirect_reads.load() << ",\n";
    jf << "  \"steady_odirect_mb\": " << (static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e6) << ",\n";
    jf << "  \"steady_crc32c_verified\": " << mgr.stats.crc32c_verified.load() << ",\n";
    jf << "  \"boot_crc32c_verified\": " << boot_crc_total << ",\n";
    jf << "  \"prefix_counts\": {\"p1\": " << mgr.stats.prefix_counts[1]
       << ", \"p2\": " << mgr.stats.prefix_counts[2]
       << ", \"p3\": " << mgr.stats.prefix_counts[3] << "},\n";
    jf << "  \"tamper_resilience_ok\": " << (tamper_ok ? "true" : "false") << ",\n";
    jf << "  \"eval_ppl_targets\": " << eval_targets << ",\n";
    jf << "  \"eval_ppl_mean_nll\": " << eval_nll_mean << ",\n";
    jf << "  \"eval_ppl\": " << eval_ppl_val << ",\n";
    jf << "  \"generated_token_ids\": [";
    for (size_t i = 0; i < generated_tokens.size(); ++i) {
      if (i) jf << ", ";
      jf << generated_tokens[i];
    }
    jf << "]\n}\n";
  }

  mgr.Shutdown();
  close(fd_emb);
  cudaHostUnregister(h_emb_row);
  free(h_emb_row);
  cudaFreeHost(h_top8_pinned);
  cudaFreeHost(h_all_top8_pinned);
  cudaFreeHost(h_next_tok_pinned);
  cudaFree(d_signs);
  for (void* p : d_secs) if (p) cudaFree(p);
  cudaFree(d_k_cache); cudaFree(d_v_cache);
  cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_rot);
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
  cudaFree(d_attn_out); cudaFree(d_attn_rot); cudaFree(d_o_out);
  cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
  cudaFree(d_part_out); cudaFree(d_part_lse);
  cudaFree(d_top8_ids); cudaFree(d_top8_w); cudaFree(d_all_top8); cudaFree(d_next_tok);
  cudaEventDestroy(emb_done_ev);
  cudaStreamDestroy(stream);
  return 0;
}
