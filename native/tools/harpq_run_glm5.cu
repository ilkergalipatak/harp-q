// HARP-Q Pure C++17/CUDA Standalone Frontier MoE+MLA Runtime for GLM-5.3 (744B, glm-dsa / HQGLM001)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Designed to execute GLM-5.3 (744B total params, 40B active, 78 layers: 3 dense + 75 MoE with
// 256 routed + 1 shared expert = 19,200 routed experts, matrix-absorbed MLA, no MTP head) inside
// tight consumer GPU VRAM (16 GB & 24 GB) AND tiny Host RAM (< 0.5 GB VmHWM) via:
//   - On-disk 4096B-aligned demand-read token_embd_f16.bin (12,288 B/row; ZERO VRAM & ZERO Host RAM!)
//   - Matrix-absorbed MLA with compressed KV cache [L, max_seq, 576] FP16 (~184 MB for all 78 layers!)
//   - Progressive HQSP0001 (g=128, RHT-128) trunk (~10.2 GB VRAM) + 19,200 on-disk experts
//   - Hardware SSE4.2 CRC32C verified parallel O_DIRECT paging (8 NVMe threads) with LFRU VRAM pool
//   - Five Small-PC operating modes:
//       resident_p2      : all experts at p2 in VRAM (small/synthetic checkpoints)
//       resident_p1      : all experts at p1 in VRAM (small/synthetic checkpoints)
//       paged_p2         : LFRU VRAM pool (--vram-expert-mb) + parallel O_DIRECT paging at p2 (16/24 GB VRAM!)
//       paged_p1         : LFRU VRAM pool + parallel O_DIRECT paging at p1 (1.94x more slots & 1.94x less SSD!)
//       paged_prog_p1_p2 : Split LFRU s0/s1 pools; Top-K hot ranks (--prog-hot-k) run p2, cold tail runs p1!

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
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "harpq/symmetric_progressive_gemv.hpp"

using harpq::native_runtime::LaunchRht128InputBatchF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluF16;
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
constexpr int kGroupSize = 128;
constexpr int kMlaSplits = 16;
constexpr int kMaxTopK = 16;
constexpr int kWorkers = 8;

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
  uint32_t n_dense_layers;
  uint32_t n_moe_layers;
  uint32_t hidden;
  uint32_t dense_inter;
  uint32_t exp_inter;
  uint32_t shared_inter;
  uint32_t n_heads;
  uint32_t q_lora_rank;
  uint32_t kv_lora_rank;
  uint32_t qk_nope_dim;
  uint32_t qk_nope_pad;
  uint32_t qk_rope_dim;
  uint32_t v_head_dim;
  uint32_t kv_a_pad;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t vocab;
  uint32_t emb_row_align;
  uint32_t max_rht_cols;
  uint32_t rope_interleave;
  float rms_eps;
  float rope_theta;
  float routed_scale;
  float attn_scale;
  uint32_t exp_s0_pkt;
  uint32_t exp_s1_pkt;
  uint32_t st_qa;
  uint32_t st_qb;
  uint32_t st_kva;
  uint32_t st_kb;
  uint32_t st_vb;
  uint32_t st_o;
  uint32_t st_ffn;
  uint32_t st_lm;
  uint32_t n_sections;
};
static_assert(sizeof(TrunkHeader) == 156, "TrunkHeader must be 156 bytes");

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

struct RowMajorHqsp128View {
  const uint16_t* scales = nullptr;
  const uint8_t* s0 = nullptr;
  const uint8_t* s1 = nullptr;
  const uint8_t* s2 = nullptr;
  const uint8_t* s3 = nullptr;
  int stages = 0;
};

struct LayerViews {
  const float* attn_norm = nullptr;
  const float* q_a_norm = nullptr;
  const float* kv_a_norm = nullptr;
  const float* ffn_norm = nullptr;

  SymmetricGemvDeviceView q_a;
  SymmetricGemvDeviceView q_b;
  SymmetricGemvDeviceView kv_a_mqa;
  RowMajorHqsp128View k_b;
  RowMajorHqsp128View v_b;
  SymmetricGemvDeviceView o_proj;

  bool is_dense = false;
  SymmetricGemvDeviceView ffn_gate;
  SymmetricGemvDeviceView ffn_up;
  SymmetricGemvDeviceView ffn_down;

  const __half* router_w = nullptr;
  const float* exp_probs_b = nullptr;
  SymmetricGemvDeviceView shexp_gate;
  SymmetricGemvDeviceView shexp_up;
  SymmetricGemvDeviceView shexp_down;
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

__global__ void ResidualAddF16ToF32Kernel(float* __restrict__ hidden,
                                          const __half* __restrict__ add_f16, int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) hidden[i] += __half2float(add_f16[i]);
}

__global__ void RmsNormF32ToF16Kernel(const float* __restrict__ hidden,
                                      const float* __restrict__ weight,
                                      __half* __restrict__ out_norm, int dim, float eps) {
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

__global__ void RmsNormF16InPlaceKernel(__half* __restrict__ vec,
                                        const float* __restrict__ weight, int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = __half2float(vec[i]);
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
    vec[i] = __float2half(__half2float(vec[i]) * inv * weight[i]);
  }
}

__global__ void ResidualAddF16RmsNormF32ToF16Kernel(float* __restrict__ hidden,
                                                    const __half* __restrict__ add_f16,
                                                    const float* __restrict__ weight,
                                                    __half* __restrict__ out_norm,
                                                    int dim, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = hidden[i] + __half2float(add_f16[i]);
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

// Split q_full [n_heads, qk_nope_dim + qk_rope_dim] -> q_nope [n_heads, qk_nope_dim]
// and q_pe [n_heads, qk_rope_dim] with RoPE applied (interleaved NORM pairs if rope_interleave==1).
// Grid: (n_heads), Block: 256
__global__ void SplitAndRopeQKernel(const __half* __restrict__ q_full,
                                    __half* __restrict__ q_nope,
                                    __half* __restrict__ q_pe,
                                    const float* __restrict__ rope_cos_pos,
                                    const float* __restrict__ rope_sin_pos,
                                    int qk_nope_dim, int qk_rope_dim, int rope_interleave) {
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int qk_head_dim = qk_nope_dim + qk_rope_dim;
  const __half* qh = q_full + h * qk_head_dim;
  __half* qn = q_nope + h * qk_nope_dim;
  __half* qp = q_pe + h * qk_rope_dim;

  for (int i = tid; i < qk_nope_dim; i += blockDim.x) {
    qn[i] = qh[i];
  }
  int half_r = qk_rope_dim >> 1;
  if (tid < half_r) {
    float c = rope_cos_pos[tid];
    float s = rope_sin_pos[tid];
    const __half* rp = qh + qk_nope_dim;
    if (rope_interleave) {
      float x0 = __half2float(rp[2 * tid]);
      float x1 = __half2float(rp[2 * tid + 1]);
      qp[2 * tid] = __float2half(x0 * c - x1 * s);
      qp[2 * tid + 1] = __float2half(x0 * s + x1 * c);
    } else {
      float x0 = __half2float(rp[tid]);
      float x1 = __half2float(rp[tid + half_r]);
      qp[tid] = __float2half(x0 * c - x1 * s);
      qp[tid + half_r] = __float2half(x0 * s + x1 * c);
    }
  }
}

// RMSNorm kv_cmpr [kv_lora_rank] + RoPE k_pe [qk_rope_dim] -> write compressed KV cache [pos, kv_lora_rank + qk_rope_dim]
// Grid: 1, Block: 256
__global__ void KvANormRopeWriteCacheKernel(const __half* __restrict__ kv_a,
                                            const float* __restrict__ kv_a_norm,
                                            const float* __restrict__ rope_cos_pos,
                                            const float* __restrict__ rope_sin_pos,
                                            __half* __restrict__ kv_cache_layer,
                                            int kv_lora_rank, int qk_rope_dim,
                                            int pos, float eps, int rope_interleave) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sum_sq = 0.0f;
  for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
    float v = __half2float(kv_a[i]);
    sum_sq += v * v;
  }
  sum_sq = WarpReduceSum(sum_sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(kv_lora_rank) + eps);
  }
  __syncthreads();

  int kv_stride = kv_lora_rank + qk_rope_dim;
  __half* dst = kv_cache_layer + static_cast<size_t>(pos) * kv_stride;
  float inv = s_inv;
  for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
    dst[i] = __float2half(__half2float(kv_a[i]) * inv * kv_a_norm[i]);
  }
  int half_r = qk_rope_dim >> 1;
  if (tid < half_r) {
    float c = rope_cos_pos[tid];
    float s = rope_sin_pos[tid];
    const __half* rp = kv_a + kv_lora_rank;
    __half* kp_dst = dst + kv_lora_rank;
    if (rope_interleave) {
      float x0 = __half2float(rp[2 * tid]);
      float x1 = __half2float(rp[2 * tid + 1]);
      kp_dst[2 * tid] = __float2half(x0 * c - x1 * s);
      kp_dst[2 * tid + 1] = __float2half(x0 * s + x1 * c);
    } else {
      float x0 = __half2float(rp[tid]);
      float x1 = __half2float(rp[tid + half_r]);
      kp_dst[tid] = __float2half(x0 * c - x1 * s);
      kp_dst[tid + half_r] = __float2half(x0 * s + x1 * c);
    }
  }
}

__device__ __forceinline__ float DecodeDot4U8(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
                                              int prefix,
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
  } else if (prefix == 3) {
    int c0 = ((static_cast<int>((b0 >> 0) & 3) << 4) | (static_cast<int>((b1 >> 0) & 3) << 2) |
              static_cast<int>((b2 >> 0) & 3)) * 2 - 63;
    int c1 = ((static_cast<int>((b0 >> 2) & 3) << 4) | (static_cast<int>((b1 >> 2) & 3) << 2) |
              static_cast<int>((b2 >> 2) & 3)) * 2 - 63;
    int c2 = ((static_cast<int>((b0 >> 4) & 3) << 4) | (static_cast<int>((b1 >> 4) & 3) << 2) |
              static_cast<int>((b2 >> 4) & 3)) * 2 - 63;
    int c3 = ((static_cast<int>((b0 >> 6) & 3) << 4) | (static_cast<int>((b1 >> 6) & 3) << 2) |
              static_cast<int>((b2 >> 6) & 3)) * 2 - 63;
    return 0.0625f * (c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3);
  } else {
    int c0 = ((static_cast<int>((b0 >> 0) & 3) << 6) | (static_cast<int>((b1 >> 0) & 3) << 4) |
              (static_cast<int>((b2 >> 0) & 3) << 2) | static_cast<int>((b3 >> 0) & 3)) * 2 - 255;
    int c1 = ((static_cast<int>((b0 >> 2) & 3) << 6) | (static_cast<int>((b1 >> 2) & 3) << 4) |
              (static_cast<int>((b2 >> 2) & 3) << 2) | static_cast<int>((b3 >> 2) & 3)) * 2 - 255;
    int c2 = ((static_cast<int>((b0 >> 4) & 3) << 6) | (static_cast<int>((b1 >> 4) & 3) << 4) |
              (static_cast<int>((b2 >> 4) & 3) << 2) | static_cast<int>((b3 >> 4) & 3)) * 2 - 255;
    int c3 = ((static_cast<int>((b0 >> 6) & 3) << 6) | (static_cast<int>((b1 >> 6) & 3) << 4) |
              (static_cast<int>((b2 >> 6) & 3) << 2) | static_cast<int>((b3 >> 6) & 3)) * 2 - 255;
    return 0.015625f * (c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3);
  }
}

// Batched per-head HQSP0001 (g=128, row-major scales) GEMV for MLA k_b and v_b!
// Grid: ((out_dim + 3) / 4, n_heads), Block: 128 (4 warps)
__global__ void BatchedHeadHqsp128GemvF16Kernel(const __half* __restrict__ x_rot,
                                                const uint16_t* __restrict__ scales,
                                                const uint8_t* __restrict__ s0,
                                                const uint8_t* __restrict__ s1,
                                                const uint8_t* __restrict__ s2,
                                                const uint8_t* __restrict__ s3,
                                                __half* __restrict__ out_f16,
                                                int out_dim, int in_dim, int prefix) {
  int head = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= out_dim) return;

  int nb = in_dim >> 7;
  int row_packed = in_dim >> 2;
  size_t global_row = static_cast<size_t>(head) * out_dim + row;

  const uint16_t* r_sc = scales + global_row * nb;
  const uint8_t* r_s0 = s0 + global_row * row_packed;
  const uint8_t* r_s1 = (prefix >= 2) ? (s1 + global_row * row_packed) : nullptr;
  const uint8_t* r_s2 = (prefix >= 3) ? (s2 + global_row * row_packed) : nullptr;
  const uint8_t* r_s3 = (prefix >= 4) ? (s3 + global_row * row_packed) : nullptr;
  const __half* xh = x_rot + static_cast<size_t>(head) * in_dim;

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    float sc = __half2float(__ushort_as_half(__ldg(r_sc + b)));
    int byte_idx = b * 32 + lane;
    uint8_t b0 = r_s0[byte_idx];
    uint8_t b1 = (prefix >= 2) ? r_s1[byte_idx] : 0u;
    uint8_t b2 = (prefix >= 3) ? r_s2[byte_idx] : 0u;
    uint8_t b3 = (prefix >= 4) ? r_s3[byte_idx] : 0u;
    int col = b * 128 + lane * 4;
    float x0 = __half2float(xh[col + 0]);
    float x1 = __half2float(xh[col + 1]);
    float x2 = __half2float(xh[col + 2]);
    float x3 = __half2float(xh[col + 3]);
    acc += DecodeDot4U8(b0, b1, b2, b3, prefix, x0, x1, x2, x3) * sc;
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    out_f16[global_row] = __float2half(acc);
  }
}

// Matrix-Absorbed FlashMLA Split-K Decode (supports kv_lora_rank <= 512, qk_rope_dim <= 256)
// Grid: (n_heads, kMlaSplits), Block: 256
__global__ void FlashMlaSplitKDecodeKernel(const __half* __restrict__ q_abs,
                                           const __half* __restrict__ q_pe,
                                           const __half* __restrict__ kv_cache_layer,
                                           float* __restrict__ part_out,
                                           float* __restrict__ part_lse,
                                           int kv_lora_rank, int qk_rope_dim,
                                           int seq_len, float attn_scale) {
  int h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;

  int chunk = (seq_len + kMlaSplits - 1) / kMlaSplits;
  int t_start = split * chunk;
  int t_end = min(seq_len, t_start + chunk);
  if (t_start >= t_end) {
    if (tid == 0) part_lse[h * kMlaSplits + split] = -1e30f;
    return;
  }

  const __half* qa = q_abs + h * kv_lora_rank;
  const __half* qp = q_pe + h * qk_rope_dim;
  float q0 = (tid < kv_lora_rank) ? (__half2float(qa[tid]) * attn_scale) : 0.0f;
  float q1 = (tid + 256 < kv_lora_rank) ? (__half2float(qa[tid + 256]) * attn_scale) : 0.0f;
  float qr = (tid < qk_rope_dim) ? (__half2float(qp[tid]) * attn_scale) : 0.0f;

  __shared__ float s_warp[8];
  __shared__ float s_dot;

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
  int kv_stride = kv_lora_rank + qk_rope_dim;

  for (int t = t_start; t < t_end; ++t) {
    const __half* kvt = kv_cache_layer + static_cast<size_t>(t) * kv_stride;
    float k0 = (tid < kv_lora_rank) ? __half2float(kvt[tid]) : 0.0f;
    float k1 = (tid + 256 < kv_lora_rank) ? __half2float(kvt[tid + 256]) : 0.0f;
    float kr = (tid < qk_rope_dim) ? __half2float(kvt[kv_lora_rank + tid]) : 0.0f;

    float partial = q0 * k0 + q1 * k1 + qr * kr;
    partial = WarpReduceSum(partial);
    if ((tid & 31) == 0) s_warp[tid >> 5] = partial;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? s_warp[tid] : 0.0f;
      v = WarpReduceSum(v);
      if (tid == 0) s_dot = v;
    }
    __syncthreads();

    float dot = s_dot;
    float m_new = fmaxf(m_i, dot);
    float alpha = expf(m_i - m_new);
    float p = expf(dot - m_new);
    l_i = l_i * alpha + p;
    o0 = o0 * alpha + p * k0;
    o1 = o1 * alpha + p * k1;
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float* po = part_out + (static_cast<size_t>(h) * kMlaSplits + split) * kv_lora_rank;
  if (tid < kv_lora_rank) po[tid] = o0 * inv_l;
  if (tid + 256 < kv_lora_rank) po[tid + 256] = o1 * inv_l;
  if (tid == 0) {
    part_lse[h * kMlaSplits + split] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
  }
}

// Grid: (n_heads), Block: 256
__global__ void FlashMlaSplitKReduceKernel(const float* __restrict__ part_out,
                                           const float* __restrict__ part_lse,
                                           __half* __restrict__ o_latent,
                                           int kv_lora_rank) {
  int h = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ float s_lse[kMlaSplits];
  __shared__ float s_w[kMlaSplits];

  if (tid < kMlaSplits) s_lse[tid] = part_lse[h * kMlaSplits + tid];
  __syncthreads();
  if (tid == 0) {
    float m = -1e30f;
    for (int s = 0; s < kMlaSplits; ++s) m = fmaxf(m, s_lse[s]);
    float sum = 0.0f;
    for (int s = 0; s < kMlaSplits; ++s) {
      float w = (s_lse[s] > -1e29f) ? expf(s_lse[s] - m) : 0.0f;
      s_w[s] = w;
      sum += w;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < kMlaSplits; ++s) s_w[s] *= inv;
  }
  __syncthreads();

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int s = 0; s < kMlaSplits; ++s) {
    float w = s_w[s];
    if (w == 0.0f) continue;
    const float* po = part_out + (static_cast<size_t>(h) * kMlaSplits + s) * kv_lora_rank;
    if (tid < kv_lora_rank) acc0 += w * po[tid];
    if (tid + 256 < kv_lora_rank) acc1 += w * po[tid + 256];
  }
  __half* dst = o_latent + h * kv_lora_rank;
  if (tid < kv_lora_rank) dst[tid] = __float2half(acc0);
  if (tid + 256 < kv_lora_rank) dst[tid + 256] = __float2half(acc1);
}

// GLM-5.3 Sigmoid + e_score_correction_bias Top-K Router (supports up to 512 experts)
// Grid: 1, Block: 256 (8 warps)
__global__ void RouterTopKSigmoidBiasKernel(const __half* __restrict__ x_norm,
                                            const __half* __restrict__ router_w,
                                            const float* __restrict__ exp_probs_b,
                                            int* __restrict__ out_ids,
                                            float* __restrict__ out_weights,
                                            int n_experts, int top_k, int hidden,
                                            float routed_scale) {
  __shared__ float s_sig[512];
  __shared__ float s_sel[512];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;

  for (int e = warp_id; e < n_experts; e += 8) {
    const __half* rw = router_w + static_cast<size_t>(e) * hidden;
    float sum = 0.0f;
    for (int i = lane; i < hidden; i += 32) {
      sum += __half2float(x_norm[i]) * __half2float(rw[i]);
    }
    sum = WarpReduceSum(sum);
    if (lane == 0) {
      float sig = 1.0f / (1.0f + expf(-sum));
      s_sig[e] = sig;
      s_sel[e] = sig + exp_probs_b[e];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int best_id[kMaxTopK];
    float best_w[kMaxTopK];
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int bi = 0;
      float bv = -1e30f;
      for (int e = 0; e < n_experts; ++e) {
        if (s_sel[e] > bv) {
          bv = s_sel[e];
          bi = e;
        }
      }
      best_id[k] = bi;
      best_w[k] = s_sig[bi];
      w_sum += best_w[k];
      s_sel[bi] = -1e30f;
    }
    float inv = routed_scale / (w_sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) {
      out_ids[k] = best_id[k];
      out_weights[k] = best_w[k] * inv;
    }
  }
}

// MoE Top-K Fused Gate + Up + SiLU(gate)*up for HQSP0001 (g=128, any hidden % 128 == 0!)
// Grid: ((exp_inter + 3) / 4, top_k), Block: 128 (4 warps)
__global__ void MoeTopKFusedGateUpSiluG128Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                 int layer_base_gid,
                                                 const int* __restrict__ d_topk_ids,
                                                 const __half* __restrict__ x_rot,
                                                 __half* __restrict__ exp_mid,
                                                 int exp_inter, int hidden) {
  int k = blockIdx.y;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  int eid = d_topk_ids[k];
  DevExpertDesc desc = exp_table[layer_base_gid + eid];
  int prefix = desc.prefix;
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;

  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay) + static_cast<size_t>(row) * nb;
  const uint8_t* g_s0 = desc.s0_pay + g_sc_bytes + static_cast<size_t>(row) * row_packed;
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes) +
                         static_cast<size_t>(row) * nb;
  const uint8_t* u_s0 = desc.s0_pay + 2 * g_sc_bytes + g_st_bytes + static_cast<size_t>(row) * row_packed;

  const uint8_t* g_s1 = (prefix >= 2) ? (desc.s1_pay + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint8_t* u_s1 = (prefix >= 2) ? (desc.s1_pay + g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b = 0; b < nb; ++b) {
    float gs = __half2float(__ushort_as_half(__ldg(g_sc + b)));
    float us = __half2float(__ushort_as_half(__ldg(u_sc + b)));
    int bi = b * 32 + lane;
    uint8_t gb0 = g_s0[bi];
    uint8_t ub0 = u_s0[bi];
    uint8_t gb1 = (prefix >= 2) ? g_s1[bi] : 0u;
    uint8_t ub1 = (prefix >= 2) ? u_s1[bi] : 0u;
    int col = b * 128 + lane * 4;
    float x0 = __half2float(x_rot[col + 0]);
    float x1 = __half2float(x_rot[col + 1]);
    float x2 = __half2float(x_rot[col + 2]);
    float x3 = __half2float(x_rot[col + 3]);
    acc_g += DecodeDot4U8(gb0, gb1, 0, 0, prefix, x0, x1, x2, x3) * gs;
    acc_u += DecodeDot4U8(ub0, ub1, 0, 0, prefix, x0, x1, x2, x3) * us;
  }

  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    float silu = acc_g / (1.0f + expf(-acc_g));
    exp_mid[static_cast<size_t>(k) * exp_inter + row] = __float2half(silu * acc_u);
  }
}

// MoE Top-K Down Weighted Sum + Shared Expert Output + FP32 Residual Add!
// Grid: ((hidden + 3) / 4), Block: 128 (4 warps)
__global__ void MoeTopKDownAddSharedResidualF32Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                      int layer_base_gid,
                                                      const int* __restrict__ d_topk_ids,
                                                      const float* __restrict__ d_topk_weights,
                                                      int top_k,
                                                      const __half* __restrict__ exp_mid_rot,
                                                      const __half* __restrict__ shexp_out,
                                                      float* __restrict__ hidden_f32,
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
  size_t s0_down_off = 2 * (g_sc_bytes + g_st_bytes);
  size_t s1_down_off = 2 * g_st_bytes;

  float total_out = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int eid = d_topk_ids[k];
    float w_k = d_topk_weights[k];
    DevExpertDesc desc = exp_table[layer_base_gid + eid];
    int prefix = desc.prefix;

    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + s0_down_off) +
                           static_cast<size_t>(row) * nb;
    const uint8_t* d_s0 = desc.s0_pay + s0_down_off + d_sc_bytes + static_cast<size_t>(row) * row_packed;
    const uint8_t* d_s1 = (prefix >= 2)
                              ? (desc.s1_pay + s1_down_off + static_cast<size_t>(row) * row_packed)
                              : nullptr;
    const __half* xk = exp_mid_rot + static_cast<size_t>(k) * exp_inter;

    float acc_k = 0.0f;
    for (int b = 0; b < nb; ++b) {
      float ds = __half2float(__ushort_as_half(__ldg(d_sc + b)));
      int bi = b * 32 + lane;
      uint8_t db0 = d_s0[bi];
      uint8_t db1 = (prefix >= 2) ? d_s1[bi] : 0u;
      int col = b * 128 + lane * 4;
      float x0 = __half2float(xk[col + 0]);
      float x1 = __half2float(xk[col + 1]);
      float x2 = __half2float(xk[col + 2]);
      float x3 = __half2float(xk[col + 3]);
      acc_k += DecodeDot4U8(db0, db1, 0, 0, prefix, x0, x1, x2, x3) * ds;
    }
    acc_k = WarpReduceSum(acc_k);
    if (lane == 0) total_out += w_k * acc_k;
  }

  if (lane == 0) {
    hidden_f32[row] += total_out + __half2float(shexp_out[row]);
  }
}

__global__ void ArgmaxF16Kernel(const __half* __restrict__ logits, int n, int* __restrict__ out_id) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = threadIdx.x;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = tid; i < n; i += blockDim.x) {
    float v = __half2float(logits[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_val[tid + stride] > s_val[tid] ||
          (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
        s_val[tid] = s_val[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_id = s_idx[0];
}

__global__ void TargetNllF16Kernel(const __half* __restrict__ logits, int vocab, int target_id,
                                   float* __restrict__ out_nll) {
  __shared__ float s_max[256];
  __shared__ float s_sum[256];
  int tid = threadIdx.x;
  float mx = -1e30f;
  for (int i = tid; i < vocab; i += blockDim.x) mx = fmaxf(mx, __half2float(logits[i]));
  s_max[tid] = mx;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
    __syncthreads();
  }
  float m = s_max[0];
  float sm = 0.0f;
  for (int i = tid; i < vocab; i += blockDim.x) sm += expf(__half2float(logits[i]) - m);
  s_sum[tid] = sm;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    float lse = m + logf(s_sum[0]);
    float tgt = __half2float(logits[target_id]);
    *out_nll = lse - tgt;
  }
}

// ========================== LFRU EXPERT TIER MANAGER ==========================

struct LfruStats {
  uint64_t total_activations = 0;
  uint64_t vram_hits = 0;
  uint64_t vram_misses = 0;
  uint64_t sync_stalls = 0;
  uint64_t evictions = 0;
  std::atomic<uint64_t> odirect_reads{0};
  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> crc32c_verified{0};
  std::atomic<uint64_t> integrity_fallbacks{0};
  uint64_t prefix_counts[4] = {0, 0, 0, 0};

  void Reset() {
    total_activations = vram_hits = vram_misses = sync_stalls = evictions = 0;
    odirect_reads.store(0);
    odirect_bytes.store(0);
    crc32c_verified.store(0);
    integrity_fallbacks.store(0);
    for (int i = 0; i < 4; ++i) prefix_counts[i] = 0;
  }
};

class SmallPcGlm5Manager {
 public:
  std::string mode;
  int total_experts = 0;
  int top_k = 8;
  int prog_hot_k = 4;  // In paged_prog_p1_p2: ranks 0..prog_hot_k-1 run p2, tail runs p1!
  int io_threads = kWorkers;
  size_t s0_pkt = 0, s1_pkt = 0;
  size_t s0_pay = 0, s1_pay = 0;
  int fd_s0 = -1, fd_s1 = -1;

  uint8_t* d_base_s0 = nullptr;
  uint8_t* d_base_s1 = nullptr;
  uint8_t* d_pool = nullptr;
  uint8_t* d_pool_s1 = nullptr;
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
  uint64_t tick = 0;

  uint8_t* stage_buf[kWorkers] = {nullptr};
  size_t stage_cap = 0;

  int tamper_gid = -1;
  int tamper_stage = -1;

  LfruStats stats;
  size_t vram_bytes_allocated = 0;

  double LfruScore(int gid) const {
    double age = static_cast<double>(tick - last_seen[gid]);
    return static_cast<double>(freq[gid]) / (1.0 + 0.05 * age);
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
            int n_total, int tk, size_t pkt0, size_t pkt1, size_t pay0, size_t pay1,
            int hot_k, int n_io_threads) {
    mode = run_mode;
    total_experts = n_total;
    top_k = tk;
    prog_hot_k = std::max(0, std::min(top_k, hot_k));
    io_threads = std::max(1, std::min(kWorkers, n_io_threads));
    s0_pkt = pkt0; s1_pkt = pkt1;
    s0_pay = pay0; s1_pay = pay1;

    fd_s0 = open((pack_dir + "/experts_s0.bin").c_str(), O_RDONLY | O_DIRECT);
    if (fd_s0 < 0) {
      std::fprintf(stderr, "Failed to open O_DIRECT %s/experts_s0.bin (errno=%d)\n", pack_dir.c_str(), errno);
      std::exit(1);
    }
    bool need_s1 = (mode != "resident_p1" && mode != "paged_p1");
    fd_s1 = open((pack_dir + "/experts_s1.bin").c_str(), O_RDONLY | O_DIRECT);
    if (need_s1 && fd_s1 < 0) {
      std::fprintf(stderr, "Failed to open O_DIRECT %s/experts_s1.bin (errno=%d)\n", pack_dir.c_str(), errno);
      std::exit(1);
    }

    // Pinned staging buffers (at most io_threads * (s0_pkt + s1_pkt) <= 155 MB -> Host RSS < 0.4 GB!)
    stage_cap = AlignUp(s0_pkt + s1_pkt, kAlign);
    for (int w = 0; w < io_threads; ++w) {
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
    exp_to_slot_s1.assign(total_experts, -1);
    freq.assign(total_experts, 0);
    last_seen.assign(total_experts, 0);

    auto load_all_stage_parallel = [&](int fd, int stage, size_t pkt, size_t pay, uint8_t* d_dst) {
      std::atomic<int> next_gid{0};
      std::vector<std::thread> ths;
      for (int w = 0; w < io_threads; ++w) {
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
    } else if (mode == "paged_p1" || mode == "paged_p2") {
      slot_stride = (mode == "paged_p1") ? s0_pay : (s0_pay + s1_pay);
      max_slots = std::min(total_experts, std::max(top_k * 2, static_cast<int>(budget_bytes / slot_stride)));
      CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(max_slots) * slot_stride));
      vram_bytes_allocated += static_cast<size_t>(max_slots) * slot_stride;
      slot_to_exp.assign(max_slots, -1);
    } else if (mode == "paged_prog_p1_p2") {
      // Split VRAM pool: 62% for s0 base experts, 38% for hot-rank s1 refinements!
      size_t b0 = static_cast<size_t>(budget_bytes * 0.62);
      size_t b1 = budget_bytes - b0;
      slot_stride = s0_pay;
      max_slots = std::min(total_experts, std::max(top_k * 2, static_cast<int>(b0 / s0_pay)));
      max_slots_s1 = std::min(total_experts, std::max(top_k * 2, static_cast<int>(b1 / s1_pay)));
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

  int AllocLfruSlot(std::vector<int>& s2e, std::vector<int>& e2s, int n_slots,
                    int layer_base_gid, const int* topk_ids, bool is_s1_pool) {
    for (int s = 0; s < n_slots; ++s) {
      if (s2e[s] < 0) return s;
    }
    int slot = -1;
    double best_sc = 1e30;
    for (int s = 0; s < n_slots; ++s) {
      int cand = s2e[s];
      bool pinned = false;
      for (int j = 0; j < top_k; ++j) {
        if (cand == layer_base_gid + topk_ids[j]) {
          pinned = true;
          break;
        }
      }
      if (pinned) continue;
      double sc = LfruScore(cand);
      if (sc < best_sc) {
        best_sc = sc;
        slot = s;
      }
    }
    int old = s2e[slot];
    e2s[old] = -1;
    s2e[slot] = -1;
    if (is_s1_pool) {
      h_table[old].s1_pay = nullptr;
      if (h_table[old].s0_pay != nullptr) h_table[old].prefix = 1;
    } else {
      h_table[old] = {nullptr, nullptr, 0, 0};
      if (mode == "paged_prog_p1_p2" && exp_to_slot_s1[old] >= 0) {
        int ss = exp_to_slot_s1[old];
        slot_to_exp_s1[ss] = -1;
        exp_to_slot_s1[old] = -1;
      }
    }
    stats.evictions++;
    return slot;
  }

  void EnsureTopKPaged(int layer_base_gid, const int* topk_ids, cudaStream_t stream) {
    tick++;
    for (int k = 0; k < top_k; ++k) {
      int gid = layer_base_gid + topk_ids[k];
      freq[gid]++;
      last_seen[gid] = tick;
    }

    if (mode == "paged_p1" || mode == "paged_p2") {
      bool want_p2 = (mode == "paged_p2");
      int miss_gids[kMaxTopK];
      int n_miss = 0;
      for (int k = 0; k < top_k; ++k) {
        int gid = layer_base_gid + topk_ids[k];
        stats.total_activations++;
        if (exp_to_slot[gid] >= 0) {
          stats.vram_hits++;
          stats.prefix_counts[h_table[gid].prefix]++;
        } else {
          stats.vram_misses++;
          miss_gids[n_miss++] = gid;
        }
      }
      if (n_miss == 0) return;

      stats.sync_stalls++;
      bool s1_ok[kMaxTopK] = {false};
      int slots[kMaxTopK] = {-1};
      for (int m = 0; m < n_miss; ++m) {
        slots[m] = AllocLfruSlot(slot_to_exp, exp_to_slot, max_slots, layer_base_gid, topk_ids, false);
        slot_to_exp[slots[m]] = miss_gids[m];
        exp_to_slot[miss_gids[m]] = slots[m];
      }

      // Parallel O_DIRECT pread + SSE4.2 CRC32C across up to io_threads workers!
      auto read_one = [&](int m, int w) {
        uint8_t* b0 = stage_buf[w];
        if (!ReadVerifyExpertPacket(fd_s0, 0, miss_gids[m], s0_pkt, s0_pay, b0)) {
          std::fprintf(stderr, "FATAL: base s0 CRC32C mismatch on gid=%d\n", miss_gids[m]);
          std::exit(1);
        }
        if (want_p2) {
          uint8_t* b1 = b0 + s0_pkt;
          s1_ok[m] = ReadVerifyExpertPacket(fd_s1, 1, miss_gids[m], s1_pkt, s1_pay, b1);
          if (!s1_ok[m]) stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
      };

      // Process in waves of io_threads (normally 1 wave since n_miss <= top_k <= io_threads)
      for (int base_m = 0; base_m < n_miss; base_m += io_threads) {
        int wave = std::min(io_threads, n_miss - base_m);
        if (wave == 1) {
          read_one(base_m, 0);
        } else {
          std::vector<std::thread> ths;
          ths.reserve(wave);
          for (int w = 0; w < wave; ++w) {
            ths.emplace_back(read_one, base_m + w, w);
          }
          for (auto& t : ths) t.join();
        }
        for (int w = 0; w < wave; ++w) {
          int m = base_m + w;
          int gid = miss_gids[m];
          uint8_t* d_slot = d_pool + static_cast<size_t>(slots[m]) * slot_stride;
          uint8_t* b0 = stage_buf[w];
          CUDA_CHECK(cudaMemcpyAsync(d_slot, b0 + 64, s0_pay, cudaMemcpyHostToDevice, stream));
          if (want_p2 && s1_ok[m]) {
            CUDA_CHECK(cudaMemcpyAsync(d_slot + s0_pay, b0 + s0_pkt + 64, s1_pay,
                                       cudaMemcpyHostToDevice, stream));
            h_table[gid] = {d_slot, d_slot + s0_pay, 2, 0};
            stats.prefix_counts[2]++;
          } else {
            h_table[gid] = {d_slot, nullptr, 1, 0};
            stats.prefix_counts[1]++;
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                                 cudaMemcpyHostToDevice, stream));
      return;
    }

    // paged_prog_p1_p2: Split s0/s1 LFRU pools!
    // Ranks 0..prog_hot_k-1 demand p2 (s0+s1); ranks prog_hot_k..top_k-1 run at p1 (or p2 if s1 already hot!).
    struct Job {
      int gid;
      bool need_s0;
      bool need_s1;
      int slot0;
      int slot1;
      bool s1_ok;
    };
    Job jobs[kMaxTopK];
    int n_jobs = 0;

    for (int k = 0; k < top_k; ++k) {
      int gid = layer_base_gid + topk_ids[k];
      stats.total_activations++;
      bool has_s0 = (exp_to_slot[gid] >= 0);
      bool has_s1 = (exp_to_slot_s1[gid] >= 0);
      bool req_s1 = (k < prog_hot_k);
      bool need_s0 = !has_s0;
      bool need_s1 = (req_s1 && !has_s1);
      if (!need_s0 && !need_s1) {
        stats.vram_hits++;
        stats.prefix_counts[h_table[gid].prefix]++;
      } else {
        stats.vram_misses++;
        jobs[n_jobs++] = {gid, need_s0, need_s1, -1, -1, false};
      }
    }
    if (n_jobs == 0) return;

    stats.sync_stalls++;
    for (int j = 0; j < n_jobs; ++j) {
      if (jobs[j].need_s0) {
        int s0 = AllocLfruSlot(slot_to_exp, exp_to_slot, max_slots, layer_base_gid, topk_ids, false);
        slot_to_exp[s0] = jobs[j].gid;
        exp_to_slot[jobs[j].gid] = s0;
        jobs[j].slot0 = s0;
      }
      if (jobs[j].need_s1) {
        int s1 = AllocLfruSlot(slot_to_exp_s1, exp_to_slot_s1, max_slots_s1, layer_base_gid, topk_ids, true);
        slot_to_exp_s1[s1] = jobs[j].gid;
        exp_to_slot_s1[jobs[j].gid] = s1;
        jobs[j].slot1 = s1;
      }
    }

    auto read_job = [&](int j, int w) {
      uint8_t* b0 = stage_buf[w];
      if (jobs[j].need_s0) {
        if (!ReadVerifyExpertPacket(fd_s0, 0, jobs[j].gid, s0_pkt, s0_pay, b0)) {
          std::fprintf(stderr, "FATAL: base s0 CRC32C mismatch on gid=%d\n", jobs[j].gid);
          std::exit(1);
        }
      }
      if (jobs[j].need_s1) {
        uint8_t* b1 = b0 + s0_pkt;
        jobs[j].s1_ok = ReadVerifyExpertPacket(fd_s1, 1, jobs[j].gid, s1_pkt, s1_pay, b1);
        if (!jobs[j].s1_ok) stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
      }
    };

    for (int base_j = 0; base_j < n_jobs; base_j += io_threads) {
      int wave = std::min(io_threads, n_jobs - base_j);
      if (wave == 1) {
        read_job(base_j, 0);
      } else {
        std::vector<std::thread> ths;
        ths.reserve(wave);
        for (int w = 0; w < wave; ++w) ths.emplace_back(read_job, base_j + w, w);
        for (auto& t : ths) t.join();
      }
      for (int w = 0; w < wave; ++w) {
        int j = base_j + w;
        int gid = jobs[j].gid;
        uint8_t* b0 = stage_buf[w];
        if (jobs[j].need_s0) {
          uint8_t* d0 = d_pool + static_cast<size_t>(jobs[j].slot0) * s0_pay;
          CUDA_CHECK(cudaMemcpyAsync(d0, b0 + 64, s0_pay, cudaMemcpyHostToDevice, stream));
          h_table[gid].s0_pay = d0;
          if (h_table[gid].prefix < 1) h_table[gid].prefix = 1;
        }
        if (jobs[j].need_s1) {
          if (jobs[j].s1_ok) {
            uint8_t* d1 = d_pool_s1 + static_cast<size_t>(jobs[j].slot1) * s1_pay;
            CUDA_CHECK(cudaMemcpyAsync(d1, b0 + s0_pkt + 64, s1_pay, cudaMemcpyHostToDevice, stream));
            h_table[gid].s1_pay = d1;
            h_table[gid].prefix = 2;
          } else {
            slot_to_exp_s1[jobs[j].slot1] = -1;
            exp_to_slot_s1[gid] = -1;
            h_table[gid].s1_pay = nullptr;
            h_table[gid].prefix = 1;
          }
        }
        stats.prefix_counts[h_table[gid].prefix]++;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_table, h_table, sizeof(DevExpertDesc) * total_experts,
                               cudaMemcpyHostToDevice, stream));
  }

  void Shutdown() {
    if (fd_s0 >= 0) { close(fd_s0); fd_s0 = -1; }
    if (fd_s1 >= 0) { close(fd_s1); fd_s1 = -1; }
    for (int w = 0; w < kWorkers; ++w) {
      if (stage_buf[w]) {
        cudaHostUnregister(stage_buf[w]);
        free(stage_buf[w]);
        stage_buf[w] = nullptr;
      }
    }
    if (h_table) cudaFreeHost(h_table);
    if (d_table) cudaFree(d_table);
    if (d_base_s0) cudaFree(d_base_s0);
    if (d_base_s1) cudaFree(d_base_s1);
    if (d_pool) cudaFree(d_pool);
    if (d_pool_s1) cudaFree(d_pool_s1);
  }
};

SymmetricGemvDeviceView MakeTiledViewFromBlob(const uint8_t* dev_blob, int rows, int cols,
                                              int stages, const int8_t* d_signs) {
  SymmetricGemvDeviceView v;
  v.original_rows = rows;
  v.original_columns = cols;
  v.padded_rows = rows;
  v.padded_columns = cols;
  v.group_size = kGroupSize;
  v.rotated = true;
  v.rht_signs = d_signs;
  v.stage_count = stages;

  size_t nb = static_cast<size_t>(cols) / kGroupSize;
  size_t sc_cnt = static_cast<size_t>(rows) * nb;
  size_t sc_bytes = sc_cnt * 2;
  size_t st_bytes = static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 4);

  v.stages[0].scale_fp16_bits = reinterpret_cast<const uint16_t*>(dev_blob);
  v.stages[0].scale_count = sc_cnt;
  for (int s = 0; s < stages; ++s) {
    v.stages[s].packed_codes = dev_blob + sc_bytes + static_cast<size_t>(s) * st_bytes;
    v.stages[s].packed_code_bytes = st_bytes;
  }
  return v;
}

RowMajorHqsp128View MakeRowMajorViewFromBlob(const uint8_t* dev_blob, int total_rows, int cols, int stages) {
  RowMajorHqsp128View v;
  v.stages = stages;
  size_t nb = static_cast<size_t>(cols) / kGroupSize;
  size_t sc_bytes = static_cast<size_t>(total_rows) * nb * 2;
  size_t st_bytes = static_cast<size_t>(total_rows) * (static_cast<size_t>(cols) / 4);
  v.scales = reinterpret_cast<const uint16_t*>(dev_blob);
  v.s0 = dev_blob + sc_bytes;
  if (stages >= 2) v.s1 = v.s0 + st_bytes;
  if (stages >= 3) v.s2 = v.s1 + st_bytes;
  if (stages >= 4) v.s3 = v.s2 + st_bytes;
  return v;
}

bool ParseJsonIntArrayField(const std::string& line, const std::string& key, std::vector<int>& out) {
  out.clear();
  std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return false;
  p = line.find('[', p + pat.size());
  if (p == std::string::npos) return false;
  size_t q = line.find(']', p);
  if (q == std::string::npos) return false;
  std::string body = line.substr(p + 1, q - p - 1);
  std::stringstream ss(body);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t a = tok.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    out.push_back(std::stoi(tok.substr(a)));
  }
  return true;
}

int ParseJsonIntField(const std::string& line, const std::string& key, int def_val) {
  std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return def_val;
  p = line.find(':', p + pat.size());
  if (p == std::string::npos) return def_val;
  size_t a = line.find_first_of("-0123456789", p + 1);
  if (a == std::string::npos) return def_val;
  return std::stoi(line.substr(a));
}

std::string ParseJsonStringField(const std::string& line, const std::string& key,
                                 const std::string& def_val) {
  std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return def_val;
  p = line.find(':', p + pat.size());
  if (p == std::string::npos) return def_val;
  p = line.find('"', p + 1);
  if (p == std::string::npos) return def_val;
  size_t q = line.find('"', p + 1);
  if (q == std::string::npos) return def_val;
  return line.substr(p + 1, q - p - 1);
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  std::string mode = "paged_p2";
  size_t vram_expert_mb = 4096;
  int max_seq = 2048;
  int warmup_tokens = 2;
  int gen_tokens = 16;
  int prog_hot_k = 4;
  int io_threads = kWorkers;
  std::string prompt_csv = "154822,1,2,3";
  std::string out_json;
  std::string dump_logits_bin;
  bool test_tamper = false;
  bool eval_ppl = false;
  std::string ppl_csv;
  bool serve_stdio = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--vram-expert-mb" && i + 1 < argc) vram_expert_mb = std::stoull(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
    else if (a == "--warmup" && i + 1 < argc) warmup_tokens = std::stoi(argv[++i]);
    else if (a == "--gen" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--prog-hot-k" && i + 1 < argc) prog_hot_k = std::stoi(argv[++i]);
    else if (a == "--prog-p2-ranks" && i + 1 < argc) prog_hot_k = std::stoi(argv[++i]);
    else if (a == "--io-threads" && i + 1 < argc) io_threads = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--dump-logits-bin" && i + 1 < argc) dump_logits_bin = argv[++i];
    else if (a == "--test-tamper") test_tamper = true;
    else if (a == "--eval-ppl-ids" && i + 1 < argc) { eval_ppl = true; ppl_csv = argv[++i]; }
    else if (a == "--serve-stdio") serve_stdio = true;
  }
  if (pack_dir.empty()) {
    std::fprintf(stderr, "Usage: %s --pack-dir <dir> [--mode paged_p2|paged_prog_p1_p2|paged_p1|resident_p2|resident_p1] [--vram-expert-mb 4096]\n", argv[0]);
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
  if (prompt_ids.empty()) prompt_ids.push_back(1);

  auto t_boot0 = std::chrono::steady_clock::now();

  // 1. Open and parse trunk_glm5.bin (HQGLM001)
  int fd_trunk = open((pack_dir + "/trunk_glm5.bin").c_str(), O_RDONLY | O_DIRECT);
  if (fd_trunk < 0) {
    std::fprintf(stderr, "Failed to open O_DIRECT %s/trunk_glm5.bin (errno=%d)\n", pack_dir.c_str(), errno);
    return 1;
  }

  void* hdr_page = nullptr;
  if (posix_memalign(&hdr_page, kAlign, kAlign) != 0) return 1;
  PreadAllAligned(fd_trunk, hdr_page, kAlign, 0);

  TrunkHeader th;
  std::memcpy(&th, hdr_page, sizeof(th));
  if (std::memcmp(th.magic, "HQGLM001", 8) != 0 || th.version != 1) {
    std::fprintf(stderr, "Invalid trunk magic/version (expected HQGLM001 v1)\n");
    return 1;
  }
  const int L = static_cast<int>(th.n_layers);
  const int L_dense = static_cast<int>(th.n_dense_layers);
  const int L_moe = static_cast<int>(th.n_moe_layers);
  const int H = static_cast<int>(th.hidden);
  const int D_inter = static_cast<int>(th.dense_inter);
  const int I_exp = static_cast<int>(th.exp_inter);
  const int I_sh = static_cast<int>(th.shared_inter);
  const int n_heads = static_cast<int>(th.n_heads);
  const int q_lora = static_cast<int>(th.q_lora_rank);
  const int kv_lora = static_cast<int>(th.kv_lora_rank);
  const int qk_nope = static_cast<int>(th.qk_nope_dim);
  const int qk_nope_pad = static_cast<int>(th.qk_nope_pad);
  const int qk_rope = static_cast<int>(th.qk_rope_dim);
  const int v_head = static_cast<int>(th.v_head_dim);
  const int kv_a_pad = static_cast<int>(th.kv_a_pad);
  const int E = static_cast<int>(th.n_experts);
  const int top_k = static_cast<int>(th.top_k);
  const int V = static_cast<int>(th.vocab);
  const size_t emb_row_align = static_cast<size_t>(th.emb_row_align);
  const int max_rht_cols = static_cast<int>(th.max_rht_cols);
  const int rope_interleave = static_cast<int>(th.rope_interleave);
  const int n_secs = static_cast<int>(th.n_sections);

  if (top_k > kMaxTopK || kv_lora > 512 || qk_rope > 256 || E > 512) {
    std::fprintf(stderr, "Unsupported model dims: top_k=%d kv_lora=%d qk_rope=%d E=%d\n",
                 top_k, kv_lora, qk_rope, E);
    return 1;
  }

  // Read full section directory (may span multiple 4096B pages!)
  size_t full_hdr_bytes = AlignUp(sizeof(TrunkHeader) + static_cast<size_t>(n_secs) * sizeof(SectionEntry), kAlign);
  void* full_hdr = nullptr;
  if (posix_memalign(&full_hdr, kAlign, full_hdr_bytes) != 0) return 1;
  PreadAllAligned(fd_trunk, full_hdr, full_hdr_bytes, 0);
  free(hdr_page);

  std::vector<SectionEntry> secs(n_secs);
  std::memcpy(secs.data(), static_cast<const uint8_t*>(full_hdr) + sizeof(TrunkHeader),
              static_cast<size_t>(n_secs) * sizeof(SectionEntry));
  free(full_hdr);

  // 2. Load deterministic RHT-128 sign vector
  std::vector<int8_t> h_signs(max_rht_cols);
  {
    std::ifstream sf(pack_dir + "/rht_signs.bin", std::ios::binary);
    if (!sf) {
      std::fprintf(stderr, "Missing %s/rht_signs.bin\n", pack_dir.c_str());
      return 1;
    }
    sf.read(reinterpret_cast<char*>(h_signs.data()), max_rht_cols);
  }
  int8_t* d_signs = nullptr;
  CUDA_CHECK(cudaMalloc(&d_signs, max_rht_cols));
  CUDA_CHECK(cudaMemcpy(d_signs, h_signs.data(), max_rht_cols, cudaMemcpyHostToDevice));

  // 3. Stream-load trunk sections directly into GPU VRAM with SSE4.2 CRC32C verification (tiny host scratch!)
  size_t max_sec_aligned = kAlign;
  for (const auto& s : secs) max_sec_aligned = std::max(max_sec_aligned, AlignUp(s.nbytes, kAlign));
  // Cap single staging allocation at 64 MiB and stream larger sections (e.g. lm_head) in chunks!
  size_t chunk_cap = std::min(max_sec_aligned, static_cast<size_t>(64ULL << 20));
  void* trunk_stage = nullptr;
  if (posix_memalign(&trunk_stage, kAlign, chunk_cap) != 0) return 1;

  std::vector<uint8_t*> d_secs(n_secs, nullptr);
  size_t trunk_vram_bytes = 0;
  int trunk_crc_ok = 0;

  for (int i = 0; i < n_secs; ++i) {
    size_t nb = static_cast<size_t>(secs[i].nbytes);
    CUDA_CHECK(cudaMalloc(&d_secs[i], nb));
    trunk_vram_bytes += nb;

    uint32_t crc = ~0u;
    size_t done = 0;
    while (done < nb) {
      size_t rem = nb - done;
      size_t take = std::min(rem, chunk_cap);
      size_t aligned_take = AlignUp(take, kAlign);
      PreadAllAligned(fd_trunk, trunk_stage, aligned_take, static_cast<off_t>(secs[i].offset + done));
      const uint8_t* p = static_cast<const uint8_t*>(trunk_stage);
      size_t clen = take;
      while (clen >= 8) {
        uint64_t v; std::memcpy(&v, p, 8);
        crc = static_cast<uint32_t>(_mm_crc32_u64(crc, v));
        p += 8; clen -= 8;
      }
      while (clen >= 4) {
        uint32_t v; std::memcpy(&v, p, 4);
        crc = _mm_crc32_u32(crc, v);
        p += 4; clen -= 4;
      }
      while (clen > 0) {
        crc = _mm_crc32_u8(crc, *p++);
        --clen;
      }
      CUDA_CHECK(cudaMemcpy(d_secs[i] + done, trunk_stage, take, cudaMemcpyHostToDevice));
      done += take;
    }
    crc = ~crc;
    if (crc != secs[i].crc32c) {
      std::fprintf(stderr, "FATAL: trunk section %d CRC32C mismatch (got 0x%08x != 0x%08x)\n",
                   i, crc, secs[i].crc32c);
      return 1;
    }
    trunk_crc_ok++;
  }
  free(trunk_stage);
  close(fd_trunk);

  // Bind section pointers to structured views
  int sec_idx = 0;
  const float* d_output_norm = reinterpret_cast<const float*>(d_secs[sec_idx++]);
  SymmetricGemvDeviceView lm_head_view = MakeTiledViewFromBlob(d_secs[sec_idx++], V, H, th.st_lm, d_signs);

  std::vector<LayerViews> layers(L);
  int q_full_dim = n_heads * (qk_nope + qk_rope);
  int attn_v_total = n_heads * v_head;

  for (int l = 0; l < L; ++l) {
    auto& lv = layers[l];
    lv.attn_norm = reinterpret_cast<const float*>(d_secs[sec_idx++]);
    lv.q_a_norm = reinterpret_cast<const float*>(d_secs[sec_idx++]);
    lv.kv_a_norm = reinterpret_cast<const float*>(d_secs[sec_idx++]);
    lv.ffn_norm = reinterpret_cast<const float*>(d_secs[sec_idx++]);

    lv.q_a = MakeTiledViewFromBlob(d_secs[sec_idx++], q_lora, H, th.st_qa, d_signs);
    lv.q_b = MakeTiledViewFromBlob(d_secs[sec_idx++], q_full_dim, q_lora, th.st_qb, d_signs);
    lv.kv_a_mqa = MakeTiledViewFromBlob(d_secs[sec_idx++], kv_a_pad, H, th.st_kva, d_signs);
    lv.k_b = MakeRowMajorViewFromBlob(d_secs[sec_idx++], n_heads * kv_lora, qk_nope_pad, th.st_kb);
    lv.v_b = MakeRowMajorViewFromBlob(d_secs[sec_idx++], n_heads * v_head, kv_lora, th.st_vb);
    lv.o_proj = MakeTiledViewFromBlob(d_secs[sec_idx++], H, attn_v_total, th.st_o, d_signs);

    if (l < L_dense) {
      lv.is_dense = true;
      lv.ffn_gate = MakeTiledViewFromBlob(d_secs[sec_idx++], D_inter, H, th.st_ffn, d_signs);
      lv.ffn_up = MakeTiledViewFromBlob(d_secs[sec_idx++], D_inter, H, th.st_ffn, d_signs);
      lv.ffn_down = MakeTiledViewFromBlob(d_secs[sec_idx++], H, D_inter, th.st_ffn, d_signs);
    } else {
      lv.is_dense = false;
      lv.router_w = reinterpret_cast<const __half*>(d_secs[sec_idx++]);
      lv.exp_probs_b = reinterpret_cast<const float*>(d_secs[sec_idx++]);
      lv.shexp_gate = MakeTiledViewFromBlob(d_secs[sec_idx++], I_sh, H, th.st_ffn, d_signs);
      lv.shexp_up = MakeTiledViewFromBlob(d_secs[sec_idx++], I_sh, H, th.st_ffn, d_signs);
      lv.shexp_down = MakeTiledViewFromBlob(d_secs[sec_idx++], H, I_sh, th.st_ffn, d_signs);
    }
  }
  if (sec_idx != n_secs) {
    std::fprintf(stderr, "Section index mismatch: %d != %d\n", sec_idx, n_secs);
    return 1;
  }

  // 4. Precompute RoPE cos/sin table [max_seq, qk_rope / 2]
  int half_rope = qk_rope / 2;
  std::vector<float> h_cos(static_cast<size_t>(max_seq) * half_rope);
  std::vector<float> h_sin(static_cast<size_t>(max_seq) * half_rope);
  for (int p = 0; p < max_seq; ++p) {
    for (int d = 0; d < half_rope; ++d) {
      double inv_freq = std::pow(static_cast<double>(th.rope_theta),
                                 -2.0 * static_cast<double>(d) / static_cast<double>(qk_rope));
      double ang = static_cast<double>(p) * inv_freq;
      h_cos[static_cast<size_t>(p) * half_rope + d] = static_cast<float>(std::cos(ang));
      h_sin[static_cast<size_t>(p) * half_rope + d] = static_cast<float>(std::sin(ang));
    }
  }
  float *d_rope_cos = nullptr, *d_rope_sin = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rope_cos, h_cos.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rope_sin, h_sin.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_rope_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rope_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

  // 5. Open O_DIRECT token_embd_f16.bin (ZERO VRAM & ZERO Host RAM!)
  int fd_emb = open((pack_dir + "/token_embd_f16.bin").c_str(), O_RDONLY | O_DIRECT);
  if (fd_emb < 0) {
    std::fprintf(stderr, "Failed to open O_DIRECT %s/token_embd_f16.bin (errno=%d)\n", pack_dir.c_str(), errno);
    return 1;
  }
  void* h_emb_row = nullptr;
  if (posix_memalign(&h_emb_row, kAlign, emb_row_align) != 0) return 1;
  CUDA_CHECK(cudaHostRegister(h_emb_row, emb_row_align, cudaHostRegisterDefault));

  // 6. Allocate compressed MLA KV cache [L, max_seq, kv_lora + qk_rope] FP16 (~184 MB for 78L x 2048!)
  int kv_stride = kv_lora + qk_rope;
  size_t kv_layer_elems = static_cast<size_t>(max_seq) * kv_stride;
  size_t kv_total_bytes = static_cast<size_t>(L) * kv_layer_elems * sizeof(__half);
  __half* d_kv_cache = nullptr;
  CUDA_CHECK(cudaMalloc(&d_kv_cache, kv_total_bytes));
  CUDA_CHECK(cudaMemset(d_kv_cache, 0, kv_total_bytes));

  // 7. Allocate activation scratch buffers
  float* d_hidden = nullptr;
  __half *d_emb_f16 = nullptr, *d_norm = nullptr, *d_rot = nullptr;
  __half *d_q_lora = nullptr, *d_q_lora_rot = nullptr, *d_q_full = nullptr;
  __half *d_q_nope = nullptr, *d_q_nope_rot = nullptr, *d_q_pe = nullptr, *d_q_abs = nullptr;
  __half *d_kv_a = nullptr, *d_o_latent = nullptr, *d_o_latent_rot = nullptr;
  __half *d_attn_heads = nullptr, *d_o_rot = nullptr, *d_attn_out = nullptr;
  __half *d_dense_mid = nullptr, *d_dense_mid_rot = nullptr, *d_ffn_out = nullptr;
  __half *d_shexp_mid = nullptr, *d_shexp_mid_rot = nullptr, *d_shexp_out = nullptr;
  __half *d_exp_mid = nullptr, *d_exp_mid_rot = nullptr, *d_logits = nullptr;
  float *d_part_out = nullptr, *d_part_lse = nullptr, *d_topk_w = nullptr;
  int *d_topk_ids = nullptr, *d_next_tok = nullptr;

  CUDA_CHECK(cudaMalloc(&d_hidden, H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_emb_f16, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_norm, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_lora, q_lora * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_lora_rot, q_lora * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_full, q_full_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_nope, static_cast<size_t>(n_heads) * qk_nope * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_nope_rot, static_cast<size_t>(n_heads) * qk_nope_pad * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_pe, static_cast<size_t>(n_heads) * qk_rope * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q_abs, static_cast<size_t>(n_heads) * kv_lora * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_kv_a, kv_a_pad * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_latent, static_cast<size_t>(n_heads) * kv_lora * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_latent_rot, static_cast<size_t>(n_heads) * kv_lora * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_heads, attn_v_total * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_rot, attn_v_total * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_dense_mid, D_inter * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_dense_mid_rot, D_inter * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_ffn_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_shexp_mid, I_sh * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_shexp_mid_rot, I_sh * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_shexp_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid, static_cast<size_t>(top_k) * I_exp * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_rot, static_cast<size_t>(top_k) * I_exp * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_part_out, static_cast<size_t>(n_heads) * kMlaSplits * kv_lora * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, static_cast<size_t>(n_heads) * kMlaSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_topk_ids, top_k * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_topk_w, top_k * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

  int *h_topk_pinned = nullptr, *h_next_tok_pinned = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_topk_pinned, kMaxTopK * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_next_tok_pinned, sizeof(int), cudaHostAllocDefault));

  // 8. Initialize Small-PC MoE expert tier manager (ZERO Host-RAM mirror!)
  size_t g_sc_bytes = static_cast<size_t>(I_exp) * (H / kGroupSize) * 2;
  size_t g_st_bytes = static_cast<size_t>(I_exp) * (H / 4);
  size_t d_sc_bytes = static_cast<size_t>(H) * (I_exp / kGroupSize) * 2;
  size_t d_st_bytes = static_cast<size_t>(H) * (I_exp / 4);
  size_t s0_pay = 2 * (g_sc_bytes + g_st_bytes) + (d_sc_bytes + d_st_bytes);
  size_t s1_pay = 2 * g_st_bytes + d_st_bytes;

  SmallPcGlm5Manager mgr;
  if (L_moe > 0) {
    mgr.Init(pack_dir, mode, vram_expert_mb, L_moe * E, top_k, th.exp_s0_pkt, th.exp_s1_pkt,
             s0_pay, s1_pay, prog_hot_k, io_threads);
  }

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaEvent_t emb_done_ev;
  CUDA_CHECK(cudaEventCreateWithFlags(&emb_done_ev, cudaEventDisableTiming));
  bool emb_in_flight = false;

  auto t_boot1 = std::chrono::steady_clock::now();
  double boot_ms = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

  size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double boot_vram_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double boot_rss_gb = ReadPeakRssGb();
  bool is_paged = (mode == "paged_p1" || mode == "paged_p2" || mode == "paged_prog_p1_p2");

  auto step_token = [&](int token_id, int pos, bool need_logits) -> int {
    // 0. Demand-read single token embedding row via O_DIRECT (0 VRAM / 0 Host RAM!)
    // Wait until the previous token's H2D copy from h_emb_row has completed before overwriting it.
    if (emb_in_flight) {
      CUDA_CHECK(cudaEventSynchronize(emb_done_ev));
    }
    PreadAllAligned(fd_emb, h_emb_row, emb_row_align, static_cast<off_t>(token_id) * static_cast<off_t>(emb_row_align));
    CUDA_CHECK(cudaMemcpyAsync(d_emb_f16, h_emb_row, H * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(emb_done_ev, stream));
    emb_in_flight = true;
    F16ToF32Kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_emb_f16, d_hidden, H);

    const float* cos_p = d_rope_cos + static_cast<size_t>(pos) * half_rope;
    const float* sin_p = d_rope_sin + static_cast<size_t>(pos) * half_rope;

    for (int l = 0; l < L; ++l) {
      const auto& lv = layers[l];

      // 1. Pre-attention RMSNorm + RHT-128 input rotation
      RmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(d_hidden, lv.attn_norm, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_norm), d_signs,
          reinterpret_cast<uint16_t*>(d_rot), 1, H, H, true, stream));

      // 2. MLA Q path: x -> q_a -> q_a_norm -> q_b -> split(q_nope, RoPE(q_pe)) -> k_b(q_nope) = q_abs
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          reinterpret_cast<const uint16_t*>(d_rot), nullptr,
          reinterpret_cast<uint16_t*>(d_q_lora), 1, lv.q_a, th.st_qa, stream));
      RmsNormF16InPlaceKernel<<<1, 256, 0, stream>>>(d_q_lora, lv.q_a_norm, q_lora, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_q_lora), d_signs,
          reinterpret_cast<uint16_t*>(d_q_lora_rot), 1, q_lora, q_lora, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          reinterpret_cast<const uint16_t*>(d_q_lora_rot), nullptr,
          reinterpret_cast<uint16_t*>(d_q_full), 1, lv.q_b, th.st_qb, stream));

      SplitAndRopeQKernel<<<n_heads, 256, 0, stream>>>(
          d_q_full, d_q_nope, d_q_pe, cos_p, sin_p, qk_nope, qk_rope, rope_interleave);

      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_q_nope), d_signs,
          reinterpret_cast<uint16_t*>(d_q_nope_rot), n_heads, qk_nope, qk_nope_pad, true, stream));
      BatchedHeadHqsp128GemvF16Kernel<<<dim3((kv_lora + 3) / 4, n_heads), 128, 0, stream>>>(
          d_q_nope_rot, lv.k_b.scales, lv.k_b.s0, lv.k_b.s1, lv.k_b.s2, lv.k_b.s3,
          d_q_abs, kv_lora, qk_nope_pad, th.st_kb);

      // 3. MLA KV path: x -> kv_a_mqa -> [kv_a_norm(c_kv), RoPE(k_pe)] -> compressed KV cache
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          reinterpret_cast<const uint16_t*>(d_rot), nullptr,
          reinterpret_cast<uint16_t*>(d_kv_a), 1, lv.kv_a_mqa, th.st_kva, stream));
      __half* kv_layer = d_kv_cache + static_cast<size_t>(l) * kv_layer_elems;
      KvANormRopeWriteCacheKernel<<<1, 256, 0, stream>>>(
          d_kv_a, lv.kv_a_norm, cos_p, sin_p, kv_layer, kv_lora, qk_rope,
          pos, th.rms_eps, rope_interleave);

      // 4. Matrix-Absorbed FlashMLA Split-K Decode + Reduce -> o_latent [n_heads, kv_lora]
      FlashMlaSplitKDecodeKernel<<<dim3(n_heads, kMlaSplits), 256, 0, stream>>>(
          d_q_abs, d_q_pe, kv_layer, d_part_out, d_part_lse,
          kv_lora, qk_rope, pos + 1, th.attn_scale);
      FlashMlaSplitKReduceKernel<<<n_heads, 256, 0, stream>>>(
          d_part_out, d_part_lse, d_o_latent, kv_lora);

      // 5. MLA V decompression: v_b(o_latent) -> attn_heads [n_heads, v_head] -> o_proj -> residual + ffn_norm
      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_o_latent), d_signs,
          reinterpret_cast<uint16_t*>(d_o_latent_rot), n_heads, kv_lora, kv_lora, true, stream));
      BatchedHeadHqsp128GemvF16Kernel<<<dim3((v_head + 3) / 4, n_heads), 128, 0, stream>>>(
          d_o_latent_rot, lv.v_b.scales, lv.v_b.s0, lv.v_b.s1, lv.v_b.s2, lv.v_b.s3,
          d_attn_heads, v_head, kv_lora, th.st_vb);
      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_attn_heads), d_signs,
          reinterpret_cast<uint16_t*>(d_o_rot), 1, attn_v_total, attn_v_total, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          reinterpret_cast<const uint16_t*>(d_o_rot), nullptr,
          reinterpret_cast<uint16_t*>(d_attn_out), 1, lv.o_proj, th.st_o, stream));

      ResidualAddF16RmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(
          d_hidden, d_attn_out, lv.ffn_norm, d_norm, H, th.rms_eps);

      // 6. Rotate ffn_norm once (shared across dense FFN OR shared+routed MoE!)
      CUDA_CHECK(LaunchRht128InputBatchF16(
          reinterpret_cast<const uint16_t*>(d_norm), d_signs,
          reinterpret_cast<uint16_t*>(d_rot), 1, H, H, true, stream));

      if (lv.is_dense) {
        CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
            reinterpret_cast<const uint16_t*>(d_rot),
            reinterpret_cast<uint16_t*>(d_dense_mid), 1,
            lv.ffn_gate, th.st_ffn, lv.ffn_up, th.st_ffn, stream));
        CUDA_CHECK(LaunchRht128InputBatchF16(
            reinterpret_cast<const uint16_t*>(d_dense_mid), d_signs,
            reinterpret_cast<uint16_t*>(d_dense_mid_rot), 1, D_inter, D_inter, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            reinterpret_cast<const uint16_t*>(d_dense_mid_rot), nullptr,
            reinterpret_cast<uint16_t*>(d_ffn_out), 1, lv.ffn_down, th.st_ffn, stream));
        ResidualAddF16ToF32Kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_hidden, d_ffn_out, H);
      } else {
        int moe_idx = l - L_dense;
        int layer_base_gid = moe_idx * E;

        // 6a. Sigmoid + bias Top-K Router
        RouterTopKSigmoidBiasKernel<<<1, 256, 0, stream>>>(
            d_norm, lv.router_w, lv.exp_probs_b, d_topk_ids, d_topk_w,
            E, top_k, H, th.routed_scale);

        // 6b. Launch resident Shared Expert while/before CPU fetches missing routed experts!
        CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
            reinterpret_cast<const uint16_t*>(d_rot),
            reinterpret_cast<uint16_t*>(d_shexp_mid), 1,
            lv.shexp_gate, th.st_ffn, lv.shexp_up, th.st_ffn, stream));
        CUDA_CHECK(LaunchRht128InputBatchF16(
            reinterpret_cast<const uint16_t*>(d_shexp_mid), d_signs,
            reinterpret_cast<uint16_t*>(d_shexp_mid_rot), 1, I_sh, I_sh, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            reinterpret_cast<const uint16_t*>(d_shexp_mid_rot), nullptr,
            reinterpret_cast<uint16_t*>(d_shexp_out), 1, lv.shexp_down, th.st_ffn, stream));

        // 6c. Ensure Top-K routed experts in VRAM (O_DIRECT parallel paging if needed)
        if (is_paged) {
          CUDA_CHECK(cudaMemcpyAsync(h_topk_pinned, d_topk_ids, top_k * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          mgr.EnsureTopKPaged(layer_base_gid, h_topk_pinned, stream);
        } else {
          mgr.stats.total_activations += top_k;
          mgr.stats.vram_hits += top_k;
          int p = (mode == "resident_p1") ? 1 : 2;
          mgr.stats.prefix_counts[p] += top_k;
        }

        // 6d. Routed Top-K SwiGLU + weighted sum + shared expert + FP32 residual add
        MoeTopKFusedGateUpSiluG128Kernel<<<dim3((I_exp + 3) / 4, top_k), 128, 0, stream>>>(
            mgr.d_table, layer_base_gid, d_topk_ids, d_rot, d_exp_mid, I_exp, H);
        CUDA_CHECK(LaunchRht128InputBatchF16(
            reinterpret_cast<const uint16_t*>(d_exp_mid), d_signs,
            reinterpret_cast<uint16_t*>(d_exp_mid_rot), top_k, I_exp, I_exp, true, stream));
        MoeTopKDownAddSharedResidualF32Kernel<<<(H + 3) / 4, 128, 0, stream>>>(
            mgr.d_table, layer_base_gid, d_topk_ids, d_topk_w, top_k,
            d_exp_mid_rot, d_shexp_out, d_hidden, H, I_exp);
      }
    }

    if (!need_logits) return -1;

    // 7. Final RMSNorm + LM Head + Argmax
    RmsNormF32ToF16Kernel<<<1, 256, 0, stream>>>(d_hidden, d_output_norm, d_norm, H, th.rms_eps);
    CUDA_CHECK(LaunchRht128InputBatchF16(
        reinterpret_cast<const uint16_t*>(d_norm), d_signs,
        reinterpret_cast<uint16_t*>(d_rot), 1, H, H, true, stream));
    CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
        reinterpret_cast<const uint16_t*>(d_rot), nullptr,
        reinterpret_cast<uint16_t*>(d_logits), 1, lm_head_view, th.st_lm, stream));
    ArgmaxF16Kernel<<<1, 256, 0, stream>>>(d_logits, V, d_next_tok);
    CUDA_CHECK(cudaMemcpyAsync(h_next_tok_pinned, d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return *h_next_tok_pinned;
  };

  // ==================== PERSISTENT STDIO JSONL SERVING MODE ====================
  if (serve_stdio) {
    std::printf("{\"event\":\"ready\",\"format\":\"HQGLM001\",\"mode\":\"%s\","
                "\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f,\"cold_boot_ms\":%.2f,"
                "\"cache_slots_s0\":%d,\"cache_slots_s1\":%d,\"max_seq\":%d}\n",
                mode.c_str(), boot_vram_gb, boot_rss_gb, boot_ms,
                mgr.max_slots, mgr.max_slots_s1, max_seq);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line.find("\"cmd\"") != std::string::npos && line.find("\"shutdown\"") != std::string::npos) {
        std::printf("{\"event\":\"shutdown\"}\n");
        std::fflush(stdout);
        break;
      }
      std::string req_id = ParseJsonStringField(line, "id", "req");
      std::vector<int> req_prompt;
      if (!ParseJsonIntArrayField(line, "prompt_ids", req_prompt) || req_prompt.empty()) {
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"message\":\"missing prompt_ids\"}\n", req_id.c_str());
        std::fflush(stdout);
        continue;
      }
      int req_max_tokens = ParseJsonIntField(line, "max_tokens", 64);
      std::vector<int> req_stops;
      ParseJsonIntArrayField(line, "stop_ids", req_stops);
      std::unordered_set<int> stop_set(req_stops.begin(), req_stops.end());

      if (static_cast<int>(req_prompt.size()) >= max_seq) {
        req_prompt.resize(max_seq - 1);
      }

      auto rt0 = std::chrono::steady_clock::now();
      int pos = 0;
      int cur_tok = req_prompt[0];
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
    close(fd_emb);
    cudaHostUnregister(h_emb_row); free(h_emb_row);
    cudaFreeHost(h_topk_pinned); cudaFreeHost(h_next_tok_pinned);
    cudaFree(d_signs); cudaFree(d_rope_cos); cudaFree(d_rope_sin);
    for (uint8_t* p : d_secs) if (p) cudaFree(p);
    cudaFree(d_kv_cache);
    cudaFree(d_hidden); cudaFree(d_emb_f16); cudaFree(d_norm); cudaFree(d_rot);
    cudaFree(d_q_lora); cudaFree(d_q_lora_rot); cudaFree(d_q_full);
    cudaFree(d_q_nope); cudaFree(d_q_nope_rot); cudaFree(d_q_pe); cudaFree(d_q_abs);
    cudaFree(d_kv_a); cudaFree(d_o_latent); cudaFree(d_o_latent_rot);
    cudaFree(d_attn_heads); cudaFree(d_o_rot); cudaFree(d_attn_out);
    cudaFree(d_dense_mid); cudaFree(d_dense_mid_rot); cudaFree(d_ffn_out);
    cudaFree(d_shexp_mid); cudaFree(d_shexp_mid_rot); cudaFree(d_shexp_out);
    cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
    cudaFree(d_part_out); cudaFree(d_part_lse); cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_next_tok);
    cudaEventDestroy(emb_done_ev);
    cudaStreamDestroy(stream);
    return 0;
  }

  // Optional 1-bit CRC32C tamper resilience check
  bool tamper_ok = false;
  if (test_tamper && L_moe > 0 && (mode == "paged_p2" || mode == "paged_prog_p1_p2")) {
    mgr.tamper_gid = 0;
    mgr.tamper_stage = 1;
    int test_ids[kMaxTopK];
    for (int k = 0; k < top_k; ++k) test_ids[k] = k;
    mgr.EnsureTopKPaged(0, test_ids, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tamper_ok = (mgr.stats.integrity_fallbacks.load() >= 1 && mgr.h_table[0].prefix == 1 &&
                 (prog_hot_k < 2 || mgr.h_table[1].prefix == 2));
    mgr.tamper_gid = -1;
    mgr.tamper_stage = -1;
    for (int e = 0; e < top_k; ++e) {
      int s0 = mgr.exp_to_slot[e];
      if (s0 >= 0) { mgr.slot_to_exp[s0] = -1; mgr.exp_to_slot[e] = -1; }
      int s1 = mgr.exp_to_slot_s1[e];
      if (s1 >= 0) { mgr.slot_to_exp_s1[s1] = -1; mgr.exp_to_slot_s1[e] = -1; }
      mgr.h_table[e] = {nullptr, nullptr, 0, 0};
    }
    CUDA_CHECK(cudaMemcpy(mgr.d_table, mgr.h_table, sizeof(DevExpertDesc) * top_k, cudaMemcpyHostToDevice));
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
      step_token(ppl_ids[i], static_cast<int>(i), true);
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

  // Optional exact logit dump after last prompt token (for parity tests!)
  if (!dump_logits_bin.empty()) {
    std::vector<__half> h_logits_f16(V);
    CUDA_CHECK(cudaMemcpy(h_logits_f16.data(), d_logits, V * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> h_logits_f32(V);
    for (int i = 0; i < V; ++i) h_logits_f32[i] = __half2float(h_logits_f16[i]);
    std::ofstream lf(dump_logits_bin, std::ios::binary);
    lf.write(reinterpret_cast<const char*>(h_logits_f32.data()), V * sizeof(float));
  }

  // Warmup tokens
  std::vector<int> generated;
  generated.push_back(cur_tok);
  for (int w = 0; w < warmup_tokens; ++w) {
    cur_tok = step_token(cur_tok, pos++, true);
    generated.push_back(cur_tok);
  }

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

  double gen_wall_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();
  double steady_tok_s = (gen_tokens > 0 && gen_wall_ms > 0.0) ? ((gen_tokens * 1000.0) / gen_wall_ms) : 0.0;
  std::vector<double> sorted_ms = step_ms;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  double p50_ms = sorted_ms.empty() ? 0.0 : sorted_ms[sorted_ms.size() / 2];
  double p99_ms = sorted_ms.empty() ? 0.0 : sorted_ms[std::min(sorted_ms.size() - 1, (sorted_ms.size() * 99) / 100)];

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
      "[HQGLM001 %-16s] VRAM=%.2f GB | HostRSS=%.3f GB (sum=%.2f GB) | slots=%d/%d | "
      "steady=%.3f tok/s | p50=%.2f ms | p99=%.2f ms | TTFT=%.1f ms | "
      "hit=%.1f%% | O_DIRECT=%.3f GB/tok | p1=%.1f%% p2=%.1f%% | crc_ok=%llu\n",
      mode.c_str(), peak_vram_gb, peak_rss_gb, peak_vram_gb + peak_rss_gb,
      mgr.max_slots, mgr.max_slots_s1, steady_tok_s, p50_ms, p99_ms, ttft_ms,
      hit_pct, od_gb_per_tok, p1_pct, p2_pct,
      static_cast<unsigned long long>(mgr.stats.crc32c_verified.load()));

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"format\": \"HQGLM001\",\n";
    jf << "  \"mode\": \"" << mode << "\",\n";
    jf << "  \"n_layers\": " << L << ",\n";
    jf << "  \"n_dense_layers\": " << L_dense << ",\n";
    jf << "  \"n_moe_layers\": " << L_moe << ",\n";
    jf << "  \"n_experts\": " << E << ",\n";
    jf << "  \"top_k\": " << top_k << ",\n";
    jf << "  \"total_experts\": " << (L_moe * E) << ",\n";
    jf << "  \"vram_expert_mb_budget\": " << vram_expert_mb << ",\n";
    jf << "  \"cache_slots_s0\": " << mgr.max_slots << ",\n";
    jf << "  \"cache_slots_s1\": " << mgr.max_slots_s1 << ",\n";
    jf << "  \"prog_hot_k\": " << prog_hot_k << ",\n";
    jf << "  \"io_threads\": " << io_threads << ",\n";
    jf << "  \"trunk_vram_gb\": " << (static_cast<double>(trunk_vram_bytes) / 1e9) << ",\n";
    jf << "  \"kv_cache_vram_gb\": " << (static_cast<double>(kv_total_bytes) / 1e9) << ",\n";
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
  close(fd_emb);
  cudaHostUnregister(h_emb_row); free(h_emb_row);
  cudaFreeHost(h_topk_pinned); cudaFreeHost(h_next_tok_pinned);
  cudaFree(d_signs); cudaFree(d_rope_cos); cudaFree(d_rope_sin);
  for (uint8_t* p : d_secs) if (p) cudaFree(p);
  cudaFree(d_kv_cache);
  cudaFree(d_hidden); cudaFree(d_emb_f16); cudaFree(d_norm); cudaFree(d_rot);
  cudaFree(d_q_lora); cudaFree(d_q_lora_rot); cudaFree(d_q_full);
  cudaFree(d_q_nope); cudaFree(d_q_nope_rot); cudaFree(d_q_pe); cudaFree(d_q_abs);
  cudaFree(d_kv_a); cudaFree(d_o_latent); cudaFree(d_o_latent_rot);
  cudaFree(d_attn_heads); cudaFree(d_o_rot); cudaFree(d_attn_out);
  cudaFree(d_dense_mid); cudaFree(d_dense_mid_rot); cudaFree(d_ffn_out);
  cudaFree(d_shexp_mid); cudaFree(d_shexp_mid_rot); cudaFree(d_shexp_out);
  cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_logits);
  cudaFree(d_part_out); cudaFree(d_part_lse); cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_next_tok);
  cudaEventDestroy(emb_done_ev);
  cudaStreamDestroy(stream);
  return 0;
}
