#pragma once
// HARP-Q Pure C++17/CUDA Apache-2.0 Native DFlash-2 Parallel Block-Diffusion Drafter
// for Dense Transformers (HQDN0001, e.g. meta-models/Muse-Glimmer-1.5-30B + -assistant).
//
// Features:
//   - Streams model.safetensors directly to GPU in 4 MB chunks (zero Host RAM spike!)
//   - Quantizes ALL linear projections (fc, q, k, v, o, gate, up, down, attn/mlp conv_proj)
//     on-the-fly into Q8_128 (~2.92 GB VRAM for 5.54 GB BF16 5L Muse-Glimmer assistant!)
//   - Single-pass Tile-16 hardware __dp4a GEMM & Fused Gate+Up+SiLU (handles block_size=16
//     in ONE weight pass instead of two!)
//   - 100% CUDA-Graph-safe draft pass (reads d_pos0 and d_anchor_tok on device)
//   - Supports target normed embeddings (Muse-Glimmer weightless RMSNorm) and logit softcap

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "harpq/platform_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace harpq::dflash2_dense {

#ifndef HARPQ_DF_CUDA_CHECK
#define HARPQ_DF_CUDA_CHECK(call)                                                                  \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    if (err__ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "DFlash2 CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(err__));                                                     \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)
#endif

inline float Bf16BitsToF32(uint16_t b) {
  uint32_t f = static_cast<uint32_t>(b) << 16;
  float out;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

inline float Fp16BitsToF32(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, sizeof(uint16_t));
  return __half2float(h);
}

inline uint16_t F32ToFp16Bits(float v) {
  __half h = __float2half(v);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(uint16_t));
  return bits;
}

__device__ __forceinline__ float DfWarpReduceSum(float val) {
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
  return val;
}

__device__ __forceinline__ float DfWarpReduceMax(float val) {
  for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
  return val;
}

__device__ __forceinline__ float DfSilu(float x) {
  return x / (1.0f + expf(-x));
}

// Fast per-128-column FP16 -> Q8_128 activation quantizer (1 warp per 128-element group, zero smem!)
// Grid: (C / 128, B), Block: 32
__global__ void DfQuantizeF16ToQ8_128Kernel(const __half* __restrict__ x_f16,
                                            int8_t* __restrict__ x_q8,
                                            float* __restrict__ x_sc,
                                            int C) {
  int g = blockIdx.x;
  int b = blockIdx.y;
  int lane = threadIdx.x;
  int nb = C >> 7;
  int col = g * 128 + lane * 4;
  const __half* src = x_f16 + static_cast<size_t>(b) * C + col;
  float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
  float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
  float mx = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
  mx = DfWarpReduceMax(mx);
  mx = __shfl_sync(0xffffffffu, mx, 0);
  float sc = mx * (1.0f / 127.0f);
  float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
  char4 qv;
  qv.x = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f01.x * inv))));
  qv.y = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f01.y * inv))));
  qv.z = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f23.x * inv))));
  qv.w = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f23.y * inv))));
  *reinterpret_cast<char4*>(x_q8 + static_cast<size_t>(b) * C + col) = qv;
  if (lane == 0) x_sc[static_cast<size_t>(b) * nb + g] = sc;
}

// Capture target hidden state d_hidden [B, H] into aux tap buffer [B, n_taps, H]
// Grid: B, Block: 256
__global__ void DfCopyAuxTapKernel(const __half* __restrict__ src_h,
                                   __half* __restrict__ dst_aux,
                                   int n_taps, int tap_idx, int H) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_h + static_cast<size_t>(b) * H);
  uint4* d4 = reinterpret_cast<uint4*>(dst_aux + (static_cast<size_t>(b) * n_taps + tap_idx) * H);
  int n_vec = H >> 3;
  for (int i = tid; i < n_vec; i += blockDim.x) {
    d4[i] = s4[i];
  }
}

// One-shot weightless RMSNorm in-place for a single embedding row [H] (used for d_mask_emb on load)
// Grid: 1, Block: 256
__global__ void DfWeightlessRmsNorm1Kernel(__half* x, int H, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int tid = threadIdx.x;
  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = __half2float(x[d]);
    sq += v * v;
  }
  sq = DfWarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    x[d] = __float2half(__half2float(x[d]) * inv);
  }
}

// Initialize block_size DFlash2 residual [block_size, H] FP32 + input_layernorm -> FP16.
// Row 0 = anchor embedding (optionally weightless RMS-normed for Muse-Glimmer), rows 1..B-1 = cached mask embedding.
// Grid: block_size, Block: 256
__global__ void DfInitBlockInputNormKernel(const __half* __restrict__ d_anchor_emb,
                                           const __half* __restrict__ d_mask_emb,
                                           const float* __restrict__ gamma,
                                           float* __restrict__ res_out,
                                           __half* __restrict__ norm_out,
                                           int H, float df_eps,
                                           int norm_anchor, float target_eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int p = blockIdx.x;
  int tid = threadIdx.x;
  const __half* src = (p == 0) ? d_anchor_emb : d_mask_emb;
  float* rdst = res_out + static_cast<size_t>(p) * H;
  __half* ndst = norm_out + static_cast<size_t>(p) * H;

  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = __half2float(src[d]);
    rdst[d] = v;
    sq += v * v;
  }
  sq = DfWarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) {
      if (p == 0 && norm_anchor != 0) {
        s_inv = rsqrtf(v / static_cast<float>(H) + target_eps);
      } else {
        s_inv = rsqrtf(v / static_cast<float>(H) + df_eps);
      }
    }
  }
  __syncthreads();
  if (p == 0 && norm_anchor != 0) {
    float a_inv = s_inv;
    float sq2 = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
      float v = rdst[d] * a_inv;
      rdst[d] = v;
      sq2 += v * v;
    }
    sq2 = DfWarpReduceSum(sq2);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq2;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? s_warp[tid] : 0.0f;
      v = DfWarpReduceSum(v);
      if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + df_eps);
    }
    __syncthreads();
  }
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    ndst[d] = __float2half(rdst[d] * inv * gamma[d]);
  }
}

// Standard FP16 -> FP16 RMSNorm (hidden_norm on context projection)
// Grid: B, Block: 256
__global__ void DfRmsNormF16Kernel(const __half* __restrict__ x,
                                   const float* __restrict__ gamma,
                                   __half* __restrict__ out,
                                   int H, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const __half* src = x + static_cast<size_t>(b) * H;
  __half* dst = out + static_cast<size_t>(b) * H;

  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = __half2float(src[d]);
    sq += v * v;
  }
  sq = DfWarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    dst[d] = __float2half(__half2float(src[d]) * inv * gamma[d]);
  }
}

// GroupedDynamicCausalConv prepare (side=0): exact 2-tap grouped causal conv inside DFlash2 block
// Grid: B, Block: 256
__global__ void DfGroupedConvPrepareKernel(const __half* __restrict__ x_in,
                                           const float* __restrict__ base_kernel,
                                           const float* __restrict__ coeff,
                                           __half* __restrict__ y_out,
                                           int H, int block_size, int group_size) {
  int p = blockIdx.x;
  int in_blk = p % block_size;
  int num_groups = H / group_size;
  const float* b0 = base_kernel;
  const float* b1 = base_kernel + H;
  const float* c0 = coeff + static_cast<size_t>(p * 4 + 0) * num_groups;
  const float* c1 = coeff + static_cast<size_t>(p * 4 + 1) * num_groups;
  const __half* xp = x_in + static_cast<size_t>(p) * H;
  const __half* xm = (in_blk >= 1) ? (x_in + static_cast<size_t>(p - 1) * H) : nullptr;
  __half* yp = y_out + static_cast<size_t>(p) * H;

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    int g = d / group_size;
    float v = (b0[d] + c0[g]) * __half2float(xp[d]);
    if (in_blk >= 1) {
      v += (b1[d] + c1[g]) * __half2float(xm[d]);
    }
    yp[d] = __float2half(v);
  }
}

// Fused GroupedDynamicCausalConv finish (side=1) + FP32 Residual Add + RMSNorm -> FP16
// Grid: B, Block: 256
__global__ void DfConvFinishAddRmsNormKernel(const __half* __restrict__ x_sub,
                                             const float* __restrict__ base_kernel,
                                             const float* __restrict__ coeff,
                                             const float* __restrict__ gamma,
                                             float* __restrict__ res_inout,
                                             __half* __restrict__ norm_out,
                                             int H, int block_size, int group_size, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int p = blockIdx.x;
  int tid = threadIdx.x;
  int in_blk = p % block_size;
  int num_groups = H / group_size;
  const float* b0 = base_kernel + 2 * H;
  const float* b1 = base_kernel + 3 * H;
  const float* c0 = coeff + static_cast<size_t>(p * 4 + 2) * num_groups;
  const float* c1 = coeff + static_cast<size_t>(p * 4 + 3) * num_groups;
  const __half* xp = x_sub + static_cast<size_t>(p) * H;
  const __half* xm = (in_blk >= 1) ? (x_sub + static_cast<size_t>(p - 1) * H) : nullptr;
  float* rp = res_inout + static_cast<size_t>(p) * H;
  __half* ndst = norm_out + static_cast<size_t>(p) * H;

  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    int g = d / group_size;
    float conv = (b0[d] + c0[g]) * __half2float(xp[d]);
    if (in_blk >= 1) {
      conv += (b1[d] + c1[g]) * __half2float(xm[d]);
    }
    float nr = rp[d] + conv;
    rp[d] = nr;
    sq += nr * nr;
  }
  sq = DfWarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    ndst[d] = __float2half(rp[d] * inv * gamma[d]);
  }
}

// Vectorized 16B uint4 Tile-16 FP16 GEMM (used for sel_hidden_proj [256, H] on n_slots <= 16)
// Grid: ((R + 3) / 4, (B + 15) / 16), Block: 128 (C % 8 == 0)
template <typename OutT>
__global__ void DfFp16GemmTile16VecKernel(const __half* __restrict__ W,
                                          const __half* __restrict__ X,
                                          OutT* __restrict__ Y,
                                          int B, int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 16;
  if (row >= R || b0 >= B) return;
  int bn = min(16, B - b0);

  const uint4* wr16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * C);
  int n_vec = C >> 3;
  float acc[16];
  #pragma unroll
  for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

  for (int v = lane; v < n_vec; v += 32) {
    uint4 wu = __ldg(&wr16[v]);
    const __half2* wp = reinterpret_cast<const __half2*>(&wu);
    float2 wf0 = __half22float2(wp[0]);
    float2 wf1 = __half22float2(wp[1]);
    float2 wf2 = __half22float2(wp[2]);
    float2 wf3 = __half22float2(wp[3]);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < bn) {
        const uint4* xb16 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(b0 + t) * C);
        uint4 xu = __ldg(&xb16[v]);
        const __half2* xp = reinterpret_cast<const __half2*>(&xu);
        float2 xf0 = __half22float2(xp[0]);
        float2 xf1 = __half22float2(xp[1]);
        float2 xf2 = __half22float2(xp[2]);
        float2 xf3 = __half22float2(xp[3]);
        acc[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y +
                  wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    if (t < bn) {
      float sum = DfWarpReduceSum(acc[t]);
      if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(b0 + t) * R + row] = __float2half(sum);
        else Y[static_cast<size_t>(b0 + t) * R + row] = sum;
      }
    }
  }
}

// Q8_128 hardware __dp4a Tile-16 GEMM (reads W ONCE across all 16 block tokens! Supports any C % 128 == 0)
// Grid: ((R + 3) / 4, (B + 15) / 16), Block: 128
template <typename OutT>
__global__ void DfQ8GemmDp4aTile16Kernel(const int8_t* __restrict__ w_q8,
                                         const uint16_t* __restrict__ w_sc,
                                         const int8_t* __restrict__ x_q8,
                                         const float* __restrict__ x_sc,
                                         OutT* __restrict__ y,
                                         int B, int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 16;
  if (row >= R || b0 >= B) return;
  int bn = min(16, B - b0);
  int nb = C >> 7;
  int sub_b = lane >> 3;

  const int4* wr16 = reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(row) * C);
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;
  float acc[16];
  #pragma unroll
  for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

  for (int g0 = 0; g0 < nb; g0 += 4) {
    int rem_g = min(4, nb - g0);
    float ws_l = (lane < rem_g) ? __half2float(__ushort_as_half(__ldg(&sr[g0 + lane]))) : 0.0f;
    float ws = __shfl_sync(0xffffffffu, ws_l, sub_b);
    int4 w16 = (sub_b < rem_g) ? __ldg(&wr16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < rem_g) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * C);
        int4 x16 = (sub_b < rem_g) ? __ldg(&xb16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
        int d = 0;
        d = __dp4a(w16.x, x16.x, d);
        d = __dp4a(w16.y, x16.y, d);
        d = __dp4a(w16.z, x16.z, d);
        d = __dp4a(w16.w, x16.w, d);
        acc[t] += static_cast<float>(d) * (ws * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    if (t < bn) {
      float sum = DfWarpReduceSum(acc[t]);
      if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(b0 + t) * R + row] = __float2half(sum);
        else y[static_cast<size_t>(b0 + t) * R + row] = sum;
      }
    }
  }
}

// Q8_128 hardware __dp4a Tile-16 Fused Gate + Up + SiLU (256B smem_g eliminates register spills!)
// Grid: ((I + 3) / 4, (B + 15) / 16), Block: 128
__global__ void DfQ8FusedGateUpSiluDp4aTile16Kernel(const int8_t* __restrict__ wg_q8,
                                                    const uint16_t* __restrict__ wg_sc,
                                                    const int8_t* __restrict__ wu_q8,
                                                    const uint16_t* __restrict__ wu_sc,
                                                    const int8_t* __restrict__ x_q8,
                                                    const float* __restrict__ x_sc,
                                                    __half* __restrict__ y,
                                                    int B, int I, int H) {
  __shared__ float smem_g[4][16];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 16;
  if (row >= I || b0 >= B) return;
  int bn = min(16, B - b0);
  int nb = H >> 7;
  int sub_b = lane >> 3;

  const int4* wg16 = reinterpret_cast<const int4*>(wg_q8 + static_cast<size_t>(row) * H);
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  float acc[16];
  #pragma unroll
  for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

  for (int g0 = 0; g0 < nb; g0 += 4) {
    int rem_g = min(4, nb - g0);
    float sg_l = (lane < rem_g) ? __half2float(__ushort_as_half(__ldg(&sgr[g0 + lane]))) : 0.0f;
    float sg = __shfl_sync(0xffffffffu, sg_l, sub_b);
    int4 qg16 = (sub_b < rem_g) ? __ldg(&wg16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < rem_g) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * H);
        int4 x16 = (sub_b < rem_g) ? __ldg(&xb16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
        int dg = 0;
        dg = __dp4a(qg16.x, x16.x, dg); dg = __dp4a(qg16.y, x16.y, dg);
        dg = __dp4a(qg16.z, x16.z, dg); dg = __dp4a(qg16.w, x16.w, dg);
        acc[t] += static_cast<float>(dg) * (sg * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    if (t < bn) {
      float vg = DfWarpReduceSum(acc[t]);
      if (lane == 0) smem_g[warp_id][t] = vg;
    }
  }

  const int4* wu16 = reinterpret_cast<const int4*>(wu_q8 + static_cast<size_t>(row) * H);
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;
  #pragma unroll
  for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

  for (int g0 = 0; g0 < nb; g0 += 4) {
    int rem_g = min(4, nb - g0);
    float su_l = (lane < rem_g) ? __half2float(__ushort_as_half(__ldg(&sur[g0 + lane]))) : 0.0f;
    float su = __shfl_sync(0xffffffffu, su_l, sub_b);
    int4 qu16 = (sub_b < rem_g) ? __ldg(&wu16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < rem_g) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * H);
        int4 x16 = (sub_b < rem_g) ? __ldg(&xb16[g0 * 8 + lane]) : make_int4(0, 0, 0, 0);
        int du = 0;
        du = __dp4a(qu16.x, x16.x, du); du = __dp4a(qu16.y, x16.y, du);
        du = __dp4a(qu16.z, x16.z, du); du = __dp4a(qu16.w, x16.w, du);
        acc[t] += static_cast<float>(du) * (su * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    if (t < bn) {
      float vu = DfWarpReduceSum(acc[t]);
      if (lane == 0) y[static_cast<size_t>(b0 + t) * I + row] = __float2half(DfSilu(smem_g[warp_id][t]) * vu);
    }
  }
}

// Context K/V commit into DFlash2 circular sliding-window ring [ring_size, n_kv_heads, head_dim] FP16
// Applies per-head k_norm + full 128-dim NeoX RoPE on K and copies V into slot = (pos0 + b) % ring_size.
// Grid: (n_kv_heads, count), Block: 128
__global__ void DfCtxKvWriteRingKernel(const __half* __restrict__ k_in,
                                       const __half* __restrict__ v_in,
                                       const float* __restrict__ k_norm,
                                       __half* __restrict__ k_ring,
                                       __half* __restrict__ v_ring,
                                       int n_kv_heads, int head_dim, int ring_size,
                                       int pos0, float eps, float rope_theta) {
  __shared__ float s_k[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  int h = blockIdx.x;
  int b = blockIdx.y;
  int tid = threadIdx.x;
  int pos = pos0 + b;
  int slot = pos % ring_size;

  size_t src_off = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
  size_t dst_off = (static_cast<size_t>(slot) * n_kv_heads + h) * head_dim;

  v_ring[dst_off + tid] = v_in[src_off + tid];

  float kv = __half2float(k_in[src_off + tid]);
  float sq = DfWarpReduceSum(kv * kv);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 4) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  s_k[tid] = kv * s_inv * k_norm[tid];
  __syncthreads();

  int half_d = head_dim >> 1;
  if (tid < half_d) {
    float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float cs = cosf(angle), sn = sinf(angle);
    float x0 = s_k[tid];
    float x1 = s_k[tid + half_d];
    k_ring[dst_off + tid] = __float2half(x0 * cs - x1 * sn);
    k_ring[dst_off + tid + half_d] = __float2half(x1 * cs + x0 * sn);
  }
}

// In-place Q/K Head-RMSNorm + Full 128-dim NeoX RoPE for block_size DFlash2 block (reads d_pos0 for CUDA Graph!)
// Grid: (n_heads + n_kv_heads, block_size), Block: 128
__global__ void DfQkNormRopeBlockKernel(__half* __restrict__ q_io,
                                        __half* __restrict__ k_io,
                                        const float* __restrict__ q_norm,
                                        const float* __restrict__ k_norm,
                                        int n_heads, int n_kv_heads, int head_dim,
                                        const int* __restrict__ d_pos0,
                                        float eps, float rope_theta) {
  __shared__ float s_x[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  int h_all = blockIdx.x;
  int b = blockIdx.y;
  int tid = threadIdx.x;
  int pos = (*d_pos0) + b;

  bool is_q = (h_all < n_heads);
  int h = is_q ? h_all : (h_all - n_heads);
  int nh = is_q ? n_heads : n_kv_heads;
  __half* ptr = (is_q ? q_io : k_io) + (static_cast<size_t>(b) * nh + h) * head_dim;
  const float* nw = is_q ? q_norm : k_norm;

  float xv = __half2float(ptr[tid]);
  float sq = DfWarpReduceSum(xv * xv);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 4) ? s_warp[tid] : 0.0f;
    v = DfWarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  s_x[tid] = xv * s_inv * nw[tid];
  __syncthreads();

  int half_d = head_dim >> 1;
  if (tid < half_d) {
    float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float cs = cosf(angle), sn = sinf(angle);
    float x0 = s_x[tid];
    float x1 = s_x[tid + half_d];
    ptr[tid] = __float2half(x0 * cs - x1 * sn);
    ptr[tid + half_d] = __float2half(x1 * cs + x0 * sn);
  }
}

// Non-Causal Sliding-Window GQA Attention for DFlash2 (any n_heads, n_kv_heads, block_size, head_dim=128)
// Grid: (n_heads, block_size), Block: 128 (4 warps, 100% CUDA-Graph-safe via d_pos0!)
__global__ void DfBlockNonCausalAttnKernel(const __half* __restrict__ q_blk,
                                           const __half* __restrict__ k_blk,
                                           const __half* __restrict__ v_blk,
                                           const __half* __restrict__ k_ring,
                                           const __half* __restrict__ v_ring,
                                           __half* __restrict__ out_blk,
                                           int n_heads, int n_kv_heads, int block_size,
                                           int ring_size, const int* __restrict__ d_pos0,
                                           float attn_scale) {
  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][128];

  int h = blockIdx.x;
  int p = blockIdx.y;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int kv_h = h / (n_heads / n_kv_heads);
  int pos0 = *d_pos0;
  int t_start = max(0, (pos0 + p) - (ring_size - 1));
  int t_end = pos0;

  const __half* qp = q_blk + (static_cast<size_t>(p) * n_heads + h) * 128 + lane * 4;
  float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(qp));
  float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(qp + 2));
  float q0 = q01.x * attn_scale, q1 = q01.y * attn_scale;
  float q2 = q23.x * attn_scale, q3 = q23.y * attn_scale;

  float m_w = -1e30f;
  float l_w = 0.0f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

  auto attend_kv = [&](const __half* kp, const __half* vp) {
    float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(kp));
    float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(kp + 2));
    float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
    dot = DfWarpReduceSum(dot);
    float sc = __shfl_sync(0xffffffffu, dot, 0);
    float m_new = fmaxf(m_w, sc);
    float alpha = expf(m_w - m_new);
    float beta = expf(sc - m_new);
    l_w = l_w * alpha + beta;
    float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(vp));
    float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(vp + 2));
    o0 = o0 * alpha + beta * v01.x;
    o1 = o1 * alpha + beta * v01.y;
    o2 = o2 * alpha + beta * v23.x;
    o3 = o3 * alpha + beta * v23.y;
    m_w = m_new;
  };

  for (int t = t_start + warp; t < t_end; t += 4) {
    int slot = t % ring_size;
    size_t off = (static_cast<size_t>(slot) * n_kv_heads + kv_h) * 128 + lane * 4;
    attend_kv(k_ring + off, v_ring + off);
  }
  for (int j = warp; j < block_size; j += 4) {
    size_t off = (static_cast<size_t>(j) * n_kv_heads + kv_h) * 128 + lane * 4;
    attend_kv(k_blk + off, v_blk + off);
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][lane * 4 + 0] = o0;
  s_o[warp][lane * 4 + 1] = o1;
  s_o[warp][lane * 4 + 2] = o2;
  s_o[warp][lane * 4 + 3] = o3;
  __syncthreads();

  int d = threadIdx.x;
  float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
  float w0 = (s_l[0] > 0.f) ? expf(s_m[0] - gm) : 0.f;
  float w1 = (s_l[1] > 0.f) ? expf(s_m[1] - gm) : 0.f;
  float w2 = (s_l[2] > 0.f) ? expf(s_m[2] - gm) : 0.f;
  float w3 = (s_l[3] > 0.f) ? expf(s_m[3] - gm) : 0.f;
  float denom = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
  float inv_l = (denom > 0.f) ? (1.0f / denom) : 0.0f;
  float val = (w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d]) * inv_l;
  out_blk[(static_cast<size_t>(p) * n_heads + h) * 128 + d] = __float2half(val);
}

// Exact Top-16 over FP16 logits [n_slots, V]
// Grid: n_slots, Block: 256
__global__ void DfTop16BatchF16Kernel(const __half* __restrict__ logits, int V,
                                      int* __restrict__ out_ids, float* __restrict__ out_vals) {
  constexpr int kTopK = 16;
  __shared__ float s_wv[8];
  __shared__ int s_wr[8];
  __shared__ int s_picked[kTopK];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const __half* row = logits + static_cast<size_t>(b) * V;

  for (int k = 0; k < kTopK; ++k) {
    float bv = -1e30f;
    int br = 0x7fffffff;
    for (int i = tid; i < V; i += 256) {
      bool skip = false;
      for (int j = 0; j < k; ++j) {
        if (i == s_picked[j]) { skip = true; break; }
      }
      if (skip) continue;
      float v = __half2float(row[i]);
      if (v > bv || (v == bv && i < br)) { bv = v; br = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int orow = __shfl_down_sync(0xffffffffu, br, off);
      if (ov > bv || (ov == bv && orow < br)) { bv = ov; br = orow; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wr[warp] = br; }
    __syncthreads();
    if (tid == 0) {
      float g_v = s_wv[0];
      int g_r = s_wr[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_wv[w] > g_v || (s_wv[w] == g_v && s_wr[w] < g_r)) {
          g_v = s_wv[w]; g_r = s_wr[w];
        }
      }
      s_picked[k] = g_r;
      out_ids[b * kTopK + k] = g_r;
      out_vals[b * kTopK + k] = g_v;
    }
    __syncthreads();
  }
}

// DFlash2 CandidateSelector Greedy Bilinear Path Walk (rank=256, top_k=16, n_slots=block_size-1)
// score[s, c] = unary_logits[s, c] + dot(pred_cb[prev_tok] * hp[s], succ_cb[cand_ids[s, c]])
// Grid: 1, Block: 256
__global__ void DfCandidateSelectorWalkKernel(const int* __restrict__ cand_ids,
                                              const float* __restrict__ unary_logits,
                                              const float* __restrict__ hp,
                                              const __half* __restrict__ pred_cb,
                                              const __half* __restrict__ succ_cb,
                                              const int* __restrict__ d_anchor_tok,
                                              int* __restrict__ out_drafts,
                                              int n_slots, int top_k, int rank) {
  __shared__ float s_pm[256];
  __shared__ float s_sc[32];
  __shared__ int s_prev;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  if (tid == 0) s_prev = *d_anchor_tok;
  __syncthreads();

  for (int s = 0; s < n_slots; ++s) {
    int prev = s_prev;
    if (tid < rank) {
      s_pm[tid] = __half2float(__ldg(pred_cb + static_cast<size_t>(prev) * rank + tid))
                * hp[static_cast<size_t>(s) * rank + tid];
    }
    __syncthreads();

    for (int c = warp; c < top_k; c += 8) {
      int cid = cand_ids[s * top_k + c];
      const __half* sc_row = succ_cb + static_cast<size_t>(cid) * rank;
      float acc = 0.0f;
      if (rank == 256) {
        uint4 su = __ldg(reinterpret_cast<const uint4*>(sc_row + lane * 8));
        const __half2* sp = reinterpret_cast<const __half2*>(&su);
        const float* pm = s_pm + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(sp[j]);
          acc += f.x * pm[j * 2 + 0] + f.y * pm[j * 2 + 1];
        }
      } else {
        for (int d = lane; d < rank; d += 32) {
          acc += __half2float(__ldg(&sc_row[d])) * s_pm[d];
        }
      }
      acc = DfWarpReduceSum(acc);
      if (lane == 0) {
        s_sc[c] = unary_logits[s * top_k + c] + acc;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_c = 0;
      float best_v = s_sc[0];
      for (int c = 1; c < top_k; ++c) {
        if (s_sc[c] > best_v) {
          best_v = s_sc[c];
          best_c = c;
        }
      }
      int chosen = cand_ids[s * top_k + best_c];
      out_drafts[s] = chosen;
      s_prev = chosen;
    }
    __syncthreads();
  }
}

struct DFlash2DenseModel {
  bool loaded = false;
  std::string dir;
  int n_layers = 5;
  int hidden = 6656;
  int inter = 19968;
  int n_heads = 32;
  int n_kv_heads = 8;
  int head_dim = 128;
  int q_dim = 4096;
  int kv_dim = 1024;
  int sliding_window = 2048;
  int block_size = 16;
  int mask_token_id = 201818;
  int conv_kernel_size = 2;
  int conv_group_size = 16;
  int num_groups = 416;
  int sel_rank = 256;
  int sel_top_k = 16;
  int vocab = 202048;
  float rms_eps = 1e-5f;
  float rope_theta = 500000.0f;
  float attn_scale = 0.0883883476f;
  std::vector<int> target_layer_ids;
  int n_taps = 5;
  size_t vram_bytes = 0;

  // All large linear projections stored in Q8_128 for 2x lower VRAM & 2x higher HBM bandwidth!
  int8_t* fc_q8 = nullptr;
  uint16_t* fc_sc = nullptr;
  float* hidden_norm_w = nullptr;
  float* final_norm_w = nullptr;

  struct LayerW {
    float* input_ln = nullptr;
    float* post_ln = nullptr;
    float* attn_conv_base = nullptr;
    int8_t* attn_conv_q8 = nullptr;
    uint16_t* attn_conv_sc = nullptr;
    int8_t* q_q8 = nullptr;
    uint16_t* q_sc = nullptr;
    int8_t* k_q8 = nullptr;
    uint16_t* k_sc = nullptr;
    int8_t* v_q8 = nullptr;
    uint16_t* v_sc = nullptr;
    int8_t* o_q8 = nullptr;
    uint16_t* o_sc = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* mlp_conv_base = nullptr;
    int8_t* mlp_conv_q8 = nullptr;
    uint16_t* mlp_conv_sc = nullptr;
    int8_t* gate_q8 = nullptr;
    uint16_t* gate_sc = nullptr;
    int8_t* up_q8 = nullptr;
    uint16_t* up_sc = nullptr;
    int8_t* down_q8 = nullptr;
    uint16_t* down_sc = nullptr;
  };
  std::vector<LayerW> layers;

  // CandidateSelector weights (FP16)
  __half* sel_hidden_proj = nullptr;
  __half* sel_pred_cb = nullptr;
  __half* sel_succ_cb = nullptr;

  // Circular sliding-window KV ring [n_layers, sliding_window, n_kv_heads, head_dim] FP16
  __half* d_k_ring = nullptr;
  __half* d_v_ring = nullptr;
  size_t ring_layer_elems = 0;

  // Cached <|MASK|> + anchor embeddings & workspaces
  __half* d_mask_emb = nullptr;
  __half* d_anchor_emb = nullptr;
  __half* d_aux = nullptr;          // [max_B, n_taps * hidden]
  int8_t* d_df_q8 = nullptr;        // [max_B, max(n_taps * hidden, inter)]
  float* d_df_xsc = nullptr;        // [max_B, max(n_taps * hidden, inter) / 128]
  __half* d_ctx_fc = nullptr;       // [max_B, hidden]
  __half* d_ctx_h = nullptr;        // [max_B, hidden]
  __half* d_ctx_k = nullptr;        // [max_B, kv_dim]
  __half* d_ctx_v = nullptr;        // [max_B, kv_dim]
  float* d_blk_res = nullptr;       // [block_size, hidden]
  __half* d_blk_hnorm = nullptr;    // [block_size, hidden]
  __half* d_blk_hin = nullptr;      // [block_size, hidden]
  float* d_blk_coeff = nullptr;     // [block_size, 4 * num_groups]
  __half* d_blk_q = nullptr;        // [block_size, q_dim]
  __half* d_blk_k = nullptr;        // [block_size, kv_dim]
  __half* d_blk_v = nullptr;        // [block_size, kv_dim]
  __half* d_blk_aout = nullptr;     // [block_size, q_dim]
  __half* d_blk_sub = nullptr;      // [block_size, hidden]
  __half* d_blk_mlp_mid = nullptr;  // [block_size, inter]
  float* d_sel_hp = nullptr;        // [block_size - 1, sel_rank]
  int* d_sel_cids = nullptr;        // [block_size - 1, sel_top_k]
  float* d_sel_ulogs = nullptr;     // [block_size - 1, sel_top_k]
  int* d_pos0 = nullptr;
  int* d_anchor_tok = nullptr;
  int* d_drafts = nullptr;          // [block_size - 1]
  int* h_pos0 = nullptr;
  int* h_anchor_tok = nullptr;
  int* h_drafts = nullptr;
  cudaGraphExec_t draft_graph = nullptr;

  __half* LayerKRing(int dl) const { return d_k_ring + static_cast<size_t>(dl) * ring_layer_elems; }
  __half* LayerVRing(int dl) const { return d_v_ring + static_cast<size_t>(dl) * ring_layer_elems; }

  static size_t FindJsonKey(const std::string& s, const std::string& key, size_t start = 0) {
    std::string needle = "\"" + key + "\"";
    size_t p = start;
    while ((p = s.find(needle, p)) != std::string::npos) {
      size_t q = p + needle.size();
      while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\n' || s[q] == '\r')) ++q;
      if (q < s.size() && s[q] == ':') return q + 1;
      p += needle.size();
    }
    return std::string::npos;
  }

  static int JsonInt(const std::string& s, const std::string& key, int def_val) {
    size_t p = FindJsonKey(s, key);
    if (p == std::string::npos) return def_val;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (p >= s.size() || (s[p] != '-' && (s[p] < '0' || s[p] > '9'))) return def_val;
    return static_cast<int>(std::strtoll(s.c_str() + p, nullptr, 10));
  }

  static double JsonDouble(const std::string& s, const std::string& key, double def_val) {
    size_t p = FindJsonKey(s, key);
    if (p == std::string::npos) return def_val;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    if (p >= s.size() || (s[p] != '-' && s[p] != '.' && (s[p] < '0' || s[p] > '9'))) return def_val;
    return std::strtod(s.c_str() + p, nullptr);
  }

  static std::vector<int> JsonIntArray(const std::string& s, const std::string& key) {
    std::vector<int> out;
    size_t p = FindJsonKey(s, key);
    if (p == std::string::npos) return out;
    size_t lb = s.find('[', p);
    size_t rb = (lb != std::string::npos) ? s.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string body = s.substr(lb + 1, rb - lb - 1);
    for (char& c : body) if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    std::istringstream iss(body);
    int v = 0;
    while (iss >> v) out.push_back(v);
    return out;
  }

  void Load(const std::string& df_dir, int target_H, int target_V, int max_B_in,
            harpq::platform::DirectFile fd_emb, size_t emb_row_bytes, size_t emb_row_stride,
            void* h_emb_io, bool norm_mask_emb, float target_rms_eps, cudaStream_t stream) {
    dir = df_dir;
    std::ifstream cf(df_dir + "/config.json");
    if (!cf.good()) {
      std::fprintf(stderr, "Missing %s/config.json\n", df_dir.c_str());
      std::exit(1);
    }
    std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    n_layers = JsonInt(cfg, "num_hidden_layers", 5);
    hidden = JsonInt(cfg, "hidden_size", target_H);
    inter = JsonInt(cfg, "intermediate_size", 19968);
    n_heads = JsonInt(cfg, "num_attention_heads", 32);
    n_kv_heads = JsonInt(cfg, "num_key_value_heads", 8);
    head_dim = JsonInt(cfg, "head_dim", 128);
    sliding_window = JsonInt(cfg, "sliding_window", 2048);
    block_size = JsonInt(cfg, "block_size", 16);
    mask_token_id = JsonInt(cfg, "mask_token_id", 201818);
    conv_kernel_size = JsonInt(cfg, "conv_kernel_size", 2);
    conv_group_size = JsonInt(cfg, "conv_group_size", 16);
    sel_rank = JsonInt(cfg, "selector_rank", 256);
    sel_top_k = JsonInt(cfg, "selector_top_k", 16);
    int draft_v = JsonInt(cfg, "draft_vocab_size", -1);
    vocab = (draft_v > 0) ? draft_v : JsonInt(cfg, "vocab_size", target_V);
    rms_eps = static_cast<float>(JsonDouble(cfg, "rms_norm_eps", 1e-5));
    rope_theta = static_cast<float>(JsonDouble(cfg, "rope_theta", 500000.0));
    target_layer_ids = JsonIntArray(cfg, "target_layer_ids");
    if (target_layer_ids.empty()) target_layer_ids = {1, 13, 25, 37, 49};
    n_taps = static_cast<int>(target_layer_ids.size());
    q_dim = n_heads * head_dim;
    kv_dim = n_kv_heads * head_dim;
    num_groups = hidden / conv_group_size;
    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (hidden != target_H || head_dim != 128 || conv_kernel_size != 2 || sel_top_k != 16 ||
        (hidden % 128) != 0 || (inter % 128) != 0 || (q_dim % 128) != 0 || block_size < 2 || block_size > 16) {
      std::fprintf(stderr,
                   "Unsupported DFlash2 dense geometry (H=%d target_H=%d I=%d Q=%d head_dim=%d blk=%d conv_k=%d top_k=%d)\n",
                   hidden, target_H, inter, q_dim, head_dim, block_size, conv_kernel_size, sel_top_k);
      std::exit(1);
    }

    // Read safetensors header
    std::string st_path = df_dir + "/model.safetensors";
    std::ifstream sf(st_path, std::ios::binary);
    if (!sf.good()) {
      std::fprintf(stderr, "Missing %s\n", st_path.c_str());
      std::exit(1);
    }
    uint64_t hdr_len = 0;
    sf.read(reinterpret_cast<char*>(&hdr_len), 8);
    std::string hdr(hdr_len, '\0');
    sf.read(&hdr[0], static_cast<std::streamsize>(hdr_len));
    const uint64_t data_base = 8ULL + hdr_len;

    // Reusable 4 MB streaming buffers (keeps Host Peak RSS completely flat!)
    constexpr size_t kChunkElems = 2ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> raw_chunk(kChunkElems * 4);
    std::vector<uint16_t> f16_chunk(kChunkElems);
    std::vector<float> f32_chunk(kChunkElems);

    auto find_tensor = [&](const std::string& name, std::string& dtype_out, uint64_t& off0, uint64_t& off1) {
      size_t p = FindJsonKey(hdr, name);
      if (p == std::string::npos) {
        std::fprintf(stderr, "Missing DFlash2 tensor '%s' in %s\n", name.c_str(), st_path.c_str());
        std::exit(1);
      }
      size_t b0 = hdr.find('{', p);
      size_t b1 = hdr.find('}', b0);
      if (b0 == std::string::npos || b1 == std::string::npos) {
        std::fprintf(stderr, "Malformed safetensors entry for '%s'\n", name.c_str());
        std::exit(1);
      }
      std::string obj = hdr.substr(b0, b1 - b0 + 1);
      size_t dp = FindJsonKey(obj, "dtype");
      size_t dq1 = obj.find('"', dp);
      size_t dq2 = obj.find('"', dq1 + 1);
      dtype_out = obj.substr(dq1 + 1, dq2 - dq1 - 1);
      size_t op = FindJsonKey(obj, "data_offsets");
      size_t lb = obj.find('[', op);
      size_t cm = obj.find(',', lb);
      size_t rb = obj.find(']', cm);
      off0 = std::strtoull(obj.c_str() + lb + 1, nullptr, 10);
      off1 = std::strtoull(obj.c_str() + cm + 1, nullptr, 10);
    };

    auto load_f16 = [&](const std::string& name, size_t expect_elems) -> __half* {
      std::string dt;
      uint64_t o0 = 0, o1 = 0;
      find_tensor(name, dt, o0, o1);
      size_t esz = (dt == "F32") ? 4 : 2;
      size_t n_el = static_cast<size_t>((o1 - o0) / esz);
      if (n_el != expect_elems) {
        std::fprintf(stderr, "DFlash2 tensor '%s' elem mismatch: got %zu expect %zu\n", name.c_str(), n_el, expect_elems);
        std::exit(1);
      }
      __half* dp = nullptr;
      HARPQ_DF_CUDA_CHECK(cudaMalloc(&dp, n_el * sizeof(__half)));
      vram_bytes += n_el * sizeof(__half);
      sf.seekg(static_cast<std::streamoff>(data_base + o0));
      for (size_t done = 0; done < n_el; done += kChunkElems) {
        size_t cnt = std::min(kChunkElems, n_el - done);
        sf.read(reinterpret_cast<char*>(raw_chunk.data()), static_cast<std::streamsize>(cnt * esz));
        if (dt == "BF16") {
          const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f16_chunk[i] = F32ToFp16Bits(Bf16BitsToF32(src[i]));
        } else if (dt == "F16") {
          std::memcpy(f16_chunk.data(), raw_chunk.data(), cnt * 2);
        } else if (dt == "F32") {
          const float* src = reinterpret_cast<const float*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f16_chunk[i] = F32ToFp16Bits(src[i]);
        } else {
          std::fprintf(stderr, "Unsupported DFlash2 dtype '%s' on '%s'\n", dt.c_str(), name.c_str());
          std::exit(1);
        }
        HARPQ_DF_CUDA_CHECK(cudaMemcpy(dp + done, f16_chunk.data(), cnt * sizeof(__half), cudaMemcpyHostToDevice));
      }
      return dp;
    };

    auto load_f32 = [&](const std::string& name, size_t expect_elems) -> float* {
      std::string dt;
      uint64_t o0 = 0, o1 = 0;
      find_tensor(name, dt, o0, o1);
      size_t esz = (dt == "F32") ? 4 : 2;
      size_t n_el = static_cast<size_t>((o1 - o0) / esz);
      if (n_el != expect_elems) {
        std::fprintf(stderr, "DFlash2 tensor '%s' elem mismatch: got %zu expect %zu\n", name.c_str(), n_el, expect_elems);
        std::exit(1);
      }
      float* dp = nullptr;
      HARPQ_DF_CUDA_CHECK(cudaMalloc(&dp, n_el * sizeof(float)));
      vram_bytes += n_el * sizeof(float);
      sf.seekg(static_cast<std::streamoff>(data_base + o0));
      for (size_t done = 0; done < n_el; done += kChunkElems) {
        size_t cnt = std::min(kChunkElems, n_el - done);
        sf.read(reinterpret_cast<char*>(raw_chunk.data()), static_cast<std::streamsize>(cnt * esz));
        if (dt == "BF16") {
          const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f32_chunk[i] = Bf16BitsToF32(src[i]);
        } else if (dt == "F16") {
          const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f32_chunk[i] = Fp16BitsToF32(src[i]);
        } else if (dt == "F32") {
          std::memcpy(f32_chunk.data(), raw_chunk.data(), cnt * 4);
        } else {
          std::fprintf(stderr, "Unsupported DFlash2 dtype '%s' on '%s'\n", dt.c_str(), name.c_str());
          std::exit(1);
        }
        HARPQ_DF_CUDA_CHECK(cudaMemcpy(dp + done, f32_chunk.data(), cnt * sizeof(float), cudaMemcpyHostToDevice));
      }
      return dp;
    };

    auto load_q8 = [&](const std::string& name, size_t R, size_t C, int8_t** d_q8_out, uint16_t** d_sc_out) {
      std::string dt;
      uint64_t o0 = 0, o1 = 0;
      find_tensor(name, dt, o0, o1);
      size_t esz = (dt == "F32") ? 4 : 2;
      size_t n_el = static_cast<size_t>((o1 - o0) / esz);
      if (n_el != R * C || (C % 128) != 0) {
        std::fprintf(stderr, "DFlash2 Q8 tensor '%s' mismatch: got %zu expect %zu x %zu\n", name.c_str(), n_el, R, C);
        std::exit(1);
      }
      size_t nb = C / 128;
      int8_t* dp_q8 = nullptr;
      uint16_t* dp_sc = nullptr;
      HARPQ_DF_CUDA_CHECK(cudaMalloc(&dp_q8, R * C * sizeof(int8_t)));
      HARPQ_DF_CUDA_CHECK(cudaMalloc(&dp_sc, R * nb * sizeof(uint16_t)));
      vram_bytes += R * C * sizeof(int8_t) + R * nb * sizeof(uint16_t);
      size_t chunk_rows = std::max<size_t>(1, kChunkElems / C);
      std::vector<int8_t> q8_buf(chunk_rows * C);
      std::vector<uint16_t> sc_buf(chunk_rows * nb);
      sf.seekg(static_cast<std::streamoff>(data_base + o0));
      for (size_t r0 = 0; r0 < R; r0 += chunk_rows) {
        size_t nr = std::min(chunk_rows, R - r0);
        size_t cnt = nr * C;
        sf.read(reinterpret_cast<char*>(raw_chunk.data()), static_cast<std::streamsize>(cnt * esz));
        if (dt == "BF16") {
          const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f32_chunk[i] = Bf16BitsToF32(src[i]);
        } else if (dt == "F16") {
          const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_chunk.data());
          for (size_t i = 0; i < cnt; ++i) f32_chunk[i] = Fp16BitsToF32(src[i]);
        } else if (dt == "F32") {
          std::memcpy(f32_chunk.data(), raw_chunk.data(), cnt * 4);
        } else {
          std::fprintf(stderr, "Unsupported DFlash2 dtype '%s' on '%s'\n", dt.c_str(), name.c_str());
          std::exit(1);
        }
        for (size_t r = 0; r < nr; ++r) {
          const float* row = f32_chunk.data() + r * C;
          int8_t* qdst = q8_buf.data() + r * C;
          uint16_t* sdst = sc_buf.data() + r * nb;
          for (size_t g = 0; g < nb; ++g) {
            const float* grp = row + g * 128;
            float mx = 0.0f;
            for (int j = 0; j < 128; ++j) {
              float a = std::fabs(grp[j]);
              if (a > mx) mx = a;
            }
            float sc = mx * (1.0f / 127.0f);
            float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            sdst[g] = F32ToFp16Bits(sc);
            int8_t* qg = qdst + g * 128;
            for (int j = 0; j < 128; ++j) {
              int qv = static_cast<int>(std::lrintf(grp[j] * inv));
              qg[j] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
            }
          }
        }
        HARPQ_DF_CUDA_CHECK(cudaMemcpy(dp_q8 + r0 * C, q8_buf.data(), cnt * sizeof(int8_t), cudaMemcpyHostToDevice));
        HARPQ_DF_CUDA_CHECK(cudaMemcpy(dp_sc + r0 * nb, sc_buf.data(), nr * nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
      }
      *d_q8_out = dp_q8;
      *d_sc_out = dp_sc;
    };

    load_q8("fc.weight", static_cast<size_t>(hidden), static_cast<size_t>(n_taps) * hidden, &fc_q8, &fc_sc);
    hidden_norm_w = load_f32("hidden_norm.weight", static_cast<size_t>(hidden));
    final_norm_w = load_f32("norm.weight", static_cast<size_t>(hidden));

    layers.resize(n_layers);
    for (int dl = 0; dl < n_layers; ++dl) {
      std::string p = "layers." + std::to_string(dl) + ".";
      auto& lw = layers[dl];
      lw.input_ln = load_f32(p + "input_layernorm.weight", static_cast<size_t>(hidden));
      lw.post_ln = load_f32(p + "post_attention_layernorm.weight", static_cast<size_t>(hidden));
      lw.attn_conv_base = load_f32(p + "attention_conv.base_kernel", static_cast<size_t>(4) * hidden);
      load_q8(p + "attention_conv.kernel_projection.weight", static_cast<size_t>(4) * num_groups,
              static_cast<size_t>(hidden), &lw.attn_conv_q8, &lw.attn_conv_sc);
      load_q8(p + "self_attn.q_proj.weight", static_cast<size_t>(q_dim), static_cast<size_t>(hidden),
              &lw.q_q8, &lw.q_sc);
      load_q8(p + "self_attn.k_proj.weight", static_cast<size_t>(kv_dim), static_cast<size_t>(hidden),
              &lw.k_q8, &lw.k_sc);
      load_q8(p + "self_attn.v_proj.weight", static_cast<size_t>(kv_dim), static_cast<size_t>(hidden),
              &lw.v_q8, &lw.v_sc);
      load_q8(p + "self_attn.o_proj.weight", static_cast<size_t>(hidden), static_cast<size_t>(q_dim),
              &lw.o_q8, &lw.o_sc);
      lw.q_norm = load_f32(p + "self_attn.q_norm.weight", static_cast<size_t>(head_dim));
      lw.k_norm = load_f32(p + "self_attn.k_norm.weight", static_cast<size_t>(head_dim));
      lw.mlp_conv_base = load_f32(p + "mlp_conv.base_kernel", static_cast<size_t>(4) * hidden);
      load_q8(p + "mlp_conv.kernel_projection.weight", static_cast<size_t>(4) * num_groups,
              static_cast<size_t>(hidden), &lw.mlp_conv_q8, &lw.mlp_conv_sc);
      load_q8(p + "mlp.gate_proj.weight", static_cast<size_t>(inter), static_cast<size_t>(hidden),
              &lw.gate_q8, &lw.gate_sc);
      load_q8(p + "mlp.up_proj.weight", static_cast<size_t>(inter), static_cast<size_t>(hidden),
              &lw.up_q8, &lw.up_sc);
      load_q8(p + "mlp.down_proj.weight", static_cast<size_t>(hidden), static_cast<size_t>(inter),
              &lw.down_q8, &lw.down_sc);
    }

    sel_hidden_proj = load_f16("candidate_selector.hidden_projection.weight", static_cast<size_t>(sel_rank) * hidden);
    sel_pred_cb = load_f16("candidate_selector.predecessor_codebook", static_cast<size_t>(vocab) * sel_rank);
    sel_succ_cb = load_f16("candidate_selector.successor_codebook", static_cast<size_t>(vocab) * sel_rank);

    // Circular KV ring (fixed 41.9 MB VRAM for 5L x 2048 x 8 x 128 FP16!)
    ring_layer_elems = static_cast<size_t>(sliding_window) * n_kv_heads * head_dim;
    size_t ring_bytes = static_cast<size_t>(n_layers) * ring_layer_elems * sizeof(__half);
    HARPQ_DF_CUDA_CHECK(cudaMalloc(&d_k_ring, ring_bytes));
    HARPQ_DF_CUDA_CHECK(cudaMalloc(&d_v_ring, ring_bytes));
    HARPQ_DF_CUDA_CHECK(cudaMemset(d_k_ring, 0, ring_bytes));
    HARPQ_DF_CUDA_CHECK(cudaMemset(d_v_ring, 0, ring_bytes));
    vram_bytes += 2 * ring_bytes;

    // Cache <|MASK|> embedding ONCE in VRAM (normalized to match Muse-Glimmer input distribution if enabled)
    HARPQ_DF_CUDA_CHECK(cudaMalloc(&d_mask_emb, emb_row_bytes));
    HARPQ_DF_CUDA_CHECK(cudaMalloc(&d_anchor_emb, emb_row_bytes));
    harpq::platform::PreadExactOrExit(fd_emb, h_emb_io, emb_row_stride,
                                      static_cast<uint64_t>(mask_token_id) * static_cast<uint64_t>(emb_row_stride));
    HARPQ_DF_CUDA_CHECK(cudaMemcpy(d_mask_emb, h_emb_io, emb_row_bytes, cudaMemcpyHostToDevice));
    if (norm_mask_emb) {
      DfWeightlessRmsNorm1Kernel<<<1, 256, 0, stream>>>(d_mask_emb, hidden, target_rms_eps);
      HARPQ_DF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Workspaces
    const int max_B = std::max(max_B_in, block_size);
    const int n_slots = block_size - 1;
    const size_t df_q8_cols = static_cast<size_t>(std::max(n_taps * hidden, inter));
    auto alloc_ws = [&](auto** ptr, size_t bytes) {
      HARPQ_DF_CUDA_CHECK(cudaMalloc(ptr, bytes));
      vram_bytes += bytes;
    };
    alloc_ws(&d_aux, static_cast<size_t>(max_B) * n_taps * hidden * sizeof(__half));
    alloc_ws(&d_df_q8, static_cast<size_t>(max_B) * df_q8_cols * sizeof(int8_t));
    alloc_ws(&d_df_xsc, static_cast<size_t>(max_B) * (df_q8_cols / 128) * sizeof(float));
    alloc_ws(&d_ctx_fc, static_cast<size_t>(max_B) * hidden * sizeof(__half));
    alloc_ws(&d_ctx_h, static_cast<size_t>(max_B) * hidden * sizeof(__half));
    alloc_ws(&d_ctx_k, static_cast<size_t>(max_B) * kv_dim * sizeof(__half));
    alloc_ws(&d_ctx_v, static_cast<size_t>(max_B) * kv_dim * sizeof(__half));
    alloc_ws(&d_blk_res, static_cast<size_t>(block_size) * hidden * sizeof(float));
    alloc_ws(&d_blk_hnorm, static_cast<size_t>(block_size) * hidden * sizeof(__half));
    alloc_ws(&d_blk_hin, static_cast<size_t>(block_size) * hidden * sizeof(__half));
    alloc_ws(&d_blk_coeff, static_cast<size_t>(block_size) * 4 * num_groups * sizeof(float));
    alloc_ws(&d_blk_q, static_cast<size_t>(block_size) * q_dim * sizeof(__half));
    alloc_ws(&d_blk_k, static_cast<size_t>(block_size) * kv_dim * sizeof(__half));
    alloc_ws(&d_blk_v, static_cast<size_t>(block_size) * kv_dim * sizeof(__half));
    alloc_ws(&d_blk_aout, static_cast<size_t>(block_size) * q_dim * sizeof(__half));
    alloc_ws(&d_blk_sub, static_cast<size_t>(block_size) * hidden * sizeof(__half));
    alloc_ws(&d_blk_mlp_mid, static_cast<size_t>(block_size) * inter * sizeof(__half));
    alloc_ws(&d_sel_hp, static_cast<size_t>(n_slots) * sel_rank * sizeof(float));
    alloc_ws(&d_sel_cids, static_cast<size_t>(n_slots) * sel_top_k * sizeof(int));
    alloc_ws(&d_sel_ulogs, static_cast<size_t>(n_slots) * sel_top_k * sizeof(float));
    alloc_ws(&d_pos0, sizeof(int));
    alloc_ws(&d_anchor_tok, sizeof(int));
    alloc_ws(&d_drafts, static_cast<size_t>(n_slots) * sizeof(int));
    HARPQ_DF_CUDA_CHECK(cudaMallocHost(&h_pos0, sizeof(int)));
    HARPQ_DF_CUDA_CHECK(cudaMallocHost(&h_anchor_tok, sizeof(int)));
    HARPQ_DF_CUDA_CHECK(cudaMallocHost(&h_drafts, static_cast<size_t>(n_slots) * sizeof(int)));
    loaded = true;
  }

  void Destroy() {
    if (!loaded) return;
    if (draft_graph) cudaGraphExecDestroy(draft_graph);
    cudaFree(fc_q8); cudaFree(fc_sc); cudaFree(hidden_norm_w); cudaFree(final_norm_w);
    for (auto& lw : layers) {
      cudaFree(lw.input_ln); cudaFree(lw.post_ln);
      cudaFree(lw.attn_conv_base); cudaFree(lw.attn_conv_q8); cudaFree(lw.attn_conv_sc);
      cudaFree(lw.q_q8); cudaFree(lw.q_sc); cudaFree(lw.k_q8); cudaFree(lw.k_sc);
      cudaFree(lw.v_q8); cudaFree(lw.v_sc); cudaFree(lw.o_q8); cudaFree(lw.o_sc);
      cudaFree(lw.q_norm); cudaFree(lw.k_norm);
      cudaFree(lw.mlp_conv_base); cudaFree(lw.mlp_conv_q8); cudaFree(lw.mlp_conv_sc);
      cudaFree(lw.gate_q8); cudaFree(lw.gate_sc); cudaFree(lw.up_q8); cudaFree(lw.up_sc);
      cudaFree(lw.down_q8); cudaFree(lw.down_sc);
    }
    cudaFree(sel_hidden_proj); cudaFree(sel_pred_cb); cudaFree(sel_succ_cb);
    cudaFree(d_k_ring); cudaFree(d_v_ring); cudaFree(d_mask_emb); cudaFree(d_anchor_emb);
    cudaFree(d_aux); cudaFree(d_df_q8); cudaFree(d_df_xsc); cudaFree(d_ctx_fc); cudaFree(d_ctx_h);
    cudaFree(d_ctx_k); cudaFree(d_ctx_v);
    cudaFree(d_blk_res); cudaFree(d_blk_hnorm); cudaFree(d_blk_hin); cudaFree(d_blk_coeff);
    cudaFree(d_blk_q); cudaFree(d_blk_k); cudaFree(d_blk_v); cudaFree(d_blk_aout);
    cudaFree(d_blk_sub); cudaFree(d_blk_mlp_mid);
    cudaFree(d_sel_hp); cudaFree(d_sel_cids); cudaFree(d_sel_ulogs);
    cudaFree(d_pos0); cudaFree(d_anchor_tok); cudaFree(d_drafts);
    cudaFreeHost(h_pos0); cudaFreeHost(h_anchor_tok); cudaFreeHost(h_drafts);
    loaded = false;
  }
};

}  // namespace harpq::dflash2_dense
