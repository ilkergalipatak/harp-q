#pragma once

// HARP-Q Qwen4-35B-A3B (qwen4exp / HQQW4001) CUDA Kernels
// Covers:
//   - Warp-vectorized Q8_128 and FP16 GEMV/GEMM (Hyper-Connections, Shared Experts, K/V/Indexer/PLE)
//   - Hyper-Connections (hc_count=4): grouped RMSNorm, low-rank mix, 2*sigmoid combine
//   - Per-Layer N-gram Embedding (PLE): grouped norm, signed-sqrt sigmoid gate, dilated causal conv1d
//   - Gated DeltaNet: causal depthwise conv1d + SiLU, fused L2-norm + FP32 recurrent state (with
//     speculative verify snapshots) + sigmoid-gated RMSNorm
//   - Qwen Sparse Attention (QSA): interleaved [Q|gate] split, QK-norm, NeoX partial IMRoPE (64 dims),
//     Q8_0 quantized KV cache (4.9 GB at 450K context), kpool=4 indexer + top-512 pool selector,
//     Split-K Sparse Q8_0 Flash-Attention, and sigmoid output gate
//   - Batched Top-8 MoE (256 experts, progressive p1/p2/p3) + Shared Expert fused SwiGLU

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace harpq::qwen4 {

constexpr int kTopK = 8;
constexpr int kQ8Block = 32;        // Q8_0 KV cache block size (34 bytes per 32 floats)
constexpr int kQ8KvBytes = 34;      // 2B fp16 scale + 32B int8
constexpr int kAttnSplits = 16;     // Split-K partitions for QSA decode attention
constexpr int kMaxTopPools = 512;   // indexer_top_k / kpool = 2048 / 4 = 512

struct DevExpertDesc {
  const uint8_t* s0_pay;
  const uint8_t* s1_pay;
  const uint8_t* s2_pay;
  int prefix;
  int pad;
};

__device__ __forceinline__ float WarpReduceSum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  return val;
}

__device__ __forceinline__ float WarpReduceMax(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
  }
  return val;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0f + expf(-x));
}

// ========================== 1. Q8_128 & FP16 GEMV/GEMM ==========================

// Row-major Q8_128 matrix [R, C] (C % 128 == 0) times FP16 input batch [B, C] -> out [B, R]
// Grid: ((R + WarpsPerCta - 1) / WarpsPerCta, B), Block: WarpsPerCta * 32
// Uses 16-byte vectorized int4/uint4 loads when (C/128) % 4 == 0 (C % 512 == 0).
template <typename OutT, int WarpsPerCta = 4>
__global__ void Q8_128GemmKernel(const int8_t* __restrict__ w_q8,
                                 const uint16_t* __restrict__ w_sc,
                                 const __half* __restrict__ x,
                                 OutT* __restrict__ y,
                                 int R, int C, float out_scale) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * WarpsPerCta + warp_id;
  int b = blockIdx.y;
  if (row >= R) return;

  int nb = C >> 7;
  const __half* xb = x + static_cast<size_t>(b) * C;
  const int8_t* wr = w_q8 + static_cast<size_t>(row) * C;
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;

  float acc = 0.0f;
  if ((nb & 3) == 0) {
    const int4* wr16 = reinterpret_cast<const int4*>(wr);
    const uint4* xb16 = reinterpret_cast<const uint4*>(xb);
    int sub_b = lane >> 3;
    for (int g0 = 0; g0 < nb; g0 += 4) {
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(sr[g0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int4 q16 = wr16[g0 * 8 + lane];
      uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
      uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
      const int8_t* qp = reinterpret_cast<const int8_t*>(&q16);
      const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
      const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp0[j]);
        dot += static_cast<float>(qp[j * 2 + 0]) * f.x + static_cast<float>(qp[j * 2 + 1]) * f.y;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp1[j]);
        dot += static_cast<float>(qp[8 + j * 2 + 0]) * f.x + static_cast<float>(qp[8 + j * 2 + 1]) * f.y;
      }
      acc += dot * sc;
    }
  } else {
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      __half2 x01 = *reinterpret_cast<const __half2*>(xb + col);
      __half2 x23 = *reinterpret_cast<const __half2*>(xb + col + 2);
      float2 f01 = __half22float2(x01);
      float2 f23 = __half22float2(x23);
      float dot = static_cast<float>(qv.x) * f01.x + static_cast<float>(qv.y) * f01.y +
                  static_cast<float>(qv.z) * f23.x + static_cast<float>(qv.w) * f23.y;
      acc += dot * sc;
    }
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    float v = acc * out_scale;
    if constexpr (sizeof(OutT) == 2) {
      y[static_cast<size_t>(b) * R + row] = __float2half(v);
    } else {
      y[static_cast<size_t>(b) * R + row] = v;
    }
  }
}

// Fused Q8_128 Gate + Up + SiLU(gate) * up for Shared Expert: [I, H] x [B, H] -> [B, I] FP16
// Grid: ((I + 3) / 4, B), Block: 128
__global__ void Q8_128FusedGateUpSiluKernel(const int8_t* __restrict__ wg_q8,
                                            const uint16_t* __restrict__ wg_sc,
                                            const int8_t* __restrict__ wu_q8,
                                            const uint16_t* __restrict__ wu_sc,
                                            const __half* __restrict__ x,
                                            __half* __restrict__ y,
                                            int I, int H) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b = blockIdx.y;
  if (row >= I) return;

  int nb = H >> 7;
  const __half* xb = x + static_cast<size_t>(b) * H;
  const int8_t* wgr = wg_q8 + static_cast<size_t>(row) * H;
  const int8_t* wur = wu_q8 + static_cast<size_t>(row) * H;
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if ((nb & 3) == 0) {
    const int4* wg16 = reinterpret_cast<const int4*>(wgr);
    const int4* wu16 = reinterpret_cast<const int4*>(wur);
    const uint4* xb16 = reinterpret_cast<const uint4*>(xb);
    int sub_b = lane >> 3;
    for (int g0 = 0; g0 < nb; g0 += 4) {
      float sg_lane = (lane < 4) ? __half2float(__ushort_as_half(sgr[g0 + lane])) : 0.0f;
      float su_lane = (lane < 4) ? __half2float(__ushort_as_half(sur[g0 + lane])) : 0.0f;
      float sg = __shfl_sync(0xffffffffu, sg_lane, sub_b);
      float su = __shfl_sync(0xffffffffu, su_lane, sub_b);
      int4 qg16 = wg16[g0 * 8 + lane];
      int4 qu16 = wu16[g0 * 8 + lane];
      uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
      uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
      const int8_t* qgp = reinterpret_cast<const int8_t*>(&qg16);
      const int8_t* qup = reinterpret_cast<const int8_t*>(&qu16);
      const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
      const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
      float dg = 0.0f, du = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp0[j]);
        dg += static_cast<float>(qgp[j * 2 + 0]) * f.x + static_cast<float>(qgp[j * 2 + 1]) * f.y;
        du += static_cast<float>(qup[j * 2 + 0]) * f.x + static_cast<float>(qup[j * 2 + 1]) * f.y;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp1[j]);
        dg += static_cast<float>(qgp[8 + j * 2 + 0]) * f.x + static_cast<float>(qgp[8 + j * 2 + 1]) * f.y;
        du += static_cast<float>(qup[8 + j * 2 + 0]) * f.x + static_cast<float>(qup[8 + j * 2 + 1]) * f.y;
      }
      acc_g += dg * sg;
      acc_u += du * su;
    }
  } else {
    for (int g = 0; g < nb; ++g) {
      float sg = __half2float(__ushort_as_half(sgr[g]));
      float su = __half2float(__ushort_as_half(sur[g]));
      int col = g * 128 + lane * 4;
      char4 qg = *reinterpret_cast<const char4*>(wgr + col);
      char4 qu = *reinterpret_cast<const char4*>(wur + col);
      float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
      float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
      acc_g += (static_cast<float>(qg.x) * f01.x + static_cast<float>(qg.y) * f01.y +
                static_cast<float>(qg.z) * f23.x + static_cast<float>(qg.w) * f23.y) * sg;
      acc_u += (static_cast<float>(qu.x) * f01.x + static_cast<float>(qu.y) * f01.y +
                static_cast<float>(qu.z) * f23.x + static_cast<float>(qu.w) * f23.y) * su;
    }
  }
  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    y[static_cast<size_t>(b) * I + row] = __float2half(Silu(acc_g) * acc_u);
  }
}

// Tiled-B (up to 8 tokens per warp) Q8_128 Fused Gate + Up + SiLU for Shared Expert prefill
// Grid: ((I + 3) / 4, (B + 7) / 8), Block: 128
__global__ void Q8_128FusedGateUpSiluTile8Kernel(const int8_t* __restrict__ wg_q8,
                                                 const uint16_t* __restrict__ wg_sc,
                                                 const int8_t* __restrict__ wu_q8,
                                                 const uint16_t* __restrict__ wu_sc,
                                                 const __half* __restrict__ x,
                                                 __half* __restrict__ y,
                                                 int B, int I, int H) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= I || b0 >= B) return;
  int bn = min(8, B - b0);

  int nb = H >> 7;
  const int8_t* wgr = wg_q8 + static_cast<size_t>(row) * H;
  const int8_t* wur = wu_q8 + static_cast<size_t>(row) * H;
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int g = 0; g < nb; ++g) {
    float sg = __half2float(__ushort_as_half(sgr[g]));
    float su = __half2float(__ushort_as_half(sur[g]));
    int col = g * 128 + lane * 4;
    char4 qg = *reinterpret_cast<const char4*>(wgr + col);
    char4 qu = *reinterpret_cast<const char4*>(wur + col);
    float wg0 = static_cast<float>(qg.x) * sg, wg1 = static_cast<float>(qg.y) * sg;
    float wg2 = static_cast<float>(qg.z) * sg, wg3 = static_cast<float>(qg.w) * sg;
    float wu0 = static_cast<float>(qu.x) * su, wu1 = static_cast<float>(qu.y) * su;
    float wu2 = static_cast<float>(qu.z) * su, wu3 = static_cast<float>(qu.w) * su;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const __half* xb = x + static_cast<size_t>(b0 + t) * H + col;
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
        acc_g[t] += wg0 * f01.x + wg1 * f01.y + wg2 * f23.x + wg3 * f23.y;
        acc_u[t] += wu0 * f01.x + wu1 * f01.y + wu2 * f23.x + wu3 * f23.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sg_sum = WarpReduceSum(acc_g[t]);
      float su_sum = WarpReduceSum(acc_u[t]);
      if (lane == 0) {
        y[static_cast<size_t>(b0 + t) * I + row] = __float2half(Silu(sg_sum) * su_sum);
      }
    }
  }
}

// Tiled-B (up to 8 tokens per warp) Q8_128 Shared Expert Down + scalar sigmoid gate accumulate
// Grid: ((H + 3) / 4, (B + 7) / 8), Block: 128
__global__ void Q8_128SharedDownGatedAccumTile8Kernel(const int8_t* __restrict__ wd_q8,
                                                      const uint16_t* __restrict__ wd_sc,
                                                      const __half* __restrict__ sh_mid,
                                                      const float* __restrict__ sh_gate_sig,
                                                      __half* __restrict__ ffn_out,
                                                      int B, int H, int I) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= H || b0 >= B) return;
  int bn = min(8, B - b0);

  int nb = I >> 7;
  const int8_t* wr = wd_q8 + static_cast<size_t>(row) * I;
  const uint16_t* sr = wd_sc + static_cast<size_t>(row) * nb;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int g = 0; g < nb; ++g) {
    float sc = __half2float(__ushort_as_half(sr[g]));
    int col = g * 128 + lane * 4;
    char4 qv = *reinterpret_cast<const char4*>(wr + col);
    float w0 = static_cast<float>(qv.x) * sc, w1 = static_cast<float>(qv.y) * sc;
    float w2 = static_cast<float>(qv.z) * sc, w3 = static_cast<float>(qv.w) * sc;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const __half* xb = sh_mid + static_cast<size_t>(b0 + t) * I + col;
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
        acc[t] += w0 * f01.x + w1 * f01.y + w2 * f23.x + w3 * f23.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        size_t idx = static_cast<size_t>(b0 + t) * H + row;
        ffn_out[idx] = __float2half(__half2float(ffn_out[idx]) + sh_gate_sig[b0 + t] * sum);
      }
    }
  }
}

// Q8_128 Shared Expert Down + scalar sigmoid gate accumulate into ffn_out [B, H] FP16
// Grid: ((H + 3) / 4, B), Block: 128
__global__ void Q8_128SharedDownGatedAccumKernel(const int8_t* __restrict__ wd_q8,
                                                 const uint16_t* __restrict__ wd_sc,
                                                 const __half* __restrict__ sh_mid,
                                                 const float* __restrict__ sh_gate_sig,
                                                 __half* __restrict__ ffn_out,
                                                 int H, int I) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b = blockIdx.y;
  if (row >= H) return;

  int nb = I >> 7;
  const __half* xb = sh_mid + static_cast<size_t>(b) * I;
  const int8_t* wr = wd_q8 + static_cast<size_t>(row) * I;
  const uint16_t* sr = wd_sc + static_cast<size_t>(row) * nb;

  float acc = 0.0f;
  if ((nb & 3) == 0) {
    const int4* wr16 = reinterpret_cast<const int4*>(wr);
    const uint4* xb16 = reinterpret_cast<const uint4*>(xb);
    int sub_b = lane >> 3;
    for (int g0 = 0; g0 < nb; g0 += 4) {
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(sr[g0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int4 q16 = wr16[g0 * 8 + lane];
      uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
      uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
      const int8_t* qp = reinterpret_cast<const int8_t*>(&q16);
      const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
      const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp0[j]);
        dot += static_cast<float>(qp[j * 2 + 0]) * f.x + static_cast<float>(qp[j * 2 + 1]) * f.y;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp1[j]);
        dot += static_cast<float>(qp[8 + j * 2 + 0]) * f.x + static_cast<float>(qp[8 + j * 2 + 1]) * f.y;
      }
      acc += dot * sc;
    }
  } else {
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
      float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
      acc += (static_cast<float>(qv.x) * f01.x + static_cast<float>(qv.y) * f01.y +
              static_cast<float>(qv.z) * f23.x + static_cast<float>(qv.w) * f23.y) * sc;
    }
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    float g = sh_gate_sig[b];
    size_t idx = static_cast<size_t>(b) * H + row;
    ffn_out[idx] = __float2half(__half2float(ffn_out[idx]) + g * acc);
  }
}

// Tiled-B (up to 8 tokens per warp) Q8_128 GEMM for fast prefill (8x HBM weight reuse!)
// Grid: ((R + 3) / 4, (B + 7) / 8), Block: 128
template <typename OutT>
__global__ void Q8_128GemmTile8Kernel(const int8_t* __restrict__ w_q8,
                                      const uint16_t* __restrict__ w_sc,
                                      const __half* __restrict__ x,
                                      OutT* __restrict__ y,
                                      int B, int R, int C, float out_scale) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);

  int nb = C >> 7;
  const int8_t* wr = w_q8 + static_cast<size_t>(row) * C;
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int g = 0; g < nb; ++g) {
    float sc = __half2float(__ushort_as_half(sr[g]));
    int col = g * 128 + lane * 4;
    char4 qv = *reinterpret_cast<const char4*>(wr + col);
    float w0 = static_cast<float>(qv.x) * sc;
    float w1 = static_cast<float>(qv.y) * sc;
    float w2 = static_cast<float>(qv.z) * sc;
    float w3 = static_cast<float>(qv.w) * sc;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const __half* xb = x + static_cast<size_t>(b0 + t) * C + col;
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
        acc[t] += w0 * f01.x + w1 * f01.y + w2 * f23.x + w3 * f23.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        float v = sum * out_scale;
        if constexpr (sizeof(OutT) == 2) {
          y[static_cast<size_t>(b0 + t) * R + row] = __float2half(v);
        } else {
          y[static_cast<size_t>(b0 + t) * R + row] = v;
        }
      }
    }
  }
}

// Tiled-B (up to 8 tokens per warp) FP16 GEMM for fast prefill (8x HBM weight reuse!)
// Grid: ((R + 3) / 4, (B + 7) / 8), Block: 128
template <typename OutT>
__global__ void Fp16GemmTile8Kernel(const __half* __restrict__ W,
                                    const __half* __restrict__ X,
                                    OutT* __restrict__ Y,
                                    int B, int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);

  const __half* wr = W + static_cast<size_t>(row) * C;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int col = lane * 4; col < C; col += 128) {
    float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(wr + col));
    float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(wr + col + 2));
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const __half* xb = X + static_cast<size_t>(b0 + t) * C + col;
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
        acc[t] += w01.x * x01.x + w01.y * x01.y + w23.x * x23.x + w23.y * x23.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) {
          Y[static_cast<size_t>(b0 + t) * R + row] = __float2half(sum);
        } else {
          Y[static_cast<size_t>(b0 + t) * R + row] = sum;
        }
      }
    }
  }
}

// High-occupancy 8-warp/row (256 threads/CTA) FP16 GEMM for small-R matrices (R <= 512: Router, K, V, ba, idx_q, idx_k)!
// For H=2048: 256 threads x 8 halfs (16B uint4) = ENTIRE ROW IN ONE SINGLE LDG.128! 16 warps/SM -> ~900 GB/s!
// Grid: (R, (B + 3) / 4), Block: 256
template <typename OutT>
__global__ void Fp16Gemv8WarpTile4Kernel(const __half* __restrict__ W,
                                         const __half* __restrict__ X,
                                         OutT* __restrict__ Y,
                                         int B, int R, int C) {
  __shared__ float s_warp[4][8];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 4;
  if (row >= R || b0 >= B) return;
  int bn = min(4, B - b0);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  const __half* wr = W + static_cast<size_t>(row) * C;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  if ((C & 255) == 0) {
    const uint4* wr16 = reinterpret_cast<const uint4*>(wr);
    int n_vec = C >> 3;  // 8 halfs per uint4 (256 vectors for C=2048 -> 1 iteration!)
    for (int v = tid; v < n_vec; v += 256) {
      uint4 wu = wr16[v];
      const __half2* wp = reinterpret_cast<const __half2*>(&wu);
      float2 wf0 = __half22float2(wp[0]);
      float2 wf1 = __half22float2(wp[1]);
      float2 wf2 = __half22float2(wp[2]);
      float2 wf3 = __half22float2(wp[3]);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const uint4* xb16 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(b0 + t) * C);
          uint4 xu = xb16[v];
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
  } else {
    for (int col = tid * 2; col < C; col += 512) {
      float2 wf = __half22float2(*reinterpret_cast<const __half2*>(wr + col));
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          float2 xf = __half22float2(*reinterpret_cast<const __half2*>(X + static_cast<size_t>(b0 + t) * C + col));
          acc[t] += wf.x * xf.x + wf.y * xf.y;
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t < bn) {
      float s = WarpReduceSum(acc[t]);
      if (lane == 0) s_warp[t][warp] = s;
    }
  }
  __syncthreads();
  if (tid < 32) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < bn) {
        float v = (tid < 8) ? s_warp[t][tid] : 0.0f;
        v = WarpReduceSum(v);
        if (tid == 0) {
          if constexpr (sizeof(OutT) == 2) {
            Y[static_cast<size_t>(b0 + t) * R + row] = __float2half(v);
          } else {
            Y[static_cast<size_t>(b0 + t) * R + row] = v;
          }
        }
      }
    }
  }
}

// High-occupancy 4-warp/row (128 threads/CTA) Q8_128 Fused Gate + Up + SiLU for Shared Expert (SI=512, H=2048)!
// 512 CTAs x 4 warps = 2048 warps = 16 warps/SM; each warp does ONE 16B int4 load of wg & wu!
// Grid: (I, (B + 3) / 4), Block: 128
__global__ void Q8_128FusedGateUpSilu4WarpTile4Kernel(const int8_t* __restrict__ wg_q8,
                                                      const uint16_t* __restrict__ wg_sc,
                                                      const int8_t* __restrict__ wu_q8,
                                                      const uint16_t* __restrict__ wu_sc,
                                                      const __half* __restrict__ x,
                                                      __half* __restrict__ y,
                                                      int B, int I, int H) {
  __shared__ float s_g[4][4];
  __shared__ float s_u[4][4];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 4;
  if (row >= I || b0 >= B) return;
  int bn = min(4, B - b0);
  int warp = threadIdx.x >> 5;  // 0..3
  int lane = threadIdx.x & 31;
  int nb = H >> 7;

  const int8_t* wgr = wg_q8 + static_cast<size_t>(row) * H;
  const int8_t* wur = wu_q8 + static_cast<size_t>(row) * H;
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;

  float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_u[4] = {0.f, 0.f, 0.f, 0.f};

  if ((nb & 3) == 0) {
    const int4* wg16 = reinterpret_cast<const int4*>(wgr);
    const int4* wu16 = reinterpret_cast<const int4*>(wur);
    int sub_b = lane >> 3;
    for (int g0 = warp * 4; g0 < nb; g0 += 16) {
      float sg_lane = (lane < 4) ? __half2float(__ushort_as_half(sgr[g0 + lane])) : 0.0f;
      float su_lane = (lane < 4) ? __half2float(__ushort_as_half(sur[g0 + lane])) : 0.0f;
      float sg = __shfl_sync(0xffffffffu, sg_lane, sub_b);
      float su = __shfl_sync(0xffffffffu, su_lane, sub_b);
      int4 qg16 = wg16[g0 * 8 + lane];
      int4 qu16 = wu16[g0 * 8 + lane];
      const int8_t* qgp = reinterpret_cast<const int8_t*>(&qg16);
      const int8_t* qup = reinterpret_cast<const int8_t*>(&qu16);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const uint4* xb16 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b0 + t) * H);
          uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
          uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
          const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
          const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
          float dg = 0.0f, du = 0.0f;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp0[j]);
            dg += static_cast<float>(qgp[j * 2 + 0]) * f.x + static_cast<float>(qgp[j * 2 + 1]) * f.y;
            du += static_cast<float>(qup[j * 2 + 0]) * f.x + static_cast<float>(qup[j * 2 + 1]) * f.y;
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp1[j]);
            dg += static_cast<float>(qgp[8 + j * 2 + 0]) * f.x + static_cast<float>(qgp[8 + j * 2 + 1]) * f.y;
            du += static_cast<float>(qup[8 + j * 2 + 0]) * f.x + static_cast<float>(qup[8 + j * 2 + 1]) * f.y;
          }
          acc_g[t] += dg * sg;
          acc_u[t] += du * su;
        }
      }
    }
  } else {
    for (int g = warp; g < nb; g += 4) {
      float sg = __half2float(__ushort_as_half(sgr[g]));
      float su = __half2float(__ushort_as_half(sur[g]));
      int col = g * 128 + lane * 4;
      char4 qg = *reinterpret_cast<const char4*>(wgr + col);
      char4 qu = *reinterpret_cast<const char4*>(wur + col);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const __half* xb = x + static_cast<size_t>(b0 + t) * H + col;
          float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
          float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
          acc_g[t] += (static_cast<float>(qg.x) * f01.x + static_cast<float>(qg.y) * f01.y +
                       static_cast<float>(qg.z) * f23.x + static_cast<float>(qg.w) * f23.y) * sg;
          acc_u[t] += (static_cast<float>(qu.x) * f01.x + static_cast<float>(qu.y) * f01.y +
                       static_cast<float>(qu.z) * f23.x + static_cast<float>(qu.w) * f23.y) * su;
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t < bn) {
      float sg = WarpReduceSum(acc_g[t]);
      float su = WarpReduceSum(acc_u[t]);
      if (lane == 0) {
        s_g[t][warp] = sg;
        s_u[t][warp] = su;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < bn) {
        float vg = (lane < 4) ? s_g[t][lane] : 0.0f;
        float vu = (lane < 4) ? s_u[t][lane] : 0.0f;
        vg = WarpReduceSum(vg);
        vu = WarpReduceSum(vu);
        if (lane == 0) {
          y[static_cast<size_t>(b0 + t) * I + row] = __float2half(Silu(vg) * vu);
        }
      }
    }
  }
}

// Vectorized 16B int4 Tile-4 Shared Expert Down + sigmoid gate accumulate (H=2048, SI=512 -> 1 int4 load!)
// Grid: ((H + 3) / 4, (B + 3) / 4), Block: 128
__global__ void Q8_128SharedDownGatedAccumTile4I4Kernel(const int8_t* __restrict__ wd_q8,
                                                        const uint16_t* __restrict__ wd_sc,
                                                        const __half* __restrict__ sh_mid,
                                                        const float* __restrict__ sh_gate_sig,
                                                        __half* __restrict__ ffn_out,
                                                        int B, int H, int I) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 4;
  if (row >= H || b0 >= B) return;
  int bn = min(4, B - b0);
  int nb = I >> 7;
  const int8_t* wr = wd_q8 + static_cast<size_t>(row) * I;
  const uint16_t* sr = wd_sc + static_cast<size_t>(row) * nb;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if ((nb & 3) == 0) {
    const int4* wr16 = reinterpret_cast<const int4*>(wr);
    int sub_b = lane >> 3;
    for (int g0 = 0; g0 < nb; g0 += 4) {
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(sr[g0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int4 q16 = wr16[g0 * 8 + lane];
      const int8_t* qp = reinterpret_cast<const int8_t*>(&q16);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const uint4* xb16 = reinterpret_cast<const uint4*>(sh_mid + static_cast<size_t>(b0 + t) * I);
          uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
          uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
          const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
          const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
          float dot = 0.0f;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp0[j]);
            dot += static_cast<float>(qp[j * 2 + 0]) * f.x + static_cast<float>(qp[j * 2 + 1]) * f.y;
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp1[j]);
            dot += static_cast<float>(qp[8 + j * 2 + 0]) * f.x + static_cast<float>(qp[8 + j * 2 + 1]) * f.y;
          }
          acc[t] += dot * sc;
        }
      }
    }
  } else {
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const __half* xb = sh_mid + static_cast<size_t>(b0 + t) * I + col;
          float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
          float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
          acc[t] += (static_cast<float>(qv.x) * f01.x + static_cast<float>(qv.y) * f01.y +
                     static_cast<float>(qv.z) * f23.x + static_cast<float>(qv.w) * f23.y) * sc;
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        size_t idx = static_cast<size_t>(b0 + t) * H + row;
        ffn_out[idx] = __float2half(__half2float(ffn_out[idx]) + sh_gate_sig[b0 + t] * sum);
      }
    }
  }
}

// Generic FP16 GEMV/GEMM: W [R, C] (C % 4 == 0) times X [B, C] -> Y [B, R]
// Grid: ((R + WarpsPerCta - 1) / WarpsPerCta, B), Block: WarpsPerCta * 32
template <typename OutT, int WarpsPerCta = 4>
__global__ void Fp16GemmKernel(const __half* __restrict__ W,
                               const __half* __restrict__ X,
                               OutT* __restrict__ Y,
                               int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * WarpsPerCta + warp_id;
  int b = blockIdx.y;
  if (row >= R) return;

  const __half* wr = W + static_cast<size_t>(row) * C;
  const __half* xb = X + static_cast<size_t>(b) * C;
  float acc = 0.0f;
  if ((C & 255) == 0) {
    const uint4* wr16 = reinterpret_cast<const uint4*>(wr);
    const uint4* xb16 = reinterpret_cast<const uint4*>(xb);
    int n_vec = C >> 3;  // 8 halfs per uint4
    for (int v = lane; v < n_vec; v += 32) {
      uint4 wu = wr16[v];
      uint4 xu = xb16[v];
      const __half2* wp = reinterpret_cast<const __half2*>(&wu);
      const __half2* xp = reinterpret_cast<const __half2*>(&xu);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(wp[j]);
        float2 xf = __half22float2(xp[j]);
        acc += wf.x * xf.x + wf.y * xf.y;
      }
    }
  } else {
    for (int col = lane * 4; col < C; col += 128) {
      float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(wr + col));
      float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(wr + col + 2));
      float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
      float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
      acc += w01.x * x01.x + w01.y * x01.y + w23.x * x23.x + w23.y * x23.y;
    }
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    if constexpr (sizeof(OutT) == 2) {
      Y[static_cast<size_t>(b) * R + row] = __float2half(acc);
    } else {
      Y[static_cast<size_t>(b) * R + row] = acc;
    }
  }
}

// ========================== 2. HYPER-CONNECTIONS ==========================

// Initialize res_hc [B, hc, H] FP32 by repeating tok_embd [B, H] FP16 across hc streams
// Grid: (B, hc), Block: 256
__global__ void HcInitFromEmbdKernel(const __half* __restrict__ embd,
                                     float* __restrict__ res_hc,
                                     int hc, int H) {
  int b = blockIdx.x;
  int s = blockIdx.y;
  const __half* src = embd + static_cast<size_t>(b) * H;
  float* dst = res_hc + (static_cast<size_t>(b) * hc + s) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    dst[d] = __half2float(src[d]);
  }
}

// Grouped RMSNorm over each stream [B, hc, H] FP32 -> xn [B, hc, H] FP16
// Grid: (B, hc), Block: 256
__global__ void HcGroupedRmsNormF32ToF16Kernel(const float* __restrict__ res_hc,
                                               const float* __restrict__ gamma,
                                               __half* __restrict__ xn_out,
                                               int hc, int H, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int b = blockIdx.x;
  int s = blockIdx.y;
  int tid = threadIdx.x;
  const float* src = res_hc + (static_cast<size_t>(b) * hc + s) * H;
  const float* gw = gamma + static_cast<size_t>(s) * H;
  __half* dst = xn_out + (static_cast<size_t>(b) * hc + s) * H;

  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = src[d];
    sq += v * v;
  }
  sq = WarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    dst[d] = __float2half(src[d] * inv * gw[d]);
  }
}

// Split lo_inject [B, lr + hc] FP32 -> lo_silu [B, lr] FP16 and inject [B, hc] FP32
// Grid: B, Block: 256 (or 512 if lr > 256)
__global__ void HcSplitSiluInjectKernel(const float* __restrict__ lo_inject,
                                        __half* __restrict__ lo_silu,
                                        float* __restrict__ inject_out,
                                        int lr, int hc) {
  int b = blockIdx.x;
  int tot = lr + (inject_out ? hc : 0);
  const float* src = lo_inject + static_cast<size_t>(b) * tot;
  __half* dst_lo = lo_silu + static_cast<size_t>(b) * lr;
  for (int i = threadIdx.x; i < lr; i += blockDim.x) {
    dst_lo[i] = __float2half(Silu(src[i]));
  }
  if (inject_out && threadIdx.x < hc) {
    inject_out[static_cast<size_t>(b) * hc + threadIdx.x] = src[lr + threadIdx.x];
  }
}

// Fused Hyper-Connection Up (Q8_128 [hc*H, lr]) + Sigmoid Gate + Mean over hc streams!
// Eliminates global d_hc_gate buffer writes/reads + 80 kernel launches/token + reuses lo_silu across all hc streams!
// Grid: ((H + 3) / 4, B), Block: 128
__global__ void HcUpGateMeanKernel(const int8_t* __restrict__ up_q8,
                                   const uint16_t* __restrict__ up_sc,
                                   const __half* __restrict__ lo_silu,  // [B, lr]
                                   const __half* __restrict__ xn,       // [B, hc, H]
                                   __half* __restrict__ mixed,          // [B, H]
                                   int hc, int H, int lr) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int d = blockIdx.x * 4 + warp_id;
  int b = blockIdx.y;
  if (d >= H) return;

  int nb = lr >> 7;  // typically 2 (lr=256) or 1 (lr=128)
  const __half* lb = lo_silu + static_cast<size_t>(b) * lr;
  // Cache lo_silu in registers (up to nb <= 4 -> lr <= 512) so it is read ONCE across all hc streams!
  float lx0[4], lx1[4], lx2[4], lx3[4];
  int max_c = min(nb, 4);
  for (int g = 0; g < max_c; ++g) {
    int col = g * 128 + lane * 4;
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(lb + col));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(lb + col + 2));
    lx0[g] = f01.x; lx1[g] = f01.y; lx2[g] = f23.x; lx3[g] = f23.y;
  }

  float sum = 0.0f;
  size_t xn_base = static_cast<size_t>(b) * hc * H + d;
  for (int s = 0; s < hc; ++s) {
    int row = s * H + d;
    const int8_t* wr = up_q8 + static_cast<size_t>(row) * lr;
    const uint16_t* sr = up_sc + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      float x0, x1, x2, x3;
      if (g < 4) {
        x0 = lx0[g]; x1 = lx1[g]; x2 = lx2[g]; x3 = lx3[g];
      } else {
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(lb + col));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(lb + col + 2));
        x0 = f01.x; x1 = f01.y; x2 = f23.x; x3 = f23.y;
      }
      acc += (static_cast<float>(qv.x) * x0 + static_cast<float>(qv.y) * x1 +
              static_cast<float>(qv.z) * x2 + static_cast<float>(qv.w) * x3) * sc;
    }
    acc = WarpReduceSum(acc);
    if (lane == 0) {
      sum += __half2float(xn[xn_base + static_cast<size_t>(s) * H]) * Sigmoid(acc);
    }
  }
  if (lane == 0) {
    mixed[static_cast<size_t>(b) * H + d] = __float2half(sum / static_cast<float>(hc));
  }
}

// Tiled-B (up to 8 tokens) Fused Hyper-Connection Up + Sigmoid Gate + Mean (8x up_q8 weight reuse!)
// Grid: ((H + 3) / 4, (B + 7) / 8), Block: 128
__global__ void HcUpGateMeanTile8Kernel(const int8_t* __restrict__ up_q8,
                                        const uint16_t* __restrict__ up_sc,
                                        const __half* __restrict__ lo_silu,  // [B, lr]
                                        const __half* __restrict__ xn,       // [B, hc, H]
                                        __half* __restrict__ mixed,          // [B, H]
                                        int B, int hc, int H, int lr) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int d = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (d >= H || b0 >= B) return;
  int bn = min(8, B - b0);
  int nb = lr >> 7;

  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < hc; ++s) {
    int row = s * H + d;
    const int8_t* wr = up_q8 + static_cast<size_t>(row) * lr;
    const uint16_t* sr = up_sc + static_cast<size_t>(row) * nb;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      float w0 = static_cast<float>(qv.x) * sc;
      float w1 = static_cast<float>(qv.y) * sc;
      float w2 = static_cast<float>(qv.z) * sc;
      float w3 = static_cast<float>(qv.w) * sc;
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < bn) {
          const __half* lb = lo_silu + static_cast<size_t>(b0 + t) * lr + col;
          float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(lb));
          float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(lb + 2));
          acc[t] += w0 * f01.x + w1 * f01.y + w2 * f23.x + w3 * f23.y;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        float g_sum = WarpReduceSum(acc[t]);
        if (lane == 0) {
          size_t xn_idx = (static_cast<size_t>(b0 + t) * hc + s) * H + d;
          sum[t] += __half2float(xn[xn_idx]) * Sigmoid(g_sum);
        }
      }
    }
  }
  if (lane == 0) {
    float inv_hc = 1.0f / static_cast<float>(hc);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        mixed[static_cast<size_t>(b0 + t) * H + d] = __float2half(sum[t] * inv_hc);
      }
    }
  }
}

// Collapse gated streams: mixed[b, d] = (1/hc) * sum_{s=0..hc-1} xn[b, s, d] * sigmoid(gate[b, s, d])
// Grid: (B, (H + 255) / 256), Block: 256
__global__ void HcGateMeanKernel(const __half* __restrict__ xn,
                                 const float* __restrict__ gate,
                                 __half* __restrict__ mixed,
                                 int hc, int H) {
  int b = blockIdx.x;
  int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (d >= H) return;
  float sum = 0.0f;
  size_t base = static_cast<size_t>(b) * hc * H + d;
  for (int s = 0; s < hc; ++s) {
    float x = __half2float(xn[base + static_cast<size_t>(s) * H]);
    float g = Sigmoid(gate[base + static_cast<size_t>(s) * H]);
    sum += x * g;
  }
  mixed[static_cast<size_t>(b) * H + d] = __float2half(sum / static_cast<float>(hc));
}

// High-occupancy 8-warp/row (256 threads/CTA) Fused Q8_128 HC Down+Inject + SiLU split!
// For hc_down_inject [260, 8192]: 260 CTAs x 8 warps = 2080 warps = 16 warps/SM (8x higher occupancy!)
// + 16-byte vectorized int4/uint4 loads across BOTH B=1 decode and B=4 MTP3 verify!
// Grid: (R, (B + 3) / 4), Block: 256
__global__ void HcDownInjectSilu8WarpTile4Kernel(const int8_t* __restrict__ w_q8,
                                                 const uint16_t* __restrict__ w_sc,
                                                 const __half* __restrict__ x,
                                                 __half* __restrict__ lo_silu,
                                                 float* __restrict__ inject_out,
                                                 int B, int R, int C, int lr, float out_scale) {
  __shared__ float s_warp[4][8];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 4;
  if (row >= R || b0 >= B) return;
  int bn = min(4, B - b0);
  int tid = threadIdx.x;
  int warp = tid >> 5;  // 0..7
  int lane = tid & 31;
  int nb = C >> 7;

  const int8_t* wr = w_q8 + static_cast<size_t>(row) * C;
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  if ((nb & 3) == 0) {
    const int4* wr16 = reinterpret_cast<const int4*>(wr);
    int sub_b = lane >> 3;
    for (int g0 = warp * 4; g0 < nb; g0 += 32) {
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(sr[g0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int4 q16 = wr16[g0 * 8 + lane];
      const int8_t* qp = reinterpret_cast<const int8_t*>(&q16);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const uint4* xb16 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b0 + t) * C);
          uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
          uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
          const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
          const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
          float dot = 0.0f;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp0[j]);
            dot += static_cast<float>(qp[j * 2 + 0]) * f.x + static_cast<float>(qp[j * 2 + 1]) * f.y;
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xp1[j]);
            dot += static_cast<float>(qp[8 + j * 2 + 0]) * f.x + static_cast<float>(qp[8 + j * 2 + 1]) * f.y;
          }
          acc[t] += dot * sc;
        }
      }
    }
  } else {
    for (int g = warp; g < nb; g += 8) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < bn) {
          const __half* xb = x + static_cast<size_t>(b0 + t) * C + col;
          float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
          float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
          acc[t] += (static_cast<float>(qv.x) * f01.x + static_cast<float>(qv.y) * f01.y +
                     static_cast<float>(qv.z) * f23.x + static_cast<float>(qv.w) * f23.y) * sc;
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t < bn) {
      float s = WarpReduceSum(acc[t]);
      if (lane == 0) s_warp[t][warp] = s;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int hc_r = R - lr;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < bn) {
        float v = (tid < 8) ? s_warp[t][tid] : 0.0f;
        v = WarpReduceSum(v);
        if (tid == 0) {
          float res = v * out_scale;
          if (row < lr) {
            lo_silu[static_cast<size_t>(b0 + t) * lr + row] = __float2half(Silu(res));
          } else if (inject_out != nullptr) {
            inject_out[static_cast<size_t>(b0 + t) * hc_r + (row - lr)] = res;
          }
        }
      }
    }
  }
}

// Fused Q8_128 HC Down+Inject + SiLU split:
//   row < lr  -> lo_silu[b, row] = half(SiLU(dot * out_scale))
//   row >= lr -> inject_out[b, row - lr] = dot * out_scale (when inject_out != nullptr)
// Eliminates 80 HcSplitSiluInjectKernel launches/token and global d_lo_inj traffic!
template <int WarpsPerCta = 2>
__global__ void HcDownInjectSiluKernel(const int8_t* __restrict__ w_q8,
                                       const uint16_t* __restrict__ w_sc,
                                       const __half* __restrict__ x,
                                       __half* __restrict__ lo_silu,
                                       float* __restrict__ inject_out,
                                       int R, int C, int lr, float out_scale) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * WarpsPerCta + warp_id;
  int b = blockIdx.y;
  if (row >= R) return;

  int nb = C >> 7;
  const __half* xb = x + static_cast<size_t>(b) * C;
  const int8_t* wr = w_q8 + static_cast<size_t>(row) * C;
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;

  float acc = 0.0f;
  if ((nb & 3) == 0) {
    const int4* wr16 = reinterpret_cast<const int4*>(wr);
    const uint4* xb16 = reinterpret_cast<const uint4*>(xb);
    int sub_b = lane >> 3;
    for (int g0 = 0; g0 < nb; g0 += 4) {
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(sr[g0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int4 q16 = wr16[g0 * 8 + lane];
      uint4 x0_u = xb16[g0 * 16 + lane * 2 + 0];
      uint4 x1_u = xb16[g0 * 16 + lane * 2 + 1];
      const int8_t* qp = reinterpret_cast<const int8_t*>(&q16);
      const __half2* xp0 = reinterpret_cast<const __half2*>(&x0_u);
      const __half2* xp1 = reinterpret_cast<const __half2*>(&x1_u);
      float dot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp0[j]);
        dot += static_cast<float>(qp[j * 2 + 0]) * f.x + static_cast<float>(qp[j * 2 + 1]) * f.y;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xp1[j]);
        dot += static_cast<float>(qp[8 + j * 2 + 0]) * f.x + static_cast<float>(qp[8 + j * 2 + 1]) * f.y;
      }
      acc += dot * sc;
    }
  } else {
    for (int g = 0; g < nb; ++g) {
      float sc = __half2float(__ushort_as_half(sr[g]));
      int col = g * 128 + lane * 4;
      char4 qv = *reinterpret_cast<const char4*>(wr + col);
      float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
      float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
      acc += (static_cast<float>(qv.x) * f01.x + static_cast<float>(qv.y) * f01.y +
              static_cast<float>(qv.z) * f23.x + static_cast<float>(qv.w) * f23.y) * sc;
    }
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    float v = acc * out_scale;
    if (row < lr) {
      lo_silu[static_cast<size_t>(b) * lr + row] = __float2half(Silu(v));
    } else if (inject_out != nullptr) {
      int hc_r = R - lr;
      inject_out[static_cast<size_t>(b) * hc_r + (row - lr)] = v;
    }
  }
}

// Tiled-B (up to 8 tokens) Fused Q8_128 HC Down+Inject + SiLU split
__global__ void HcDownInjectSiluTile8Kernel(const int8_t* __restrict__ w_q8,
                                            const uint16_t* __restrict__ w_sc,
                                            const __half* __restrict__ x,
                                            __half* __restrict__ lo_silu,
                                            float* __restrict__ inject_out,
                                            int B, int R, int C, int lr, float out_scale) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);
  int nb = C >> 7;
  const int8_t* wr = w_q8 + static_cast<size_t>(row) * C;
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int g = 0; g < nb; ++g) {
    float sc = __half2float(__ushort_as_half(sr[g]));
    int col = g * 128 + lane * 4;
    char4 qv = *reinterpret_cast<const char4*>(wr + col);
    float w0 = static_cast<float>(qv.x) * sc, w1 = static_cast<float>(qv.y) * sc;
    float w2 = static_cast<float>(qv.z) * sc, w3 = static_cast<float>(qv.w) * sc;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const __half* xb = x + static_cast<size_t>(b0 + t) * C + col;
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + 2));
        acc[t] += w0 * f01.x + w1 * f01.y + w2 * f23.x + w3 * f23.y;
      }
    }
  }
  int hc_r = R - lr;
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        float v = sum * out_scale;
        if (row < lr) {
          lo_silu[static_cast<size_t>(b0 + t) * lr + row] = __float2half(Silu(v));
        } else if (inject_out != nullptr) {
          inject_out[static_cast<size_t>(b0 + t) * hc_r + (row - lr)] = v;
        }
      }
    }
  }
}

// Hyper-Connection combine: res_hc[b, s, d] += (2 * sigmoid(inject[b, s])) * block_out[b, d]
// Fused variant: combines in-place AND computes next Grouped RMSNorm -> xn_out in ONE pass!
// Grid: (B, hc), Block: 256
__global__ void HcCombineAndGroupedRmsNormF32ToF16Kernel(float* __restrict__ res_hc,
                                                         const __half* __restrict__ block_out,
                                                         const float* __restrict__ inject,
                                                         const float* __restrict__ gamma,
                                                         __half* __restrict__ xn_out,
                                                         int hc, int H, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int b = blockIdx.x;
  int s = blockIdx.y;
  int tid = threadIdx.x;

  float w = 2.0f * Sigmoid(inject[static_cast<size_t>(b) * hc + s]);
  const __half* bo = block_out + static_cast<size_t>(b) * H;
  float* dst = res_hc + (static_cast<size_t>(b) * hc + s) * H;
  const float* gw = gamma + static_cast<size_t>(s) * H;
  __half* xdst = xn_out + (static_cast<size_t>(b) * hc + s) * H;

  float sq = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = dst[d] + w * __half2float(bo[d]);
    dst[d] = v;
    sq += v * v;
  }
  sq = WarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    xdst[d] = __float2half(dst[d] * inv * gw[d]);
  }
}

// Hyper-Connection combine: res_hc[b, s, d] += (2 * sigmoid(inject[b, s])) * block_out[b, d]
// Grid: (B, hc), Block: 256
__global__ void HcCombineKernel(float* __restrict__ res_hc,
                                const __half* __restrict__ block_out,
                                const float* __restrict__ inject,
                                int hc, int H) {
  int b = blockIdx.x;
  int s = blockIdx.y;
  float w = 2.0f * Sigmoid(inject[static_cast<size_t>(b) * hc + s]);
  const __half* bo = block_out + static_cast<size_t>(b) * H;
  float* dst = res_hc + (static_cast<size_t>(b) * hc + s) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    dst[d] += w * __half2float(bo[d]);
  }
}

// ========================== 3. PLE (PER-LAYER N-GRAM EMBEDDING) ==========================

// Compute PLE gated value + pre-conv grouped norm for [B, hc, H]:
//   key_n = grouped_norm(ple_key_out, norm_key)
//   qry_n = grouped_norm(res_hc, norm_query)
//   s = sum_d(key_n * qry_n) / sqrt(H)
//   gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
//   gated[b, s, d] = val[b, d] * gate
//   normed[b, s, d] = grouped_norm(gated, norm_conv)
// Grid: (B, hc), Block: 256
__global__ void PleGateAndNormKernel(const float* __restrict__ ple_key_out,  // [B, hc, H]
                                     const float* __restrict__ ple_val_out,  // [B, H]
                                     const float* __restrict__ res_hc,       // [B, hc, H]
                                     const float* __restrict__ norm_key,     // [hc, H]
                                     const float* __restrict__ norm_query,   // [hc, H]
                                     const float* __restrict__ norm_conv,    // [hc, H]
                                     float* __restrict__ gated_out,          // [B, hc, H]
                                     float* __restrict__ conv_in_out,        // [B, hc, H]
                                     int hc, int H, float eps) {
  __shared__ float s_w1[8], s_w2[8], s_w3[8];
  __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_g;
  int b = blockIdx.x;
  int s = blockIdx.y;
  int tid = threadIdx.x;

  size_t off = (static_cast<size_t>(b) * hc + s) * H;
  const float* k_src = ple_key_out + off;
  const float* q_src = res_hc + off;
  const float* v_src = ple_val_out + static_cast<size_t>(b) * H;
  const float* nk = norm_key + static_cast<size_t>(s) * H;
  const float* nq = norm_query + static_cast<size_t>(s) * H;
  const float* nc = norm_conv + static_cast<size_t>(s) * H;

  float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float kv = k_src[d];
    float qv = q_src[d];
    float vv = v_src[d];
    sq_k += kv * kv;
    sq_q += qv * qv;
    sq_v += vv * vv;
  }
  sq_k = WarpReduceSum(sq_k);
  sq_q = WarpReduceSum(sq_q);
  sq_v = WarpReduceSum(sq_v);
  if ((tid & 31) == 0) {
    s_w1[tid >> 5] = sq_k;
    s_w2[tid >> 5] = sq_q;
    s_w3[tid >> 5] = sq_v;
  }
  __syncthreads();
  if (tid < 32) {
    float vk = (tid < (blockDim.x >> 5)) ? s_w1[tid] : 0.0f;
    float vq = (tid < (blockDim.x >> 5)) ? s_w2[tid] : 0.0f;
    float vv = (tid < (blockDim.x >> 5)) ? s_w3[tid] : 0.0f;
    vk = WarpReduceSum(vk);
    vq = WarpReduceSum(vq);
    vv = WarpReduceSum(vv);
    if (tid == 0) {
      s_inv_k = rsqrtf(vk / static_cast<float>(H) + eps);
      s_inv_q = rsqrtf(vq / static_cast<float>(H) + eps);
      s_inv_g = vv;  // temporary sum_sq of v
    }
  }
  __syncthreads();

  float inv_k = s_inv_k, inv_q = s_inv_q;
  float dot = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float kn = k_src[d] * inv_k * nk[d];
    float qn = q_src[d] * inv_q * nq[d];
    dot += kn * qn;
  }
  dot = WarpReduceSum(dot);
  if ((tid & 31) == 0) s_w1[tid >> 5] = dot;
  __syncthreads();
  if (tid < 32) {
    float vd = (tid < (blockDim.x >> 5)) ? s_w1[tid] : 0.0f;
    vd = WarpReduceSum(vd);
    if (tid == 0) {
      float sc = vd * rsqrtf(static_cast<float>(H));
      float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
      float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
      float g = Sigmoid(sgn * mag);
      s_gate = g;
      // RMS of gated = v * g: mean((v*g)^2) = g^2 * mean(v^2)
      float mean_sq_g = (s_inv_g / static_cast<float>(H)) * (g * g);
      s_inv_g = rsqrtf(mean_sq_g + eps);
    }
  }
  __syncthreads();

  float g = s_gate;
  float inv_g = s_inv_g;
  float* g_dst = gated_out + off;
  float* c_dst = conv_in_out + off;
  for (int d = tid; d < H; d += blockDim.x) {
    float gv = v_src[d] * g;
    g_dst[d] = gv;
    c_dst[d] = gv * inv_g * nc[d];
  }
}

// Dilated causal depthwise conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// Also updates conv_hist [hist, hc_dim] and optionally saves post-token snapshots [snap_slots, hist, hc_dim].
// Grid: ((hc_dim + 255) / 256), Block: 256
__global__ void PleDilatedConvAndAddKernel(float* __restrict__ res_hc,           // [B, hc_dim]
                                           const float* __restrict__ gated,      // [B, hc_dim]
                                           const float* __restrict__ conv_in,    // [B, hc_dim]
                                           const float* __restrict__ conv_w,     // [hc_dim, kern]
                                           float* __restrict__ conv_hist,        // [hist, hc_dim]
                                           float* __restrict__ hist_snaps,       // optional [B, hist, hc_dim]
                                           int B, int hc_dim, int kern, int dil) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hc_dim) return;
  int hist = (kern - 1) * dil;  // 9

  float w0 = conv_w[c * kern + 0];
  float w1 = conv_w[c * kern + 1];
  float w2 = conv_w[c * kern + 2];
  float w3 = conv_w[c * kern + 3];

  // Local sliding window of last `hist` entries (hist <= 16)
  float ring[16];
  for (int i = 0; i < hist; ++i) {
    ring[i] = conv_hist[static_cast<size_t>(i) * hc_dim + c];
  }

  for (int b = 0; b < B; ++b) {
    float cur = conv_in[static_cast<size_t>(b) * hc_dim + c];
    // Taps at t - 3*dil, t - 2*dil, t - 1*dil, t
    // In `ring` (oldest at index 0, newest t-1 at index hist-1):
    //   t - 3*dil = ring[hist - 3*dil] = ring[0]
    //   t - 2*dil = ring[hist - 2*dil] = ring[dil]
    //   t - 1*dil = ring[hist - 1*dil] = ring[2*dil]
    float acc = w0 * ring[0] + w1 * ring[dil] + w2 * ring[2 * dil] + w3 * cur;
    float co = Silu(acc);
    size_t idx = static_cast<size_t>(b) * hc_dim + c;
    res_hc[idx] += gated[idx] + co;

    // Shift ring left by 1 and push cur
    for (int i = 0; i < hist - 1; ++i) ring[i] = ring[i + 1];
    ring[hist - 1] = cur;

    if (hist_snaps != nullptr) {
      float* snap = hist_snaps + static_cast<size_t>(b) * hist * hc_dim;
      for (int i = 0; i < hist; ++i) {
        snap[static_cast<size_t>(i) * hc_dim + c] = ring[i];
      }
    }
  }

  for (int i = 0; i < hist; ++i) {
    conv_hist[static_cast<size_t>(i) * hc_dim + c] = ring[i];
  }
}

// ========================== 4. GATED DELTANET (LINEAR ATTENTION) ==========================

// Causal depthwise conv1d (k=4) + SiLU on qkv_mixed (first conv_dim cols of qkvz [B, qkvz_dim])
// Updates conv_state [3, conv_dim] and optionally saves snapshots [B, 3, conv_dim].
// Grid: ((conv_dim + 255) / 256), Block: 256
__global__ void GdnConv1dSiluKernel(const __half* __restrict__ qkvz,         // [B, qkvz_dim]
                                    const float* __restrict__ conv_w,        // [conv_dim, 4]
                                    float* __restrict__ conv_state,          // [3, conv_dim]
                                    float* __restrict__ conv_out,            // [B, conv_dim] FP32
                                    float* __restrict__ conv_snaps,          // optional [B, 3, conv_dim]
                                    int B, int conv_dim, int qkvz_dim) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;

  float w0 = conv_w[c * 4 + 0];
  float w1 = conv_w[c * 4 + 1];
  float w2 = conv_w[c * 4 + 2];
  float w3 = conv_w[c * 4 + 3];

  float h0 = conv_state[0 * conv_dim + c];
  float h1 = conv_state[1 * conv_dim + c];
  float h2 = conv_state[2 * conv_dim + c];

  for (int b = 0; b < B; ++b) {
    float x = __half2float(qkvz[static_cast<size_t>(b) * qkvz_dim + c]);
    float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
    conv_out[static_cast<size_t>(b) * conv_dim + c] = Silu(y);
    h0 = h1;
    h1 = h2;
    h2 = x;
    if (conv_snaps != nullptr) {
      float* sp = conv_snaps + static_cast<size_t>(b) * 3 * conv_dim;
      sp[0 * conv_dim + c] = h0;
      sp[1 * conv_dim + c] = h1;
      sp[2 * conv_dim + c] = h2;
    }
  }
  conv_state[0 * conv_dim + c] = h0;
  conv_state[1 * conv_dim + c] = h1;
  conv_state[2 * conv_dim + c] = h2;
}

// Fused Gated DeltaNet Recurrent Kernel (exact match to llama.cpp gated_delta_net.cu):
//   - S_v = 128, H_v = 32, H_k = 16 (head map: iq1 = h_idx % H_k !!)
//   - L2-norm on q & k: x / sqrt(sum(x^2) + eps)
//   - beta = sigmoid(ba[b, h_idx]), g_log = softplus(ba[b, H_v + h_idx] + ssm_dt[h_idx]) * ssm_a[h_idx]
//   - State layout: state[h_idx, col, i] = S[i][col] (transposed, col contiguous over i=0..127)
//   - Grid: (H_v, 1, 8), Block: (32, 4) -> 4 warps x 4 cols/warp = 16 cols/CTA x 8 CTAs = 128 cols!
//   - Optionally writes per-token state snapshots into state_snaps[b, H_v, 128, 128] for MTP verify rollback!
__global__ void __launch_bounds__(128, 2)
GatedDeltaNetFusedKernel(const float* __restrict__ qkv_conv,      // [B, conv_dim = 2*H_k*128 + H_v*128]
                         const float* __restrict__ ba,            // [B, 2*H_v] (beta | alpha)
                         const float* __restrict__ ssm_dt,        // [H_v]
                         const float* __restrict__ ssm_a,         // [H_v]
                         float* __restrict__ ssm_state,           // [H_v, 128, 128]
                         float* __restrict__ out_attn,            // [B, H_v, 128] FP32
                         float* __restrict__ state_snaps,         // optional [B, H_v, 128, 128]
                         int B, int H_k, int H_v, int conv_dim, float eps) {
  constexpr int S_v = 128;
  constexpr int cols_per_warp = 4;
  constexpr int lanes_per_col = 8;
  constexpr int rows_per_lane = 16;  // 128 / 8

  int h_idx = blockIdx.x;
  int iq1 = h_idx % H_k;  // Exact llama.cpp GDN modulo head mapping!
  int lane = threadIdx.x;
  int col_in_warp = lane >> 3;
  int lane_in_col = lane & 7;
  int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

  float* st_col = ssm_state + (static_cast<size_t>(h_idx) * S_v + col) * S_v;
  float s_shard[rows_per_lane];
  #pragma unroll
  for (int r = 0; r < rows_per_lane; ++r) {
    s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
  }

  float dt_h = ssm_dt[h_idx];
  float a_h = ssm_a[h_idx];
  constexpr float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const int key_dim = H_k * S_v;

  for (int t = 0; t < B; ++t) {
    const float* row = qkv_conv + static_cast<size_t>(t) * conv_dim;
    const float* q_t = row + iq1 * S_v;
    const float* k_t = row + key_dim + iq1 * S_v;
    const float* v_t = row + 2 * key_dim + h_idx * S_v;

    // Warp-level L2 norm of q_t and k_t (each lane reads 4 elements via float4)
    float4 q4 = reinterpret_cast<const float4*>(q_t)[lane];
    float4 k4 = reinterpret_cast<const float4*>(k_t)[lane];
    float q_sq = WarpReduceSum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
    float k_sq = WarpReduceSum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
    float inv_q = __shfl_sync(0xffffffffu, rsqrtf(q_sq + eps), 0);
    float inv_k = __shfl_sync(0xffffffffu, rsqrtf(k_sq + eps), 0);

    float q_reg[rows_per_lane];
    float k_reg[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      int i = r * lanes_per_col + lane_in_col;
      q_reg[r] = q_t[i] * inv_q;
      k_reg[r] = k_t[i] * inv_k;
    }

    const float* ba_t = ba + static_cast<size_t>(t) * (2 * H_v);
    float beta_val = Sigmoid(ba_t[h_idx]);
    float alpha = ba_t[H_v + h_idx] + dt_h;
    float g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
    float g_val = expf(g_log);

    // kv[col] = sum_i S[i][col] * k[i]
    float kv_shard = 0.0f;
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      kv_shard += s_shard[r] * k_reg[r];
    }
    // 8-lane sub-warp sum
    kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, 4);
    kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, 2);
    kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, 1);

    float delta_col = (v_t[col] - g_val * kv_shard) * beta_val;

    float attn_partial = 0.0f;
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
      attn_partial += s_shard[r] * q_reg[r];
    }
    attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, 4);
    attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, 2);
    attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, 1);

    if (lane_in_col == 0) {
      out_attn[(static_cast<size_t>(t) * H_v + h_idx) * S_v + col] = attn_partial * q_scale;
    }

    if (state_snaps != nullptr) {
      float* snap_col = state_snaps + ((static_cast<size_t>(t) * H_v + h_idx) * S_v + col) * S_v;
      #pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        snap_col[r * lanes_per_col + lane_in_col] = s_shard[r];
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < rows_per_lane; ++r) {
    st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
  }
}

// Fused Gated RMSNorm + Sigmoid Gate + RHT-128 rotation for Qwen4 GDN (eliminates 30 Rht128 launches/token!)
// Grid: (B, H_v), Block: 128 (each head d=0..127 is ONE exact 128-element RHT-128 block!)
__global__ void GdnNormSigmoidGateRht128F16Kernel(const float* __restrict__ out_attn,   // [B, H_v, 128]
                                                  const __half* __restrict__ qkvz,      // [B, qkvz_dim]
                                                  const float* __restrict__ ssm_norm,   // [128]
                                                  const int8_t* __restrict__ rht_signs, // [H_v * 128]
                                                  __half* __restrict__ out_rot_f16,     // [B, H_v * 128]
                                                  int H_v, int conv_dim, int qkvz_dim, float eps) {
  __shared__ float s_w[4];
  __shared__ float s_inv;
  __shared__ float smem[4][32];
  int b = blockIdx.x;
  int h = blockIdx.y;
  int d = threadIdx.x;  // 0..127
  int warp = d >> 5;
  int lane = d & 31;

  const float* src = out_attn + (static_cast<size_t>(b) * H_v + h) * 128;
  const __half* z_src = qkvz + static_cast<size_t>(b) * qkvz_dim + conv_dim + h * 128;
  float x = src[d];
  float sq = WarpReduceSum(x * x);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_w[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / 128.0f + eps);
  }
  __syncthreads();
  float val = (x * s_inv * ssm_norm[d]) * Sigmoid(__half2float(z_src[d]));

  // Exact single-barrier RHT-128 butterfly in registers + 512B smem!
  int col = h * 128 + d;
  float v = val * static_cast<float>(__ldg(rht_signs + col));
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  smem[warp][lane] = v;
  __syncthreads();
  float a = smem[0][lane], bv = smem[1][lane], c = smem[2][lane], dv = smem[3][lane];
  float ab = ((warp & 1) == 0) ? (a + bv) : (a - bv);
  float cd = ((warp & 1) == 0) ? (c + dv) : (c - dv);
  float res = ((warp & 2) == 0) ? (ab + cd) : (ab - cd);
  out_rot_f16[(static_cast<size_t>(b) * H_v + h) * 128 + d] = __float2half(res * 0.08838834764831845f);
}

// Gated RMSNorm for Qwen4 GDN: RMSNorm(out_attn[b, h, :], ssm_norm) * sigmoid(z[b, h, :]) -> [B, H_v*128] FP16
// NOTE: Qwen4 uses SIGMOID gate (NOT SiLU like Qwen3.5)!
// Grid: (B, H_v), Block: 128
__global__ void GdnNormSigmoidGateF16Kernel(const float* __restrict__ out_attn,   // [B, H_v, 128]
                                            const __half* __restrict__ qkvz,      // [B, qkvz_dim] (z at offset conv_dim)
                                            const float* __restrict__ ssm_norm,   // [128]
                                            __half* __restrict__ out_f16,         // [B, H_v * 128]
                                            int H_v, int conv_dim, int qkvz_dim, float eps) {
  __shared__ float s_w[4];
  __shared__ float s_inv;
  int b = blockIdx.x;
  int h = blockIdx.y;
  int d = threadIdx.x;  // 0..127

  const float* src = out_attn + (static_cast<size_t>(b) * H_v + h) * 128;
  const __half* z_src = qkvz + static_cast<size_t>(b) * qkvz_dim + conv_dim + h * 128;
  float x = src[d];
  float sq = WarpReduceSum(x * x);
  if ((d & 31) == 0) s_w[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_w[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / 128.0f + eps);
  }
  __syncthreads();
  float xn = x * s_inv * ssm_norm[d];
  float g = Sigmoid(__half2float(z_src[d]));
  out_f16[(static_cast<size_t>(b) * H_v + h) * 128 + d] = __float2half(xn * g);
}

// ========================== 5. QWEN SPARSE ATTENTION (QSA) + Q8_0 KV ==========================

__device__ __forceinline__ void StoreQ8_0Block32(uint8_t* dst34, float val, int lane) {
  // lane is 0..31; writes 2B fp16 scale + 32B int8
  float amax = WarpReduceMax(fabsf(val));
  amax = __shfl_sync(0xffffffffu, amax, 0);
  float sc = amax / 127.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int q = __float2int_rn(val * inv);
  q = max(-127, min(127, q));
  if (lane == 0) {
    uint16_t sc_bits = __half_as_ushort(__float2half(sc));
    dst34[0] = static_cast<uint8_t>(sc_bits & 0xffu);
    dst34[1] = static_cast<uint8_t>((sc_bits >> 8) & 0xffu);
  }
  dst34[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ float LoadQ8_0Elem(const uint8_t* blk34, int idx_in_32) {
  uint16_t sc_bits = static_cast<uint16_t>(blk34[0]) | (static_cast<uint16_t>(blk34[1]) << 8);
  float sc = __half2float(__ushort_as_half(sc_bits));
  return sc * static_cast<float>(static_cast<int8_t>(blk34[2 + idx_in_32]));
}

// QSA Q/gate split + QK-norm + NeoX partial IMRoPE (rope_dims=64) + Q8_0 KV Cache write!
// Blocks: grid = (n_heads + n_kv_heads, B), block = 256 (= head_dim)
//   h_idx < n_heads: reads Q from q_full[b, h*512 + 0..255], gate from q_full[b, h*512 + 256..511]
//                    writes normed+rotated Q -> q_out[b, h, 256] FP16 and gate -> gate_out[b, h, 256] FP16
//   h_idx >= n_heads: reads K from k_in[b, kvh, 256] and V from v_in[b, kvh, 256]
//                     norms+rotates K -> writes Q8_0 K & V to k_cache_q8 / v_cache_q8 at (pos0 + b)!
__global__ void QsaPrepAndWriteQ8KvKernel(const __half* __restrict__ q_full,      // [B, n_heads * 2 * head_dim]
                                          const __half* __restrict__ k_in,        // [B, n_kv_heads * head_dim]
                                          const __half* __restrict__ v_in,        // [B, n_kv_heads * head_dim]
                                          const float* __restrict__ q_norm_w,     // [head_dim]
                                          const float* __restrict__ k_norm_w,     // [head_dim]
                                          __half* __restrict__ q_out,             // [B, n_heads * head_dim]
                                          __half* __restrict__ gate_out,          // [B, n_heads * head_dim]
                                          uint8_t* __restrict__ k_cache_q8,       // [max_seq, n_kv_heads, 8 * 34]
                                          uint8_t* __restrict__ v_cache_q8,       // [max_seq, n_kv_heads, 8 * 34]
                                          int n_heads, int n_kv_heads, int head_dim, int rope_dims,
                                          const int* __restrict__ d_pos0, float eps, float rope_theta) {
  __shared__ float s_vals[256];
  __shared__ float s_warp[8];
  __shared__ float s_inv;

  int h_idx = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;  // 0..255
  int pos = (*d_pos0) + b;

  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);

  float x;
  if (is_q) {
    size_t qf_base = (static_cast<size_t>(b) * n_heads + head) * (2 * head_dim);
    x = __half2float(q_full[qf_base + d]);
    gate_out[(static_cast<size_t>(b) * n_heads + head) * head_dim + d] = q_full[qf_base + head_dim + d];
  } else {
    x = __half2float(k_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
  }

  float sq = WarpReduceSum(x * x);
  if ((d & 31) == 0) s_warp[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 8) ? s_warp[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();

  const float* nw = is_q ? q_norm_w : k_norm_w;
  s_vals[d] = x * s_inv * nw[d];
  __syncthreads();

  float val = s_vals[d];
  int half_r = rope_dims >> 1;  // 32
  if (d < rope_dims) {
    int k = (d < half_r) ? d : (d - half_r);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * k) / static_cast<float>(rope_dims));
    float angle = static_cast<float>(pos) * inv_freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    float x0 = s_vals[k];
    float x1 = s_vals[k + half_r];
    val = (d < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
  }

  if (is_q) {
    q_out[(static_cast<size_t>(b) * n_heads + head) * head_dim + d] = __float2half(val);
  } else {
    int blk = d >> 5;
    int lane = d & 31;
    size_t row_stride = static_cast<size_t>(n_kv_heads) * 8 * kQ8KvBytes;
    uint8_t* kd = k_cache_q8 + static_cast<size_t>(pos) * row_stride + head * 8 * kQ8KvBytes + blk * kQ8KvBytes;
    uint8_t* vd = v_cache_q8 + static_cast<size_t>(pos) * row_stride + head * 8 * kQ8KvBytes + blk * kQ8KvBytes;
    StoreQ8_0Block32(kd, val, lane);
    float vv = __half2float(v_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
    StoreQ8_0Block32(vd, vv, lane);
  }
}

// Write-only Q8_0 KV cache kernel (for fast batched MTP KV priming: skips Q, attention, O, and FFN!)
// Grid: (n_kv_heads, B), Block: 256 (= head_dim)
__global__ void QsaWriteQ8KvOnlyKernel(const __half* __restrict__ k_in,        // [B, n_kv_heads * head_dim]
                                       const __half* __restrict__ v_in,        // [B, n_kv_heads * head_dim]
                                       const float* __restrict__ k_norm_w,     // [head_dim]
                                       uint8_t* __restrict__ k_cache_q8,       // [max_seq, n_kv_heads, 8 * 34]
                                       uint8_t* __restrict__ v_cache_q8,       // [max_seq, n_kv_heads, 8 * 34]
                                       int n_kv_heads, int head_dim, int rope_dims,
                                       const int* __restrict__ d_pos0, float eps, float rope_theta) {
  __shared__ float s_vals[256];
  __shared__ float s_warp[8];
  __shared__ float s_inv;

  int head = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;  // 0..255
  int pos = (*d_pos0) + b;

  float x = __half2float(k_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
  float sq = WarpReduceSum(x * x);
  if ((d & 31) == 0) s_warp[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 8) ? s_warp[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();

  s_vals[d] = x * s_inv * k_norm_w[d];
  __syncthreads();

  float val = s_vals[d];
  int half_r = rope_dims >> 1;
  if (d < rope_dims) {
    int k = (d < half_r) ? d : (d - half_r);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * k) / static_cast<float>(rope_dims));
    float angle = static_cast<float>(pos) * inv_freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    float x0 = s_vals[k];
    float x1 = s_vals[k + half_r];
    val = (d < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
  }

  int blk = d >> 5;
  int lane = d & 31;
  size_t row_stride = static_cast<size_t>(n_kv_heads) * 8 * kQ8KvBytes;
  uint8_t* kd = k_cache_q8 + static_cast<size_t>(pos) * row_stride + head * 8 * kQ8KvBytes + blk * kQ8KvBytes;
  uint8_t* vd = v_cache_q8 + static_cast<size_t>(pos) * row_stride + head * 8 * kQ8KvBytes + blk * kQ8KvBytes;
  StoreQ8_0Block32(kd, val, lane);
  float vv = __half2float(v_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
  StoreQ8_0Block32(vd, vv, lane);
}

// QSA Indexer Q norm + RoPE (rope_dims=64): [B, 4, 128] -> [B, 4, 128] FP16
// Grid: (idx_n_heads, B), Block: 128
__global__ void QsaIdxQNormRopeKernel(const __half* q_in,
                                      const float* __restrict__ q_norm_w,
                                      __half* q_out,
                                      int idx_n_heads, int rope_dims, const int* __restrict__ d_pos0,
                                      float eps, float rope_theta) {
  __shared__ float s_vals[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  int h = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
  int pos = (*d_pos0) + b;

  size_t off = (static_cast<size_t>(b) * idx_n_heads + h) * 128;
  float x = __half2float(q_in[off + d]);
  float sq = WarpReduceSum(x * x);
  if ((d & 31) == 0) s_warp[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_warp[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / 128.0f + eps);
  }
  __syncthreads();
  s_vals[d] = x * s_inv * q_norm_w[d];
  __syncthreads();

  float val = s_vals[d];
  int half_r = rope_dims >> 1;
  if (d < rope_dims) {
    int k = (d < half_r) ? d : (d - half_r);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * k) / static_cast<float>(rope_dims));
    float angle = static_cast<float>(pos) * inv_freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    val = (d < half_r) ? (s_vals[k] * cs - s_vals[k + half_r] * sn)
                       : (s_vals[k] * sn + s_vals[k + half_r] * cs);
  }
  q_out[off + d] = __float2half(val);
}

// Store newly computed k_raw [B, 128] into rolling ring buffer [ring_sz, 128] and build any
// newly completed kpool=4 pooled keys into pooled_k_cache [max_pools, 128] FP16!
// Grid: B, Block: 128
__global__ void QsaIdxStoreRawKernel(const __half* __restrict__ k_raw_in,
                                     float* __restrict__ k_raw_ring,
                                     const int* __restrict__ d_pos0, int ring_sz) {
  int b = blockIdx.x;
  int d = threadIdx.x;
  int pos = (*d_pos0) + b;
  k_raw_ring[static_cast<size_t>(pos % ring_sz) * 128 + d] = __half2float(k_raw_in[static_cast<size_t>(b) * 128 + d]);
}

// Pool blocks p in [pos0/4, (pos0+B)/4): mean of 4 raw keys -> RMSNorm(idx_k_norm) -> RoPE(pos=4*p) -> pooled_k_cache[p]
// Grid: (B + 3) / 4 + 1 (fixed for CUDA Graph capture!), Block: 128
__global__ void QsaIdxBuildPoolsKernel(const float* __restrict__ k_raw_ring,
                                       const float* __restrict__ k_norm_w,
                                       __half* __restrict__ pooled_k_cache,
                                       const int* __restrict__ d_pos0, int B,
                                       int ring_sz, int rope_dims, float eps, float rope_theta) {
  __shared__ float s_vals[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  int pos0 = *d_pos0;
  int p_start = pos0 >> 2;
  int p_end = (pos0 + B) >> 2;
  int p = p_start + blockIdx.x;
  if (p >= p_end) return;
  int d = threadIdx.x;
  int base_pos = p * 4;

  float m = 0.25f * (k_raw_ring[static_cast<size_t>((base_pos + 0) % ring_sz) * 128 + d] +
                     k_raw_ring[static_cast<size_t>((base_pos + 1) % ring_sz) * 128 + d] +
                     k_raw_ring[static_cast<size_t>((base_pos + 2) % ring_sz) * 128 + d] +
                     k_raw_ring[static_cast<size_t>((base_pos + 3) % ring_sz) * 128 + d]);
  float sq = WarpReduceSum(m * m);
  if ((d & 31) == 0) s_warp[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_warp[d] : 0.0f;
    v = WarpReduceSum(v);
    if (d == 0) s_inv = rsqrtf(v / 128.0f + eps);
  }
  __syncthreads();
  s_vals[d] = m * s_inv * k_norm_w[d];
  __syncthreads();

  float val = s_vals[d];
  int half_r = rope_dims >> 1;
  if (d < rope_dims) {
    int k = (d < half_r) ? d : (d - half_r);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * k) / static_cast<float>(rope_dims));
    float angle = static_cast<float>(base_pos) * inv_freq;  // Rotated to pool's FIRST member!
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    val = (d < half_r) ? (s_vals[k] * cs - s_vals[k + half_r] * sn)
                       : (s_vals[k] * sn + s_vals[k + half_r] * cs);
  }
  pooled_k_cache[static_cast<size_t>(p) * 128 + d] = __float2half(val);
}

// Tiled-B (up to 8 tokens per warp) QSA Indexer Pool Scorer (8x HBM reuse of pooled_k_cache at 440K context!)
// Grid: ((cap_nv + 3) / 4, (B + 7) / 8), Block: 128
__global__ void QsaIdxScorePoolsTile8Kernel(const __half* __restrict__ q_idx,          // [B, 4, 128]
                                            const __half* __restrict__ pooled_k_cache, // [max_pools, 128]
                                            float* __restrict__ scores_out,            // [B, score_stride]
                                            int B, const int* __restrict__ d_pos0, int score_stride) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int p = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  int pos0 = *d_pos0;
  int max_nv = (pos0 + B) >> 2;
  if (p >= max_nv || b0 >= B) return;
  int bn = min(8, B - b0);

  const __half* pk = pooled_k_cache + static_cast<size_t>(p) * 128;
  float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(pk + lane * 4));
  float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(pk + lane * 4 + 2));

  for (int t = 0; t < bn; ++t) {
    int b = b0 + t;
    int nv = (pos0 + b + 1) >> 2;
    if (p >= nv) {
      if (lane == 0) scores_out[static_cast<size_t>(b) * score_stride + p] = -1e30f;
      continue;
    }
    float total = 0.0f;
    const __half* qb = q_idx + static_cast<size_t>(b) * 4 * 128;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      const __half* qh = qb + h * 128;
      float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(qh + lane * 4));
      float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(qh + lane * 4 + 2));
      float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
      dot = WarpReduceSum(dot);
      if (lane == 0 && dot > 0.0f) total += dot;
    }
    if (lane == 0) {
      scores_out[static_cast<size_t>(b) * score_stride + p] = total * 0.08838834764831845f;
    }
  }
}

// Score all visible pools p in [0, nv) for token b:
//   score[p] = (1/sqrt(128)) * sum_{h=0..3} max(0.0f, dot(q_idx[b, h], pooled_k[p]))
// Grid: ((cap_nv + 3) / 4, B), Block: 128 (4 warps, 1 warp per pool)
__global__ void QsaIdxScorePoolsKernel(const __half* __restrict__ q_idx,          // [B, 4, 128]
                                       const __half* __restrict__ pooled_k_cache, // [max_pools, 128]
                                       float* __restrict__ scores_out,            // [B, score_stride]
                                       const int* __restrict__ d_pos0, int score_stride) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int p = blockIdx.x * 4 + warp_id;
  int b = blockIdx.y;
  int pos0 = *d_pos0;
  int nv = (pos0 + b + 1) >> 2;
  if (p >= nv) return;

  const __half* pk = pooled_k_cache + static_cast<size_t>(p) * 128;
  float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(pk + lane * 4));
  float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(pk + lane * 4 + 2));

  float total = 0.0f;
  const __half* qb = q_idx + static_cast<size_t>(b) * 4 * 128;
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    const __half* qh = qb + h * 128;
    float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(qh + lane * 4));
    float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(qh + lane * 4 + 2));
    float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
    dot = WarpReduceSum(dot);
    if (lane == 0 && dot > 0.0f) total += dot;
  }
  if (lane == 0) {
    scores_out[static_cast<size_t>(b) * score_stride + p] = total * 0.08838834764831845f;
  }
}

// Fast GPU Top-512 Pool Selector using 2-pass exact threshold binary search in FP32!
// Grid: B, Block: 256
__global__ void QsaTop512PoolsKernel(const float* __restrict__ scores,    // [B, score_stride]
                                     int* __restrict__ out_pools,         // [B, 512]
                                     const int* __restrict__ d_pos0, int score_stride, int top_k_pools) {
  __shared__ float s_max[8];
  __shared__ float s_hi, s_lo, s_mid;
  __shared__ unsigned int s_cnt;
  __shared__ unsigned int s_write;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  int nv = ((*d_pos0) + b + 1) >> 2;
  const float* sc = scores + static_cast<size_t>(b) * score_stride;
  int* dst = out_pools + static_cast<size_t>(b) * top_k_pools;

  if (nv <= top_k_pools) {
    for (int i = tid; i < top_k_pools; i += blockDim.x) {
      dst[i] = (i < nv) ? i : -1;
    }
    return;
  }

  // 1. Find max score
  float mx = 0.0f;
  for (int i = tid; i < nv; i += blockDim.x) {
    mx = fmaxf(mx, sc[i]);
  }
  mx = WarpReduceMax(mx);
  if ((tid & 31) == 0) s_max[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_max[tid] : 0.0f;
    v = WarpReduceMax(v);
    if (tid == 0) {
      s_lo = 0.0f;
      s_hi = v + 1e-6f;
    }
  }
  __syncthreads();

  // 2. Binary search for threshold where count(sc > mid) >= top_k_pools (early-exits on exact match!)
  for (int iter = 0; iter < 20; ++iter) {
    if (tid == 0) {
      s_mid = 0.5f * (s_lo + s_hi);
      s_cnt = 0;
    }
    __syncthreads();
    float mid = s_mid;
    unsigned int c = 0;
    for (int i = tid; i < nv; i += blockDim.x) {
      if (sc[i] > mid) ++c;
    }
    c = static_cast<unsigned int>(WarpReduceSum(static_cast<float>(c)));
    if ((tid & 31) == 0 && c > 0) atomicAdd(&s_cnt, c);
    __syncthreads();
    int cnt_val = static_cast<int>(s_cnt);
    if (tid == 0) {
      if (cnt_val >= top_k_pools) {
        s_lo = mid;
      } else {
        s_hi = mid;
      }
    }
    __syncthreads();
    if (cnt_val == top_k_pools) break;
  }

  float thresh = s_lo;
  if (tid == 0) s_write = 0;
  __syncthreads();

  // 3a. Emit strictly greater than thresh
  for (int i = tid; i < nv; i += blockDim.x) {
    if (sc[i] > thresh) {
      unsigned int slot = atomicAdd(&s_write, 1u);
      if (static_cast<int>(slot) < top_k_pools) dst[slot] = i;
    }
  }
  __syncthreads();

  // 3b. Fill remaining ties (>= thresh - 1e-7 && <= thresh) up to top_k_pools
  if (static_cast<int>(s_write) < top_k_pools) {
    for (int i = tid; i < nv; i += blockDim.x) {
      if (sc[i] <= thresh && sc[i] >= thresh - 1e-5f) {
        unsigned int slot = atomicAdd(&s_write, 1u);
        if (static_cast<int>(slot) < top_k_pools) dst[slot] = i;
      }
    }
    __syncthreads();
  }
  // 3c. Safety fallback if float tie gaps left any unfilled slot
  if (static_cast<int>(s_write) < top_k_pools) {
    for (int i = nv - 1 - tid; i >= 0; i -= blockDim.x) {
      if (sc[i] < thresh - 1e-5f) {
        unsigned int slot = atomicAdd(&s_write, 1u);
        if (static_cast<int>(slot) < top_k_pools) dst[slot] = i;
      }
    }
  }
}

// Split-K Sparse (or Dense when nv <= 512) Q8_0 Flash-Attention for QSA (16 Q heads, 2 KV heads, D=256)!
// One CTA per (q_head, split, b) -> Grid: (n_heads, kAttnSplits, B), Block: 256 (1 thread per head_dim!)
// Each thread holds 1 element of Q[d] and 1 accumulator acc_v[d], reducing dot(Q, K) across 256 threads via shared memory!
// Because D = 256 == blockDim.x, every Q8_0 block (32 elems) maps to 1 exact warp! Zero bank conflicts!
__global__ void QsaSplitKQ8AttnKernel(const __half* __restrict__ q_in,          // [B, n_heads, 256]
                                      const uint8_t* __restrict__ k_cache_q8,   // [max_seq, n_kv_heads, 8*34]
                                      const uint8_t* __restrict__ v_cache_q8,   // [max_seq, n_kv_heads, 8*34]
                                      const int* __restrict__ sel_pools,        // [B, 512] or nullptr if dense
                                      float* __restrict__ part_out,             // [B, n_heads, kAttnSplits, 256]
                                      float* __restrict__ part_lse,             // [B, n_heads, kAttnSplits]
                                      int n_heads, int n_kv_heads, const int* __restrict__ d_pos0,
                                      int top_k_pools, float attn_scale) {
  __shared__ float s_dot[8];
  __shared__ float s_score;

  int qh = blockIdx.x;
  int split = blockIdx.y;
  int b = blockIdx.z;
  int d = threadIdx.x;   // 0..255
  int blk = d >> 5;      // 0..7
  int lane = d & 31;     // 0..31

  int gqa_ratio = n_heads / n_kv_heads;
  int kvh = qh / gqa_ratio;
  int pos = (*d_pos0) + b;
  int seq_len = pos + 1;
  int nv = seq_len >> 2;
  int n_tail = seq_len & 3;
  bool sparse = (sel_pools != nullptr && nv > top_k_pools);
  int n_items = sparse ? (top_k_pools * 4 + n_tail) : seq_len;

  int chunk = (n_items + kAttnSplits - 1) / kAttnSplits;
  int i0 = split * chunk;
  int i1 = min(n_items, i0 + chunk);

  size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh) * kAttnSplits + split;
  float* po = part_out + lse_idx * 256;

  if (i0 >= i1) {
    if (d == 0) part_lse[lse_idx] = -1e30f;
    po[d] = 0.0f;
    return;
  }

  float q_val = __half2float(q_in[(static_cast<size_t>(b) * n_heads + qh) * 256 + d]);
  const int* pools_b = sparse ? (sel_pools + static_cast<size_t>(b) * top_k_pools) : nullptr;
  size_t row_stride = static_cast<size_t>(n_kv_heads) * 8 * kQ8KvBytes;
  size_t head_off = static_cast<size_t>(kvh) * 8 * kQ8KvBytes + static_cast<size_t>(blk) * kQ8KvBytes;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc_v = 0.0f;
  int tail_base = nv * 4;

  for (int it = i0; it < i1; ++it) {
    int kv_pos;
    if (sparse) {
      if (it < top_k_pools * 4) {
        int pool_id = pools_b[it >> 2];
        if (pool_id < 0) continue;
        kv_pos = pool_id * 4 + (it & 3);
      } else {
        kv_pos = tail_base + (it - top_k_pools * 4);
      }
    } else {
      kv_pos = it;
    }

    const uint8_t* kp = k_cache_q8 + static_cast<size_t>(kv_pos) * row_stride + head_off;
    const uint8_t* vp = v_cache_q8 + static_cast<size_t>(kv_pos) * row_stride + head_off;

    float k_val = LoadQ8_0Elem(kp, lane);
    float prod = WarpReduceSum(q_val * k_val);
    if (lane == 0) s_dot[blk] = prod;
    __syncthreads();
    if (d < 32) {
      float s = (d < 8) ? s_dot[d] : 0.0f;
      s = WarpReduceSum(s);
      if (d == 0) s_score = s * attn_scale;
    }
    __syncthreads();

    float sc = s_score;
    float v_val = LoadQ8_0Elem(vp, lane);
    float new_max = fmaxf(m_max, sc);
    float exp_old = (m_max > -1e29f) ? expf(m_max - new_max) : 0.0f;
    float exp_cur = expf(sc - new_max);
    acc_v = acc_v * exp_old + exp_cur * v_val;
    l_sum = l_sum * exp_old + exp_cur;
    m_max = new_max;
  }

  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  po[d] = acc_v * inv_l;
  if (d == 0) {
    part_lse[lse_idx] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1e30f;
  }
}

// GQA-Grouped Split-K Q8_0 Flash-Attention for Prefill (B >= 8, gqa_ratio <= 8)!
// Reads K and V from Q8_0 cache ONCE per KV head for ALL gqa_ratio (8) Q heads simultaneously:
// 8x fewer Q8_0 KV reads and 8x fewer __syncthreads() barriers during 128K/440K prefill!
// Grid: (n_kv_heads, kAttnSplits, B), Block: 256 (= head_dim)
__global__ void QsaPrefillGqa8Q8AttnKernel(const __half* __restrict__ q_in,          // [B, n_heads, 256]
                                           const uint8_t* __restrict__ k_cache_q8,   // [max_seq, n_kv_heads, 8*34]
                                           const uint8_t* __restrict__ v_cache_q8,   // [max_seq, n_kv_heads, 8*34]
                                           const int* __restrict__ sel_pools,        // [B, 512] or nullptr if dense
                                           float* __restrict__ part_out,             // [B, n_heads, kAttnSplits, 256]
                                           float* __restrict__ part_lse,             // [B, n_heads, kAttnSplits]
                                           int n_heads, int n_kv_heads, const int* __restrict__ d_pos0,
                                           int top_k_pools, float attn_scale) {
  __shared__ float s_dot[8][8];
  __shared__ float s_scores[8];

  int kvh = blockIdx.x;
  int split = blockIdx.y;
  int b = blockIdx.z;
  int d = threadIdx.x;   // 0..255
  int blk = d >> 5;      // 0..7
  int lane = d & 31;     // 0..31

  int gqa = n_heads / n_kv_heads;  // <= 8 (8 for Qwen4-35B-A3B, 2 for synth)
  int qh0 = kvh * gqa;
  int pos = (*d_pos0) + b;
  int seq_len = pos + 1;
  int nv = seq_len >> 2;
  int n_tail = seq_len & 3;
  bool sparse = (sel_pools != nullptr && nv > top_k_pools);
  int n_items = sparse ? (top_k_pools * 4 + n_tail) : seq_len;

  int chunk = (n_items + kAttnSplits - 1) / kAttnSplits;
  int i0 = split * chunk;
  int i1 = min(n_items, i0 + chunk);

  if (i0 >= i1) {
    for (int g = 0; g < gqa; ++g) {
      size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + g) * kAttnSplits + split;
      if (d == 0) part_lse[lse_idx] = -1e30f;
      part_out[lse_idx * 256 + d] = 0.0f;
    }
    return;
  }

  float q_val[8];
  float m_max[8];
  float l_sum[8];
  float acc_v[8];
  #pragma unroll
  for (int g = 0; g < 8; ++g) {
    q_val[g] = (g < gqa) ? __half2float(q_in[(static_cast<size_t>(b) * n_heads + qh0 + g) * 256 + d]) : 0.0f;
    m_max[g] = -1e30f;
    l_sum[g] = 0.0f;
    acc_v[g] = 0.0f;
  }

  const int* pools_b = sparse ? (sel_pools + static_cast<size_t>(b) * top_k_pools) : nullptr;
  size_t row_stride = static_cast<size_t>(n_kv_heads) * 8 * kQ8KvBytes;
  size_t head_off = static_cast<size_t>(kvh) * 8 * kQ8KvBytes + static_cast<size_t>(blk) * kQ8KvBytes;
  int tail_base = nv * 4;

  for (int it = i0; it < i1; ++it) {
    int kv_pos;
    if (sparse) {
      if (it < top_k_pools * 4) {
        int pool_id = pools_b[it >> 2];
        if (pool_id < 0) continue;
        kv_pos = pool_id * 4 + (it & 3);
      } else {
        kv_pos = tail_base + (it - top_k_pools * 4);
      }
    } else {
      kv_pos = it;
    }

    const uint8_t* kp = k_cache_q8 + static_cast<size_t>(kv_pos) * row_stride + head_off;
    const uint8_t* vp = v_cache_q8 + static_cast<size_t>(kv_pos) * row_stride + head_off;

    float k_val = LoadQ8_0Elem(kp, lane);
    float v_val = LoadQ8_0Elem(vp, lane);

    for (int g = 0; g < gqa; ++g) {
      float prod = WarpReduceSum(q_val[g] * k_val);
      if (lane == 0) s_dot[g][blk] = prod;
    }
    __syncthreads();
    if (d < 64) {
      int g = d >> 3;
      int bi = d & 7;
      float s = (g < gqa) ? s_dot[g][bi] : 0.0f;
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      if (g < gqa && bi == 0) s_scores[g] = s * attn_scale;
    }
    __syncthreads();

    for (int g = 0; g < gqa; ++g) {
      float sc = s_scores[g];
      float new_max = fmaxf(m_max[g], sc);
      float exp_old = (m_max[g] > -1e29f) ? expf(m_max[g] - new_max) : 0.0f;
      float exp_cur = expf(sc - new_max);
      acc_v[g] = acc_v[g] * exp_old + exp_cur * v_val;
      l_sum[g] = l_sum[g] * exp_old + exp_cur;
      m_max[g] = new_max;
    }
  }

  for (int g = 0; g < gqa; ++g) {
    size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + g) * kAttnSplits + split;
    float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
    part_out[lse_idx * 256 + d] = acc_v[g] * inv_l;
    if (d == 0) {
      part_lse[lse_idx] = (l_sum[g] > 0.0f) ? (m_max[g] + logf(l_sum[g])) : -1e30f;
    }
  }
}

// Fused Split-K Reduce + QSA Sigmoid Output Gate + RHT-128 rotation (eliminates 10 Rht128 launches/token!)
// Grid: (n_heads, B), Block: 256 (two independent 128-element RHT-128 blocks per head!)
__global__ void QsaSplitKReduceGateRht128F16Kernel(const float* __restrict__ part_out,
                                                   const float* __restrict__ part_lse,
                                                   const __half* __restrict__ gate_in,
                                                   const int8_t* __restrict__ rht_signs,
                                                   __half* __restrict__ out_rot_f16,
                                                   int n_heads) {
  __shared__ float smem[2][4][32];
  int qh = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;  // 0..255
  size_t base = (static_cast<size_t>(b) * n_heads + qh) * kAttnSplits;

  float m_max = -1e30f;
  #pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    m_max = fmaxf(m_max, part_lse[base + s]);
  }
  float sum_w = 0.0f;
  float acc = 0.0f;
  #pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    float lse = part_lse[base + s];
    if (lse > -1e29f) {
      float w = expf(lse - m_max);
      sum_w += w;
      acc += w * part_out[(base + s) * 256 + d];
    }
  }
  float attn = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
  size_t out_idx = (static_cast<size_t>(b) * n_heads + qh) * 256 + d;
  float val = attn * Sigmoid(__half2float(gate_in[out_idx]));

  int half_id = d >> 7;        // 0 or 1
  int local_d = d & 127;       // 0..127
  int warp = local_d >> 5;     // 0..3
  int lane = local_d & 31;     // 0..31
  int col = qh * 256 + d;
  float v = val * static_cast<float>(__ldg(rht_signs + col));
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  smem[half_id][warp][lane] = v;
  __syncthreads();
  float a = smem[half_id][0][lane], bv = smem[half_id][1][lane];
  float c = smem[half_id][2][lane], dv = smem[half_id][3][lane];
  float ab = ((warp & 1) == 0) ? (a + bv) : (a - bv);
  float cd = ((warp & 1) == 0) ? (c + dv) : (c - dv);
  float res = ((warp & 2) == 0) ? (ab + cd) : (ab - cd);
  out_rot_f16[out_idx] = __float2half(res * 0.08838834764831845f);
}

// Split-K Reduce + QSA Sigmoid Output Gate: out[b, qh, d] = reduced_attn * sigmoid(gate[b, qh, d])
// Grid: (n_heads, B), Block: 256
__global__ void QsaSplitKReduceGateF16Kernel(const float* __restrict__ part_out,
                                             const float* __restrict__ part_lse,
                                             const __half* __restrict__ gate_in,
                                             __half* __restrict__ out_f16,
                                             int n_heads) {
  int qh = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
  size_t base = (static_cast<size_t>(b) * n_heads + qh) * kAttnSplits;

  float m_max = -1e30f;
  #pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    m_max = fmaxf(m_max, part_lse[base + s]);
  }
  float sum_w = 0.0f;
  float acc = 0.0f;
  #pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    float lse = part_lse[base + s];
    if (lse > -1e29f) {
      float w = expf(lse - m_max);
      sum_w += w;
      acc += w * part_out[(base + s) * 256 + d];
    }
  }
  float attn = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
  size_t out_idx = (static_cast<size_t>(b) * n_heads + qh) * 256 + d;
  float g = Sigmoid(__half2float(gate_in[out_idx]));
  out_f16[out_idx] = __float2half(attn * g);
}

// ========================== 6. BATCHED TOP-8 MOE (256 EXPERTS) ==========================

// Fast Router Top-K Softmax + Shared Expert scalar sigmoid gate consuming coalesced router_logits [B, E]!
// Grid: B, Block: 256
__global__ void Qwen4RouterTopKAndShGateKernel(const __half* __restrict__ cur,             // [B, H]
                                               const float* __restrict__ router_logits,    // [B, E]
                                               const __half* __restrict__ shexp_gate_w,    // [H]
                                               int* __restrict__ out_ids,                  // [B, kTopK]
                                               float* __restrict__ out_weights,            // [B, kTopK]
                                               float* __restrict__ out_sh_sig,             // [B]
                                               int H, int E, float exp_w_scale) {
  __shared__ float s_logits[256];
  __shared__ float s_warp[8];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const __half* xb = cur + static_cast<size_t>(b) * H;

  // Shared expert scalar gate dot product (collaborative across 256 threads)
  float sh_dot = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    sh_dot += __half2float(xb[i]) * __half2float(shexp_gate_w[i]);
  }
  sh_dot = WarpReduceSum(sh_dot);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sh_dot;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) out_sh_sig[b] = Sigmoid(v);
  }

  if (tid < E) {
    s_logits[tid] = router_logits[static_cast<size_t>(b) * E + tid];
  }
  __syncthreads();

  if (tid == 0) {
    float mx = -1e30f;
    for (int e = 0; e < E; ++e) mx = fmaxf(mx, s_logits[e]);
    float sum_exp = 0.0f;
    for (int e = 0; e < E; ++e) {
      s_logits[e] = expf(s_logits[e] - mx);
      sum_exp += s_logits[e];
    }
    float inv_sum = 1.0f / sum_exp;
    for (int e = 0; e < E; ++e) s_logits[e] *= inv_sum;

    int best_id[kTopK];
    float best_p[kTopK];
    float top_sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
      int bi = 0;
      float bp = -1.0f;
      for (int e = 0; e < E; ++e) {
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
    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(kTopK));
    float sc = (exp_w_scale > 0.0f) ? (inv_top * exp_w_scale) : inv_top;
    for (int k = 0; k < kTopK; ++k) {
      out_ids[b * kTopK + k] = best_id[k];
      out_weights[b * kTopK + k] = best_p[k] * sc;
    }
  }
}

__device__ __forceinline__ void Decode4WeightsU8(uint8_t b0, uint8_t b1, uint8_t b2, int prefix, float sc,
                                                 float& w0, float& w1, float& w2, float& w3) {
  if (prefix == 1) {
    w0 = static_cast<float>((static_cast<int>((b0 >> 0) & 3) << 1) - 3) * sc;
    w1 = static_cast<float>((static_cast<int>((b0 >> 2) & 3) << 1) - 3) * sc;
    w2 = static_cast<float>((static_cast<int>((b0 >> 4) & 3) << 1) - 3) * sc;
    w3 = static_cast<float>((static_cast<int>((b0 >> 6) & 3) << 1) - 3) * sc;
  } else if (prefix == 2) {
    float s = 0.25f * sc;
    w0 = static_cast<float>(((static_cast<int>((b0 >> 0) & 3) << 2) | static_cast<int>((b1 >> 0) & 3)) * 2 - 15) * s;
    w1 = static_cast<float>(((static_cast<int>((b0 >> 2) & 3) << 2) | static_cast<int>((b1 >> 2) & 3)) * 2 - 15) * s;
    w2 = static_cast<float>(((static_cast<int>((b0 >> 4) & 3) << 2) | static_cast<int>((b1 >> 4) & 3)) * 2 - 15) * s;
    w3 = static_cast<float>(((static_cast<int>((b0 >> 6) & 3) << 2) | static_cast<int>((b1 >> 6) & 3)) * 2 - 15) * s;
  } else {
    float s = 0.0625f * sc;
    w0 = static_cast<float>(((static_cast<int>((b0 >> 0) & 3) << 4) | (static_cast<int>((b1 >> 0) & 3) << 2) | static_cast<int>((b2 >> 0) & 3)) * 2 - 63) * s;
    w1 = static_cast<float>(((static_cast<int>((b0 >> 2) & 3) << 4) | (static_cast<int>((b1 >> 2) & 3) << 2) | static_cast<int>((b2 >> 2) & 3)) * 2 - 63) * s;
    w2 = static_cast<float>(((static_cast<int>((b0 >> 4) & 3) << 4) | (static_cast<int>((b1 >> 4) & 3) << 2) | static_cast<int>((b2 >> 4) & 3)) * 2 - 63) * s;
    w3 = static_cast<float>(((static_cast<int>((b0 >> 6) & 3) << 4) | (static_cast<int>((b1 >> 6) & 3) << 2) | static_cast<int>((b2 >> 6) & 3)) * 2 - 63) * s;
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

// Batched Top-8 MoE Fused Gate + Up + SiLU: Grid = ((I + 3)/4, kTopK, B), Block = 128
__global__ void MoeBatchTop8GateUpSiluF16Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                int layer_base_gid,
                                                const int* __restrict__ d_top8_ids,  // [B, kTopK]
                                                const __half* __restrict__ x_rot,    // [B, H]
                                                __half* __restrict__ exp_mid,        // [B, kTopK, I]
                                                int exp_inter, int hidden) {
  int k = blockIdx.y;
  int b = blockIdx.z;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  int eid = d_top8_ids[b * kTopK + k];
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

  const __half* xb = x_rot + static_cast<size_t>(b) * hidden;
  float acc_g = 0.0f;
  float acc_u = 0.0f;

  // Coalesced 4-byte uint32 loads when nb % 4 == 0 (hidden=2048 -> nb=16: 2x faster on RTX 4090!)
  if ((nb & 3) == 0) {
    const uint32_t* g_s0_u32 = reinterpret_cast<const uint32_t*>(g_s0 + static_cast<size_t>(row) * row_packed);
    const uint32_t* u_s0_u32 = reinterpret_cast<const uint32_t*>(u_s0 + static_cast<size_t>(row) * row_packed);
    const uint32_t* g_s1_u32 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(g_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint32_t* u_s1_u32 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(u_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint32_t* g_s2_u32 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(g_s2 + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint32_t* u_s2_u32 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(u_s2 + static_cast<size_t>(row) * row_packed) : nullptr;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t gw0 = g_s0_u32[b0 * 8 + lane];
      uint32_t uw0 = u_s0_u32[b0 * 8 + lane];
      uint32_t gw1 = (prefix >= 2) ? g_s1_u32[b0 * 8 + lane] : 0u;
      uint32_t uw1 = (prefix >= 2) ? u_s1_u32[b0 * 8 + lane] : 0u;
      uint32_t gw2 = (prefix >= 3) ? g_s2_u32[b0 * 8 + lane] : 0u;
      uint32_t uw2 = (prefix >= 3) ? u_s2_u32[b0 * 8 + lane] : 0u;

      float gs_lane = (lane < 4) ? __half2float(__ushort_as_half(g_sc[row * nb + b0 + lane])) : 0.0f;
      float us_lane = (lane < 4) ? __half2float(__ushort_as_half(u_sc[row * nb + b0 + lane])) : 0.0f;
      int sub_b = lane >> 3;
      float gs = __shfl_sync(0xffffffffu, gs_lane, sub_b);
      float us = __shfl_sync(0xffffffffu, us_lane, sub_b);

      int col_base = b0 * 128 + lane * 16;
      const __half* xp = xb + col_base;
      float g_sum = 0.0f, u_sum = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4));
        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4 + 2));
        g_sum += DecodeDot4U8((gw0 >> (j * 8)) & 0xff, (gw1 >> (j * 8)) & 0xff, (gw2 >> (j * 8)) & 0xff,
                              prefix, x01.x, x01.y, x23.x, x23.y);
        u_sum += DecodeDot4U8((uw0 >> (j * 8)) & 0xff, (uw1 >> (j * 8)) & 0xff, (uw2 >> (j * 8)) & 0xff,
                              prefix, x01.x, x01.y, x23.x, x23.y);
      }
      acc_g += g_sum * gs;
      acc_u += u_sum * us;
    }
  } else {
    for (int b0 = 0; b0 < nb; ++b0) {
      float gs = __half2float(__ushort_as_half(g_sc[row * nb + b0]));
      float us = __half2float(__ushort_as_half(u_sc[row * nb + b0]));
      uint8_t gb0 = g_s0[static_cast<size_t>(row) * row_packed + b0 * 32 + lane];
      uint8_t ub0 = u_s0[static_cast<size_t>(row) * row_packed + b0 * 32 + lane];
      uint8_t gb1 = (prefix >= 2) ? g_s1[static_cast<size_t>(row) * row_packed + b0 * 32 + lane] : 0;
      uint8_t ub1 = (prefix >= 2) ? u_s1[static_cast<size_t>(row) * row_packed + b0 * 32 + lane] : 0;
      uint8_t gb2 = (prefix >= 3) ? g_s2[static_cast<size_t>(row) * row_packed + b0 * 32 + lane] : 0;
      uint8_t ub2 = (prefix >= 3) ? u_s2[static_cast<size_t>(row) * row_packed + b0 * 32 + lane] : 0;
      int col = b0 * 128 + lane * 4;
      float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
      float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
      acc_g += DecodeDot4U8(gb0, gb1, gb2, prefix, x01.x, x01.y, x23.x, x23.y) * gs;
      acc_u += DecodeDot4U8(ub0, ub1, ub2, prefix, x01.x, x01.y, x23.x, x23.y) * us;
    }
  }

  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    exp_mid[(static_cast<size_t>(b) * kTopK + k) * exp_inter + row] = __float2half(Silu(acc_g) * acc_u);
  }
}

// Batched Top-8 MoE Down Weighted Sum -> writes ffn_out [B, H] FP16 (overwrite, before shared expert add)
// Grid = ((H + 3)/4, B), Block = 128
__global__ void MoeBatchTop8DownF16Kernel(const DevExpertDesc* __restrict__ exp_table,
                                          int layer_base_gid,
                                          const int* __restrict__ d_top8_ids,      // [B, kTopK]
                                          const float* __restrict__ d_top8_w,      // [B, kTopK]
                                          const __half* __restrict__ exp_mid_rot,  // [B, kTopK, I]
                                          __half* __restrict__ ffn_out,            // [B, H]
                                          int hidden, int exp_inter) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b = blockIdx.y;
  if (row >= hidden) return;

  int nb = exp_inter >> 7;
  int row_packed = exp_inter >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  float total_out = 0.0f;
  for (int k = 0; k < kTopK; ++k) {
    int eid = d_top8_ids[b * kTopK + k];
    float w_k = d_top8_w[b * kTopK + k];
    DevExpertDesc desc = exp_table[layer_base_gid + eid];
    int prefix = desc.prefix;

    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
    const uint8_t*  d_s0 = desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes;
    const uint8_t*  d_s1 = (prefix >= 2) ? (desc.s1_pay + 2 * g_st_bytes) : nullptr;
    const uint8_t*  d_s2 = (prefix >= 3) ? (desc.s2_pay + 2 * g_st_bytes) : nullptr;

    const __half* xk = exp_mid_rot + (static_cast<size_t>(b) * kTopK + k) * exp_inter;
    const uint8_t* r_s0 = d_s0 + static_cast<size_t>(row) * row_packed;
    const uint8_t* r_s1 = (prefix >= 2) ? (d_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint8_t* r_s2 = (prefix >= 3) ? (d_s2 + static_cast<size_t>(row) * row_packed) : nullptr;

    float acc_k = 0.0f;
    if ((nb & 3) == 0) {
      const uint32_t* r0_u32 = reinterpret_cast<const uint32_t*>(r_s0);
      const uint32_t* r1_u32 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(r_s1) : nullptr;
      const uint32_t* r2_u32 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(r_s2) : nullptr;
      int sub_b = lane >> 3;
      for (int b0 = 0; b0 < nb; b0 += 4) {
        uint32_t w0 = r0_u32[b0 * 8 + lane];
        uint32_t w1 = (prefix >= 2) ? r1_u32[b0 * 8 + lane] : 0u;
        uint32_t w2 = (prefix >= 3) ? r2_u32[b0 * 8 + lane] : 0u;
        float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(d_sc[row * nb + b0 + lane])) : 0.0f;
        float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
        const __half* xp = xk + b0 * 128 + lane * 16;
        float sum4 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4));
          float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4 + 2));
          sum4 += DecodeDot4U8((w0 >> (j * 8)) & 0xff, (w1 >> (j * 8)) & 0xff, (w2 >> (j * 8)) & 0xff,
                               prefix, x01.x, x01.y, x23.x, x23.y);
        }
        acc_k += sum4 * sc;
      }
    } else {
      for (int gb = 0; gb < nb; ++gb) {
        float sc = __half2float(__ushort_as_half(d_sc[row * nb + gb]));
        uint8_t b0 = r_s0[gb * 32 + lane];
        uint8_t b1 = (prefix >= 2) ? r_s1[gb * 32 + lane] : 0;
        uint8_t b2 = (prefix >= 3) ? r_s2[gb * 32 + lane] : 0;
        int col = gb * 128 + lane * 4;
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xk + col));
        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xk + col + 2));
        acc_k += DecodeDot4U8(b0, b1, b2, prefix, x01.x, x01.y, x23.x, x23.y) * sc;
      }
    }
    acc_k = WarpReduceSum(acc_k);
    if (lane == 0) total_out += w_k * acc_k;
  }

  if (lane == 0) {
    ffn_out[static_cast<size_t>(b) * hidden + row] = __float2half(total_out);
  }
}

// ========================== 6b. GROUPED TILE-8 MOE PREFILL (5x HBM WEIGHT REUSE!) ==========================

struct MoeWorkItem {
  int eid;
  int start;
  int len;  // 1..8
};

// Build expert-grouped work list for B*kTopK assignments (E <= 256) in a single 1-block launch!
// Grid: 1, Block: 256
__global__ void MoeBuildGroupedWorkKernel(const int* __restrict__ d_top8_ids,  // [B * kTopK]
                                          int B, int E,
                                          int* __restrict__ sorted_bk,         // [B * kTopK]
                                          MoeWorkItem* __restrict__ work_out,  // [B * kTopK]
                                          int* __restrict__ n_work_out) {
  __shared__ int s_cnt[256];
  __shared__ int s_off[256];
  __shared__ int s_cur[256];
  __shared__ int s_wcnt;

  int tid = threadIdx.x;
  int N = B * kTopK;
  s_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < N; i += blockDim.x) {
    int e = d_top8_ids[i];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int acc = 0;
    for (int e = 0; e < E; ++e) {
      s_off[e] = acc;
      s_cur[e] = acc;
      acc += s_cnt[e];
    }
    s_wcnt = 0;
  }
  __syncthreads();

  for (int i = tid; i < N; i += blockDim.x) {
    int e = d_top8_ids[i];
    if (e >= 0 && e < E) {
      int pos = atomicAdd(&s_cur[e], 1);
      sorted_bk[pos] = i;  // i = b * kTopK + k
    }
  }
  __syncthreads();

  // Emit Tile-8 work chunks per active expert
  if (tid < E) {
    int c = s_cnt[tid];
    int base = s_off[tid];
    for (int st = 0; st < c; st += 8) {
      int widx = atomicAdd(&s_wcnt, 1);
      work_out[widx] = MoeWorkItem{tid, base + st, min(8, c - st)};
    }
  }
  __syncthreads();
  if (tid == 0) *n_work_out = s_wcnt;
}

// Grouped Tile-8 Gate + Up + SiLU: reads each active expert's gate & up ONCE for up to 8 tokens!
// Grid: ((exp_inter + 3) / 4, max_work_items), Block: 128
__global__ void MoeGroupedGateUpSiluTile8F16Kernel(const DevExpertDesc* __restrict__ exp_table,
                                                   int layer_base_gid,
                                                   const MoeWorkItem* __restrict__ work_items,
                                                   const int* __restrict__ n_work_ptr,
                                                   const int* __restrict__ sorted_bk,
                                                   const __half* __restrict__ x_rot,   // [B, H]
                                                   __half* __restrict__ exp_mid,       // [B * kTopK, I]
                                                   int exp_inter, int hidden) {
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  MoeWorkItem w = work_items[wid];
  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint8_t*  g_s0 = desc.s0_pay + g_sc_bytes;
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint8_t*  u_s0 = desc.s0_pay + 2 * g_sc_bytes + g_st_bytes;
  const uint8_t*  g_s1 = (prefix >= 2) ? desc.s1_pay : nullptr;
  const uint8_t*  u_s1 = (prefix >= 2) ? (desc.s1_pay + g_st_bytes) : nullptr;
  const uint8_t*  g_s2 = (prefix >= 3) ? desc.s2_pay : nullptr;
  const uint8_t*  u_s2 = (prefix >= 3) ? (desc.s2_pay + g_st_bytes) : nullptr;

  int bks[8];
  int bs[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      int bk = sorted_bk[w.start + t];
      bks[t] = bk;
      bs[t] = bk / kTopK;
    } else {
      bks[t] = 0;
      bs[t] = 0;
    }
  }

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* rg0 = g_s0 + static_cast<size_t>(row) * row_packed;
  const uint8_t* ru0 = u_s0 + static_cast<size_t>(row) * row_packed;
  const uint8_t* rg1 = (prefix >= 2) ? (g_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint8_t* ru1 = (prefix >= 2) ? (u_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint8_t* rg2 = (prefix >= 3) ? (g_s2 + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint8_t* ru2 = (prefix >= 3) ? (u_s2 + static_cast<size_t>(row) * row_packed) : nullptr;

  if ((nb & 3) == 0) {
    const uint32_t* rg0_u = reinterpret_cast<const uint32_t*>(rg0);
    const uint32_t* ru0_u = reinterpret_cast<const uint32_t*>(ru0);
    const uint32_t* rg1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(rg1) : nullptr;
    const uint32_t* ru1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(ru1) : nullptr;
    const uint32_t* rg2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(rg2) : nullptr;
    const uint32_t* ru2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(ru2) : nullptr;
    int sub_b = lane >> 3;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t gw0 = rg0_u[b0 * 8 + lane];
      uint32_t uw0 = ru0_u[b0 * 8 + lane];
      uint32_t gw1 = (prefix >= 2) ? rg1_u[b0 * 8 + lane] : 0u;
      uint32_t uw1 = (prefix >= 2) ? ru1_u[b0 * 8 + lane] : 0u;
      uint32_t gw2 = (prefix >= 3) ? rg2_u[b0 * 8 + lane] : 0u;
      uint32_t uw2 = (prefix >= 3) ? ru2_u[b0 * 8 + lane] : 0u;
      float gs_lane = (lane < 4) ? __half2float(__ushort_as_half(g_sc[row * nb + b0 + lane])) : 0.0f;
      float us_lane = (lane < 4) ? __half2float(__ushort_as_half(u_sc[row * nb + b0 + lane])) : 0.0f;
      float gs = __shfl_sync(0xffffffffu, gs_lane, sub_b);
      float us = __shfl_sync(0xffffffffu, us_lane, sub_b);
      int col_base = b0 * 128 + lane * 16;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        Decode4WeightsU8((gw0 >> (j * 8)) & 0xff, (gw1 >> (j * 8)) & 0xff, (gw2 >> (j * 8)) & 0xff,
                         prefix, gs, wg0, wg1, wg2, wg3);
        Decode4WeightsU8((uw0 >> (j * 8)) & 0xff, (uw1 >> (j * 8)) & 0xff, (uw2 >> (j * 8)) & 0xff,
                         prefix, us, wu0, wu1, wu2, wu3);
        int col = col_base + j * 4;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < w.len) {
            const __half* xp = x_rot + static_cast<size_t>(bs[t]) * hidden + col;
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xp));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xp + 2));
            acc_g[t] += wg0 * x01.x + wg1 * x01.y + wg2 * x23.x + wg3 * x23.y;
            acc_u[t] += wu0 * x01.x + wu1 * x01.y + wu2 * x23.x + wu3 * x23.y;
          }
        }
      }
    }
  } else {
    for (int gb = 0; gb < nb; ++gb) {
      float gs = __half2float(__ushort_as_half(g_sc[row * nb + gb]));
      float us = __half2float(__ushort_as_half(u_sc[row * nb + gb]));
      uint8_t gb0 = rg0[gb * 32 + lane];
      uint8_t ub0 = ru0[gb * 32 + lane];
      uint8_t gb1 = (prefix >= 2) ? rg1[gb * 32 + lane] : 0;
      uint8_t ub1 = (prefix >= 2) ? ru1[gb * 32 + lane] : 0;
      uint8_t gb2 = (prefix >= 3) ? rg2[gb * 32 + lane] : 0;
      uint8_t ub2 = (prefix >= 3) ? ru2[gb * 32 + lane] : 0;
      float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
      Decode4WeightsU8(gb0, gb1, gb2, prefix, gs, wg0, wg1, wg2, wg3);
      Decode4WeightsU8(ub0, ub1, ub2, prefix, us, wu0, wu1, wu2, wu3);
      int col = gb * 128 + lane * 4;
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < w.len) {
          const __half* xp = x_rot + static_cast<size_t>(bs[t]) * hidden + col;
          float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xp));
          float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xp + 2));
          acc_g[t] += wg0 * x01.x + wg1 * x01.y + wg2 * x23.x + wg3 * x23.y;
          acc_u[t] += wu0 * x01.x + wu1 * x01.y + wu2 * x23.x + wu3 * x23.y;
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      float sg = WarpReduceSum(acc_g[t]);
      float su = WarpReduceSum(acc_u[t]);
      if (lane == 0) {
        exp_mid[static_cast<size_t>(bks[t]) * exp_inter + row] = __float2half(Silu(sg) * su);
      }
    }
  }
}

// Grouped Tile-8 Down: reads each active expert's down ONCE for up to 8 tokens, atomicAdd into FP32 ffn_out_f32!
// Grid: ((hidden + 3) / 4, max_work_items), Block: 128
__global__ void MoeGroupedDownTile8F32AccumKernel(const DevExpertDesc* __restrict__ exp_table,
                                                  int layer_base_gid,
                                                  const MoeWorkItem* __restrict__ work_items,
                                                  const int* __restrict__ n_work_ptr,
                                                  const int* __restrict__ sorted_bk,
                                                  const float* __restrict__ d_top8_w,      // [B * kTopK]
                                                  const __half* __restrict__ exp_mid_rot,  // [B * kTopK, I]
                                                  float* __restrict__ ffn_out_f32,         // [B, H]
                                                  int hidden, int exp_inter) {
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= hidden) return;

  MoeWorkItem w = work_items[wid];
  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  int nb = exp_inter >> 7;
  int row_packed = exp_inter >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
  const uint8_t*  d_s0 = desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes;
  const uint8_t*  d_s1 = (prefix >= 2) ? (desc.s1_pay + 2 * g_st_bytes) : nullptr;
  const uint8_t*  d_s2 = (prefix >= 3) ? (desc.s2_pay + 2 * g_st_bytes) : nullptr;

  int bks[8];
  int bs[8];
  float ws[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      int bk = sorted_bk[w.start + t];
      bks[t] = bk;
      bs[t] = bk / kTopK;
      ws[t] = d_top8_w[bk];
    } else {
      bks[t] = 0; bs[t] = 0; ws[t] = 0.f;
    }
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint8_t* r_s0 = d_s0 + static_cast<size_t>(row) * row_packed;
  const uint8_t* r_s1 = (prefix >= 2) ? (d_s1 + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint8_t* r_s2 = (prefix >= 3) ? (d_s2 + static_cast<size_t>(row) * row_packed) : nullptr;

  if ((nb & 3) == 0) {
    const uint32_t* r0_u = reinterpret_cast<const uint32_t*>(r_s0);
    const uint32_t* r1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(r_s1) : nullptr;
    const uint32_t* r2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(r_s2) : nullptr;
    int sub_b = lane >> 3;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t dw0 = r0_u[b0 * 8 + lane];
      uint32_t dw1 = (prefix >= 2) ? r1_u[b0 * 8 + lane] : 0u;
      uint32_t dw2 = (prefix >= 3) ? r2_u[b0 * 8 + lane] : 0u;
      float sc_lane = (lane < 4) ? __half2float(__ushort_as_half(d_sc[row * nb + b0 + lane])) : 0.0f;
      float sc = __shfl_sync(0xffffffffu, sc_lane, sub_b);
      int col_base = b0 * 128 + lane * 16;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float wd0, wd1, wd2, wd3;
        Decode4WeightsU8((dw0 >> (j * 8)) & 0xff, (dw1 >> (j * 8)) & 0xff, (dw2 >> (j * 8)) & 0xff,
                         prefix, sc, wd0, wd1, wd2, wd3);
        int col = col_base + j * 4;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < w.len) {
            const __half* xk = exp_mid_rot + static_cast<size_t>(bks[t]) * exp_inter + col;
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xk));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xk + 2));
            acc[t] += wd0 * x01.x + wd1 * x01.y + wd2 * x23.x + wd3 * x23.y;
          }
        }
      }
    }
  } else {
    for (int gb = 0; gb < nb; ++gb) {
      float sc = __half2float(__ushort_as_half(d_sc[row * nb + gb]));
      uint8_t b0 = r_s0[gb * 32 + lane];
      uint8_t b1 = (prefix >= 2) ? r_s1[gb * 32 + lane] : 0;
      uint8_t b2 = (prefix >= 3) ? r_s2[gb * 32 + lane] : 0;
      float wd0, wd1, wd2, wd3;
      Decode4WeightsU8(b0, b1, b2, prefix, sc, wd0, wd1, wd2, wd3);
      int col = gb * 128 + lane * 4;
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < w.len) {
          const __half* xk = exp_mid_rot + static_cast<size_t>(bks[t]) * exp_inter + col;
          float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xk));
          float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xk + 2));
          acc[t] += wd0 * x01.x + wd1 * x01.y + wd2 * x23.x + wd3 * x23.y;
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        atomicAdd(&ffn_out_f32[static_cast<size_t>(bs[t]) * hidden + row], ws[t] * sum);
      }
    }
  }
}

__global__ void CastF32ToF16Kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

// ========================== 7. MTP (blk.40) + ARGMAX / NLL ==========================

// MTP input prep:
//   e_norm [H] = RMSNorm(tok_embd [H], nextn_enorm [H])
//   h_norm [hc*H] = ONE RMSNorm over whole hc*H vector res_hc with nextn_hnorm [hc*H]!
//   eh_in [hc, 2*H] FP16 where row s = [e_norm | h_norm[s*H .. (s+1)*H]]
// Grid: 1, Block: 256
__global__ void MtpPrepEhInputKernel(const __half* __restrict__ tok_embd,      // [H]
                                     const float* __restrict__ h_in,           // [hc * H]
                                     const float* __restrict__ enorm_w,        // [H]
                                     const float* __restrict__ hnorm_w,        // [hc * H]
                                     __half* __restrict__ eh_in_out,           // [hc, 2 * H]
                                     int hc, int H, float eps) {
  __shared__ float s_w1[8], s_w2[8];
  __shared__ float s_inv_e, s_inv_h;
  int tid = threadIdx.x;
  int hc_dim = hc * H;

  float sq_e = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = __half2float(tok_embd[d]);
    sq_e += v * v;
  }
  float sq_h = 0.0f;
  for (int d = tid; d < hc_dim; d += blockDim.x) {
    float v = h_in[d];
    sq_h += v * v;
  }
  sq_e = WarpReduceSum(sq_e);
  sq_h = WarpReduceSum(sq_h);
  if ((tid & 31) == 0) {
    s_w1[tid >> 5] = sq_e;
    s_w2[tid >> 5] = sq_h;
  }
  __syncthreads();
  if (tid < 32) {
    float ve = (tid < 8) ? s_w1[tid] : 0.0f;
    float vh = (tid < 8) ? s_w2[tid] : 0.0f;
    ve = WarpReduceSum(ve);
    vh = WarpReduceSum(vh);
    if (tid == 0) {
      s_inv_e = rsqrtf(ve / static_cast<float>(H) + eps);
      s_inv_h = rsqrtf(vh / static_cast<float>(hc_dim) + eps);
    }
  }
  __syncthreads();

  float inv_e = s_inv_e, inv_h = s_inv_h;
  for (int s = 0; s < hc; ++s) {
    __half* dst = eh_in_out + static_cast<size_t>(s) * (2 * H);
    for (int d = tid; d < H; d += blockDim.x) {
      dst[d] = __float2half(__half2float(tok_embd[d]) * inv_e * enorm_w[d]);
      dst[H + d] = __float2half(h_in[s * H + d] * inv_h * hnorm_w[s * H + d]);
    }
  }
}

// Batched MTP input prep (for 1000x faster batched MTP KV priming during 128K-450K prefill!):
// Grid: B, Block: 256
__global__ void MtpPrepEhInputBatchKernel(const __half* __restrict__ tok_embd,      // [B, H]
                                          const float* __restrict__ h_in,           // [B, hc * H]
                                          const float* __restrict__ enorm_w,        // [H]
                                          const float* __restrict__ hnorm_w,        // [hc * H]
                                          __half* __restrict__ eh_in_out,           // [B * hc, 2 * H]
                                          int hc, int H, float eps) {
  __shared__ float s_w1[8], s_w2[8];
  __shared__ float s_inv_e, s_inv_h;
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int hc_dim = hc * H;
  const __half* eb = tok_embd + static_cast<size_t>(b) * H;
  const float* hb = h_in + static_cast<size_t>(b) * hc_dim;

  float sq_e = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    float v = __half2float(eb[d]);
    sq_e += v * v;
  }
  float sq_h = 0.0f;
  for (int d = tid; d < hc_dim; d += blockDim.x) {
    float v = hb[d];
    sq_h += v * v;
  }
  sq_e = WarpReduceSum(sq_e);
  sq_h = WarpReduceSum(sq_h);
  if ((tid & 31) == 0) {
    s_w1[tid >> 5] = sq_e;
    s_w2[tid >> 5] = sq_h;
  }
  __syncthreads();
  if (tid < 32) {
    float ve = (tid < 8) ? s_w1[tid] : 0.0f;
    float vh = (tid < 8) ? s_w2[tid] : 0.0f;
    ve = WarpReduceSum(ve);
    vh = WarpReduceSum(vh);
    if (tid == 0) {
      s_inv_e = rsqrtf(ve / static_cast<float>(H) + eps);
      s_inv_h = rsqrtf(vh / static_cast<float>(hc_dim) + eps);
    }
  }
  __syncthreads();

  float inv_e = s_inv_e, inv_h = s_inv_h;
  for (int s = 0; s < hc; ++s) {
    __half* dst = eh_in_out + (static_cast<size_t>(b) * hc + s) * (2 * H);
    for (int d = tid; d < H; d += blockDim.x) {
      dst[d] = __float2half(__half2float(eb[d]) * inv_e * enorm_w[d]);
      dst[H + d] = __float2half(hb[s * H + d] * inv_h * hnorm_w[s * H + d]);
    }
  }
}

// Single-launch speculative snapshot restore (replaces 61 separate cudaMemcpyAsync calls on WDDM!)
// Grid: (n_lin * 4 + 1), Block: 256
__global__ void RestoreSpecSnapsKernel(float* __restrict__ d_gdn_state,
                                       const float* __restrict__ d_gdn_state_snaps,
                                       float* __restrict__ d_gdn_conv,
                                       const float* __restrict__ d_gdn_conv_snaps,
                                       float* __restrict__ d_ple_hist,
                                       const float* __restrict__ d_ple_hist_snaps,
                                       int n_lin, int max_spec_verify, int snap_idx,
                                       size_t state_elems, size_t conv_elems, size_t ple_elems) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int stride = blockDim.x;
  if (bid < n_lin * 4) {
    int li = bid >> 2;
    int sub = bid & 3;
    float* s_dst = d_gdn_state + static_cast<size_t>(li) * state_elems;
    const float* s_src = d_gdn_state_snaps + (static_cast<size_t>(li) * max_spec_verify + snap_idx) * state_elems;
    size_t chunk = (state_elems + 3) >> 2;
    size_t i0 = static_cast<size_t>(sub) * chunk;
    size_t i1 = min(state_elems, i0 + chunk);
    for (size_t i = i0 + tid; i < i1; i += stride) s_dst[i] = s_src[i];
    if (sub == 0) {
      float* c_dst = d_gdn_conv + static_cast<size_t>(li) * conv_elems;
      const float* c_src = d_gdn_conv_snaps + (static_cast<size_t>(li) * max_spec_verify + snap_idx) * conv_elems;
      for (size_t i = tid; i < conv_elems; i += stride) c_dst[i] = c_src[i];
    }
  } else if (d_ple_hist != nullptr && d_ple_hist_snaps != nullptr) {
    const float* p_src = d_ple_hist_snaps + static_cast<size_t>(snap_idx) * ple_elems;
    for (size_t i = tid; i < ple_elems; i += stride) d_ple_hist[i] = p_src[i];
  }
}

// Batched Argmax over FP16 logits [B, V] -> out_toks [B]
// Grid: B, Block: 256
__global__ void ArgmaxBatchF16Kernel(const __half* __restrict__ logits, int V, int* __restrict__ out_toks) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const __half* row = logits + static_cast<size_t>(b) * V;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = tid; i < V; i += blockDim.x) {
    float v = __half2float(row[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride && s_val[tid + stride] > s_val[tid]) {
      s_val[tid] = s_val[tid + stride];
      s_idx[tid] = s_idx[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) out_toks[b] = s_idx[0];
}

__global__ void TargetNllF16Kernel(const __half* __restrict__ logits, int V, int target_id, float* __restrict__ out_nll) {
  __shared__ float s_val[256];
  int tid = threadIdx.x;
  float mx = -1e30f;
  for (int i = tid; i < V; i += blockDim.x) {
    float v = __half2float(logits[i]);
    if (v > mx) mx = v;
  }
  s_val[tid] = mx;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_val[tid] = fmaxf(s_val[tid], s_val[tid + stride]);
    __syncthreads();
  }
  float max_v = s_val[0];
  __syncthreads();

  float sum_exp = 0.0f;
  for (int i = tid; i < V; i += blockDim.x) {
    sum_exp += expf(__half2float(logits[i]) - max_v);
  }
  s_val[tid] = sum_exp;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_val[tid] += s_val[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    float lse = max_v + logf(s_val[0]);
    float tgt = __half2float(logits[target_id]);
    *out_nll = lse - tgt;
  }
}

}  // namespace harpq::qwen4
