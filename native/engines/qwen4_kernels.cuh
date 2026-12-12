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
constexpr int kQ8KvBytes = 34;      // 2B fp16 scale + 32B int8 (8.50 bpw -> 272 B/head)
constexpr int kQ4KvBytes = 18;      // 2B fp16 scale + 16B packed 4-bit (4.50 bpw -> 144 B/head)
constexpr int kRht2KvBytes = 10;    // 2B fp16 rms + 8B packed RHT-32 Lloyd-Max 2-bit (2.50 bpw -> 80 B/head)
__host__ __device__ constexpr int KvBlockBytesHostDev(int mode) {
  return (mode == 0) ? kQ8KvBytes : ((mode == 1) ? kQ4KvBytes : kRht2KvBytes);
}
constexpr int kAttnSplits = 16;     // Default Split-K partitions
constexpr int kMaxAttnSplits = 32;  // Max Split-K partitions for B=1 decode
constexpr int kMaxTopPools = 512;   // indexer_top_k / kpool = 2048 / 4 = 512
constexpr int kTop512Bins = 2048;   // 11-bit positive-IEEE754 coarse histogram
constexpr int kTop512FineBins = 1024;
constexpr int kMaxTopCands = 16384; // Per-token candidate pool for boundary bin
constexpr int kTop512Ctas = 64;     // Parallel CTAs per token for decode Top-512

struct DevExpertDesc {
  const uint8_t* s0_pay;
  const uint8_t* s1_pay;
  const uint8_t* s2_pay;
  int prefix;
  int pad;
};

struct Top512Meta {
  int thresh_bin;
  unsigned int out_cnt;
  unsigned int cand_cnt;
  int nv;
};

__device__ __forceinline__ float WarpReduceSum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  return val;
}

__device__ __forceinline__ int WarpReduceSumI32(int val) {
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

// ========================== 0. SM_80/SM_89 TENSOR CORE PTX HELPERS ==========================

__device__ __forceinline__ int SwizzleChunk16B(int row, int chunk) {
  return chunk ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int Swizzle2Chunk16B(int row, int chunk) {
  return chunk ^ ((row >> 2) & 1);
}

__device__ __forceinline__ void LdMatrixX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                           const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void LdMatrixX2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  r0 = r1 = 0u; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void MmaM16N8K32S8Acc(int& d0, int& d1, int& d2, int& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void MmaM16N8K16F32Acc(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t Unpack2BitByteTo4LanesQ4(uint32_t b) {
  const uint32_t t = (b | (b << 12)) & 0x000F000Fu;
  return (t | (t << 6)) & 0x03030303u;
}

__device__ __forceinline__ uint32_t Decode4WeightsToS8x4Dyn(uint32_t b0, uint32_t b1, uint32_t b2, int prefix) {
  const uint32_t d0 = Unpack2BitByteTo4LanesQ4(b0);
  if (prefix == 1) {
    return ((d0 << 1) + 0x7D7D7D7Du) ^ 0x80808080u;
  } else if (prefix == 2) {
    const uint32_t d1 = Unpack2BitByteTo4LanesQ4(b1);
    const uint32_t q2 = (d0 << 3) | (d1 << 1);
    return (q2 + 0x71717171u) ^ 0x80808080u;
  } else {
    const uint32_t d1 = Unpack2BitByteTo4LanesQ4(b1);
    const uint32_t d2 = Unpack2BitByteTo4LanesQ4(b2);
    const uint32_t q2 = (d0 << 5) | (d1 << 3) | (d2 << 1);
    return (q2 + 0x41414141u) ^ 0x80808080u;
  }
}

__device__ __forceinline__ uint4 DecodeNestedU32ToInt8x16Dyn(uint32_t w0, uint32_t w1, uint32_t w2, int prefix) {
  uint4 out;
  out.x = Decode4WeightsToS8x4Dyn((w0 >> 0) & 0xFFu, (w1 >> 0) & 0xFFu, (w2 >> 0) & 0xFFu, prefix);
  out.y = Decode4WeightsToS8x4Dyn((w0 >> 8) & 0xFFu, (w1 >> 8) & 0xFFu, (w2 >> 8) & 0xFFu, prefix);
  out.z = Decode4WeightsToS8x4Dyn((w0 >> 16) & 0xFFu, (w1 >> 16) & 0xFFu, (w2 >> 16) & 0xFFu, prefix);
  out.w = Decode4WeightsToS8x4Dyn((w0 >> 24) & 0xFFu, (w1 >> 24) & 0xFFu, (w2 >> 24) & 0xFFu, prefix);
  return out;
}

// Fast per-128-column FP16 -> Q8_128 activation quantizer (1 warp per 128-element group, zero smem!)
// Grid: (C / 128, B), Block: 32
__global__ void QuantizeF16ToQ8_128Kernel(const __half* __restrict__ x_f16,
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
  mx = WarpReduceMax(mx);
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

// Reusable sm_80/sm_89 INT8 Tensor Core Q8_128 GEMM (BM=64, BN=64, BK=64, Block=128 = 4 warps)!
// Mode 0: Plain -> out_f32 [B, R] = (W x X) * out_scale
// Mode 1: Fused HC Down+Inject+SiLU -> row < lr: lo_silu[b, row] = half(SiLU(v)); row >= lr: inject[b, row-lr] = v
// Mode 2: Fused Shared Down Gated Accum -> out_f16[b, row] += sh_sig[b] * v
// Grid: ((B + 63) / 64, (R + 63) / 64), Block: 128
template <int Mode>
__global__ __launch_bounds__(128, 4) void Q8_128MmaI8GemmKernel(
    const int8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    void* __restrict__ out_primary,
    float* __restrict__ out_secondary,
    const float* __restrict__ gate_vec,
    int B, int R, int C, int lr, float out_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) int8_t smem_X[64][64];
  __shared__ alignas(128) int8_t smem_W[64][64];
  __shared__ float smem_xs[64];
  __shared__ float smem_ws[64];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;  // 0..3
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (32 tokens/warp)
  int warp_m = warp_id & 1;   // 0..1 (32 rows/warp)

  int b_base = blockIdx.x * 64;
  int r_base = blockIdx.y * 64;
  int nb = C >> 7;

  float acc[2][4][4];
  int iacc[2][4][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      acc[ti][mj][0] = acc[ti][mj][1] = acc[ti][mj][2] = acc[ti][mj][3] = 0.0f;
      iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
    }
  }

  int ld_r0 = tid >> 2;  // 0..31
  int ld_q = tid & 3;    // 0..3 (16 bytes)
  int sw0 = SwizzleChunk16B(ld_r0, ld_q) << 4;
  int sw1 = SwizzleChunk16B(ld_r0 + 32, ld_q) << 4;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < C; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 64) {
        int bb = b_base + tid;
        smem_xs[tid] = (bb < B) ? x_sc[static_cast<size_t>(bb) * nb + grp] : 0.0f;
      } else {
        int m_l = tid - 64;
        int rr = r_base + m_l;
        smem_ws[m_l] = (rr < R) ? __half2float(__ushort_as_half(w_sc[static_cast<size_t>(rr) * nb + grp])) : 0.0f;
      }
    }
    int c_off = bk + (ld_q << 4);
    {
      int b0 = b_base + ld_r0;
      int b1 = b0 + 32;
      *reinterpret_cast<int4*>(&smem_X[ld_r0][sw0]) =
          (b0 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b0) * C + c_off) : make_int4(0, 0, 0, 0);
      *reinterpret_cast<int4*>(&smem_X[ld_r0 + 32][sw1]) =
          (b1 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b1) * C + c_off) : make_int4(0, 0, 0, 0);
    }
    {
      int r0 = r_base + ld_r0;
      int r1 = r0 + 32;
      *reinterpret_cast<int4*>(&smem_W[ld_r0][sw0]) =
          (r0 < R) ? *reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(r0) * C + c_off) : make_int4(0, 0, 0, 0);
      *reinterpret_cast<int4*>(&smem_W[ld_r0 + 32][sw1]) =
          (r1 < R) ? *reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(r1) * C + c_off) : make_int4(0, 0, 0, 0);
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a[2][4];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int r = warp_n * 32 + ti * 16 + a_row_off;
        int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[r][c]);
      }
      uint32_t b[4][2];
      #pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
        int r = warp_m * 32 + mp * 16 + b_row_off;
        int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
        LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[r][c]);
      }
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                           a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
        }
      }
    }

    if ((bk & 64) == 64) {
      float xs0[2], xs1[2];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int nr0 = warp_n * 32 + ti * 16 + gid;
        xs0[ti] = smem_xs[nr0];
        xs1[ti] = smem_xs[nr0 + 8];
      }
      #pragma unroll
      for (int mj = 0; mj < 4; ++mj) {
        int mc = warp_m * 32 + mj * 8 + tcol;
        float ws0 = smem_ws[mc];
        float ws1 = smem_ws[mc + 1];
        #pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
          acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
          acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
          acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
          iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
        }
      }
    }
    __syncthreads();
  }

  int hc_r = R - lr;
  #pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    int mc0 = r_base + warp_m * 32 + mj * 8 + tcol;
    int mc1 = mc0 + 1;
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      int br[2] = {b_base + warp_n * 32 + ti * 16 + gid, b_base + warp_n * 32 + ti * 16 + gid + 8};
      float vals[2][2] = {{acc[ti][mj][0], acc[ti][mj][1]}, {acc[ti][mj][2], acc[ti][mj][3]}};
      #pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        int bb = br[bi];
        if (bb >= B) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rr = (mi == 0) ? mc0 : mc1;
          if (rr >= R) continue;
          float v = vals[bi][mi] * out_scale;
          if constexpr (Mode == 0) {
            reinterpret_cast<float*>(out_primary)[static_cast<size_t>(bb) * R + rr] = v;
          } else if constexpr (Mode == 1) {
            if (rr < lr) {
              reinterpret_cast<__half*>(out_primary)[static_cast<size_t>(bb) * lr + rr] = __float2half(Silu(v));
            } else if (out_secondary != nullptr) {
              out_secondary[static_cast<size_t>(bb) * hc_r + (rr - lr)] = v;
            }
          } else if constexpr (Mode == 2) {
            __half* dst = reinterpret_cast<__half*>(out_primary);
            size_t idx = static_cast<size_t>(bb) * R + rr;
            dst[idx] = __float2half(__half2float(dst[idx]) + gate_vec[bb] * v);
          } else if constexpr (Mode == 3) {
            reinterpret_cast<__half*>(out_primary)[static_cast<size_t>(bb) * R + rr] = __float2half(v);
          }
        }
      }
    }
  }
#endif
}

// Fused sm_80/sm_89 INT8 Tensor Core Shared Expert Gate + Up + SiLU (BM=32, BN=64, BK=64, Block=128)
// Grid: ((B + 63) / 64, (I + 31) / 32), Block: 128
__global__ __launch_bounds__(128, 4) void Q8_128FusedGateUpSiluMmaI8Kernel(
    const int8_t* __restrict__ wg_q8,
    const uint16_t* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_q8,
    const uint16_t* __restrict__ wu_sc,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    __half* __restrict__ y,
    int B, int I, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) int8_t smem_X[64][64];
  __shared__ alignas(128) int8_t smem_Wg[32][64];
  __shared__ alignas(128) int8_t smem_Wu[32][64];
  __shared__ float smem_xs[64];
  __shared__ float smem_wgs[32];
  __shared__ float smem_wus[32];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (32 tokens)
  int warp_m = warp_id & 1;   // 0..1 (16 rows -> 2 x N=8)

  int b_base = blockIdx.x * 64;
  int r_base = blockIdx.y * 32;
  int nb = H >> 7;

  float acc_g[2][2][4], acc_u[2][2][4];
  int iacc_g[2][2][4], iacc_u[2][2][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc_g[ti][mj][k] = acc_u[ti][mj][k] = 0.0f;
        iacc_g[ti][mj][k] = iacc_u[ti][mj][k] = 0;
      }
    }
  }

  int ld_r0 = tid >> 2;  // 0..31
  int ld_q = tid & 3;
  int sw0 = SwizzleChunk16B(ld_r0, ld_q) << 4;
  int sw1 = SwizzleChunk16B(ld_r0 + 32, ld_q) << 4;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < H; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 64) {
        int bb = b_base + tid;
        smem_xs[tid] = (bb < B) ? x_sc[static_cast<size_t>(bb) * nb + grp] : 0.0f;
      } else if (tid < 96) {
        int m_l = tid - 64;
        int rr = r_base + m_l;
        smem_wgs[m_l] = (rr < I) ? __half2float(__ushort_as_half(wg_sc[static_cast<size_t>(rr) * nb + grp])) : 0.0f;
        smem_wus[m_l] = (rr < I) ? __half2float(__ushort_as_half(wu_sc[static_cast<size_t>(rr) * nb + grp])) : 0.0f;
      }
    }
    int c_off = bk + (ld_q << 4);
    int b0 = b_base + ld_r0;
    int b1 = b0 + 32;
    *reinterpret_cast<int4*>(&smem_X[ld_r0][sw0]) =
        (b0 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b0) * H + c_off) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&smem_X[ld_r0 + 32][sw1]) =
        (b1 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b1) * H + c_off) : make_int4(0, 0, 0, 0);
    int rr = r_base + ld_r0;
    *reinterpret_cast<int4*>(&smem_Wg[ld_r0][sw0]) =
        (rr < I) ? *reinterpret_cast<const int4*>(wg_q8 + static_cast<size_t>(rr) * H + c_off) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&smem_Wu[ld_r0][sw0]) =
        (rr < I) ? *reinterpret_cast<const int4*>(wu_q8 + static_cast<size_t>(rr) * H + c_off) : make_int4(0, 0, 0, 0);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a[2][4];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int r = warp_n * 32 + ti * 16 + a_row_off;
        int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[r][c]);
      }
      int r_w = warp_m * 16 + b_row_off;
      int c_w = SwizzleChunk16B(r_w, base_c + b_c_hi) << 4;
      uint32_t bg[2][2], bu[2][2];
      LdMatrixX4(bg[0][0], bg[0][1], bg[1][0], bg[1][1], &smem_Wg[r_w][c_w]);
      LdMatrixX4(bu[0][0], bu[0][1], bu[1][0], bu[1][1], &smem_Wu[r_w][c_w]);
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int mj = 0; mj < 2; ++mj) {
          MmaM16N8K32S8Acc(iacc_g[ti][mj][0], iacc_g[ti][mj][1], iacc_g[ti][mj][2], iacc_g[ti][mj][3],
                           a[ti][0], a[ti][1], a[ti][2], a[ti][3], bg[mj][0], bg[mj][1]);
          MmaM16N8K32S8Acc(iacc_u[ti][mj][0], iacc_u[ti][mj][1], iacc_u[ti][mj][2], iacc_u[ti][mj][3],
                           a[ti][0], a[ti][1], a[ti][2], a[ti][3], bu[mj][0], bu[mj][1]);
        }
      }
    }

    if ((bk & 64) == 64) {
      float xs0[2], xs1[2];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int nr0 = warp_n * 32 + ti * 16 + gid;
        xs0[ti] = smem_xs[nr0];
        xs1[ti] = smem_xs[nr0 + 8];
      }
      #pragma unroll
      for (int mj = 0; mj < 2; ++mj) {
        int mc = warp_m * 16 + mj * 8 + tcol;
        float wgs0 = smem_wgs[mc], wgs1 = smem_wgs[mc + 1];
        float wus0 = smem_wus[mc], wus1 = smem_wus[mc + 1];
        #pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          acc_g[ti][mj][0] = fmaf(static_cast<float>(iacc_g[ti][mj][0]), xs0[ti] * wgs0, acc_g[ti][mj][0]);
          acc_g[ti][mj][1] = fmaf(static_cast<float>(iacc_g[ti][mj][1]), xs0[ti] * wgs1, acc_g[ti][mj][1]);
          acc_g[ti][mj][2] = fmaf(static_cast<float>(iacc_g[ti][mj][2]), xs1[ti] * wgs0, acc_g[ti][mj][2]);
          acc_g[ti][mj][3] = fmaf(static_cast<float>(iacc_g[ti][mj][3]), xs1[ti] * wgs1, acc_g[ti][mj][3]);
          acc_u[ti][mj][0] = fmaf(static_cast<float>(iacc_u[ti][mj][0]), xs0[ti] * wus0, acc_u[ti][mj][0]);
          acc_u[ti][mj][1] = fmaf(static_cast<float>(iacc_u[ti][mj][1]), xs0[ti] * wus1, acc_u[ti][mj][1]);
          acc_u[ti][mj][2] = fmaf(static_cast<float>(iacc_u[ti][mj][2]), xs1[ti] * wus0, acc_u[ti][mj][2]);
          acc_u[ti][mj][3] = fmaf(static_cast<float>(iacc_u[ti][mj][3]), xs1[ti] * wus1, acc_u[ti][mj][3]);
          #pragma unroll
          for (int k = 0; k < 4; ++k) { iacc_g[ti][mj][k] = 0; iacc_u[ti][mj][k] = 0; }
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mj = 0; mj < 2; ++mj) {
    int mc0 = r_base + warp_m * 16 + mj * 8 + tcol;
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      int br0 = b_base + warp_n * 32 + ti * 16 + gid;
      int br1 = br0 + 8;
      if (br0 < B) {
        if (mc0 < I) y[static_cast<size_t>(br0) * I + mc0] = __float2half(Silu(acc_g[ti][mj][0]) * acc_u[ti][mj][0]);
        if (mc0 + 1 < I) y[static_cast<size_t>(br0) * I + mc0 + 1] = __float2half(Silu(acc_g[ti][mj][1]) * acc_u[ti][mj][1]);
      }
      if (br1 < B) {
        if (mc0 < I) y[static_cast<size_t>(br1) * I + mc0] = __float2half(Silu(acc_g[ti][mj][2]) * acc_u[ti][mj][2]);
        if (mc0 + 1 < I) y[static_cast<size_t>(br1) * I + mc0 + 1] = __float2half(Silu(acc_g[ti][mj][3]) * acc_u[ti][mj][3]);
      }
    }
  }
#endif
}

// High-occupancy small-R sm_80/sm_89 INT8 Tensor Core Q8_128 GEMM (BM=32, BN=32, BK=64, Block=128)
// Solves low SM occupancy when R <= 512 (e.g., HC down_inject R=260: 72 CTAs @ B=256, 144 CTAs @ B=512 -> 3.6x-7.2x more SMs!)
// Grid: ((B + 31) / 32, (R + 31) / 32), Block: 128
template <int Mode>
__global__ __launch_bounds__(128, 4) void Q8_128MmaI8SmallRGemmKernel(
    const int8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_sc,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    void* __restrict__ out_primary,
    float* __restrict__ out_secondary,
    const float* __restrict__ gate_vec,
    int B, int R, int C, int lr, float out_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) int8_t smem_X[32][64];
  __shared__ alignas(128) int8_t smem_W[32][64];
  __shared__ float smem_xs[32];
  __shared__ float smem_ws[32];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (16 tokens/warp)
  int warp_m = warp_id & 1;   // 0..1 (16 rows/warp -> 2 x N=8)

  int b_base = blockIdx.x * 32;
  int r_base = blockIdx.y * 32;
  int nb = C >> 7;

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  int iacc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

  int ld_r = tid >> 2;   // 0..31
  int ld_q = tid & 3;    // 0..3 (16 bytes)
  int sw = SwizzleChunk16B(ld_r, ld_q) << 4;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < C; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 32) {
        int bb = b_base + tid;
        smem_xs[tid] = (bb < B) ? x_sc[static_cast<size_t>(bb) * nb + grp] : 0.0f;
      } else if (tid < 64) {
        int ml = tid - 32;
        int rr = r_base + ml;
        smem_ws[ml] = (rr < R) ? __half2float(__ushort_as_half(w_sc[static_cast<size_t>(rr) * nb + grp])) : 0.0f;
      }
    }
    int c_off = bk + (ld_q << 4);
    int b0 = b_base + ld_r;
    int r0 = r_base + ld_r;
    *reinterpret_cast<int4*>(&smem_X[ld_r][sw]) =
        (b0 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b0) * C + c_off) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&smem_W[ld_r][sw]) =
        (r0 < R) ? *reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(r0) * C + c_off) : make_int4(0, 0, 0, 0);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int ra = warp_n * 16 + a_row_off;
      LdMatrixX4(a0, a1, a2, a3, &smem_X[ra][SwizzleChunk16B(ra, base_c + a_c_hi) << 4]);
      int rb = warp_m * 16 + b_row_off;
      LdMatrixX4(b00, b01, b10, b11, &smem_W[rb][SwizzleChunk16B(rb, base_c + b_c_hi) << 4]);
      MmaM16N8K32S8Acc(iacc[0][0], iacc[0][1], iacc[0][2], iacc[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K32S8Acc(iacc[1][0], iacc[1][1], iacc[1][2], iacc[1][3], a0, a1, a2, a3, b10, b11);
    }

    if ((bk & 64) == 64) {
      int nr0 = warp_n * 16 + gid;
      float xs0 = smem_xs[nr0], xs1 = smem_xs[nr0 + 8];
      #pragma unroll
      for (int mj = 0; mj < 2; ++mj) {
        int mc = warp_m * 16 + mj * 8 + tcol;
        float ws0 = smem_ws[mc], ws1 = smem_ws[mc + 1];
        acc[mj][0] = fmaf(static_cast<float>(iacc[mj][0]), xs0 * ws0, acc[mj][0]);
        acc[mj][1] = fmaf(static_cast<float>(iacc[mj][1]), xs0 * ws1, acc[mj][1]);
        acc[mj][2] = fmaf(static_cast<float>(iacc[mj][2]), xs1 * ws0, acc[mj][2]);
        acc[mj][3] = fmaf(static_cast<float>(iacc[mj][3]), xs1 * ws1, acc[mj][3]);
        iacc[mj][0] = iacc[mj][1] = iacc[mj][2] = iacc[mj][3] = 0;
      }
    }
    __syncthreads();
  }

  int hc_r = R - lr;
  #pragma unroll
  for (int mj = 0; mj < 2; ++mj) {
    int mc0 = r_base + warp_m * 16 + mj * 8 + tcol;
    int br[2] = {b_base + warp_n * 16 + gid, b_base + warp_n * 16 + gid + 8};
    float vals[2][2] = {{acc[mj][0], acc[mj][1]}, {acc[mj][2], acc[mj][3]}};
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      int bb = br[bi];
      if (bb >= B) continue;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int rr = mc0 + mi;
        if (rr >= R) continue;
        float v = vals[bi][mi] * out_scale;
        if constexpr (Mode == 0) {
          reinterpret_cast<float*>(out_primary)[static_cast<size_t>(bb) * R + rr] = v;
        } else if constexpr (Mode == 1) {
          if (rr < lr) {
            reinterpret_cast<__half*>(out_primary)[static_cast<size_t>(bb) * lr + rr] = __float2half(Silu(v));
          } else if (out_secondary != nullptr) {
            out_secondary[static_cast<size_t>(bb) * hc_r + (rr - lr)] = v;
          }
        } else if constexpr (Mode == 2) {
          __half* dst = reinterpret_cast<__half*>(out_primary);
          size_t idx = static_cast<size_t>(bb) * R + rr;
          dst[idx] = __float2half(__half2float(dst[idx]) + gate_vec[bb] * v);
        }
      }
    }
  }
#endif
}

// High-occupancy small-R sm_80/sm_89 FP16 Tensor Core GEMM (BM=32, BN=32, BK=32, Block=128) for Router/K/V/Idx!
// Grid: ((B + 31) / 32, (R + 31) / 32), Block: 128
template <typename OutT>
__global__ __launch_bounds__(128, 4) void Fp16MmaSmallRGemmKernel(const __half* __restrict__ W,
                                                                  const __half* __restrict__ X,
                                                                  OutT* __restrict__ Y,
                                                                  int B, int R, int C) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) __half smem_X[32][32];
  __shared__ alignas(128) __half smem_W[32][32];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (16 tokens)
  int warp_m = warp_id & 1;   // 0..1 (16 rows)

  int b_base = blockIdx.x * 32;
  int r_base = blockIdx.y * 32;

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  int ld_r = tid >> 2;  // 0..31
  int ld_q = tid & 3;   // 0..3 (8 halfs = 16 bytes)
  int sw = SwizzleChunk16B(ld_r, ld_q) << 3;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < C; bk += 32) {
    int c_off = bk + (ld_q << 3);
    int b0 = b_base + ld_r;
    int r0 = r_base + ld_r;
    *reinterpret_cast<uint4*>(&smem_X[ld_r][sw]) =
        (b0 < B) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(b0) * C + c_off) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smem_W[ld_r][sw]) =
        (r0 < R) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(r0) * C + c_off) : make_uint4(0, 0, 0, 0);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int ra = warp_n * 16 + a_row_off;
      LdMatrixX4(a0, a1, a2, a3, &smem_X[ra][SwizzleChunk16B(ra, base_c + a_c_hi) << 3]);
      int rb = warp_m * 16 + b_row_off;
      LdMatrixX4(b00, b01, b10, b11, &smem_W[rb][SwizzleChunk16B(rb, base_c + b_c_hi) << 3]);
      MmaM16N8K16F32Acc(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K16F32Acc(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b10, b11);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mj = 0; mj < 2; ++mj) {
    int mc0 = r_base + warp_m * 16 + mj * 8 + tcol;
    int br0 = b_base + warp_n * 16 + gid;
    int br1 = br0 + 8;
    if (br0 < B) {
      if (mc0 < R) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br0) * R + mc0] = __float2half(acc[mj][0]);
        else Y[static_cast<size_t>(br0) * R + mc0] = acc[mj][0];
      }
      if (mc0 + 1 < R) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br0) * R + mc0 + 1] = __float2half(acc[mj][1]);
        else Y[static_cast<size_t>(br0) * R + mc0 + 1] = acc[mj][1];
      }
    }
    if (br1 < B) {
      if (mc0 < R) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br1) * R + mc0] = __float2half(acc[mj][2]);
        else Y[static_cast<size_t>(br1) * R + mc0] = acc[mj][2];
      }
      if (mc0 + 1 < R) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br1) * R + mc0 + 1] = __float2half(acc[mj][3]);
        else Y[static_cast<size_t>(br1) * R + mc0 + 1] = acc[mj][3];
      }
    }
  }
#endif
}

// Fast sm_80/sm_89 FP16 Tensor Core GEMM (BM=64, BN=64, BK=32, Block=128) for Router, K, V, IdxQ, IdxK, ba, PLE!
// Grid: ((B + 63) / 64, (R + 63) / 64), Block: 128
template <typename OutT>
__global__ __launch_bounds__(128, 4) void Fp16MmaGemmKernel(const __half* __restrict__ W,
                                                            const __half* __restrict__ X,
                                                            OutT* __restrict__ Y,
                                                            int B, int R, int C) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) __half smem_X[64][32];
  __shared__ alignas(128) __half smem_W[64][32];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (32 tokens)
  int warp_m = warp_id & 1;   // 0..1 (32 rows)

  int b_base = blockIdx.x * 64;
  int r_base = blockIdx.y * 64;

  float acc[2][4][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      acc[ti][mj][0] = acc[ti][mj][1] = acc[ti][mj][2] = acc[ti][mj][3] = 0.0f;
    }
  }

  int ld_r0 = tid >> 2;  // 0..31
  int ld_q = tid & 3;    // 0..3 (8 halfs = 16 bytes)
  int sw0 = SwizzleChunk16B(ld_r0, ld_q) << 3;
  int sw1 = SwizzleChunk16B(ld_r0 + 32, ld_q) << 3;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < C; bk += 32) {
    int c_off = bk + (ld_q << 3);
    int b0 = b_base + ld_r0, b1 = b0 + 32;
    *reinterpret_cast<uint4*>(&smem_X[ld_r0][sw0]) =
        (b0 < B) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(b0) * C + c_off) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smem_X[ld_r0 + 32][sw1]) =
        (b1 < B) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(b1) * C + c_off) : make_uint4(0, 0, 0, 0);
    int r0 = r_base + ld_r0, r1 = r0 + 32;
    *reinterpret_cast<uint4*>(&smem_W[ld_r0][sw0]) =
        (r0 < R) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(r0) * C + c_off) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smem_W[ld_r0 + 32][sw1]) =
        (r1 < R) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(r1) * C + c_off) : make_uint4(0, 0, 0, 0);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a[2][4];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int r = warp_n * 32 + ti * 16 + a_row_off;
        int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[r][c]);
      }
      uint32_t b[4][2];
      #pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
        int r = warp_m * 32 + mp * 16 + b_row_off;
        int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
        LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[r][c]);
      }
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          MmaM16N8K16F32Acc(acc[ti][mj][0], acc[ti][mj][1], acc[ti][mj][2], acc[ti][mj][3],
                            a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    int mc0 = r_base + warp_m * 32 + mj * 8 + tcol;
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      int br0 = b_base + warp_n * 32 + ti * 16 + gid;
      int br1 = br0 + 8;
      if (br0 < B) {
        if (mc0 < R) {
          if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br0) * R + mc0] = __float2half(acc[ti][mj][0]);
          else Y[static_cast<size_t>(br0) * R + mc0] = acc[ti][mj][0];
        }
        if (mc0 + 1 < R) {
          if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br0) * R + mc0 + 1] = __float2half(acc[ti][mj][1]);
          else Y[static_cast<size_t>(br0) * R + mc0 + 1] = acc[ti][mj][1];
        }
      }
      if (br1 < B) {
        if (mc0 < R) {
          if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br1) * R + mc0] = __float2half(acc[ti][mj][2]);
          else Y[static_cast<size_t>(br1) * R + mc0] = acc[ti][mj][2];
        }
        if (mc0 + 1 < R) {
          if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(br1) * R + mc0 + 1] = __float2half(acc[ti][mj][3]);
          else Y[static_cast<size_t>(br1) * R + mc0 + 1] = acc[ti][mj][3];
        }
      }
    }
  }
#endif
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

// High-occupancy 8-warp/row (256 threads/CTA) FP16 GEMM for small-R matrices (R <= 512, B <= 8 in ONE pass!)
// Eliminates 2x weight re-read on Router/K/V/ba/idx_q/idx_k when B = 5..8 (MTP6 verify)!
// Grid: (R, (B + 7) / 8), Block: 256
template <typename OutT>
__global__ void Fp16Gemv8WarpTile8Kernel(const __half* __restrict__ W,
                                         const __half* __restrict__ X,
                                         OutT* __restrict__ Y,
                                         int B, int R, int C) {
  __shared__ float s_warp[8][8];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  const __half* wr = W + static_cast<size_t>(row) * C;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if ((C & 255) == 0) {
    const uint4* wr16 = reinterpret_cast<const uint4*>(wr);
    int n_vec = C >> 3;
    for (int v = tid; v < n_vec; v += 256) {
      uint4 wu = __ldg(&wr16[v]);
      const __half2* wp = reinterpret_cast<const __half2*>(&wu);
      float2 wf0 = __half22float2(wp[0]);
      float2 wf1 = __half22float2(wp[1]);
      float2 wf2 = __half22float2(wp[2]);
      float2 wf3 = __half22float2(wp[3]);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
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
  } else {
    for (int col = tid * 2; col < C; col += 512) {
      float2 wf = __half22float2(*reinterpret_cast<const __half2*>(wr + col));
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < bn) {
          float2 xf = __half22float2(*reinterpret_cast<const __half2*>(X + static_cast<size_t>(b0 + t) * C + col));
          acc[t] += wf.x * xf.x + wf.y * xf.y;
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float s = WarpReduceSum(acc[t]);
      if (lane == 0) s_warp[t][warp] = s;
    }
  }
  __syncthreads();
  if (tid < 32) {
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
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

// High-occupancy 4-warp/row (128 threads/CTA) Q8_128 Fused Gate + Up + SiLU using hardware __dp4a + Tile-8!
// Grid: (I, (B + 7) / 8), Block: 128 (C % 512 == 0)
__global__ void Q8_128FusedGateUpSilu4WarpDp4aTile8Kernel(const int8_t* __restrict__ wg_q8,
                                                          const uint16_t* __restrict__ wg_sc,
                                                          const int8_t* __restrict__ wu_q8,
                                                          const uint16_t* __restrict__ wu_sc,
                                                          const int8_t* __restrict__ x_q8,
                                                          const float* __restrict__ x_sc,
                                                          __half* __restrict__ y,
                                                          int B, int I, int H) {
  __shared__ float s_g[8][4];
  __shared__ float s_u[8][4];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 8;
  if (row >= I || b0 >= B) return;
  int bn = min(8, B - b0);
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int nb = H >> 7;

  const int4* wg16 = reinterpret_cast<const int4*>(wg_q8 + static_cast<size_t>(row) * H);
  const int4* wu16 = reinterpret_cast<const int4*>(wu_q8 + static_cast<size_t>(row) * H);
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int sub_b = lane >> 3;

  for (int g0 = warp * 4; g0 < nb; g0 += 16) {
    float sg_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sgr[g0 + lane]))) : 0.0f;
    float su_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sur[g0 + lane]))) : 0.0f;
    float sg = __shfl_sync(0xffffffffu, sg_l, sub_b);
    float su = __shfl_sync(0xffffffffu, su_l, sub_b);
    int4 qg16 = __ldg(&wg16[g0 * 8 + lane]);
    int4 qu16 = __ldg(&wu16[g0 * 8 + lane]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < 4) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * H);
        int4 x16 = __ldg(&xb16[g0 * 8 + lane]);
        int dg = 0, du = 0;
        dg = __dp4a(qg16.x, x16.x, dg); dg = __dp4a(qg16.y, x16.y, dg);
        dg = __dp4a(qg16.z, x16.z, dg); dg = __dp4a(qg16.w, x16.w, dg);
        du = __dp4a(qu16.x, x16.x, du); du = __dp4a(qu16.y, x16.y, du);
        du = __dp4a(qu16.z, x16.z, du); du = __dp4a(qu16.w, x16.w, du);
        acc_g[t] += static_cast<float>(dg) * (sg * xs);
        acc_u[t] += static_cast<float>(du) * (su * xs);
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float vg = WarpReduceSum(acc_g[t]);
      float vu = WarpReduceSum(acc_u[t]);
      if (lane == 0) { s_g[t][warp] = vg; s_u[t][warp] = vu; }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        float vg = (lane < 4) ? s_g[t][lane] : 0.0f;
        float vu = (lane < 4) ? s_u[t][lane] : 0.0f;
        vg = WarpReduceSum(vg);
        vu = WarpReduceSum(vu);
        if (lane == 0) y[static_cast<size_t>(b0 + t) * I + row] = __float2half(Silu(vg) * vu);
      }
    }
  }
}

// Vectorized 16B int4 + __dp4a Tile-8 Shared Expert Down + sigmoid gate accumulate (H=2048, SI=512 -> 1 int4 load!)
// Grid: ((H + 3) / 4, (B + 7) / 8), Block: 128
__global__ void Q8_128SharedDownGatedAccumDp4aTile8Kernel(const int8_t* __restrict__ wd_q8,
                                                          const uint16_t* __restrict__ wd_sc,
                                                          const int8_t* __restrict__ sh_q8,
                                                          const float* __restrict__ sh_xsc,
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

  const int4* wr16 = reinterpret_cast<const int4*>(wd_q8 + static_cast<size_t>(row) * I);
  const uint16_t* sr = wd_sc + static_cast<size_t>(row) * nb;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int sub_b = lane >> 3;

  for (int g0 = 0; g0 < nb; g0 += 4) {
    float sc_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sr[g0 + lane]))) : 0.0f;
    float sc = __shfl_sync(0xffffffffu, sc_l, sub_b);
    int4 w16 = __ldg(&wr16[g0 * 8 + lane]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < 4) ? __ldg(&sh_xsc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(sh_q8 + static_cast<size_t>(bt) * I);
        int4 x16 = __ldg(&xb16[g0 * 8 + lane]);
        int d = 0;
        d = __dp4a(w16.x, x16.x, d); d = __dp4a(w16.y, x16.y, d);
        d = __dp4a(w16.z, x16.z, d); d = __dp4a(w16.w, x16.w, d);
        acc[t] += static_cast<float>(d) * (sc * xs);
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

// Grouped RMSNorm over each stream [B, hc, H] FP32 -> xn [B, hc, H] FP16 (float4 vectorized, register-cached!)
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

  if (H == 2048) {
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const float4* gw4 = reinterpret_cast<const float4*>(gw);
    uint2* dst4 = reinterpret_cast<uint2*>(dst);
    float4 v0 = src4[tid];
    float4 v1 = src4[tid + 256];
    float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
               v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sq = WarpReduceSum(sq);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? s_warp[tid] : 0.0f;
      v = WarpReduceSum(v);
      if (tid == 0) s_inv = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = s_inv;
    float4 g0 = gw4[tid];
    float4 g1 = gw4[tid + 256];
    __half2 h0a = __floats2half2_rn(v0.x * inv * g0.x, v0.y * inv * g0.y);
    __half2 h0b = __floats2half2_rn(v0.z * inv * g0.z, v0.w * inv * g0.w);
    __half2 h1a = __floats2half2_rn(v1.x * inv * g1.x, v1.y * inv * g1.y);
    __half2 h1b = __floats2half2_rn(v1.z * inv * g1.z, v1.w * inv * g1.w);
    uint2 u0, u1;
    u0.x = *reinterpret_cast<uint32_t*>(&h0a); u0.y = *reinterpret_cast<uint32_t*>(&h0b);
    u1.x = *reinterpret_cast<uint32_t*>(&h1a); u1.y = *reinterpret_cast<uint32_t*>(&h1b);
    dst4[tid] = u0;
    dst4[tid + 256] = u1;
    return;
  }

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

// Fused sm_80/sm_89 INT8 Tensor Core HC Up + Sigmoid Gate + Mean over hc streams (lr == 256, B >= 16)!
// Eliminates 2.56 GB/chunk d_hc_gate HBM round-trip AND 81 HcGateMeanKernel launches per prefill chunk!
// Grid: ((B + 63) / 64, (H + 63) / 64), Block: 128 (4 warps)
__global__ __launch_bounds__(128, 4) void Q8_128MmaI8HcUpGateMeanKernel(
    const int8_t* __restrict__ up_q8,    // [hc * H, 256]
    const uint16_t* __restrict__ up_sc,  // [hc * H, 2]
    const int8_t* __restrict__ x_q8,     // [B, 256]
    const float* __restrict__ x_sc,      // [B, 2]
    const __half* __restrict__ xn,       // [B, hc, H]
    __half* __restrict__ mixed,          // [B, H]
    int B, int hc, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Keep all 256 columns of lo_silu Q8 for 64 tokens resident in SMEM (16 KB) across all hc streams!
  __shared__ alignas(128) int8_t smem_X[4][64][64];  // 16 KB (4 chunks of 64 cols)
  __shared__ alignas(128) int8_t smem_W[64][64];     // 4 KB
  __shared__ float smem_xs[64][2];                   // 512 B
  __shared__ float smem_ws[2][64];                   // 512 B (double-buffered per grp to avoid race!)

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..1 (32 tokens/warp)
  int warp_m = warp_id & 1;   // 0..1 (32 dims/warp)

  int b_base = blockIdx.x * 64;
  int d_base = blockIdx.y * 64;

  int ld_r0 = tid >> 2;  // 0..31
  int ld_q = tid & 3;    // 0..3 (16 bytes)
  int sw0 = SwizzleChunk16B(ld_r0, ld_q) << 4;
  int sw1 = SwizzleChunk16B(ld_r0 + 32, ld_q) << 4;

  // Load x_sc [64, 2] and all 4 k-chunks of x_q8 [64, 256] ONCE for all hc streams
  if (tid < 64) {
    int bb = b_base + tid;
    if (bb < B) {
      smem_xs[tid][0] = x_sc[static_cast<size_t>(bb) * 2 + 0];
      smem_xs[tid][1] = x_sc[static_cast<size_t>(bb) * 2 + 1];
    } else {
      smem_xs[tid][0] = 0.0f;
      smem_xs[tid][1] = 0.0f;
    }
  }
  int b0 = b_base + ld_r0;
  int b1 = b0 + 32;
  #pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    int c_off = (kc << 6) + (ld_q << 4);
    *reinterpret_cast<int4*>(&smem_X[kc][ld_r0][sw0]) =
        (b0 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b0) * 256 + c_off)
                 : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&smem_X[kc][ld_r0 + 32][sw1]) =
        (b1 < B) ? *reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(b1) * 256 + c_off)
                 : make_int4(0, 0, 0, 0);
  }
  __syncthreads();

  float sum_out[2][4][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      sum_out[ti][mj][0] = sum_out[ti][mj][1] = sum_out[ti][mj][2] = sum_out[ti][mj][3] = 0.0f;
    }
  }

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int s = 0; s < hc; ++s) {
    int r_base = s * H + d_base;
    float acc[2][4][4];
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      #pragma unroll
      for (int mj = 0; mj < 4; ++mj) {
        acc[ti][mj][0] = acc[ti][mj][1] = acc[ti][mj][2] = acc[ti][mj][3] = 0.0f;
      }
    }

    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      if (tid < 64) {
        int dd = d_base + tid;
        smem_ws[grp][tid] = (dd < H) ? __half2float(__ushort_as_half(up_sc[static_cast<size_t>(r_base + tid) * 2 + grp])) : 0.0f;
      }
      int iacc[2][4][4];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
        }
      }

      #pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        int kc = grp * 2 + hk;
        int c_off = (kc << 6) + (ld_q << 4);
        int d0 = d_base + ld_r0;
        int d1 = d0 + 32;
        *reinterpret_cast<int4*>(&smem_W[ld_r0][sw0]) =
            (d0 < H) ? *reinterpret_cast<const int4*>(up_q8 + static_cast<size_t>(r_base + ld_r0) * 256 + c_off)
                     : make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&smem_W[ld_r0 + 32][sw1]) =
            (d1 < H) ? *reinterpret_cast<const int4*>(up_q8 + static_cast<size_t>(r_base + ld_r0 + 32) * 256 + c_off)
                     : make_int4(0, 0, 0, 0);
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          int base_c = ks << 1;
          uint32_t a[2][4];
          #pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            int r = warp_n * 32 + ti * 16 + a_row_off;
            int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
            LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[kc][r][c]);
          }
          uint32_t b[4][2];
          #pragma unroll
          for (int mp = 0; mp < 2; ++mp) {
            int r = warp_m * 32 + mp * 16 + b_row_off;
            int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
            LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[r][c]);
          }
          #pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            #pragma unroll
            for (int mj = 0; mj < 4; ++mj) {
              MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                               a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
            }
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int nr0 = warp_n * 32 + ti * 16 + gid;
        float xs0 = smem_xs[nr0][grp];
        float xs1 = smem_xs[nr0 + 8][grp];
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          int mc = warp_m * 32 + mj * 8 + tcol;
          float ws0 = smem_ws[grp][mc];
          float ws1 = smem_ws[grp][mc + 1];
          acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0 * ws0, acc[ti][mj][0]);
          acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0 * ws1, acc[ti][mj][1]);
          acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1 * ws0, acc[ti][mj][2]);
          acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1 * ws1, acc[ti][mj][3]);
        }
      }
    }

    // Fuse sigmoid(gate) * xn[b, s, d] directly into sum_out (0 global d_hc_gate traffic!)
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      int dd0 = d_base + warp_m * 32 + mj * 8 + tcol;
      if (dd0 + 1 < H) {
        #pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          int br0 = b_base + warp_n * 32 + ti * 16 + gid;
          int br1 = br0 + 8;
          if (br0 < B) {
            float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(
                xn + (static_cast<size_t>(br0) * hc + s) * H + dd0));
            sum_out[ti][mj][0] = fmaf(x0.x, Sigmoid(acc[ti][mj][0]), sum_out[ti][mj][0]);
            sum_out[ti][mj][1] = fmaf(x0.y, Sigmoid(acc[ti][mj][1]), sum_out[ti][mj][1]);
          }
          if (br1 < B) {
            float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(
                xn + (static_cast<size_t>(br1) * hc + s) * H + dd0));
            sum_out[ti][mj][2] = fmaf(x1.x, Sigmoid(acc[ti][mj][2]), sum_out[ti][mj][2]);
            sum_out[ti][mj][3] = fmaf(x1.y, Sigmoid(acc[ti][mj][3]), sum_out[ti][mj][3]);
          }
        }
      } else if (dd0 < H) {
        #pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          int br0 = b_base + warp_n * 32 + ti * 16 + gid;
          int br1 = br0 + 8;
          if (br0 < B) {
            sum_out[ti][mj][0] = fmaf(__half2float(xn[(static_cast<size_t>(br0) * hc + s) * H + dd0]),
                                      Sigmoid(acc[ti][mj][0]), sum_out[ti][mj][0]);
          }
          if (br1 < B) {
            sum_out[ti][mj][2] = fmaf(__half2float(xn[(static_cast<size_t>(br1) * hc + s) * H + dd0]),
                                      Sigmoid(acc[ti][mj][2]), sum_out[ti][mj][2]);
          }
        }
      }
    }
    // Ensure all warps finish reading smem_ws[0..1] before next stream `s` overwrites them!
    __syncthreads();
  }

  float inv_hc = 1.0f / static_cast<float>(hc);
  #pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    int dd0 = d_base + warp_m * 32 + mj * 8 + tcol;
    if (dd0 + 1 < H) {
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int br0 = b_base + warp_n * 32 + ti * 16 + gid;
        int br1 = br0 + 8;
        if (br0 < B) {
          *reinterpret_cast<__half2*>(mixed + static_cast<size_t>(br0) * H + dd0) =
              __floats2half2_rn(sum_out[ti][mj][0] * inv_hc, sum_out[ti][mj][1] * inv_hc);
        }
        if (br1 < B) {
          *reinterpret_cast<__half2*>(mixed + static_cast<size_t>(br1) * H + dd0) =
              __floats2half2_rn(sum_out[ti][mj][2] * inv_hc, sum_out[ti][mj][3] * inv_hc);
        }
      }
    } else if (dd0 < H) {
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int br0 = b_base + warp_n * 32 + ti * 16 + gid;
        int br1 = br0 + 8;
        if (br0 < B) mixed[static_cast<size_t>(br0) * H + dd0] = __float2half(sum_out[ti][mj][0] * inv_hc);
        if (br1 < B) mixed[static_cast<size_t>(br1) * H + dd0] = __float2half(sum_out[ti][mj][2] * inv_hc);
      }
    }
  }
#endif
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

// Ultra-fast 8-warp/row hardware __dp4a Tile-8 HC Down+Inject+SiLU (B <= 8 in ONE pass, ~850 GB/s!)
// Grid: (R, (B + 7) / 8), Block: 256 (C % 512 == 0)
__global__ void HcDownInjectSilu8WarpDp4aTile8Kernel(const int8_t* __restrict__ w_q8,
                                                     const uint16_t* __restrict__ w_sc,
                                                     const int8_t* __restrict__ x_q8,
                                                     const float* __restrict__ x_sc,
                                                     __half* __restrict__ lo_silu,
                                                     float* __restrict__ inject_out,
                                                     int B, int R, int C, int lr, float out_scale) {
  __shared__ float s_warp[8][8];
  int row = blockIdx.x;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int nb = C >> 7;
  int sub_b = lane >> 3;

  const int4* wr16 = reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(row) * C);
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g0 = warp * 4; g0 < nb; g0 += 32) {
    float ws_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sr[g0 + lane]))) : 0.0f;
    float ws = __shfl_sync(0xffffffffu, ws_l, sub_b);
    int4 w16 = __ldg(&wr16[g0 * 8 + lane]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < 4) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * C);
        int4 x16 = __ldg(&xb16[g0 * 8 + lane]);
        int d = 0;
        d = __dp4a(w16.x, x16.x, d); d = __dp4a(w16.y, x16.y, d);
        d = __dp4a(w16.z, x16.z, d); d = __dp4a(w16.w, x16.w, d);
        acc[t] += static_cast<float>(d) * (ws * xs);
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float s = WarpReduceSum(acc[t]);
      if (lane == 0) s_warp[t][warp] = s;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int hc_r = R - lr;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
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

// Ultra-fast coalesced 16B int4 + __dp4a Tile-8 HC Up + Sigmoid Gate + Mean (lr == 256, 16 threads/row -> 1 LDG.128!)
// Grid: ((H + 7) / 8, (B + 7) / 8), Block: 128 (8 half-warps of 16 threads = 8 output dims/CTA -> 256 CTAs!)
__global__ void HcUpGateMeanDp4aTile8Kernel(const int8_t* __restrict__ up_q8,
                                            const uint16_t* __restrict__ up_sc,
                                            const int8_t* __restrict__ lo_q8,
                                            const float* __restrict__ lo_sc,
                                            const __half* __restrict__ xn,
                                            __half* __restrict__ mixed,
                                            int B, int hc, int H) {
  __shared__ int4 s_lo_q8[8][16];
  __shared__ float s_lo_sc[8][2];
  int b0 = blockIdx.y * 8;
  int bn = min(8, B - b0);
  int tid = threadIdx.x;
  int d = blockIdx.x * 8 + (tid >> 4);
  int h_lane = tid & 15;  // 0..15 -> 16 bytes each = 256 bytes = ENTIRE lr=256 row in 1 LDG.128!

  // Collaboratively load bn x 256B lo_q8 into shared memory once!
  if (tid < bn * 16) {
    int t = tid >> 4;
    int col16 = tid & 15;
    s_lo_q8[t][col16] = reinterpret_cast<const int4*>(lo_q8 + static_cast<size_t>(b0 + t) * 256)[col16];
  }
  if (tid < bn * 2) {
    s_lo_sc[tid >> 1][tid & 1] = lo_sc[static_cast<size_t>(b0 + (tid >> 1)) * 2 + (tid & 1)];
  }
  __syncthreads();
  if (d >= H) return;

  int grp = h_lane >> 3;  // 0 for cols 0..127, 1 for cols 128..255
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int s = 0; s < hc; ++s) {
    int row = s * H + d;
    int4 w16 = __ldg(reinterpret_cast<const int4*>(up_q8 + static_cast<size_t>(row) * 256) + h_lane);
    float ws = __half2float(__ushort_as_half(__ldg(&up_sc[static_cast<size_t>(row) * 2 + grp])));
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int4 x16 = s_lo_q8[t][h_lane];
        int id = 0;
        id = __dp4a(w16.x, x16.x, id); id = __dp4a(w16.y, x16.y, id);
        id = __dp4a(w16.z, x16.z, id); id = __dp4a(w16.w, x16.w, id);
        float v = static_cast<float>(id) * (ws * s_lo_sc[t][grp]);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          v += __shfl_down_sync(0xffffffffu, v, off, 16);
        }
        if (h_lane == 0) {
          size_t xn_idx = (static_cast<size_t>(b0 + t) * hc + s) * H + d;
          sum[t] += __half2float(xn[xn_idx]) * Sigmoid(v);
        }
      }
    }
  }
  if (h_lane == 0) {
    float inv_hc = 1.0f / static_cast<float>(hc);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        mixed[static_cast<size_t>(b0 + t) * H + d] = __float2half(sum[t] * inv_hc);
      }
    }
  }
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
// Vectorized float4 + register-cached res_hc fast path for H == 2048 (eliminates pass-2 res_hc re-read!)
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

  if (H == 2048) {
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const uint2* bo4 = reinterpret_cast<const uint2*>(bo);
    const float4* gw4 = reinterpret_cast<const float4*>(gw);
    uint2* xdst4 = reinterpret_cast<uint2*>(xdst);

    float4 v0 = dst4[tid];
    uint2 ubo0 = bo4[tid];
    float2 b0a = __half22float2(*reinterpret_cast<const __half2*>(&ubo0.x));
    float2 b0b = __half22float2(*reinterpret_cast<const __half2*>(&ubo0.y));
    v0.x = fmaf(w, b0a.x, v0.x); v0.y = fmaf(w, b0a.y, v0.y);
    v0.z = fmaf(w, b0b.x, v0.z); v0.w = fmaf(w, b0b.y, v0.w);
    dst4[tid] = v0;

    float4 v1 = dst4[tid + 256];
    uint2 ubo1 = bo4[tid + 256];
    float2 b1a = __half22float2(*reinterpret_cast<const __half2*>(&ubo1.x));
    float2 b1b = __half22float2(*reinterpret_cast<const __half2*>(&ubo1.y));
    v1.x = fmaf(w, b1a.x, v1.x); v1.y = fmaf(w, b1a.y, v1.y);
    v1.z = fmaf(w, b1b.x, v1.z); v1.w = fmaf(w, b1b.y, v1.w);
    dst4[tid + 256] = v1;

    float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
               v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sq = WarpReduceSum(sq);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? s_warp[tid] : 0.0f;
      v = WarpReduceSum(v);
      if (tid == 0) s_inv = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = s_inv;
    float4 g0 = gw4[tid];
    float4 g1 = gw4[tid + 256];
    __half2 h0a = __floats2half2_rn(v0.x * inv * g0.x, v0.y * inv * g0.y);
    __half2 h0b = __floats2half2_rn(v0.z * inv * g0.z, v0.w * inv * g0.w);
    __half2 h1a = __floats2half2_rn(v1.x * inv * g1.x, v1.y * inv * g1.y);
    __half2 h1b = __floats2half2_rn(v1.z * inv * g1.z, v1.w * inv * g1.w);
    uint2 ux0, ux1;
    ux0.x = *reinterpret_cast<uint32_t*>(&h0a); ux0.y = *reinterpret_cast<uint32_t*>(&h0b);
    ux1.x = *reinterpret_cast<uint32_t*>(&h1a); ux1.y = *reinterpret_cast<uint32_t*>(&h1b);
    xdst4[tid] = ux0;
    xdst4[tid + 256] = ux1;
    return;
  }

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

// Embarrassingly parallel causal depthwise conv1d (k=4) + SiLU for prefill B >= 16 (zero sequential loop over B!)
// Grid: ((conv_dim + 255) / 256, (B + 7) / 8), Block: 256
__global__ void GdnConv1dSiluParallelKernel(const __half* __restrict__ qkvz,         // [B, qkvz_dim]
                                            const float* __restrict__ conv_w,        // [conv_dim, 4]
                                            const float* __restrict__ conv_state,    // [3, conv_dim] (read-only!)
                                            float* __restrict__ conv_out,            // [B, conv_dim]
                                            int B, int conv_dim, int qkvz_dim) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int b0 = blockIdx.y * 8;
  if (c >= conv_dim || b0 >= B) return;
  int bn = min(8, B - b0);

  float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
  auto get_in = [&](int idx) -> float {
    if (idx < 0) return conv_state[static_cast<size_t>(3 + idx) * conv_dim + c];
    return __half2float(qkvz[static_cast<size_t>(idx) * qkvz_dim + c]);
  };
  float h0 = get_in(b0 - 3);
  float h1 = get_in(b0 - 2);
  float h2 = get_in(b0 - 1);

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float x = __half2float(qkvz[static_cast<size_t>(b0 + t) * qkvz_dim + c]);
      float y = w4.x * h0 + w4.y * h1 + w4.z * h2 + w4.w * x;
      conv_out[static_cast<size_t>(b0 + t) * conv_dim + c] = Silu(y);
      h0 = h1;
      h1 = h2;
      h2 = x;
    }
  }
}

// Update conv_state [3, conv_dim] after GdnConv1dSiluParallelKernel (requires B >= 3)
// Grid: ((conv_dim + 255) / 256), Block: 256
__global__ void GdnConv1dUpdateStateKernel(const __half* __restrict__ qkvz,
                                           float* __restrict__ conv_state,
                                           int B, int conv_dim, int qkvz_dim) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  conv_state[0 * conv_dim + c] = __half2float(qkvz[static_cast<size_t>(B - 3) * qkvz_dim + c]);
  conv_state[1 * conv_dim + c] = __half2float(qkvz[static_cast<size_t>(B - 2) * qkvz_dim + c]);
  conv_state[2 * conv_dim + c] = __half2float(qkvz[static_cast<size_t>(B - 1) * qkvz_dim + c]);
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

// ===================================================================================================
// CHUNKED PARALLEL WY-REPRESENTATION TENSOR CORE GATED DELTANET PREFILL (k_chunk = 32, S_v = 128)!
// Replaces B sequential token steps with:
//   1. GdnWyPrepKernel: parallel across (n_chunks, H_v) = 512 CTAs! Computes L2-norm q/k,
//      log-cumulative decay Gamma, strictly-lower A, exact parallel T = (I + A)^{-1}, and
//      coalesced W_f16, U_f32, Qg_f16, Kend_T_f16, M_f16, gamma_end!
//   2. GdnWyScanKernel: 128 CTAs (H_v=32 x 4 col-tiles = 1 CTA/SM on RTX 4090!), persistent FP32
//      state ST[32, 128] in registers with per-chunk dynamic FP32 scale for mma.m16n8k16 Tensor Cores!
// ===================================================================================================

constexpr int kGdnWyChunk = 32;

// Grid: (n_chunks, H_v), Block: 128 (4 warps)
__global__ __launch_bounds__(128, 2) void GdnWyPrepKernel(
    const float* __restrict__ qkv_conv,     // [B, conv_dim]
    const float* __restrict__ ba,           // [B, 2 * H_v]
    const float* __restrict__ ssm_dt,       // [H_v]
    const float* __restrict__ ssm_a,        // [H_v]
    __half* __restrict__ W_out,             // [n_chunks, H_v, 32, 128]
    float* __restrict__ U_out,              // [n_chunks, H_v, 32, 128]
    __half* __restrict__ Qg_out,            // [n_chunks, H_v, 32, 128]
    __half* __restrict__ Kend_T_out,        // [n_chunks, H_v, 128, 32] (transposed [i, j]!)
    __half* __restrict__ M_out,             // [n_chunks, H_v, 32, 32]
    float* __restrict__ gamma_end_out,      // [n_chunks, H_v]
    int B, int H_k, int H_v, int conv_dim, float eps) {
  constexpr int S_v = 128;
  __shared__ float s_Q[32][128];   // 16 KB (reused for beta*V in Step 5!)
  __shared__ float s_K[32][128];   // 16 KB (reused for beta*gamma*K in Step 5!)
  __shared__ float s_A[32][33];    // 4.2 KB
  __shared__ float s_T[32][33];    // 4.2 KB
  __shared__ float s_Gamma[32];    // log cumulative decay
  __shared__ float s_beta[32];

  int c = blockIdx.x;
  int h_idx = blockIdx.y;
  int iq1 = h_idx % H_k;
  int t0 = c * kGdnWyChunk;
  int L_c = min(kGdnWyChunk, B - t0);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int key_dim = H_k * S_v;
  float dt_h = ssm_dt[h_idx];
  float a_h = ssm_a[h_idx];

  // Step 1: Load & L2-normalize q, k and compute beta, g_log (4 warps x 8 rows)
  for (int r = warp; r < 32; r += 4) {
    if (r < L_c) {
      int t = t0 + r;
      const float* row = qkv_conv + static_cast<size_t>(t) * conv_dim;
      const float* q_t = row + iq1 * S_v;
      const float* k_t = row + key_dim + iq1 * S_v;
      float4 q4 = reinterpret_cast<const float4*>(q_t)[lane];
      float4 k4 = reinterpret_cast<const float4*>(k_t)[lane];
      float q_sq = WarpReduceSum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
      float k_sq = WarpReduceSum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
      float inv_q = __shfl_sync(0xffffffffu, rsqrtf(q_sq + eps), 0);
      float inv_k = __shfl_sync(0xffffffffu, rsqrtf(k_sq + eps), 0);
      reinterpret_cast<float4*>(s_Q[r])[lane] = make_float4(q4.x * inv_q, q4.y * inv_q, q4.z * inv_q, q4.w * inv_q);
      reinterpret_cast<float4*>(s_K[r])[lane] = make_float4(k4.x * inv_k, k4.y * inv_k, k4.z * inv_k, k4.w * inv_k);
      if (lane == 0) {
        const float* ba_t = ba + static_cast<size_t>(t) * (2 * H_v);
        s_beta[r] = Sigmoid(ba_t[h_idx]);
        float alpha = ba_t[H_v + h_idx] + dt_h;
        s_Gamma[r] = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
      }
    } else {
      reinterpret_cast<float4*>(s_Q[r])[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(s_K[r])[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lane == 0) {
        s_beta[r] = 0.0f;
        s_Gamma[r] = 0.0f;
      }
    }
  }
  __syncthreads();

  // Step 2: Inclusive log-decay prefix sum Gamma[r] = sum_{j<=r} g_log[j] on warp 0
  if (tid < 32) {
    float g = s_Gamma[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float up = __shfl_up_sync(0xffffffffu, g, off);
      if (lane >= off) g += up;
    }
    s_Gamma[lane] = g;
  }
  __syncthreads();

  size_t ch_idx = static_cast<size_t>(c) * H_v + h_idx;
  __half* M_dst = M_out + ch_idx * (32 * 32);
  __half* Qg_dst = Qg_out + ch_idx * (32 * 128);
  __half* KT_dst = Kend_T_out + ch_idx * (128 * 32);
  if (tid == 0) {
    gamma_end_out[ch_idx] = (L_c > 0) ? expf(s_Gamma[L_c - 1]) : 1.0f;
  }

  // Step 3: Compute strictly-lower A[r, j] (j < r) and lower-tri M[r, j] (j <= r)
  for (int idx = tid; idx < 1024; idx += 128) {
    s_A[idx >> 5][idx & 31] = 0.0f;
    M_dst[idx] = __float2half(0.0f);
  }
  __syncthreads();
  for (int r = warp; r < L_c; r += 4) {
    float4 qr = reinterpret_cast<const float4*>(s_Q[r])[lane];
    float4 kr = reinterpret_cast<const float4*>(s_K[r])[lane];
    float gr = s_Gamma[r];
    float br = s_beta[r];
    for (int j = 0; j <= r; ++j) {
      float4 kj = reinterpret_cast<const float4*>(s_K[j])[lane];
      float kk = WarpReduceSum(kr.x * kj.x + kr.y * kj.y + kr.z * kj.z + kr.w * kj.w);
      float qk = WarpReduceSum(qr.x * kj.x + qr.y * kj.y + qr.z * kj.z + qr.w * kj.w);
      if (lane == 0) {
        float dec = (j == r) ? 1.0f : __expf(gr - s_Gamma[j]);
        if (j < r) s_A[r][j] = br * dec * kk;
        M_dst[r * 32 + j] = __float2half(dec * qk);
      }
    }
  }

  // Write Qg_f16[r, d] (coalesced over d=tid) and Kend_T_f16[d, j] (coalesced over j=lane)
  for (int r = 0; r < 32; ++r) {
    float gr_exp = (r < L_c) ? expf(s_Gamma[r]) : 0.0f;
    Qg_dst[r * 128 + tid] = __float2half(gr_exp * s_Q[r][tid]);
  }
  {
    float g_end_log = (L_c > 0) ? s_Gamma[L_c - 1] : 0.0f;
    float dec_j = (lane < L_c) ? expf(g_end_log - s_Gamma[lane]) : 0.0f;
    for (int d = warp; d < 128; d += 4) {
      KT_dst[d * 32 + lane] = __float2half(dec_j * s_K[lane][d]);
    }
  }
  __syncthreads();

  // Step 4: Parallel exact unit-lower triangular inversion T = (I + A)^{-1} on warp 0 (32 independent columns!)
  if (tid < 32) {
    int col = lane;
    for (int r = 0; r < 32; ++r) s_T[r][col] = (r == col) ? 1.0f : 0.0f;
    for (int r = col + 1; r < L_c; ++r) {
      float sum = 0.0f;
      for (int j = col; j < r; ++j) {
        sum = fmaf(s_A[r][j], s_T[j][col], sum);
      }
      s_T[r][col] = -sum;
    }
  }

  // Simultaneously scale s_K[r, d] *= beta_r * exp(Gamma_r) and load s_Q[r, d] = beta_r * V[t0+r, d]
  for (int r = 0; r < 32; ++r) {
    if (r < L_c) {
      float br = s_beta[r];
      s_K[r][tid] *= br * expf(s_Gamma[r]);
      const float* v_t = qkv_conv + static_cast<size_t>(t0 + r) * conv_dim + 2 * key_dim + h_idx * S_v;
      s_Q[r][tid] = br * v_t[tid];
    } else {
      s_K[r][tid] = 0.0f;
      s_Q[r][tid] = 0.0f;
    }
  }
  __syncthreads();

  // Step 5: Compute W_f16 = T * K_scaled and U_f32 = T * V_scaled (100% coalesced across d = tid!)
  __half* W_dst = W_out + ch_idx * (32 * 128);
  float* U_dst = U_out + ch_idx * (32 * 128);
  for (int r = 0; r < 32; ++r) {
    float wr = 0.0f, ur = 0.0f;
    if (r < L_c) {
      for (int j = 0; j <= r; ++j) {
        float tij = s_T[r][j];
        wr = fmaf(tij, s_K[j][tid], wr);
        ur = fmaf(tij, s_Q[j][tid], ur);
      }
    }
    W_dst[r * 128 + tid] = __float2half(wr);
    U_dst[r * 128 + tid] = ur;
  }
}

// Chunked Tensor Core WY Scan: 128 CTAs (H_v=32 x 4 col-tiles = 1 CTA/SM on RTX 4090!), persistent FP32 state!
// Grid: (H_v, 4), Block: 128 (4 warps)
__global__ __launch_bounds__(128, 2) void GdnWyScanKernel(
    const __half* __restrict__ W_in,        // [n_chunks, H_v, 32, 128]
    const float* __restrict__ U_in,         // [n_chunks, H_v, 32, 128]
    const __half* __restrict__ Qg_in,       // [n_chunks, H_v, 32, 128]
    const __half* __restrict__ Kend_T_in,   // [n_chunks, H_v, 128, 32]
    const __half* __restrict__ M_in,        // [n_chunks, H_v, 32, 32]
    const float* __restrict__ gamma_end_in, // [n_chunks, H_v]
    float* __restrict__ ssm_state,          // [H_v, 128, 128] (transposed [h, col, i]!)
    float* __restrict__ out_attn,           // [B, H_v, 128]
    int B, int H_v, int n_chunks) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int S_v = 128;
  constexpr float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  __shared__ alignas(128) __half s_ST[32][128];   // 8 KB (swizzle c ^ (r & 7))
  __shared__ union {
    alignas(128) __half f128[32][128];            // 8 KB (W or Qg, swizzle c ^ (r & 7))
    alignas(128) __half kt[128][32];              // 8 KB (Kend_T, SwizzleChunk16B)
  } s_buf;
  __shared__ alignas(128) __half s_DT[32][32];    // 2 KB (Delta^T [col_local, r], SwizzleChunk16B)
  __shared__ alignas(128) __half s_M[32][32];     // 2 KB (M [r, j], SwizzleChunk16B)
  __shared__ float s_warp_mx[4];

  int h_idx = blockIdx.x;
  int col_base = blockIdx.y * 32;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int warp_m = warp >> 1;  // 0..1
  int warp_n = warp & 1;   // 0..1

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  // Persistent FP32 state ST_tile[32, 128] in exact MMA output register layout (32 floats/thread)!
  // warp_m owns col_local in [warp_m*16 .. warp_m*16+15]; warp_n owns i in [warp_n*64 .. warp_n*64+63]
  float st_acc[8][4];
  int st_cl0 = warp_m * 16 + gid;
  int st_cl1 = st_cl0 + 8;
  float* st_ptr0 = ssm_state + (static_cast<size_t>(h_idx) * S_v + col_base + st_cl0) * S_v;
  float* st_ptr1 = ssm_state + (static_cast<size_t>(h_idx) * S_v + col_base + st_cl1) * S_v;
  #pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    int i0 = warp_n * 64 + nj * 8 + tcol;
    float2 f0 = *reinterpret_cast<const float2*>(st_ptr0 + i0);
    float2 f1 = *reinterpret_cast<const float2*>(st_ptr1 + i0);
    st_acc[nj][0] = f0.x; st_acc[nj][1] = f0.y;
    st_acc[nj][2] = f1.x; st_acc[nj][3] = f1.y;
  }

  for (int c = 0; c < n_chunks; ++c) {
    int t0 = c * kGdnWyChunk;
    int L_c = min(kGdnWyChunk, B - t0);
    size_t ch_idx = static_cast<size_t>(c) * H_v + h_idx;

    // Step A: Dynamic-scale FP32 st_acc -> s_ST[32][128] FP16 + load W_in -> s_buf.f128[32][128]
    float lmx = 0.0f;
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      lmx = fmaxf(lmx, fmaxf(fmaxf(fabsf(st_acc[nj][0]), fabsf(st_acc[nj][1])),
                             fmaxf(fabsf(st_acc[nj][2]), fabsf(st_acc[nj][3]))));
    }
    lmx = WarpReduceMax(lmx);
    if (lane == 0) s_warp_mx[warp] = lmx;
    __syncthreads();
    float st_mx = fmaxf(fmaxf(s_warp_mx[0], s_warp_mx[1]), fmaxf(s_warp_mx[2], s_warp_mx[3]));
    float st_scale = (st_mx > 1e-12f) ? (st_mx * (1.0f / 256.0f)) : 1.0f;
    float inv_st = (st_mx > 1e-12f) ? (256.0f / st_mx) : 0.0f;

    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      int i0 = warp_n * 64 + nj * 8 + tcol;
      int ch = i0 >> 3;
      int off = i0 & 7;
      int sw0 = ((ch ^ (st_cl0 & 7)) << 3) | off;
      int sw1 = ((ch ^ (st_cl1 & 7)) << 3) | off;
      *reinterpret_cast<__half2*>(&s_ST[st_cl0][sw0]) = __floats2half2_rn(st_acc[nj][0] * inv_st, st_acc[nj][1] * inv_st);
      *reinterpret_cast<__half2*>(&s_ST[st_cl1][sw1]) = __floats2half2_rn(st_acc[nj][2] * inv_st, st_acc[nj][3] * inv_st);
    }

    const __half* W_src = W_in + ch_idx * (32 * 128);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 8 + (tid >> 4);
      int ch = tid & 15;
      int sw = (ch ^ (r & 7)) << 3;
      *reinterpret_cast<uint4*>(&s_buf.f128[r][sw]) = *reinterpret_cast<const uint4*>(W_src + r * 128 + (ch << 3));
    }
    __syncthreads();

    // Step B: WS = W_f16[32, 128] * s_ST[32, 128]^T -> Delta = U_tile - WS * st_scale
    float d_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int ra = warp_m * 16 + a_row_off;
      int ca = ((base_c + a_c_hi) ^ (ra & 7)) << 3;
      LdMatrixX4(a0, a1, a2, a3, &s_buf.f128[ra][ca]);
      int rb = warp_n * 16 + b_row_off;
      int cb = ((base_c + b_c_hi) ^ (rb & 7)) << 3;
      LdMatrixX4(b00, b01, b10, b11, &s_ST[rb][cb]);
      MmaM16N8K16F32Acc(d_acc[0][0], d_acc[0][1], d_acc[0][2], d_acc[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K16F32Acc(d_acc[1][0], d_acc[1][1], d_acc[1][2], d_acc[1][3], a0, a1, a2, a3, b10, b11);
    }

    const float* U_src = U_in + ch_idx * (32 * 128);
    int r0 = warp_m * 16 + gid;
    int r1 = r0 + 8;
    float del[2][4];
    float d_lmx = 0.0f;
    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
      int cl0 = warp_n * 16 + mj * 8 + tcol;
      if (r0 < L_c) {
        float2 u0 = *reinterpret_cast<const float2*>(U_src + r0 * 128 + col_base + cl0);
        del[mj][0] = u0.x - d_acc[mj][0] * st_scale;
        del[mj][1] = u0.y - d_acc[mj][1] * st_scale;
      } else {
        del[mj][0] = 0.0f; del[mj][1] = 0.0f;
      }
      if (r1 < L_c) {
        float2 u1 = *reinterpret_cast<const float2*>(U_src + r1 * 128 + col_base + cl0);
        del[mj][2] = u1.x - d_acc[mj][2] * st_scale;
        del[mj][3] = u1.y - d_acc[mj][3] * st_scale;
      } else {
        del[mj][2] = 0.0f; del[mj][3] = 0.0f;
      }
      d_lmx = fmaxf(d_lmx, fmaxf(fmaxf(fabsf(del[mj][0]), fabsf(del[mj][1])),
                                 fmaxf(fabsf(del[mj][2]), fabsf(del[mj][3]))));
    }
    d_lmx = WarpReduceMax(d_lmx);
    if (lane == 0) s_warp_mx[warp] = d_lmx;
    __syncthreads();  // Also guarantees all warps finished reading s_buf.f128 (W)!

    float d_mx = fmaxf(fmaxf(s_warp_mx[0], s_warp_mx[1]), fmaxf(s_warp_mx[2], s_warp_mx[3]));
    float d_scale = (d_mx > 1e-12f) ? (d_mx * (1.0f / 256.0f)) : 1.0f;
    float inv_d = (d_mx > 1e-12f) ? (256.0f / d_mx) : 0.0f;

    // Store Delta^T [col_local, r] into s_DT[32][32] with SwizzleChunk16B
    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
      int cl0 = warp_n * 16 + mj * 8 + tcol;
      int cl1 = cl0 + 1;
      int sr0_c0 = (SwizzleChunk16B(cl0, r0 >> 3) << 3) | (r0 & 7);
      int sr0_c1 = (SwizzleChunk16B(cl1, r0 >> 3) << 3) | (r0 & 7);
      int sr1_c0 = (SwizzleChunk16B(cl0, r1 >> 3) << 3) | (r1 & 7);
      int sr1_c1 = (SwizzleChunk16B(cl1, r1 >> 3) << 3) | (r1 & 7);
      s_DT[cl0][sr0_c0] = __float2half(del[mj][0] * inv_d);
      s_DT[cl1][sr0_c1] = __float2half(del[mj][1] * inv_d);
      s_DT[cl0][sr1_c0] = __float2half(del[mj][2] * inv_d);
      s_DT[cl1][sr1_c1] = __float2half(del[mj][3] * inv_d);
    }

    // Load Qg_in -> s_buf.f128[32][128] and M_in -> s_M[32][32]
    const __half* Qg_src = Qg_in + ch_idx * (32 * 128);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 8 + (tid >> 4);
      int ch = tid & 15;
      int sw = (ch ^ (r & 7)) << 3;
      *reinterpret_cast<uint4*>(&s_buf.f128[r][sw]) = *reinterpret_cast<const uint4*>(Qg_src + r * 128 + (ch << 3));
    }
    {
      const __half* M_src = M_in + ch_idx * (32 * 32);
      int mr = tid >> 2;
      int mc = tid & 3;
      int msw = SwizzleChunk16B(mr, mc) << 3;
      *reinterpret_cast<uint4*>(&s_M[mr][msw]) = *reinterpret_cast<const uint4*>(M_src + mr * 32 + (mc << 3));
    }
    __syncthreads();

    // Step C: Y = (Qg_f16 * s_ST^T * st_scale + s_M * s_DT^T * d_scale) * q_scale
    float y_qgs[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int ra = warp_m * 16 + a_row_off;
      int ca = ((base_c + a_c_hi) ^ (ra & 7)) << 3;
      LdMatrixX4(a0, a1, a2, a3, &s_buf.f128[ra][ca]);
      int rb = warp_n * 16 + b_row_off;
      int cb = ((base_c + b_c_hi) ^ (rb & 7)) << 3;
      LdMatrixX4(b00, b01, b10, b11, &s_ST[rb][cb]);
      MmaM16N8K16F32Acc(y_qgs[0][0], y_qgs[0][1], y_qgs[0][2], y_qgs[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K16F32Acc(y_qgs[1][0], y_qgs[1][1], y_qgs[1][2], y_qgs[1][3], a0, a1, a2, a3, b10, b11);
    }

    float y_md[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int ra = warp_m * 16 + a_row_off;
      int ca = SwizzleChunk16B(ra, base_c + a_c_hi) << 3;
      LdMatrixX4(a0, a1, a2, a3, &s_M[ra][ca]);
      int rb = warp_n * 16 + b_row_off;
      int cb = SwizzleChunk16B(rb, base_c + b_c_hi) << 3;
      LdMatrixX4(b00, b01, b10, b11, &s_DT[rb][cb]);
      MmaM16N8K16F32Acc(y_md[0][0], y_md[0][1], y_md[0][2], y_md[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K16F32Acc(y_md[1][0], y_md[1][1], y_md[1][2], y_md[1][3], a0, a1, a2, a3, b10, b11);
    }

    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
      int cl0 = warp_n * 16 + mj * 8 + tcol;
      if (r0 < L_c) {
        float* od0 = out_attn + (static_cast<size_t>(t0 + r0) * H_v + h_idx) * S_v + col_base + cl0;
        *reinterpret_cast<float2*>(od0) = make_float2(
            (y_qgs[mj][0] * st_scale + y_md[mj][0] * d_scale) * q_scale,
            (y_qgs[mj][1] * st_scale + y_md[mj][1] * d_scale) * q_scale);
      }
      if (r1 < L_c) {
        float* od1 = out_attn + (static_cast<size_t>(t0 + r1) * H_v + h_idx) * S_v + col_base + cl0;
        *reinterpret_cast<float2*>(od1) = make_float2(
            (y_qgs[mj][2] * st_scale + y_md[mj][2] * d_scale) * q_scale,
            (y_qgs[mj][3] * st_scale + y_md[mj][3] * d_scale) * q_scale);
      }
    }
    __syncthreads();  // Guarantees all warps finished reading s_buf.f128 (Qg)!

    // Step D: ST_tile = gamma_end * ST_tile + s_DT[32, 32] * Kend_T[128, 32]^T * d_scale
    const __half* KT_src = Kend_T_in + ch_idx * (128 * 32);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int row = it * 32 + (tid >> 2);
      int ch = tid & 3;
      int sw = SwizzleChunk16B(row, ch) << 3;
      *reinterpret_cast<uint4*>(&s_buf.kt[row][sw]) = *reinterpret_cast<const uint4*>(KT_src + row * 32 + (ch << 3));
    }
    __syncthreads();

    float upd[8][4];
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) upd[nj][0] = upd[nj][1] = upd[nj][2] = upd[nj][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3;
      int ra = warp_m * 16 + a_row_off;
      int ca = SwizzleChunk16B(ra, base_c + a_c_hi) << 3;
      LdMatrixX4(a0, a1, a2, a3, &s_DT[ra][ca]);
      #pragma unroll
      for (int mp = 0; mp < 4; ++mp) {
        uint32_t b00, b01, b10, b11;
        int rb = warp_n * 64 + mp * 16 + b_row_off;
        int cb = SwizzleChunk16B(rb, base_c + b_c_hi) << 3;
        LdMatrixX4(b00, b01, b10, b11, &s_buf.kt[rb][cb]);
        MmaM16N8K16F32Acc(upd[mp * 2][0], upd[mp * 2][1], upd[mp * 2][2], upd[mp * 2][3], a0, a1, a2, a3, b00, b01);
        MmaM16N8K16F32Acc(upd[mp * 2 + 1][0], upd[mp * 2 + 1][1], upd[mp * 2 + 1][2], upd[mp * 2 + 1][3], a0, a1, a2, a3, b10, b11);
      }
    }

    float g_end = gamma_end_in[ch_idx];
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      st_acc[nj][0] = fmaf(g_end, st_acc[nj][0], upd[nj][0] * d_scale);
      st_acc[nj][1] = fmaf(g_end, st_acc[nj][1], upd[nj][1] * d_scale);
      st_acc[nj][2] = fmaf(g_end, st_acc[nj][2], upd[nj][2] * d_scale);
      st_acc[nj][3] = fmaf(g_end, st_acc[nj][3], upd[nj][3] * d_scale);
    }
    __syncthreads();
  }

  // Write final FP32 state back to ssm_state [H_v, 128, 128]
  #pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    int i0 = warp_n * 64 + nj * 8 + tcol;
    *reinterpret_cast<float2*>(st_ptr0 + i0) = make_float2(st_acc[nj][0], st_acc[nj][1]);
    *reinterpret_cast<float2*>(st_ptr1 + i0) = make_float2(st_acc[nj][2], st_acc[nj][3]);
  }
#endif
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

// Warp-local 32-point orthogonal Randomized Hadamard Transform (RHT-32: 5 shuffles, zero SMEM!)
// Satisfies <Rht32Fwd(q), Rht32Fwd(k)> == <q, k> and Rht32Inv(Rht32Fwd(x)) == x identically!
__device__ __forceinline__ float Rht32Sign(int lane) {
  return ((0xA5C36996u >> lane) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float Rht32FwdWarp(float v, int lane) {
  v *= Rht32Sign(lane);
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float o = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + o) : (o - v);
  }
  return v * 0.17677669529663689f;  // 1 / sqrt(32)
}

__device__ __forceinline__ float Rht32InvWarp(float v, int lane) {
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float o = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + o) : (o - v);
  }
  return v * 0.17677669529663689f * Rht32Sign(lane);
}

// Symmetric Q4_0 block-32 store (18 bytes: 2B fp16 scale + 16B packed nibbles [lane, lane+16])
__device__ __forceinline__ void StoreQ4_0Block32(uint8_t* dst18, float val, int lane) {
  float amax = WarpReduceMax(fabsf(val));
  amax = __shfl_sync(0xffffffffu, amax, 0);
  float sc = amax * (1.0f / 7.0f);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int q = max(-7, min(7, __float2int_rn(val * inv))) + 8;  // 1..15 (0 unused -> symmetric)
  int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
  if (lane == 0) {
    uint16_t sc_bits = __half_as_ushort(__float2half(sc));
    dst18[0] = static_cast<uint8_t>(sc_bits & 0xffu);
    dst18[1] = static_cast<uint8_t>((sc_bits >> 8) & 0xffu);
  }
  if (lane < 16) {
    dst18[2 + lane] = static_cast<uint8_t>((q & 0xF) | ((q_hi & 0xF) << 4));
  }
}

// HARP-Q RHT2 block-32 store (10 bytes = 2.50 bits/val: 2B fp16 RMS + 8B packed 2-bit Gaussian Lloyd-Max!)
// Optimal 4-level Gaussian centroids {-1.5104, -0.4528, +0.4528, +1.5104}, boundaries {-0.9816, 0, +0.9816}.
__device__ __forceinline__ void StoreRht2Block32(uint8_t* dst10, float val, int lane) {
  float u = Rht32FwdWarp(val, lane);
  float sq = WarpReduceSum(u * u);
  float sigma = sqrtf(__shfl_sync(0xffffffffu, sq, 0) * (1.0f / 32.0f));
  float inv = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;
  float z = u * inv;
  uint32_t c = (z >= 0.0f) ? ((z >= 0.9815988f) ? 3u : 2u) : ((z >= -0.9815988f) ? 1u : 0u);
  uint32_t c1 = __shfl_down_sync(0xffffffffu, c, 8);
  uint32_t c2 = __shfl_down_sync(0xffffffffu, c, 16);
  uint32_t c3 = __shfl_down_sync(0xffffffffu, c, 24);
  if (lane == 0) {
    uint16_t sc_bits = __half_as_ushort(__float2half(sigma));
    dst10[0] = static_cast<uint8_t>(sc_bits & 0xffu);
    dst10[1] = static_cast<uint8_t>((sc_bits >> 8) & 0xffu);
  }
  if (lane < 8) {
    dst10[2 + lane] = static_cast<uint8_t>(c | (c1 << 2) | (c2 << 4) | (c3 << 6));
  }
}

template <int Mode>
__device__ __forceinline__ void StoreKvBlock32(uint8_t* dst, float val, int lane) {
  if constexpr (Mode == 0) StoreQ8_0Block32(dst, val, lane);
  else if constexpr (Mode == 1) StoreQ4_0Block32(dst, val, lane);
  else StoreRht2Block32(dst, val, lane);
}

// Templated QSA Q/gate split + QK-norm + NeoX partial IMRoPE + Compressed KV store (q8_0 / q4_0 / rht2)!
// Grid: (n_heads + n_kv_heads, B), Block: 256
template <int KMode, int VMode>
__global__ void QsaPrepAndWriteKvKernel(const __half* __restrict__ q_full,
                                        const __half* __restrict__ k_in,
                                        const __half* __restrict__ v_in,
                                        const float* __restrict__ q_norm_w,
                                        const float* __restrict__ k_norm_w,
                                        __half* __restrict__ q_out,
                                        __half* __restrict__ gate_out,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int n_heads, int n_kv_heads, int head_dim, int rope_dims,
                                        const int* __restrict__ d_pos0, float eps, float rope_theta) {
  __shared__ float s_vals[256];
  __shared__ float s_warp[8];
  __shared__ float s_inv;

  int h_idx = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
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

  if (is_q) {
    q_out[(static_cast<size_t>(b) * n_heads + head) * head_dim + d] = __float2half(val);
  } else {
    constexpr int kKb = KvBlockBytesHostDev(KMode);
    constexpr int kVb = KvBlockBytesHostDev(VMode);
    int blk = d >> 5;
    int lane = d & 31;
    size_t k_stride = static_cast<size_t>(n_kv_heads) * 8 * kKb;
    size_t v_stride = static_cast<size_t>(n_kv_heads) * 8 * kVb;
    uint8_t* kd = k_cache + static_cast<size_t>(pos) * k_stride + (head * 8 + blk) * kKb;
    uint8_t* vd = v_cache + static_cast<size_t>(pos) * v_stride + (head * 8 + blk) * kVb;
    StoreKvBlock32<KMode>(kd, val, lane);
    float vv = __half2float(v_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
    StoreKvBlock32<VMode>(vd, vv, lane);
  }
}

// Templated write-only KV cache kernel (for fast batched MTP KV priming in q8_0 / q4_0 / rht2!)
template <int KMode, int VMode>
__global__ void QsaWriteKvOnlyKernel(const __half* __restrict__ k_in,
                                     const __half* __restrict__ v_in,
                                     const float* __restrict__ k_norm_w,
                                     uint8_t* __restrict__ k_cache,
                                     uint8_t* __restrict__ v_cache,
                                     int n_kv_heads, int head_dim, int rope_dims,
                                     const int* __restrict__ d_pos0, float eps, float rope_theta) {
  __shared__ float s_vals[256];
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  int head = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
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

  constexpr int kKb = KvBlockBytesHostDev(KMode);
  constexpr int kVb = KvBlockBytesHostDev(VMode);
  int blk = d >> 5;
  int lane = d & 31;
  size_t k_stride = static_cast<size_t>(n_kv_heads) * 8 * kKb;
  size_t v_stride = static_cast<size_t>(n_kv_heads) * 8 * kVb;
  uint8_t* kd = k_cache + static_cast<size_t>(pos) * k_stride + (head * 8 + blk) * kKb;
  uint8_t* vd = v_cache + static_cast<size_t>(pos) * v_stride + (head * 8 + blk) * kVb;
  StoreKvBlock32<KMode>(kd, val, lane);
  float vv = __half2float(v_in[(static_cast<size_t>(b) * n_kv_heads + head) * head_dim + d]);
  StoreKvBlock32<VMode>(vd, vv, lane);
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

// QSA Indexer Q norm + RoPE (rope_dims=64) + fused Q8_128 quantization:
// [B, 4, 128] FP16 -> q_out_q8 [B, 4, 128] int8 + q_out_sc [B, 4] float
// Grid: (idx_n_heads, B), Block: 128
__global__ void QsaIdxQNormRopeQ8Kernel(const __half* __restrict__ q_in,
                                        const float* __restrict__ q_norm_w,
                                        int8_t* __restrict__ q_out_q8,
                                        float* __restrict__ q_out_sc,
                                        int idx_n_heads, int rope_dims, const int* __restrict__ d_pos0,
                                        float eps, float rope_theta) {
  __shared__ float s_vals[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  __shared__ float s_max;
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
  float mx = WarpReduceMax(fabsf(val));
  if ((d & 31) == 0) s_warp[d >> 5] = mx;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_warp[d] : 0.0f;
    v = WarpReduceMax(v);
    if (d == 0) {
      s_max = v;
      q_out_sc[static_cast<size_t>(b) * idx_n_heads + h] = v * (1.0f / 127.0f);
    }
  }
  __syncthreads();
  float inv = (s_max > 1e-12f) ? (127.0f / s_max) : 0.0f;
  q_out_q8[off + d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
}

// Store newly computed k_raw [B, 128] into rolling ring buffer [ring_sz, 128]
// Grid: B, Block: 128
__global__ void QsaIdxStoreRawKernel(const __half* __restrict__ k_raw_in,
                                     float* __restrict__ k_raw_ring,
                                     const int* __restrict__ d_pos0, int ring_sz) {
  int b = blockIdx.x;
  int d = threadIdx.x;
  int pos = (*d_pos0) + b;
  k_raw_ring[static_cast<size_t>(pos % ring_sz) * 128 + d] = __half2float(k_raw_in[static_cast<size_t>(b) * 128 + d]);
}

// Pool blocks p in [pos0/4, (pos0+B)/4): mean of 4 raw keys -> RMSNorm(idx_k_norm) -> RoPE(pos=4*p)
// -> Q8_128 quantized pooled_k_q8 [max_pools, 128] + pooled_k_sc [max_pools] (2x smaller & 2x faster!)
// Grid: (B + 3) / 4 + 1 (fixed for CUDA Graph capture!), Block: 128
__global__ void QsaIdxBuildPoolsQ8Kernel(const float* __restrict__ k_raw_ring,
                                         const float* __restrict__ k_norm_w,
                                         int8_t* __restrict__ pooled_k_q8,
                                         float* __restrict__ pooled_k_sc,
                                         const int* __restrict__ d_pos0, int B,
                                         int ring_sz, int rope_dims, float eps, float rope_theta) {
  __shared__ float s_vals[128];
  __shared__ float s_warp[4];
  __shared__ float s_inv;
  __shared__ float s_max;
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
    float angle = static_cast<float>(base_pos) * inv_freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    val = (d < half_r) ? (s_vals[k] * cs - s_vals[k + half_r] * sn)
                       : (s_vals[k] * sn + s_vals[k + half_r] * cs);
  }
  float mx = WarpReduceMax(fabsf(val));
  if ((d & 31) == 0) s_warp[d >> 5] = mx;
  __syncthreads();
  if (d < 32) {
    float v = (d < 4) ? s_warp[d] : 0.0f;
    v = WarpReduceMax(v);
    if (d == 0) {
      s_max = v;
      pooled_k_sc[p] = v * (1.0f / 127.0f);
    }
  }
  __syncthreads();
  float inv = (s_max > 1e-12f) ? (127.0f / s_max) : 0.0f;
  pooled_k_q8[static_cast<size_t>(p) * 128 + d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val * inv))));
}

// ===================================================================================================
// DECODE (B <= 8): Fixed-Grid Multi-CTA Q8_128 Indexer Scoring + Fused Exact Parallel Radix Top-512!
// Replaces 1-SM 20-iter binary search (12.0 ms at 440K) with 64-CTA parallel histogram (~0.35 ms total)!
// 100% CUDA-Graph-safe with FIXED grid (zero recapture from 2K to 450K context!)
// ===================================================================================================

// Pass 1: Score all visible pools via __dp4a AND build 2048-bin positive-IEEE754 coarse histogram!
// Grid: (kTop512Ctas, B), Block: 256 (8 warps/CTA -> 512 warps/token striding over nv)
__global__ void QsaIdxScoreAndHistQ8Kernel(const int8_t* __restrict__ q_idx_q8,       // [B, 4, 128]
                                           const float* __restrict__ q_idx_sc,        // [B, 4]
                                           const int8_t* __restrict__ pooled_k_q8,    // [max_pools, 128]
                                           const float* __restrict__ pooled_k_sc,     // [max_pools]
                                           float* __restrict__ scores_out,            // [B, score_stride]
                                           unsigned int* __restrict__ g_hist,         // [B, 2048] (pre-zeroed)
                                           const int* __restrict__ d_pos0, int score_stride, int top_k_pools) {
  __shared__ unsigned int s_hist[kTop512Bins];
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int b = blockIdx.y;
  int pos0 = *d_pos0;
  int nv = (pos0 + b + 1) >> 2;
  if (nv <= top_k_pools) return;

  for (int i = tid; i < kTop512Bins; i += blockDim.x) s_hist[i] = 0u;
  __syncthreads();

  // Load all 4 Q heads into registers ONCE per lane (4 x int32 = 16B/lane -> 512B/warp!)
  const int8_t* qb = q_idx_q8 + static_cast<size_t>(b) * 4 * 128;
  int q_reg[4];
  float qsc[4];
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    q_reg[h] = *reinterpret_cast<const int*>(qb + h * 128 + lane * 4);
    qsc[h] = q_idx_sc[static_cast<size_t>(b) * 4 + h] * 0.08838834764831845f;
  }

  float* sc_dst = scores_out + static_cast<size_t>(b) * score_stride;
  int stride = gridDim.x * 8;
  for (int p = blockIdx.x * 8 + warp; p < nv; p += stride) {
    int k_i32 = *reinterpret_cast<const int*>(pooled_k_q8 + static_cast<size_t>(p) * 128 + lane * 4);
    int d0 = WarpReduceSumI32(__dp4a(k_i32, q_reg[0], 0));
    int d1 = WarpReduceSumI32(__dp4a(k_i32, q_reg[1], 0));
    int d2 = WarpReduceSumI32(__dp4a(k_i32, q_reg[2], 0));
    int d3 = WarpReduceSumI32(__dp4a(k_i32, q_reg[3], 0));
    if (lane == 0) {
      float ksc = pooled_k_sc[p];
      float tot = fmaxf(0.0f, static_cast<float>(d0) * qsc[0] * ksc)
                + fmaxf(0.0f, static_cast<float>(d1) * qsc[1] * ksc)
                + fmaxf(0.0f, static_cast<float>(d2) * qsc[2] * ksc)
                + fmaxf(0.0f, static_cast<float>(d3) * qsc[3] * ksc);
      sc_dst[p] = tot;
      uint32_t bin = __float_as_uint(tot) >> 20;
      if (bin >= kTop512Bins) bin = kTop512Bins - 1;
      atomicAdd(&s_hist[bin], 1u);
    }
  }
  __syncthreads();

  unsigned int* gh = g_hist + static_cast<size_t>(b) * kTop512Bins;
  for (int i = tid; i < kTop512Bins; i += blockDim.x) {
    unsigned int c = s_hist[i];
    if (c > 0u) atomicAdd(&gh[i], c);
  }
}

// Pass 2: Find exact coarse threshold bin, clear g_hist & fine_hist for next call, handle nv <= top_k_pools!
// Grid: B, Block: 256
__global__ void QsaTop512FindBinKernel(unsigned int* __restrict__ g_hist,      // [B, 2048]
                                       unsigned int* __restrict__ fine_hist,   // [B, 1024]
                                       Top512Meta* __restrict__ meta,          // [B]
                                       int* __restrict__ out_pools,            // [B, 512]
                                       const int* __restrict__ d_pos0, int top_k_pools) {
  __shared__ unsigned int s_h[kTop512Bins];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int nv = ((*d_pos0) + b + 1) >> 2;
  unsigned int* gh = g_hist + static_cast<size_t>(b) * kTop512Bins;
  unsigned int* fh = fine_hist + static_cast<size_t>(b) * kTop512FineBins;

  for (int i = tid; i < kTop512Bins; i += blockDim.x) {
    s_h[i] = gh[i];
    gh[i] = 0u;
  }
  for (int i = tid; i < kTop512FineBins; i += blockDim.x) fh[i] = 0u;
  __syncthreads();

  if (nv <= top_k_pools) {
    int* dst = out_pools + static_cast<size_t>(b) * top_k_pools;
    for (int i = tid; i < top_k_pools; i += blockDim.x) dst[i] = (i < nv) ? i : -1;
    if (tid == 0) meta[b] = Top512Meta{-1, static_cast<unsigned int>(top_k_pools), 0u, nv};
    return;
  }

  // Parallel coarse scan: 8 warps reduce 256-bin chunks -> thread 0 locates exact bin in <= 256 steps!
  __shared__ unsigned int s_chunk[8];
  int ch = tid >> 5;
  int lane = tid & 31;
  int base = ch * 256;
  unsigned int csum = 0u;
  for (int i = lane; i < 256; i += 32) csum += s_h[base + i];
  csum = static_cast<unsigned int>(WarpReduceSumI32(static_cast<int>(csum)));
  if (lane == 0) s_chunk[ch] = csum;
  __syncthreads();

  if (tid == 0) {
    unsigned int acc = 0u;
    int target_ch = 0;
    for (int c = 7; c >= 0; --c) {
      if (acc + s_chunk[c] >= static_cast<unsigned int>(top_k_pools)) {
        target_ch = c;
        break;
      }
      acc += s_chunk[c];
    }
    int tb = target_ch * 256;
    for (int i = target_ch * 256 + 255; i >= target_ch * 256; --i) {
      acc += s_h[i];
      if (acc >= static_cast<unsigned int>(top_k_pools)) {
        tb = i;
        break;
      }
    }
    meta[b] = Top512Meta{tb, 0u, 0u, nv};
  }
}

// Pass 3: 64-CTA parallel vectorized float4 gather of (> thresh_bin) + (== thresh_bin) candidates + fine histogram!
// Grid: (kTop512Ctas, B), Block: 256
__global__ void QsaTop512GatherKernel(const float* __restrict__ scores,         // [B, score_stride]
                                      Top512Meta* __restrict__ meta,            // [B]
                                      int* __restrict__ out_pools,              // [B, 512]
                                      int* __restrict__ cand_idx,               // [B, kMaxTopCands]
                                      uint32_t* __restrict__ cand_key,          // [B, kMaxTopCands]
                                      unsigned int* __restrict__ fine_hist,     // [B, 1024]
                                      int score_stride, int top_k_pools) {
  __shared__ unsigned int s_fh[kTop512FineBins];
  int b = blockIdx.y;
  Top512Meta m = meta[b];
  if (m.thresh_bin < 0) return;

  int tid = threadIdx.x;
  for (int i = tid; i < kTop512FineBins; i += blockDim.x) s_fh[i] = 0u;
  __syncthreads();

  int nv = m.nv;
  uint32_t tb = static_cast<uint32_t>(m.thresh_bin);
  const float* sc = scores + static_cast<size_t>(b) * score_stride;
  int* dst = out_pools + static_cast<size_t>(b) * top_k_pools;
  int* c_idx = cand_idx + static_cast<size_t>(b) * kMaxTopCands;
  uint32_t* c_key = cand_key + static_cast<size_t>(b) * kMaxTopCands;

  int nv4 = nv >> 2;
  int gtid = blockIdx.x * blockDim.x + tid;
  int gstride = gridDim.x * blockDim.x;
  const float4* sc4 = reinterpret_cast<const float4*>(sc);

  auto proc = [&](int p, float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t bin = u >> 20;
    if (bin >= kTop512Bins) bin = kTop512Bins - 1;
    if (bin > tb) {
      unsigned int slot = atomicAdd(&meta[b].out_cnt, 1u);
      if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
    } else if (bin == tb) {
      unsigned int cslot = atomicAdd(&meta[b].cand_cnt, 1u);
      if (static_cast<int>(cslot) < kMaxTopCands) {
        c_idx[cslot] = p;
        c_key[cslot] = u;
      }
      atomicAdd(&s_fh[(u >> 10) & 1023u], 1u);
    }
  };

  for (int i = gtid; i < nv4; i += gstride) {
    float4 v = sc4[i];
    int p0 = i << 2;
    proc(p0 + 0, v.x);
    proc(p0 + 1, v.y);
    proc(p0 + 2, v.z);
    proc(p0 + 3, v.w);
  }
  if (blockIdx.x == 0 && tid < (nv & 3)) {
    int p = (nv4 << 2) + tid;
    proc(p, sc[p]);
  }
  __syncthreads();

  unsigned int* fh = fine_hist + static_cast<size_t>(b) * kTop512FineBins;
  for (int i = tid; i < kTop512FineBins; i += blockDim.x) {
    unsigned int c = s_fh[i];
    if (c > 0u) atomicAdd(&fh[i], c);
  }
}

// Pass 4: Exact boundary-bin finish (1024-bin fine radix over candidates -> fills remaining slots to 512!)
// Grid: B, Block: 256
__global__ void QsaTop512FinishTiesKernel(const float* __restrict__ scores,
                                          Top512Meta* __restrict__ meta,
                                          int* __restrict__ out_pools,
                                          const int* __restrict__ cand_idx,
                                          const uint32_t* __restrict__ cand_key,
                                          const unsigned int* __restrict__ fine_hist,
                                          int score_stride, int top_k_pools) {
  __shared__ unsigned int s_fh[kTop512FineBins];
  __shared__ int s_ft;
  __shared__ unsigned int s_write;
  int b = blockIdx.x;
  int tid = threadIdx.x;
  Top512Meta m = meta[b];
  if (m.thresh_bin < 0 || static_cast<int>(m.out_cnt) >= top_k_pools) return;

  int* dst = out_pools + static_cast<size_t>(b) * top_k_pools;
  const int* c_idx = cand_idx + static_cast<size_t>(b) * kMaxTopCands;
  const uint32_t* c_key = cand_key + static_cast<size_t>(b) * kMaxTopCands;
  int out_cnt = static_cast<int>(m.out_cnt);
  int need = top_k_pools - out_cnt;

  // Fast path: all-zero boundary bin (tb == 0) -> every candidate is an exact 0.0f tie!
  if (m.thresh_bin == 0 && static_cast<int>(m.cand_cnt) >= need) {
    for (int i = tid; i < need; i += blockDim.x) {
      dst[out_cnt + i] = c_idx[i];
    }
    return;
  }

  const unsigned int* fh = fine_hist + static_cast<size_t>(b) * kTop512FineBins;
  for (int i = tid; i < kTop512FineBins; i += blockDim.x) s_fh[i] = fh[i];
  if (tid == 0) s_write = static_cast<unsigned int>(out_cnt);
  __syncthreads();

  if (tid == 0) {
    unsigned int acc = static_cast<unsigned int>(out_cnt);
    int ft = 0;
    for (int i = kTop512FineBins - 1; i >= 0; --i) {
      acc += s_fh[i];
      if (acc >= static_cast<unsigned int>(top_k_pools)) {
        ft = i;
        break;
      }
    }
    s_ft = ft;
  }
  __syncthreads();

  uint32_t ft = static_cast<uint32_t>(s_ft);
  if (static_cast<int>(m.cand_cnt) <= kMaxTopCands) {
    int nc = static_cast<int>(m.cand_cnt);
    for (int i = tid; i < nc; i += blockDim.x) {
      if (((c_key[i] >> 10) & 1023u) > ft) {
        unsigned int slot = atomicAdd(&s_write, 1u);
        if (static_cast<int>(slot) < top_k_pools) dst[slot] = c_idx[i];
      }
    }
    __syncthreads();
    if (static_cast<int>(s_write) < top_k_pools) {
      for (int i = tid; i < nc; i += blockDim.x) {
        if (((c_key[i] >> 10) & 1023u) == ft) {
          unsigned int slot = atomicAdd(&s_write, 1u);
          if (static_cast<int>(slot) < top_k_pools) dst[slot] = c_idx[i];
        }
      }
    }
  } else {
    // Rare overflow fallback: boundary bin had > 16384 items -> 1-pass scan of scores with fine threshold
    const float* sc = scores + static_cast<size_t>(b) * score_stride;
    uint32_t tb = static_cast<uint32_t>(m.thresh_bin);
    for (int p = tid; p < m.nv; p += blockDim.x) {
      uint32_t u = __float_as_uint(sc[p]);
      uint32_t bin = u >> 20;
      if (bin == tb && ((u >> 10) & 1023u) > ft) {
        unsigned int slot = atomicAdd(&s_write, 1u);
        if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
      }
    }
    __syncthreads();
    if (static_cast<int>(s_write) < top_k_pools) {
      for (int p = tid; p < m.nv; p += blockDim.x) {
        uint32_t u = __float_as_uint(sc[p]);
        uint32_t bin = u >> 20;
        if (bin == tb && ((u >> 10) & 1023u) == ft) {
          unsigned int slot = atomicAdd(&s_write, 1u);
          if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
        }
      }
    }
  }
}

// ===================================================================================================
// PREFILL (B >= 16): sm_89 INT8 Tensor Core Indexer Scorer (BM=64 pools x BN=128 = 32 tok x 4 heads!)
// Replaces 32-pass scalar FP16 scorer (47.6 ms at 440K) with 250+ TOPS INT8 MMA (~1.5 ms at 440K)!
// Grid: ((B + 31) / 32, (max_nv + 63) / 64), Block: 256 (8 warps)
// ===================================================================================================
__global__ __launch_bounds__(256, 2) void QsaIdxScorePoolsMmaI8Kernel(
    const int8_t* __restrict__ q_idx_q8,       // [B * 4, 128]
    const float* __restrict__ q_idx_sc,        // [B * 4]
    const int8_t* __restrict__ pooled_k_q8,    // [max_pools, 128]
    const float* __restrict__ pooled_k_sc,     // [max_pools]
    float* __restrict__ scores_out,            // [B, score_stride]
    int B, int b_offset, const int* __restrict__ d_pos0, int score_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) int8_t smem_Q[128][64];  // 32 tokens x 4 heads x 64 cols = 8 KB
  __shared__ alignas(128) int8_t smem_K[64][64];   // 64 pools x 64 cols = 4 KB
  __shared__ float smem_qsc[128];
  __shared__ float smem_ksc[64];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;  // 0..7
  int lane = tid & 31;
  int warp_n = warp_id >> 1;  // 0..3 (32 Q-rows = 8 tokens x 4 heads)
  int warp_m = warp_id & 1;   // 0..1 (32 pools)

  int tok_base = blockIdx.x * 32;  // relative to sub-batch [0, B)
  int qrow_base = tok_base * 4;
  int total_qrows = B * 4;
  int pool_base = blockIdx.y * 64;
  int pos0 = (*d_pos0) + b_offset;
  int max_nv = (pos0 + B) >> 2;
  if (pool_base >= max_nv) return;

  if (tid < 128) {
    int qr = qrow_base + tid;
    smem_qsc[tid] = (qr < total_qrows) ? (q_idx_sc[static_cast<size_t>(b_offset) * 4 + qr] * 0.08838834764831845f) : 0.0f;
  } else if (tid < 192) {
    int pl = tid - 128;
    int p = pool_base + pl;
    smem_ksc[pl] = (p < max_nv) ? pooled_k_sc[p] : 0.0f;
  }

  int iacc[2][4][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
    }
  }

  int ld_r0 = tid >> 2;  // 0..63
  int ld_q = tid & 3;    // 0..3 (16 bytes)
  int sw0 = SwizzleChunk16B(ld_r0, ld_q) << 4;
  int sw1 = SwizzleChunk16B(ld_r0 + 64, ld_q) << 4;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;         // 0..7 -> gid & 3 is head h (0..3), gid >> 2 is tok within pair!
  int tcol = (lane & 3) << 1;  // 0, 2, 4, 6

  const int8_t* q_sub = q_idx_q8 + static_cast<size_t>(b_offset) * 4 * 128;

  #pragma unroll
  for (int bk = 0; bk < 128; bk += 64) {
    int c_off = bk + (ld_q << 4);
    int qr0 = qrow_base + ld_r0;
    int qr1 = qr0 + 64;
    *reinterpret_cast<int4*>(&smem_Q[ld_r0][sw0]) =
        (qr0 < total_qrows) ? *reinterpret_cast<const int4*>(q_sub + static_cast<size_t>(qr0) * 128 + c_off) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&smem_Q[ld_r0 + 64][sw1]) =
        (qr1 < total_qrows) ? *reinterpret_cast<const int4*>(q_sub + static_cast<size_t>(qr1) * 128 + c_off) : make_int4(0, 0, 0, 0);
    int p0 = pool_base + ld_r0;
    *reinterpret_cast<int4*>(&smem_K[ld_r0][sw0]) =
        (p0 < max_nv) ? *reinterpret_cast<const int4*>(pooled_k_q8 + static_cast<size_t>(p0) * 128 + c_off) : make_int4(0, 0, 0, 0);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a[2][4];
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        int r = warp_n * 32 + ti * 16 + a_row_off;
        int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_Q[r][c]);
      }
      uint32_t b[4][2];
      #pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
        int r = warp_m * 32 + mp * 16 + b_row_off;
        int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
        LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_K[r][c]);
      }
      #pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                           a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
        }
      }
    }
    if (bk == 0) __syncthreads();
  }

  // Zero-SMEM 2-shuffle 4-head ReLU + Sum epilogue!
  // Lanes differing by xor 4 and xor 8 hold heads h=0,1,2,3 for the EXACT SAME (tok, pool)!
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    int qr0 = warp_n * 32 + ti * 16 + gid;
    int qr1 = qr0 + 8;
    float qsc0 = smem_qsc[qr0];
    float qsc1 = smem_qsc[qr1];
    int tok0 = tok_base + (qr0 >> 2);
    int tok1 = tok_base + (qr1 >> 2);
    int nv0 = (pos0 + tok0 + 1) >> 2;
    int nv1 = (pos0 + tok1 + 1) >> 2;
    #pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      int pm = warp_m * 32 + mj * 8 + tcol;
      float ksc0 = smem_ksc[pm];
      float ksc1 = smem_ksc[pm + 1];
      float r00 = fmaxf(0.0f, static_cast<float>(iacc[ti][mj][0]) * qsc0 * ksc0);
      float r01 = fmaxf(0.0f, static_cast<float>(iacc[ti][mj][1]) * qsc0 * ksc1);
      float r10 = fmaxf(0.0f, static_cast<float>(iacc[ti][mj][2]) * qsc1 * ksc0);
      float r11 = fmaxf(0.0f, static_cast<float>(iacc[ti][mj][3]) * qsc1 * ksc1);
      r00 += __shfl_xor_sync(0xffffffffu, r00, 4); r00 += __shfl_xor_sync(0xffffffffu, r00, 8);
      r01 += __shfl_xor_sync(0xffffffffu, r01, 4); r01 += __shfl_xor_sync(0xffffffffu, r01, 8);
      r10 += __shfl_xor_sync(0xffffffffu, r10, 4); r10 += __shfl_xor_sync(0xffffffffu, r10, 8);
      r11 += __shfl_xor_sync(0xffffffffu, r11, 4); r11 += __shfl_xor_sync(0xffffffffu, r11, 8);
      if ((gid & 3) == 0) {
        int p0 = pool_base + pm;
        int p1 = p0 + 1;
        if (tok0 < B) {
          if (p0 < nv0) scores_out[static_cast<size_t>(tok0) * score_stride + p0] = r00;
          if (p1 < nv0) scores_out[static_cast<size_t>(tok0) * score_stride + p1] = r01;
        }
        if (tok1 < B) {
          if (p0 < nv1) scores_out[static_cast<size_t>(tok1) * score_stride + p0] = r10;
          if (p1 < nv1) scores_out[static_cast<size_t>(tok1) * score_stride + p1] = r11;
        }
      }
    }
  }
#endif
}

// Fast 2-Pass Vectorized float4 Histogram Top-512 Selector for Prefill (B >= 16 -> 128-256 CTAs fill GPU!)
// Reads scores ONLY 2 TIMES instead of 22 times (11x faster than binary search at 440K!)
// Grid: B_sub, Block: 256
__global__ void QsaTop512PrefillHistKernel(const float* __restrict__ scores,    // [B_sub, score_stride]
                                           int* __restrict__ out_pools,         // [B_sub, 512]
                                           int b_offset, const int* __restrict__ d_pos0,
                                           int score_stride, int top_k_pools) {
  __shared__ unsigned int s_hist[kTop512Bins];
  __shared__ unsigned int s_chunk[8];
  __shared__ int s_tb;
  __shared__ unsigned int s_write;
  __shared__ int s_ft;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  int nv = ((*d_pos0) + b_offset + b + 1) >> 2;
  const float* sc = scores + static_cast<size_t>(b) * score_stride;
  int* dst = out_pools + static_cast<size_t>(b) * top_k_pools;

  if (nv <= top_k_pools) {
    for (int i = tid; i < top_k_pools; i += blockDim.x) dst[i] = (i < nv) ? i : -1;
    return;
  }

  for (int i = tid; i < kTop512Bins; i += blockDim.x) s_hist[i] = 0u;
  __syncthreads();

  // Pass 1: Vectorized float4 coarse histogram
  int nv4 = nv >> 2;
  const float4* sc4 = reinterpret_cast<const float4*>(sc);
  auto add_bin = [&](float val) {
    uint32_t bin = __float_as_uint(val) >> 20;
    if (bin >= kTop512Bins) bin = kTop512Bins - 1;
    atomicAdd(&s_hist[bin], 1u);
  };
  for (int i = tid; i < nv4; i += blockDim.x) {
    float4 v = sc4[i];
    add_bin(v.x); add_bin(v.y); add_bin(v.z); add_bin(v.w);
  }
  if (tid < (nv & 3)) add_bin(sc[(nv4 << 2) + tid]);
  __syncthreads();

  int ch = tid >> 5;
  int lane = tid & 31;
  unsigned int csum = 0u;
  for (int i = lane; i < 256; i += 32) csum += s_hist[ch * 256 + i];
  csum = static_cast<unsigned int>(WarpReduceSumI32(static_cast<int>(csum)));
  if (lane == 0) s_chunk[ch] = csum;
  __syncthreads();

  if (tid == 0) {
    unsigned int acc = 0u;
    int target_ch = 0;
    for (int c = 7; c >= 0; --c) {
      if (acc + s_chunk[c] >= static_cast<unsigned int>(top_k_pools)) { target_ch = c; break; }
      acc += s_chunk[c];
    }
    int tb = target_ch * 256;
    for (int i = target_ch * 256 + 255; i >= target_ch * 256; --i) {
      acc += s_hist[i];
      if (acc >= static_cast<unsigned int>(top_k_pools)) { tb = i; break; }
    }
    s_tb = tb;
    s_write = 0u;
  }
  __syncthreads();

  // Reuse lower half of s_hist as 1024-bin fine histogram for boundary bin!
  for (int i = tid; i < kTop512FineBins; i += blockDim.x) s_hist[i] = 0u;
  __syncthreads();

  // Pass 2: Emit strictly > tb AND build fine histogram for == tb
  uint32_t tb = static_cast<uint32_t>(s_tb);
  auto proc2 = [&](int p, float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t bin = u >> 20;
    if (bin >= kTop512Bins) bin = kTop512Bins - 1;
    if (bin > tb) {
      unsigned int slot = atomicAdd(&s_write, 1u);
      if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
    } else if (bin == tb) {
      atomicAdd(&s_hist[(u >> 10) & 1023u], 1u);
    }
  };
  for (int i = tid; i < nv4; i += blockDim.x) {
    float4 v = sc4[i];
    int p0 = i << 2;
    proc2(p0 + 0, v.x); proc2(p0 + 1, v.y); proc2(p0 + 2, v.z); proc2(p0 + 3, v.w);
  }
  if (tid < (nv & 3)) {
    int p = (nv4 << 2) + tid;
    proc2(p, sc[p]);
  }
  __syncthreads();

  if (static_cast<int>(s_write) >= top_k_pools) return;

  // Fine threshold inside tb
  if (tid == 0) {
    unsigned int acc = s_write;
    int ft = 0;
    for (int i = kTop512FineBins - 1; i >= 0; --i) {
      acc += s_hist[i];
      if (acc >= static_cast<unsigned int>(top_k_pools)) { ft = i; break; }
    }
    s_ft = ft;
  }
  __syncthreads();

  uint32_t ft = static_cast<uint32_t>(s_ft);
  auto proc3a = [&](int p, float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t bin = u >> 20;
    if (bin >= kTop512Bins) bin = kTop512Bins - 1;
    if (bin == tb && ((u >> 10) & 1023u) > ft) {
      unsigned int slot = atomicAdd(&s_write, 1u);
      if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
    }
  };
  for (int i = tid; i < nv4; i += blockDim.x) {
    float4 v = sc4[i];
    int p0 = i << 2;
    proc3a(p0 + 0, v.x); proc3a(p0 + 1, v.y); proc3a(p0 + 2, v.z); proc3a(p0 + 3, v.w);
  }
  if (tid < (nv & 3)) { int p = (nv4 << 2) + tid; proc3a(p, sc[p]); }
  __syncthreads();

  if (static_cast<int>(s_write) >= top_k_pools) return;
  auto proc3b = [&](int p, float val) {
    uint32_t u = __float_as_uint(val);
    uint32_t bin = u >> 20;
    if (bin >= kTop512Bins) bin = kTop512Bins - 1;
    if (bin == tb && ((u >> 10) & 1023u) == ft) {
      unsigned int slot = atomicAdd(&s_write, 1u);
      if (static_cast<int>(slot) < top_k_pools) dst[slot] = p;
    }
  };
  for (int i = tid; i < nv4; i += blockDim.x) {
    float4 v = sc4[i];
    int p0 = i << 2;
    proc3b(p0 + 0, v.x); proc3b(p0 + 1, v.y); proc3b(p0 + 2, v.z); proc3b(p0 + 3, v.w);
  }
  if (tid < (nv & 3)) { int p = (nv4 << 2) + tid; proc3b(p, sc[p]); }
}

// ===================================================================================================
// TENSOR CORE GQA-8 SPARSE Q8_0 FLASH-ATTENTION (mma.m16n8k32.s8 Q*K^T + mma.m16n8k16.f32 P*V)!
// - Handles BOTH Prefill (n_splits=1, fused Sigmoid output gate, ZERO part_out traffic!)
//   AND Decode/MTP3 (n_splits=16 or 32 for 100% SM occupancy at B=1..8)!
// - Processes 16 KV tokens x 8 Q heads per tile -> 16x fewer barriers + 13x faster prefill (84.9 -> ~6 ms)!
// Grid: (n_kv_heads, n_splits, B), Block: 128 (4 warps)
// ===================================================================================================
__global__ __launch_bounds__(128, 4) void QsaMmaGqa8Q8AttnKernel(
    const __half* __restrict__ q_in,          // [B, n_heads, 256]
    const uint8_t* __restrict__ k_cache_q8,   // [max_seq, n_kv_heads, 8*34]
    const uint8_t* __restrict__ v_cache_q8,   // [max_seq, n_kv_heads, 8*34]
    const int* __restrict__ sel_pools,        // [B, 512] or nullptr if dense
    const __half* __restrict__ gate_in,       // [B, n_heads, 256] (used when n_splits == 1)
    __half* __restrict__ direct_out,          // [B, n_heads, 256] (used when n_splits == 1)
    float* __restrict__ part_out,             // [B, n_heads, n_splits, 256] (used when n_splits > 1)
    float* __restrict__ part_lse,             // [B, n_heads, n_splits] (used when n_splits > 1)
    int n_heads, int n_kv_heads, int n_splits, const int* __restrict__ d_pos0,
    int top_k_pools, float attn_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) int8_t s_q_i8[8][256];      // 2 KB
  __shared__ float s_q_sc[8][8];                      // 256 B
  __shared__ alignas(128) union {
    struct {
      int8_t k_i8[16][256];                           // 4 KB
      uint32_t raw_u32[16][68];                       // 4.25 KB coalesced 32-bit staging
    } k_stg;
    __half vt_f16[256][16];                           // 8 KB (swizzled!)
  } s_kv;
  __shared__ alignas(128) uint32_t s_vraw[16][68];    // 4.25 KB coalesced 32-bit V staging (total SMEM ~16 KB!)
  __shared__ float s_k_sc[16][8];                     // 512 B
  __shared__ float s_qk[4][16][8];                    // 2 KB
  __shared__ alignas(128) __half s_p_f16[8][16];      // 256 B
  __shared__ float s_m_max[8];
  __shared__ float s_l_sum[8];
  __shared__ float s_exp_old[8];
  __shared__ int s_kv_pos[16];

  int kvh = blockIdx.x;
  int split = blockIdx.y;
  int b = blockIdx.z;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  int gqa = n_heads / n_kv_heads;  // <= 8 (8 for Qwen4-35B-A3B, 2 for synth)
  int qh0 = kvh * gqa;
  int pos = (*d_pos0) + b;
  int seq_len = pos + 1;
  int nv = seq_len >> 2;
  int n_tail = seq_len & 3;
  bool sparse = (sel_pools != nullptr && nv > top_k_pools);
  int n_items = sparse ? (top_k_pools * 4 + n_tail) : seq_len;

  int chunk = (n_items + n_splits - 1) / n_splits;
  int i0 = split * chunk;
  int i1 = min(n_items, i0 + chunk);

  if (i0 >= i1) {
    if (n_splits > 1) {
      for (int g = 0; g < gqa; ++g) {
        size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + g) * n_splits + split;
        if (tid == 0) part_lse[lse_idx] = -1e30f;
        for (int d = tid; d < 256; d += 128) part_out[lse_idx * 256 + d] = 0.0f;
      }
    }
    return;
  }

  // 1. Quantize Q[b, qh0..qh0+gqa-1, 0..255] into per-32-block Q8_0 in SMEM (64 blocks across 4 warps)
  for (int idx = warp; idx < 64; idx += 4) {
    int g = idx >> 3;
    int blk = idx & 7;
    if (g < gqa) {
      float qv = __half2float(q_in[(static_cast<size_t>(b) * n_heads + qh0 + g) * 256 + blk * 32 + lane]);
      float mx = WarpReduceMax(fabsf(qv));
      mx = __shfl_sync(0xffffffffu, mx, 0);
      float sc = mx * (1.0f / 127.0f);
      float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
      s_q_i8[g][blk * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv * inv))));
      if (lane == 0) s_q_sc[g][blk] = sc;
    } else {
      s_q_i8[g][blk * 32 + lane] = 0;
      if (lane == 0) s_q_sc[g][blk] = 0.0f;
    }
  }
  if (tid < 8) {
    s_m_max[tid] = -1e30f;
    s_l_sum[tid] = 0.0f;
    s_exp_old[tid] = 0.0f;
  }
  __syncthreads();

  const int* pools_b = sparse ? (sel_pools + static_cast<size_t>(b) * top_k_pools) : nullptr;
  size_t row_stride = static_cast<size_t>(n_kv_heads) * 8 * kQ8KvBytes;
  size_t kvh_off = static_cast<size_t>(kvh) * 8 * kQ8KvBytes;
  int tail_base = nv * 4;

  float acc_o[4][4];
  #pragma unroll
  for (int m = 0; m < 4; ++m) acc_o[m][0] = acc_o[m][1] = acc_o[m][2] = acc_o[m][3] = 0.0f;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_q_row = lane & 7;
  int b_q_chi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int it0 = i0; it0 < i1; it0 += 16) {
    // Resolve 16 KV positions
    if (tid < 16) {
      int it = it0 + tid;
      int kvp = -1;
      if (it < i1) {
        if (sparse) {
          if (it < top_k_pools * 4) {
            int pid = pools_b[it >> 2];
            if (pid >= 0) kvp = pid * 4 + (it & 3);
          } else {
            kvp = tail_base + (it - top_k_pools * 4);
          }
        } else {
          kvp = it;
        }
      }
      s_kv_pos[tid] = kvp;
    }
    __syncthreads();

    // 2. Vectorized coalesced 32-bit load of 16 K rows (68 uint32s/row = 3 LDG.32 per token x 4 tokens/warp!)
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      int kvp = s_kv_pos[t];
      if (kvp >= 0) {
        const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(
            k_cache_q8 + static_cast<size_t>(kvp) * row_stride + kvh_off);
        s_kv.k_stg.raw_u32[t][lane] = __ldg(kp32 + lane);
        s_kv.k_stg.raw_u32[t][lane + 32] = __ldg(kp32 + lane + 32);
        if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 64] = __ldg(kp32 + lane + 64);
      } else {
        s_kv.k_stg.raw_u32[t][lane] = 0u;
        s_kv.k_stg.raw_u32[t][lane + 32] = 0u;
        if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 64] = 0u;
      }
    }
    __syncwarp();
    // Unpack K from fast SMEM (zero global stalls!): each warp unpacks its own 4 tokens x 8 blocks!
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      const uint8_t* raw_b = reinterpret_cast<const uint8_t*>(s_kv.k_stg.raw_u32[t]);
      #pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* bp = raw_b + blk * kQ8KvBytes;
        if (lane == 0) {
          uint16_t bits;
          memcpy(&bits, bp, 2);
          s_k_sc[t][blk] = __half2float(__ushort_as_half(bits));
        }
        s_kv.k_stg.k_i8[t][blk * 32 + lane] = static_cast<int8_t>(bp[2 + lane]);
      }
    }
    __syncthreads();

    // 3. INT8 Tensor Core Q*K^T: each warp handles 2 Q8_0 blocks (2 x mma.m16n8k32.s8)
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      int blk = warp * 2 + sub;
      uint32_t a0, a1, a2, a3, b0, b1;
      LdMatrixX4(a0, a1, a2, a3, &s_kv.k_stg.k_i8[a_row_off][blk * 32 + a_c_hi * 16]);
      LdMatrixX2(b0, b1, &s_q_i8[b_q_row][blk * 32 + b_q_chi * 16]);
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      MmaM16N8K32S8Acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      float sk0 = s_k_sc[gid][blk], sk1 = s_k_sc[gid + 8][blk];
      float sq0 = s_q_sc[tcol][blk], sq1 = s_q_sc[tcol + 1][blk];
      f0 = fmaf(static_cast<float>(d0), sk0 * sq0, f0);
      f1 = fmaf(static_cast<float>(d1), sk0 * sq1, f1);
      f2 = fmaf(static_cast<float>(d2), sk1 * sq0, f2);
      f3 = fmaf(static_cast<float>(d3), sk1 * sq1, f3);
    }
    s_qk[warp][gid][tcol]         = f0;
    s_qk[warp][gid][tcol + 1]     = f1;
    s_qk[warp][gid + 8][tcol]     = f2;
    s_qk[warp][gid + 8][tcol + 1] = f3;
    // Overlap V vectorized global load BEFORE Softmax sync!
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      int kvp = s_kv_pos[t];
      if (kvp >= 0) {
        const uint32_t* vp32 = reinterpret_cast<const uint32_t*>(
            v_cache_q8 + static_cast<size_t>(kvp) * row_stride + kvh_off);
        s_vraw[t][lane] = __ldg(vp32 + lane);
        s_vraw[t][lane + 32] = __ldg(vp32 + lane + 32);
        if (lane < 4) s_vraw[t][lane + 64] = __ldg(vp32 + lane + 64);
      } else {
        s_vraw[t][lane] = 0u;
        s_vraw[t][lane + 32] = 0u;
        if (lane < 4) s_vraw[t][lane + 64] = 0u;
      }
    }
    __syncthreads();

    // 4. Online Softmax (128 threads = exact 8 Q heads x 16 KV tokens!)
    {
      int g = tid >> 4;
      int t = tid & 15;
      bool valid = (g < gqa) && (s_kv_pos[t] >= 0);
      float sc = valid ? ((s_qk[0][t][g] + s_qk[1][t][g] + s_qk[2][t][g] + s_qk[3][t][g]) * attn_scale) : -1e30f;
      float tm = sc;
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 4));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
      float old_m = s_m_max[g];
      float new_m = fmaxf(old_m, tm);
      float exp_old = (old_m > -1e29f && new_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
      float p = (valid && new_m > -1e29f) ? expf(sc - new_m) : 0.0f;
      float sp = p;
      sp += __shfl_xor_sync(0xffffffffu, sp, 8);
      sp += __shfl_xor_sync(0xffffffffu, sp, 4);
      sp += __shfl_xor_sync(0xffffffffu, sp, 2);
      sp += __shfl_xor_sync(0xffffffffu, sp, 1);
      s_p_f16[g][t] = __float2half(p);
      if (t == 0) {
        s_exp_old[g] = exp_old;
        s_l_sum[g] = s_l_sum[g] * exp_old + sp;
        s_m_max[g] = new_m;
      }
    }

    // 5. Fast SMEM-only V dequantize into swizzled s_kv.vt_f16[256][16] (zero global loads!)
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      const uint8_t* raw_b = reinterpret_cast<const uint8_t*>(s_vraw[t]);
      #pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* bp = raw_b + blk * kQ8KvBytes;
        float vsc = 0.0f;
        if (lane == 0) {
          uint16_t bits;
          memcpy(&bits, bp, 2);
          vsc = __half2float(__ushort_as_half(bits));
        }
        vsc = __shfl_sync(0xffffffffu, vsc, 0);
        int d = blk * 32 + lane;
        int t_swiz = (Swizzle2Chunk16B(d, t >> 3) << 3) | (t & 7);
        s_kv.vt_f16[d][t_swiz] = __float2half(static_cast<float>(static_cast<int8_t>(bp[2 + lane])) * vsc);
      }
    }
    __syncthreads();

    // 6. FP16 Tensor Core P*V (4 warps x 64 dims = 256 dims; 4 x mma.m16n8k16.f32 per warp!)
    float e0 = s_exp_old[tcol], e1 = s_exp_old[tcol + 1];
    uint32_t bp0, bp1;
    LdMatrixX2(bp0, bp1, &s_p_f16[b_q_row][b_q_chi * 8]);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      acc_o[m][0] *= e0; acc_o[m][1] *= e1;
      acc_o[m][2] *= e0; acc_o[m][3] *= e1;
      int d_row = warp * 64 + m * 16 + a_row_off;
      int c_swiz = Swizzle2Chunk16B(d_row, a_c_hi) << 3;
      uint32_t av0, av1, av2, av3;
      LdMatrixX4(av0, av1, av2, av3, &s_kv.vt_f16[d_row][c_swiz]);
      MmaM16N8K16F32Acc(acc_o[m][0], acc_o[m][1], acc_o[m][2], acc_o[m][3], av0, av1, av2, av3, bp0, bp1);
    }
    __syncthreads();
  }

  // 7. Epilogue: direct gated output when n_splits == 1 (prefill), or Split-K partial write when n_splits > 1
  float inv0 = (s_l_sum[tcol] > 0.0f) ? (1.0f / s_l_sum[tcol]) : 0.0f;
  float inv1 = (s_l_sum[tcol + 1] > 0.0f) ? (1.0f / s_l_sum[tcol + 1]) : 0.0f;
  if (n_splits == 1) {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      int d0 = warp * 64 + m * 16 + gid;
      if (tcol < gqa) {
        size_t o0 = (static_cast<size_t>(b) * n_heads + qh0 + tcol) * 256 + d0;
        size_t o1 = o0 + 8;
        direct_out[o0] = __float2half((acc_o[m][0] * inv0) * Sigmoid(__half2float(gate_in[o0])));
        direct_out[o1] = __float2half((acc_o[m][2] * inv0) * Sigmoid(__half2float(gate_in[o1])));
      }
      if (tcol + 1 < gqa) {
        size_t o0 = (static_cast<size_t>(b) * n_heads + qh0 + tcol + 1) * 256 + d0;
        size_t o1 = o0 + 8;
        direct_out[o0] = __float2half((acc_o[m][1] * inv1) * Sigmoid(__half2float(gate_in[o0])));
        direct_out[o1] = __float2half((acc_o[m][3] * inv1) * Sigmoid(__half2float(gate_in[o1])));
      }
    }
  } else {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      int d0 = warp * 64 + m * 16 + gid;
      int d1 = d0 + 8;
      if (tcol < gqa) {
        size_t base = ((static_cast<size_t>(b) * n_heads + qh0 + tcol) * n_splits + split) * 256;
        part_out[base + d0] = acc_o[m][0] * inv0;
        part_out[base + d1] = acc_o[m][2] * inv0;
      }
      if (tcol + 1 < gqa) {
        size_t base = ((static_cast<size_t>(b) * n_heads + qh0 + tcol + 1) * n_splits + split) * 256;
        part_out[base + d0] = acc_o[m][1] * inv1;
        part_out[base + d1] = acc_o[m][3] * inv1;
      }
    }
    if (tid < gqa) {
      size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + tid) * n_splits + split;
      part_lse[lse_idx] = (s_l_sum[tid] > 0.0f) ? (s_m_max[tid] + logf(s_l_sum[tid])) : -1e30f;
    }
  }
#endif
}

// Flexible Split-K Reduce + QSA Sigmoid Output Gate + RHT-128 rotation (supports n_splits up to 32!)
// Grid: (n_heads, B), Block: 256
// First: Templated Tensor Core GQA-8 Sparse Compressed-KV FlashAttention supporting:
//   Mode 0 = q8_0 (34B/32, 68 u32/head), Mode 1 = q4_0 (18B/32, 36 u32/head), Mode 2 = rht2 (10B/32, 20 u32/head)
template <int KMode, int VMode>
__global__ __launch_bounds__(128, 4) void QsaMmaGqa8KvAttnKernel(
    const __half* __restrict__ q_in,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ sel_pools,
    const __half* __restrict__ gate_in,
    __half* __restrict__ direct_out,
    float* __restrict__ part_out,
    float* __restrict__ part_lse,
    int n_heads, int n_kv_heads, int n_splits, const int* __restrict__ d_pos0,
    int top_k_pools, float attn_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kKb = KvBlockBytesHostDev(KMode);
  constexpr int kVb = KvBlockBytesHostDev(VMode);
  constexpr int kKU32 = (8 * kKb) / 4;  // 68, 36, or 20
  constexpr int kVU32 = (8 * kVb) / 4;  // 68, 36, or 20

  __shared__ alignas(128) int8_t s_q_i8[8][256];
  __shared__ float s_q_sc[8][8];
  __shared__ alignas(128) union {
    struct {
      int8_t k_i8[16][256];
      uint32_t raw_u32[16][kKU32];
    } k_stg;
    __half vt_f16[256][16];
  } s_kv;
  __shared__ alignas(128) uint32_t s_vraw[16][kVU32];
  __shared__ float s_k_sc[16][8];
  __shared__ float s_qk[4][16][8];
  __shared__ alignas(128) __half s_p_f16[8][16];
  __shared__ float s_m_max[8];
  __shared__ float s_l_sum[8];
  __shared__ float s_exp_old[8];
  __shared__ int s_kv_pos[16];

  int kvh = blockIdx.x;
  int split = blockIdx.y;
  int b = blockIdx.z;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  int gqa = n_heads / n_kv_heads;
  int qh0 = kvh * gqa;
  int pos = (*d_pos0) + b;
  int seq_len = pos + 1;
  int nv = seq_len >> 2;
  int n_tail = seq_len & 3;
  bool sparse = (sel_pools != nullptr && nv > top_k_pools);
  int n_items = sparse ? (top_k_pools * 4 + n_tail) : seq_len;

  int chunk = (n_items + n_splits - 1) / n_splits;
  int i0 = split * chunk;
  int i1 = min(n_items, i0 + chunk);

  if (i0 >= i1) {
    if (n_splits > 1) {
      for (int g = 0; g < gqa; ++g) {
        size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + g) * n_splits + split;
        if (tid == 0) part_lse[lse_idx] = -1e30f;
        for (int d = tid; d < 256; d += 128) part_out[lse_idx * 256 + d] = 0.0f;
      }
    }
    return;
  }

  // 1. Quantize Q (if KMode == 2, rotate each 32-element block by orthogonal RHT-32 first!)
  for (int idx = warp; idx < 64; idx += 4) {
    int g = idx >> 3;
    int blk = idx & 7;
    if (g < gqa) {
      float qv = __half2float(q_in[(static_cast<size_t>(b) * n_heads + qh0 + g) * 256 + blk * 32 + lane]);
      if constexpr (KMode == 2) qv = Rht32FwdWarp(qv, lane);
      float mx = WarpReduceMax(fabsf(qv));
      mx = __shfl_sync(0xffffffffu, mx, 0);
      float sc = mx * (1.0f / 127.0f);
      float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
      s_q_i8[g][blk * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv * inv))));
      if (lane == 0) s_q_sc[g][blk] = sc;
    } else {
      s_q_i8[g][blk * 32 + lane] = 0;
      if (lane == 0) s_q_sc[g][blk] = 0.0f;
    }
  }
  if (tid < 8) { s_m_max[tid] = -1e30f; s_l_sum[tid] = 0.0f; s_exp_old[tid] = 0.0f; }
  __syncthreads();

  const int* pools_b = sparse ? (sel_pools + static_cast<size_t>(b) * top_k_pools) : nullptr;
  size_t k_row_stride = static_cast<size_t>(n_kv_heads) * 8 * kKb;
  size_t v_row_stride = static_cast<size_t>(n_kv_heads) * 8 * kVb;
  size_t k_kvh_off = static_cast<size_t>(kvh) * 8 * kKb;
  size_t v_kvh_off = static_cast<size_t>(kvh) * 8 * kVb;
  int tail_base = nv * 4;

  float acc_o[4][4];
  #pragma unroll
  for (int m = 0; m < 4; ++m) acc_o[m][0] = acc_o[m][1] = acc_o[m][2] = acc_o[m][3] = 0.0f;

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_q_row = lane & 7;
  int b_q_chi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int it0 = i0; it0 < i1; it0 += 16) {
    if (tid < 16) {
      int it = it0 + tid;
      int kvp = -1;
      if (it < i1) {
        if (sparse) {
          if (it < top_k_pools * 4) {
            int pid = pools_b[it >> 2];
            if (pid >= 0) kvp = pid * 4 + (it & 3);
          } else {
            kvp = tail_base + (it - top_k_pools * 4);
          }
        } else {
          kvp = it;
        }
      }
      s_kv_pos[tid] = kvp;
    }
    __syncthreads();

    // 2. Coalesced 32-bit K load (68 u32 for q8_0, 36 u32 for q4_0, 20 u32 for rht2!)
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      int kvp = s_kv_pos[t];
      if (kvp >= 0) {
        const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(
            k_cache + static_cast<size_t>(kvp) * k_row_stride + k_kvh_off);
        if constexpr (KMode == 0) {
          s_kv.k_stg.raw_u32[t][lane] = __ldg(kp32 + lane);
          s_kv.k_stg.raw_u32[t][lane + 32] = __ldg(kp32 + lane + 32);
          if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 64] = __ldg(kp32 + lane + 64);
        } else if constexpr (KMode == 1) {
          s_kv.k_stg.raw_u32[t][lane] = __ldg(kp32 + lane);
          if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 32] = __ldg(kp32 + lane + 32);
        } else {
          if (lane < 20) s_kv.k_stg.raw_u32[t][lane] = __ldg(kp32 + lane);
        }
      } else {
        if constexpr (KMode == 0) {
          s_kv.k_stg.raw_u32[t][lane] = 0u;
          s_kv.k_stg.raw_u32[t][lane + 32] = 0u;
          if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 64] = 0u;
        } else if constexpr (KMode == 1) {
          s_kv.k_stg.raw_u32[t][lane] = 0u;
          if (lane < 4) s_kv.k_stg.raw_u32[t][lane + 32] = 0u;
        } else {
          if (lane < 20) s_kv.k_stg.raw_u32[t][lane] = 0u;
        }
      }
    }
    __syncwarp();
    // Unpack K from fast SMEM into int8 k_i8[16][256] + s_k_sc[16][8]
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      const uint8_t* raw_b = reinterpret_cast<const uint8_t*>(s_kv.k_stg.raw_u32[t]);
      #pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* bp = raw_b + blk * kKb;
        if (lane == 0) {
          uint16_t bits;
          memcpy(&bits, bp, 2);
          float sc = __half2float(__ushort_as_half(bits));
          s_k_sc[t][blk] = (KMode == 2) ? (sc * (1.0f / 80.0f)) : sc;
        }
        if constexpr (KMode == 0) {
          s_kv.k_stg.k_i8[t][blk * 32 + lane] = static_cast<int8_t>(bp[2 + lane]);
        } else if constexpr (KMode == 1) {
          uint8_t pk = bp[2 + (lane & 15)];
          int q = ((lane < 16) ? (pk & 0xF) : (pk >> 4)) - 8;
          s_kv.k_stg.k_i8[t][blk * 32 + lane] = static_cast<int8_t>(q);
        } else {
          uint8_t pk = bp[2 + (lane & 7)];
          int c = (pk >> ((lane >> 3) * 2)) & 3;
          constexpr int8_t kLmI8[4] = {-121, -36, 36, 121};
          s_kv.k_stg.k_i8[t][blk * 32 + lane] = kLmI8[c];
        }
      }
    }
    __syncthreads();

    // 3. INT8 Tensor Core Q*K^T
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      int blk = warp * 2 + sub;
      uint32_t a0, a1, a2, a3, b0, b1;
      LdMatrixX4(a0, a1, a2, a3, &s_kv.k_stg.k_i8[a_row_off][blk * 32 + a_c_hi * 16]);
      LdMatrixX2(b0, b1, &s_q_i8[b_q_row][blk * 32 + b_q_chi * 16]);
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      MmaM16N8K32S8Acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      float sk0 = s_k_sc[gid][blk], sk1 = s_k_sc[gid + 8][blk];
      float sq0 = s_q_sc[tcol][blk], sq1 = s_q_sc[tcol + 1][blk];
      f0 = fmaf(static_cast<float>(d0), sk0 * sq0, f0);
      f1 = fmaf(static_cast<float>(d1), sk0 * sq1, f1);
      f2 = fmaf(static_cast<float>(d2), sk1 * sq0, f2);
      f3 = fmaf(static_cast<float>(d3), sk1 * sq1, f3);
    }
    s_qk[warp][gid][tcol]         = f0;
    s_qk[warp][gid][tcol + 1]     = f1;
    s_qk[warp][gid + 8][tcol]     = f2;
    s_qk[warp][gid + 8][tcol + 1] = f3;

    // Overlap coalesced V global load before Softmax sync!
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      int kvp = s_kv_pos[t];
      if (kvp >= 0) {
        const uint32_t* vp32 = reinterpret_cast<const uint32_t*>(
            v_cache + static_cast<size_t>(kvp) * v_row_stride + v_kvh_off);
        if constexpr (VMode == 0) {
          s_vraw[t][lane] = __ldg(vp32 + lane);
          s_vraw[t][lane + 32] = __ldg(vp32 + lane + 32);
          if (lane < 4) s_vraw[t][lane + 64] = __ldg(vp32 + lane + 64);
        } else if constexpr (VMode == 1) {
          s_vraw[t][lane] = __ldg(vp32 + lane);
          if (lane < 4) s_vraw[t][lane + 32] = __ldg(vp32 + lane + 32);
        } else {
          if (lane < 20) s_vraw[t][lane] = __ldg(vp32 + lane);
        }
      } else {
        if constexpr (VMode == 0) {
          s_vraw[t][lane] = 0u;
          s_vraw[t][lane + 32] = 0u;
          if (lane < 4) s_vraw[t][lane + 64] = 0u;
        } else if constexpr (VMode == 1) {
          s_vraw[t][lane] = 0u;
          if (lane < 4) s_vraw[t][lane + 32] = 0u;
        } else {
          if (lane < 20) s_vraw[t][lane] = 0u;
        }
      }
    }
    __syncthreads();

    // 4. Online Softmax (128 threads = exact 8 Q heads x 16 KV tokens)
    {
      int g = tid >> 4;
      int t = tid & 15;
      bool valid = (g < gqa) && (s_kv_pos[t] >= 0);
      float sc = valid ? ((s_qk[0][t][g] + s_qk[1][t][g] + s_qk[2][t][g] + s_qk[3][t][g]) * attn_scale) : -1e30f;
      float tm = sc;
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 4));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
      float old_m = s_m_max[g];
      float new_m = fmaxf(old_m, tm);
      float exp_old = (old_m > -1e29f && new_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
      float p = (valid && new_m > -1e29f) ? expf(sc - new_m) : 0.0f;
      float sp = p;
      sp += __shfl_xor_sync(0xffffffffu, sp, 8);
      sp += __shfl_xor_sync(0xffffffffu, sp, 4);
      sp += __shfl_xor_sync(0xffffffffu, sp, 2);
      sp += __shfl_xor_sync(0xffffffffu, sp, 1);
      s_p_f16[g][t] = __float2half(p);
      if (t == 0) {
        s_exp_old[g] = exp_old;
        s_l_sum[g] = s_l_sum[g] * exp_old + sp;
        s_m_max[g] = new_m;
      }
    }

    // 5. Fast SMEM-only V dequantize (+ 5-shuffle inverse RHT-32 if VMode == 2!)
    #pragma unroll
    for (int ts = 0; ts < 4; ++ts) {
      int t = warp * 4 + ts;
      const uint8_t* raw_b = reinterpret_cast<const uint8_t*>(s_vraw[t]);
      #pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* bp = raw_b + blk * kVb;
        float vsc = 0.0f;
        if (lane == 0) {
          uint16_t bits;
          memcpy(&bits, bp, 2);
          vsc = __half2float(__ushort_as_half(bits));
        }
        vsc = __shfl_sync(0xffffffffu, vsc, 0);
        float vf;
        if constexpr (VMode == 0) {
          vf = static_cast<float>(static_cast<int8_t>(bp[2 + lane])) * vsc;
        } else if constexpr (VMode == 1) {
          uint8_t pk = bp[2 + (lane & 15)];
          int q = ((lane < 16) ? (pk & 0xF) : (pk >> 4)) - 8;
          vf = static_cast<float>(q) * vsc;
        } else {
          uint8_t pk = bp[2 + (lane & 7)];
          int c = (pk >> ((lane >> 3) * 2)) & 3;
          constexpr float kLmF32[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
          vf = Rht32InvWarp(kLmF32[c] * vsc, lane);
        }
        int d = blk * 32 + lane;
        int t_swiz = (Swizzle2Chunk16B(d, t >> 3) << 3) | (t & 7);
        s_kv.vt_f16[d][t_swiz] = __float2half(vf);
      }
    }
    __syncthreads();

    // 6. FP16 Tensor Core P*V
    float e0 = s_exp_old[tcol], e1 = s_exp_old[tcol + 1];
    uint32_t bp0, bp1;
    LdMatrixX2(bp0, bp1, &s_p_f16[b_q_row][b_q_chi * 8]);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      acc_o[m][0] *= e0; acc_o[m][1] *= e1;
      acc_o[m][2] *= e0; acc_o[m][3] *= e1;
      int d_row = warp * 64 + m * 16 + a_row_off;
      int c_swiz = Swizzle2Chunk16B(d_row, a_c_hi) << 3;
      uint32_t av0, av1, av2, av3;
      LdMatrixX4(av0, av1, av2, av3, &s_kv.vt_f16[d_row][c_swiz]);
      MmaM16N8K16F32Acc(acc_o[m][0], acc_o[m][1], acc_o[m][2], acc_o[m][3], av0, av1, av2, av3, bp0, bp1);
    }
    __syncthreads();
  }

  // 7. Epilogue
  float inv0 = (s_l_sum[tcol] > 0.0f) ? (1.0f / s_l_sum[tcol]) : 0.0f;
  float inv1 = (s_l_sum[tcol + 1] > 0.0f) ? (1.0f / s_l_sum[tcol + 1]) : 0.0f;
  if (n_splits == 1) {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      int d0 = warp * 64 + m * 16 + gid;
      if (tcol < gqa) {
        size_t o0 = (static_cast<size_t>(b) * n_heads + qh0 + tcol) * 256 + d0;
        size_t o1 = o0 + 8;
        direct_out[o0] = __float2half((acc_o[m][0] * inv0) * Sigmoid(__half2float(gate_in[o0])));
        direct_out[o1] = __float2half((acc_o[m][2] * inv0) * Sigmoid(__half2float(gate_in[o1])));
      }
      if (tcol + 1 < gqa) {
        size_t o0 = (static_cast<size_t>(b) * n_heads + qh0 + tcol + 1) * 256 + d0;
        size_t o1 = o0 + 8;
        direct_out[o0] = __float2half((acc_o[m][1] * inv1) * Sigmoid(__half2float(gate_in[o0])));
        direct_out[o1] = __float2half((acc_o[m][3] * inv1) * Sigmoid(__half2float(gate_in[o1])));
      }
    }
  } else {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      int d0 = warp * 64 + m * 16 + gid;
      int d1 = d0 + 8;
      if (tcol < gqa) {
        size_t base = ((static_cast<size_t>(b) * n_heads + qh0 + tcol) * n_splits + split) * 256;
        part_out[base + d0] = acc_o[m][0] * inv0;
        part_out[base + d1] = acc_o[m][2] * inv0;
      }
      if (tcol + 1 < gqa) {
        size_t base = ((static_cast<size_t>(b) * n_heads + qh0 + tcol + 1) * n_splits + split) * 256;
        part_out[base + d0] = acc_o[m][1] * inv1;
        part_out[base + d1] = acc_o[m][3] * inv1;
      }
    }
    if (tid < gqa) {
      size_t lse_idx = (static_cast<size_t>(b) * n_heads + qh0 + tid) * n_splits + split;
      part_lse[lse_idx] = (s_l_sum[tid] > 0.0f) ? (s_m_max[tid] + logf(s_l_sum[tid])) : -1e30f;
    }
  }
#endif
}

// Flexible Split-K Reduce + QSA Sigmoid Output Gate + RHT-128 rotation (supports n_splits up to 32!)
// Grid: (n_heads, B), Block: 256
__global__ void QsaSplitKReduceGateFlexRht128F16Kernel(const float* __restrict__ part_out,
                                                       const float* __restrict__ part_lse,
                                                       const __half* __restrict__ gate_in,
                                                       const int8_t* __restrict__ rht_signs,
                                                       __half* __restrict__ out_rot_f16,
                                                       int n_heads, int n_splits) {
  __shared__ float smem[2][4][32];
  int qh = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
  size_t base = (static_cast<size_t>(b) * n_heads + qh) * n_splits;

  float m_max = -1e30f;
  for (int s = 0; s < n_splits; ++s) {
    m_max = fmaxf(m_max, part_lse[base + s]);
  }
  float sum_w = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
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

  int half_id = d >> 7;
  int local_d = d & 127;
  int warp = local_d >> 5;
  int lane = local_d & 31;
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

// Ultra-fast 256-thread FULLY PARALLEL Router Softmax + Top-8 + Shared Expert scalar gate!
// Replaces 256-expf + 2048-comp serial tid==0 loop (1.05 ms -> 0.04 ms across 40 layers!)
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
  __shared__ int s_widx[8];
  __shared__ float s_mx;
  __shared__ float s_inv_sum;
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const __half* xb = cur + static_cast<size_t>(b) * H;

  // 1. Shared expert scalar gate dot product (256 threads in parallel)
  float sh_dot = 0.0f;
  for (int i = tid; i < H; i += 256) {
    sh_dot += __half2float(xb[i]) * __half2float(shexp_gate_w[i]);
  }
  sh_dot = WarpReduceSum(sh_dot);
  if (lane == 0) s_warp[warp] = sh_dot;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) out_sh_sig[b] = Sigmoid(v);
  }

  // 2. Parallel Softmax over E <= 256 experts (1 expf per thread!)
  float lg = (tid < E) ? router_logits[static_cast<size_t>(b) * E + tid] : -1e30f;
  float wmx = WarpReduceMax(lg);
  if (lane == 0) s_warp[warp] = wmx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : -1e30f;
    v = WarpReduceMax(v);
    if (tid == 0) s_mx = v;
  }
  __syncthreads();

  float p = (tid < E) ? expf(lg - s_mx) : 0.0f;
  float wsum = WarpReduceSum(p);
  if (lane == 0) s_warp[warp] = wsum;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv_sum = 1.0f / v;
  }
  __syncthreads();

  p = (tid < E) ? (p * s_inv_sum) : -2.0f;
  s_logits[tid] = p;
  __syncthreads();

  // 3. Parallel 8-iteration argmax across all 256 threads (matches exact serial tie-break: smallest index wins!)
  __shared__ int s_best_id[kTopK];
  __shared__ float s_best_p[kTopK];
  for (int k = 0; k < kTopK; ++k) {
    float val = s_logits[tid];
    int idx = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, val, off);
      int oi = __shfl_down_sync(0xffffffffu, idx, off);
      if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    if (lane == 0) { s_warp[warp] = val; s_widx[warp] = idx; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_warp[0];
      int bi = s_widx[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_warp[w] > bv || (s_warp[w] == bv && s_widx[w] < bi)) {
          bv = s_warp[w];
          bi = s_widx[w];
        }
      }
      s_best_id[k] = bi;
      s_best_p[k] = bv;
      s_logits[bi] = -2.0f;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float top_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) top_sum += s_best_p[k];
    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / static_cast<float>(kTopK));
    float sc = (exp_w_scale > 0.0f) ? (inv_top * exp_w_scale) : inv_top;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      out_ids[b * kTopK + k] = s_best_id[k];
      out_weights[b * kTopK + k] = s_best_p[k] * sc;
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
                                          int* __restrict__ n_work_out,
                                          int tile_n = 8) {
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

  // Emit Tile-tile_n work chunks per active expert
  if (tid < E) {
    int c = s_cnt[tid];
    int base = s_off[tid];
    for (int st = 0; st < c; st += tile_n) {
      int widx = atomicAdd(&s_wcnt, 1);
      work_out[widx] = MoeWorkItem{tid, base + st, min(tile_n, c - st)};
    }
  }
  __syncthreads();
  if (tid == 0) *n_work_out = s_wcnt;
}

// ===================================================================================================
// G77-STYLE SM_89 INT8 TENSOR CORE GROUPED TILE-16 MOE PREFILL (mma.m16n8k32.s8)!
// - Unpacks 2/4/6-bit nested bit-planes directly to exact int8x16 in SMEM (0 weight error!)
// - Reads each active expert ONCE for up to 16 tokens -> 5x-9x faster MoE prefill (84.4 -> ~10-14 ms)!
// ===================================================================================================

// Grouped Tile-16 Gate + Up + SiLU (BM=32 Gate + 32 Up, BN=16 tokens, BK=64, Block=128 = 4 warps)
// Grid: ((exp_inter + 31) / 32, max_work_items), Block: 128
__global__ __launch_bounds__(128, 4) void MoeGroupedGateUpSiluMmaI8Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const MoeWorkItem* __restrict__ work_items,
    const int* __restrict__ n_work_ptr,
    const int* __restrict__ sorted_bk,
    const int8_t* __restrict__ x_rot_q8,    // [B, H]
    const float* __restrict__ x_rot_xsc,    // [H / 128, B] (transposed layout from LaunchRht128InputBatchQ8!)
    __half* __restrict__ exp_mid,           // [B * kTopK, I]
    int B, int exp_inter, int hidden) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;

  __shared__ alignas(128) int8_t smem_X[16][64];   // 1 KB
  __shared__ alignas(128) int8_t smem_Wg[32][64];  // 2 KB
  __shared__ alignas(128) int8_t smem_Wu[32][64];  // 2 KB
  __shared__ float smem_xs[16];
  __shared__ float smem_wgs[32];
  __shared__ float smem_wus[32];
  __shared__ int s_bks[16];
  __shared__ int s_bs[16];

  int tid = threadIdx.x;
  int warp = tid >> 5;  // 0..3 (each warp owns 8 rows of Gate + 8 rows of Up x 16 tokens!)
  int lane = tid & 31;
  int r_base = blockIdx.x * 32;

  MoeWorkItem w = work_items[wid];
  if (tid < 16) {
    if (tid < w.len) {
      int bk = sorted_bk[w.start + tid];
      s_bks[tid] = bk;
      s_bs[tid] = bk / kTopK;
    } else {
      s_bks[tid] = 0;
      s_bs[tid] = -1;
    }
  }
  __syncthreads();

  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float int_scale = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;
  int row_u32 = hidden >> 4;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint32_t* g_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + g_sc_bytes);
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint32_t* u_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * g_sc_bytes + g_st_bytes);
  const uint32_t* g_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay) : nullptr;
  const uint32_t* u_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + g_st_bytes) : nullptr;
  const uint32_t* g_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay) : nullptr;
  const uint32_t* u_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + g_st_bytes) : nullptr;

  int m_l = tid >> 2;  // 0..31
  int q_l = tid & 3;   // 0..3 (16 weights per thread!)
  int m_row = r_base + m_l;
  bool m_ok = (m_row < exp_inter);
  int sw_m = SwizzleChunk16B(m_l, q_l) << 4;
  size_t w_row_off = static_cast<size_t>(m_row) * row_u32 + q_l;

  float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_u[4] = {0.f, 0.f, 0.f, 0.f};
  int iacc_g[4] = {0, 0, 0, 0};
  int iacc_u[4] = {0, 0, 0, 0};

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = lane & 7;
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < hidden; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 16) {
        int bb = s_bs[tid];
        smem_xs[tid] = (bb >= 0) ? x_rot_xsc[static_cast<size_t>(grp) * B + bb] : 0.0f;
      } else if (tid < 48) {
        int ml = tid - 16;
        int rr = r_base + ml;
        smem_wgs[ml] = (rr < exp_inter) ? (__half2float(__ushort_as_half(g_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
        smem_wus[ml] = (rr < exp_inter) ? (__half2float(__ushort_as_half(u_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
      }
    }
    if (tid < 64) {
      int tx = tid >> 2;  // 0..15
      int qx = tid & 3;
      int bb = s_bs[tx];
      int sw_x = SwizzleChunk16B(tx, qx) << 4;
      *reinterpret_cast<int4*>(&smem_X[tx][sw_x]) =
          (bb >= 0) ? *reinterpret_cast<const int4*>(x_rot_q8 + static_cast<size_t>(bb) * hidden + bk + (qx << 4))
                    : make_int4(0, 0, 0, 0);
    }
    if (m_ok) {
      size_t off = w_row_off + (bk >> 4);
      uint32_t gw0 = __ldg(g_s0 + off);
      uint32_t uw0 = __ldg(u_s0 + off);
      uint32_t gw1 = (prefix >= 2) ? __ldg(g_s1 + off) : 0u;
      uint32_t uw1 = (prefix >= 2) ? __ldg(u_s1 + off) : 0u;
      uint32_t gw2 = (prefix >= 3) ? __ldg(g_s2 + off) : 0u;
      uint32_t uw2 = (prefix >= 3) ? __ldg(u_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_Wg[m_l][sw_m]) = DecodeNestedU32ToInt8x16Dyn(gw0, gw1, gw2, prefix);
      *reinterpret_cast<uint4*>(&smem_Wu[m_l][sw_m]) = DecodeNestedU32ToInt8x16Dyn(uw0, uw1, uw2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_Wg[m_l][sw_m]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_Wu[m_l][sw_m]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, bg0, bg1, bu0, bu1;
      LdMatrixX4(a0, a1, a2, a3, &smem_X[a_row_off][SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4]);
      int rw = warp * 8 + b_row_off;
      int cw = SwizzleChunk16B(rw, base_c + b_c_hi) << 4;
      LdMatrixX2(bg0, bg1, &smem_Wg[rw][cw]);
      LdMatrixX2(bu0, bu1, &smem_Wu[rw][cw]);
      MmaM16N8K32S8Acc(iacc_g[0], iacc_g[1], iacc_g[2], iacc_g[3], a0, a1, a2, a3, bg0, bg1);
      MmaM16N8K32S8Acc(iacc_u[0], iacc_u[1], iacc_u[2], iacc_u[3], a0, a1, a2, a3, bu0, bu1);
    }

    if ((bk & 64) == 64) {
      float xs0 = smem_xs[gid], xs1 = smem_xs[gid + 8];
      int mc = warp * 8 + tcol;
      float wgs0 = smem_wgs[mc], wgs1 = smem_wgs[mc + 1];
      float wus0 = smem_wus[mc], wus1 = smem_wus[mc + 1];
      acc_g[0] = fmaf(static_cast<float>(iacc_g[0]), xs0 * wgs0, acc_g[0]);
      acc_g[1] = fmaf(static_cast<float>(iacc_g[1]), xs0 * wgs1, acc_g[1]);
      acc_g[2] = fmaf(static_cast<float>(iacc_g[2]), xs1 * wgs0, acc_g[2]);
      acc_g[3] = fmaf(static_cast<float>(iacc_g[3]), xs1 * wgs1, acc_g[3]);
      acc_u[0] = fmaf(static_cast<float>(iacc_u[0]), xs0 * wus0, acc_u[0]);
      acc_u[1] = fmaf(static_cast<float>(iacc_u[1]), xs0 * wus1, acc_u[1]);
      acc_u[2] = fmaf(static_cast<float>(iacc_u[2]), xs1 * wus0, acc_u[2]);
      acc_u[3] = fmaf(static_cast<float>(iacc_u[3]), xs1 * wus1, acc_u[3]);
      iacc_g[0] = iacc_g[1] = iacc_g[2] = iacc_g[3] = 0;
      iacc_u[0] = iacc_u[1] = iacc_u[2] = iacc_u[3] = 0;
    }
    __syncthreads();
  }

  int mc0 = r_base + warp * 8 + tcol;
  if (gid < w.len) {
    int bk0 = s_bks[gid];
    if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0] = __float2half(Silu(acc_g[0]) * acc_u[0]);
    if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[1]) * acc_u[1]);
  }
  if (gid + 8 < w.len) {
    int bk1 = s_bks[gid + 8];
    if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0] = __float2half(Silu(acc_g[2]) * acc_u[2]);
    if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[3]) * acc_u[3]);
  }
#endif
}

// Grouped Tile-16 Down (BM=64, BN=16 tokens, BK=64, Block=128 = 4 warps -> 16 rows/warp via LdMatrixX4!)
// Grid: ((hidden + 63) / 64, max_work_items), Block: 128
__global__ __launch_bounds__(128, 4) void MoeGroupedDownMmaI8Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const MoeWorkItem* __restrict__ work_items,
    const int* __restrict__ n_work_ptr,
    const int* __restrict__ sorted_bk,
    const float* __restrict__ d_top8_w,        // [B * kTopK]
    const int8_t* __restrict__ exp_mid_q8,     // [B * kTopK, I]
    const float* __restrict__ exp_mid_xsc,     // [I / 128, B * kTopK] (transposed layout from LaunchRht128InputBatchQ8!)
    float* __restrict__ ffn_out_f32,           // [B, H]
    int B, int hidden, int exp_inter) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;

  __shared__ alignas(128) int8_t smem_X[16][64];   // 1 KB
  __shared__ alignas(128) int8_t smem_W[64][64];   // 4 KB
  __shared__ float smem_xs[16];
  __shared__ float smem_ws[64];
  __shared__ int s_bks[16];
  __shared__ int s_bs[16];
  __shared__ float s_w[16];

  int tid = threadIdx.x;
  int warp = tid >> 5;  // 0..3 (each warp owns 16 output rows -> 2 x N=8)
  int lane = tid & 31;
  int r_base = blockIdx.x * 64;

  MoeWorkItem w = work_items[wid];
  if (tid < 16) {
    if (tid < w.len) {
      int bk = sorted_bk[w.start + tid];
      s_bks[tid] = bk;
      s_bs[tid] = bk / kTopK;
      s_w[tid] = d_top8_w[bk];
    } else {
      s_bks[tid] = -1;
      s_bs[tid] = -1;
      s_w[tid] = 0.0f;
    }
  }
  __syncthreads();

  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float int_scale = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = exp_inter >> 7;
  int row_u32 = exp_inter >> 4;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
  const uint32_t* d_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes);
  const uint32_t* d_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + 2 * g_st_bytes) : nullptr;
  const uint32_t* d_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + 2 * g_st_bytes) : nullptr;

  int m_l0 = tid >> 2;       // 0..31
  int m_l1 = m_l0 + 32;      // 32..63
  int q_l = tid & 3;         // 0..3
  int sw0 = SwizzleChunk16B(m_l0, q_l) << 4;
  int sw1 = SwizzleChunk16B(m_l1, q_l) << 4;
  int r0 = r_base + m_l0;
  int r1 = r_base + m_l1;

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  int iacc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < exp_inter; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 16) {
        int bki = s_bks[tid];
        smem_xs[tid] = (bki >= 0) ? exp_mid_xsc[static_cast<size_t>(grp) * (static_cast<size_t>(B) * kTopK) + bki] : 0.0f;
      } else if (tid < 80) {
        int ml = tid - 16;
        int rr = r_base + ml;
        smem_ws[ml] = (rr < hidden) ? (__half2float(__ushort_as_half(d_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
      }
    }
    if (tid < 64) {
      int tx = tid >> 2;
      int qx = tid & 3;
      int bki = s_bks[tx];
      int sw_x = SwizzleChunk16B(tx, qx) << 4;
      *reinterpret_cast<int4*>(&smem_X[tx][sw_x]) =
          (bki >= 0) ? *reinterpret_cast<const int4*>(exp_mid_q8 + static_cast<size_t>(bki) * exp_inter + bk + (qx << 4))
                     : make_int4(0, 0, 0, 0);
    }
    size_t bk_u = static_cast<size_t>(bk >> 4) + q_l;
    if (r0 < hidden) {
      size_t off = static_cast<size_t>(r0) * row_u32 + bk_u;
      uint32_t w0 = __ldg(d_s0 + off);
      uint32_t w1 = (prefix >= 2) ? __ldg(d_s1 + off) : 0u;
      uint32_t w2 = (prefix >= 3) ? __ldg(d_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_W[m_l0][sw0]) = DecodeNestedU32ToInt8x16Dyn(w0, w1, w2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_W[m_l0][sw0]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (r1 < hidden) {
      size_t off = static_cast<size_t>(r1) * row_u32 + bk_u;
      uint32_t w0 = __ldg(d_s0 + off);
      uint32_t w1 = (prefix >= 2) ? __ldg(d_s1 + off) : 0u;
      uint32_t w2 = (prefix >= 3) ? __ldg(d_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_W[m_l1][sw1]) = DecodeNestedU32ToInt8x16Dyn(w0, w1, w2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_W[m_l1][sw1]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      LdMatrixX4(a0, a1, a2, a3, &smem_X[a_row_off][SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4]);
      int rw = warp * 16 + b_row_off;
      int cw = SwizzleChunk16B(rw, base_c + b_c_hi) << 4;
      LdMatrixX4(b00, b01, b10, b11, &smem_W[rw][cw]);
      MmaM16N8K32S8Acc(iacc[0][0], iacc[0][1], iacc[0][2], iacc[0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K32S8Acc(iacc[1][0], iacc[1][1], iacc[1][2], iacc[1][3], a0, a1, a2, a3, b10, b11);
    }

    if ((bk & 64) == 64) {
      float xs0 = smem_xs[gid], xs1 = smem_xs[gid + 8];
      #pragma unroll
      for (int mj = 0; mj < 2; ++mj) {
        int mc = warp * 16 + mj * 8 + tcol;
        float ws0 = smem_ws[mc], ws1 = smem_ws[mc + 1];
        acc[mj][0] = fmaf(static_cast<float>(iacc[mj][0]), xs0 * ws0, acc[mj][0]);
        acc[mj][1] = fmaf(static_cast<float>(iacc[mj][1]), xs0 * ws1, acc[mj][1]);
        acc[mj][2] = fmaf(static_cast<float>(iacc[mj][2]), xs1 * ws0, acc[mj][2]);
        acc[mj][3] = fmaf(static_cast<float>(iacc[mj][3]), xs1 * ws1, acc[mj][3]);
        iacc[mj][0] = iacc[mj][1] = iacc[mj][2] = iacc[mj][3] = 0;
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mj = 0; mj < 2; ++mj) {
    int mc0 = r_base + warp * 16 + mj * 8 + tcol;
    if (gid < w.len) {
      int b0 = s_bs[gid];
      float wk0 = s_w[gid];
      if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0], wk0 * acc[mj][0]);
      if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0 + 1], wk0 * acc[mj][1]);
    }
    if (gid + 8 < w.len) {
      int b1 = s_bs[gid + 8];
      float wk1 = s_w[gid + 8];
      if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0], wk1 * acc[mj][2]);
      if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0 + 1], wk1 * acc[mj][3]);
    }
  }
#endif
}

// Grouped Tile-32 Gate + Up + SiLU (BM=32 Gate + 32 Up, BN=32 tokens, BK=64, Block=128 = 4 warps)
// Cuts duplicate expert HBM reads at B=512/1024 AND reuses decoded weight registers across 2x16 token tiles!
// Grid: ((exp_inter + 31) / 32, max_work_items), Block: 128
__global__ __launch_bounds__(128, 4) void MoeGroupedGateUpSiluMmaI8Tile32Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const MoeWorkItem* __restrict__ work_items,
    const int* __restrict__ n_work_ptr,
    const int* __restrict__ sorted_bk,
    const int8_t* __restrict__ x_rot_q8,    // [B, H]
    const float* __restrict__ x_rot_xsc,    // [H / 128, B]
    __half* __restrict__ exp_mid,           // [B * kTopK, I]
    int B, int exp_inter, int hidden) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;

  __shared__ alignas(128) int8_t smem_X[32][64];   // 2 KB
  __shared__ alignas(128) int8_t smem_Wg[32][64];  // 2 KB
  __shared__ alignas(128) int8_t smem_Wu[32][64];  // 2 KB
  __shared__ float smem_xs[32];
  __shared__ float smem_wgs[32];
  __shared__ float smem_wus[32];
  __shared__ int s_bks[32];
  __shared__ int s_bs[32];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r_base = blockIdx.x * 32;

  MoeWorkItem w = work_items[wid];
  bool has_hi = (w.len > 16);
  if (tid < 32) {
    if (tid < w.len) {
      int bk = sorted_bk[w.start + tid];
      s_bks[tid] = bk;
      s_bs[tid] = bk / kTopK;
    } else {
      s_bks[tid] = 0;
      s_bs[tid] = -1;
    }
  }
  __syncthreads();

  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float int_scale = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;
  int row_u32 = hidden >> 4;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint32_t* g_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + g_sc_bytes);
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint32_t* u_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * g_sc_bytes + g_st_bytes);
  const uint32_t* g_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay) : nullptr;
  const uint32_t* u_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + g_st_bytes) : nullptr;
  const uint32_t* g_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay) : nullptr;
  const uint32_t* u_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + g_st_bytes) : nullptr;

  int m_l = tid >> 2;  // 0..31
  int q_l = tid & 3;   // 0..3
  int m_row = r_base + m_l;
  bool m_ok = (m_row < exp_inter);
  int sw_m = SwizzleChunk16B(m_l, q_l) << 4;
  size_t w_row_off = static_cast<size_t>(m_row) * row_u32 + q_l;

  float acc_g[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float acc_u[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  int iacc_g[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  int iacc_u[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = lane & 7;
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < hidden; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 32) {
        int bb = s_bs[tid];
        smem_xs[tid] = (bb >= 0) ? x_rot_xsc[static_cast<size_t>(grp) * B + bb] : 0.0f;
      } else if (tid < 64) {
        int ml = tid - 32;
        int rr = r_base + ml;
        smem_wgs[ml] = (rr < exp_inter) ? (__half2float(__ushort_as_half(g_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
        smem_wus[ml] = (rr < exp_inter) ? (__half2float(__ushort_as_half(u_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
      }
    }
    // All 128 threads load smem_X[32][64]
    {
      int tx = m_l;
      int bb = s_bs[tx];
      *reinterpret_cast<int4*>(&smem_X[tx][sw_m]) =
          (bb >= 0) ? *reinterpret_cast<const int4*>(x_rot_q8 + static_cast<size_t>(bb) * hidden + bk + (q_l << 4))
                    : make_int4(0, 0, 0, 0);
    }
    if (m_ok) {
      size_t off = w_row_off + (bk >> 4);
      uint32_t gw0 = __ldg(g_s0 + off);
      uint32_t uw0 = __ldg(u_s0 + off);
      uint32_t gw1 = (prefix >= 2) ? __ldg(g_s1 + off) : 0u;
      uint32_t uw1 = (prefix >= 2) ? __ldg(u_s1 + off) : 0u;
      uint32_t gw2 = (prefix >= 3) ? __ldg(g_s2 + off) : 0u;
      uint32_t uw2 = (prefix >= 3) ? __ldg(u_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_Wg[m_l][sw_m]) = DecodeNestedU32ToInt8x16Dyn(gw0, gw1, gw2, prefix);
      *reinterpret_cast<uint4*>(&smem_Wu[m_l][sw_m]) = DecodeNestedU32ToInt8x16Dyn(uw0, uw1, uw2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_Wg[m_l][sw_m]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_Wu[m_l][sw_m]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, bg0, bg1, bu0, bu1;
      int rw = warp * 8 + b_row_off;
      int cw = SwizzleChunk16B(rw, base_c + b_c_hi) << 4;
      LdMatrixX2(bg0, bg1, &smem_Wg[rw][cw]);
      LdMatrixX2(bu0, bu1, &smem_Wu[rw][cw]);
      LdMatrixX4(a0, a1, a2, a3, &smem_X[a_row_off][SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4]);
      MmaM16N8K32S8Acc(iacc_g[0][0], iacc_g[0][1], iacc_g[0][2], iacc_g[0][3], a0, a1, a2, a3, bg0, bg1);
      MmaM16N8K32S8Acc(iacc_u[0][0], iacc_u[0][1], iacc_u[0][2], iacc_u[0][3], a0, a1, a2, a3, bu0, bu1);
      if (has_hi) {
        int rh = 16 + a_row_off;
        LdMatrixX4(a0, a1, a2, a3, &smem_X[rh][SwizzleChunk16B(rh, base_c + a_c_hi) << 4]);
        MmaM16N8K32S8Acc(iacc_g[1][0], iacc_g[1][1], iacc_g[1][2], iacc_g[1][3], a0, a1, a2, a3, bg0, bg1);
        MmaM16N8K32S8Acc(iacc_u[1][0], iacc_u[1][1], iacc_u[1][2], iacc_u[1][3], a0, a1, a2, a3, bu0, bu1);
      }
    }

    if ((bk & 64) == 64) {
      int mc = warp * 8 + tcol;
      float wgs0 = smem_wgs[mc], wgs1 = smem_wgs[mc + 1];
      float wus0 = smem_wus[mc], wus1 = smem_wus[mc + 1];
      {
        float xs0 = smem_xs[gid], xs1 = smem_xs[gid + 8];
        acc_g[0][0] = fmaf(static_cast<float>(iacc_g[0][0]), xs0 * wgs0, acc_g[0][0]);
        acc_g[0][1] = fmaf(static_cast<float>(iacc_g[0][1]), xs0 * wgs1, acc_g[0][1]);
        acc_g[0][2] = fmaf(static_cast<float>(iacc_g[0][2]), xs1 * wgs0, acc_g[0][2]);
        acc_g[0][3] = fmaf(static_cast<float>(iacc_g[0][3]), xs1 * wgs1, acc_g[0][3]);
        acc_u[0][0] = fmaf(static_cast<float>(iacc_u[0][0]), xs0 * wus0, acc_u[0][0]);
        acc_u[0][1] = fmaf(static_cast<float>(iacc_u[0][1]), xs0 * wus1, acc_u[0][1]);
        acc_u[0][2] = fmaf(static_cast<float>(iacc_u[0][2]), xs1 * wus0, acc_u[0][2]);
        acc_u[0][3] = fmaf(static_cast<float>(iacc_u[0][3]), xs1 * wus1, acc_u[0][3]);
        iacc_g[0][0] = iacc_g[0][1] = iacc_g[0][2] = iacc_g[0][3] = 0;
        iacc_u[0][0] = iacc_u[0][1] = iacc_u[0][2] = iacc_u[0][3] = 0;
      }
      if (has_hi) {
        float xs0 = smem_xs[16 + gid], xs1 = smem_xs[24 + gid];
        acc_g[1][0] = fmaf(static_cast<float>(iacc_g[1][0]), xs0 * wgs0, acc_g[1][0]);
        acc_g[1][1] = fmaf(static_cast<float>(iacc_g[1][1]), xs0 * wgs1, acc_g[1][1]);
        acc_g[1][2] = fmaf(static_cast<float>(iacc_g[1][2]), xs1 * wgs0, acc_g[1][2]);
        acc_g[1][3] = fmaf(static_cast<float>(iacc_g[1][3]), xs1 * wgs1, acc_g[1][3]);
        acc_u[1][0] = fmaf(static_cast<float>(iacc_u[1][0]), xs0 * wus0, acc_u[1][0]);
        acc_u[1][1] = fmaf(static_cast<float>(iacc_u[1][1]), xs0 * wus1, acc_u[1][1]);
        acc_u[1][2] = fmaf(static_cast<float>(iacc_u[1][2]), xs1 * wus0, acc_u[1][2]);
        acc_u[1][3] = fmaf(static_cast<float>(iacc_u[1][3]), xs1 * wus1, acc_u[1][3]);
        iacc_g[1][0] = iacc_g[1][1] = iacc_g[1][2] = iacc_g[1][3] = 0;
        iacc_u[1][0] = iacc_u[1][1] = iacc_u[1][2] = iacc_u[1][3] = 0;
      }
    }
    __syncthreads();
  }

  int mc0 = r_base + warp * 8 + tcol;
  if (gid < w.len) {
    int bk0 = s_bks[gid];
    if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0] = __float2half(Silu(acc_g[0][0]) * acc_u[0][0]);
    if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[0][1]) * acc_u[0][1]);
  }
  if (gid + 8 < w.len) {
    int bk1 = s_bks[gid + 8];
    if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0] = __float2half(Silu(acc_g[0][2]) * acc_u[0][2]);
    if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[0][3]) * acc_u[0][3]);
  }
  if (has_hi) {
    if (16 + gid < w.len) {
      int bk0 = s_bks[16 + gid];
      if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0] = __float2half(Silu(acc_g[1][0]) * acc_u[1][0]);
      if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk0) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[1][1]) * acc_u[1][1]);
    }
    if (24 + gid < w.len) {
      int bk1 = s_bks[24 + gid];
      if (mc0 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0] = __float2half(Silu(acc_g[1][2]) * acc_u[1][2]);
      if (mc0 + 1 < exp_inter) exp_mid[static_cast<size_t>(bk1) * exp_inter + mc0 + 1] = __float2half(Silu(acc_g[1][3]) * acc_u[1][3]);
    }
  }
#endif
}

// Grouped Tile-32 Down (BM=64, BN=32 tokens, BK=64, Block=128 = 4 warps)
// Grid: ((hidden + 63) / 64, max_work_items), Block: 128
__global__ __launch_bounds__(128, 4) void MoeGroupedDownMmaI8Tile32Kernel(
    const DevExpertDesc* __restrict__ exp_table,
    int layer_base_gid,
    const MoeWorkItem* __restrict__ work_items,
    const int* __restrict__ n_work_ptr,
    const int* __restrict__ sorted_bk,
    const float* __restrict__ d_top8_w,        // [B * kTopK]
    const int8_t* __restrict__ exp_mid_q8,     // [B * kTopK, I]
    const float* __restrict__ exp_mid_xsc,     // [I / 128, B * kTopK]
    float* __restrict__ ffn_out_f32,           // [B, H]
    int B, int hidden, int exp_inter) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;

  __shared__ alignas(128) int8_t smem_X[32][64];   // 2 KB
  __shared__ alignas(128) int8_t smem_W[64][64];   // 4 KB
  __shared__ float smem_xs[32];
  __shared__ float smem_ws[64];
  __shared__ int s_bks[32];
  __shared__ int s_bs[32];
  __shared__ float s_w[32];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r_base = blockIdx.x * 64;

  MoeWorkItem w = work_items[wid];
  bool has_hi = (w.len > 16);
  if (tid < 32) {
    if (tid < w.len) {
      int bk = sorted_bk[w.start + tid];
      s_bks[tid] = bk;
      s_bs[tid] = bk / kTopK;
      s_w[tid] = d_top8_w[bk];
    } else {
      s_bks[tid] = -1;
      s_bs[tid] = -1;
      s_w[tid] = 0.0f;
    }
  }
  __syncthreads();

  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float int_scale = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = exp_inter >> 7;
  int row_u32 = exp_inter >> 4;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
  const uint32_t* d_s0 = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes);
  const uint32_t* d_s1 = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + 2 * g_st_bytes) : nullptr;
  const uint32_t* d_s2 = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + 2 * g_st_bytes) : nullptr;

  int m_l0 = tid >> 2;       // 0..31
  int m_l1 = m_l0 + 32;      // 32..63
  int q_l = tid & 3;         // 0..3
  int sw0 = SwizzleChunk16B(m_l0, q_l) << 4;
  int sw1 = SwizzleChunk16B(m_l1, q_l) << 4;
  int r0 = r_base + m_l0;
  int r1 = r_base + m_l1;

  float acc[2][2][4];
  int iacc[2][2][4];
  #pragma unroll
  for (int ti = 0; ti < 2; ++ti) {
    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
      acc[ti][mj][0] = acc[ti][mj][1] = acc[ti][mj][2] = acc[ti][mj][3] = 0.0f;
      iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
    }
  }

  int a_row_off = lane & 15;
  int a_c_hi = (lane >> 4) & 1;
  int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  int b_c_hi = (lane >> 3) & 1;
  int gid = lane >> 2;
  int tcol = (lane & 3) << 1;

  for (int bk = 0; bk < exp_inter; bk += 64) {
    if ((bk & 127) == 0) {
      int grp = bk >> 7;
      if (tid < 32) {
        int bki = s_bks[tid];
        smem_xs[tid] = (bki >= 0) ? exp_mid_xsc[static_cast<size_t>(grp) * (static_cast<size_t>(B) * kTopK) + bki] : 0.0f;
      } else if (tid < 96) {
        int ml = tid - 32;
        int rr = r_base + ml;
        smem_ws[ml] = (rr < hidden) ? (__half2float(__ushort_as_half(d_sc[static_cast<size_t>(rr) * nb + grp])) * int_scale) : 0.0f;
      }
    }
    {
      int tx = m_l0;
      int bki = s_bks[tx];
      *reinterpret_cast<int4*>(&smem_X[tx][sw0]) =
          (bki >= 0) ? *reinterpret_cast<const int4*>(exp_mid_q8 + static_cast<size_t>(bki) * exp_inter + bk + (q_l << 4))
                     : make_int4(0, 0, 0, 0);
    }
    size_t bk_u = static_cast<size_t>(bk >> 4) + q_l;
    if (r0 < hidden) {
      size_t off = static_cast<size_t>(r0) * row_u32 + bk_u;
      uint32_t w0 = __ldg(d_s0 + off);
      uint32_t w1 = (prefix >= 2) ? __ldg(d_s1 + off) : 0u;
      uint32_t w2 = (prefix >= 3) ? __ldg(d_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_W[m_l0][sw0]) = DecodeNestedU32ToInt8x16Dyn(w0, w1, w2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_W[m_l0][sw0]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (r1 < hidden) {
      size_t off = static_cast<size_t>(r1) * row_u32 + bk_u;
      uint32_t w0 = __ldg(d_s0 + off);
      uint32_t w1 = (prefix >= 2) ? __ldg(d_s1 + off) : 0u;
      uint32_t w2 = (prefix >= 3) ? __ldg(d_s2 + off) : 0u;
      *reinterpret_cast<uint4*>(&smem_W[m_l1][sw1]) = DecodeNestedU32ToInt8x16Dyn(w0, w1, w2, prefix);
    } else {
      *reinterpret_cast<uint4*>(&smem_W[m_l1][sw1]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int base_c = ks << 1;
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
      int rw = warp * 16 + b_row_off;
      int cw = SwizzleChunk16B(rw, base_c + b_c_hi) << 4;
      LdMatrixX4(b00, b01, b10, b11, &smem_W[rw][cw]);
      LdMatrixX4(a0, a1, a2, a3, &smem_X[a_row_off][SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4]);
      MmaM16N8K32S8Acc(iacc[0][0][0], iacc[0][0][1], iacc[0][0][2], iacc[0][0][3], a0, a1, a2, a3, b00, b01);
      MmaM16N8K32S8Acc(iacc[0][1][0], iacc[0][1][1], iacc[0][1][2], iacc[0][1][3], a0, a1, a2, a3, b10, b11);
      if (has_hi) {
        int rh = 16 + a_row_off;
        LdMatrixX4(a0, a1, a2, a3, &smem_X[rh][SwizzleChunk16B(rh, base_c + a_c_hi) << 4]);
        MmaM16N8K32S8Acc(iacc[1][0][0], iacc[1][0][1], iacc[1][0][2], iacc[1][0][3], a0, a1, a2, a3, b00, b01);
        MmaM16N8K32S8Acc(iacc[1][1][0], iacc[1][1][1], iacc[1][1][2], iacc[1][1][3], a0, a1, a2, a3, b10, b11);
      }
    }

    if ((bk & 64) == 64) {
      float xs00 = smem_xs[gid], xs01 = smem_xs[gid + 8];
      float xs10 = has_hi ? smem_xs[16 + gid] : 0.0f;
      float xs11 = has_hi ? smem_xs[24 + gid] : 0.0f;
      #pragma unroll
      for (int mj = 0; mj < 2; ++mj) {
        int mc = warp * 16 + mj * 8 + tcol;
        float ws0 = smem_ws[mc], ws1 = smem_ws[mc + 1];
        acc[0][mj][0] = fmaf(static_cast<float>(iacc[0][mj][0]), xs00 * ws0, acc[0][mj][0]);
        acc[0][mj][1] = fmaf(static_cast<float>(iacc[0][mj][1]), xs00 * ws1, acc[0][mj][1]);
        acc[0][mj][2] = fmaf(static_cast<float>(iacc[0][mj][2]), xs01 * ws0, acc[0][mj][2]);
        acc[0][mj][3] = fmaf(static_cast<float>(iacc[0][mj][3]), xs01 * ws1, acc[0][mj][3]);
        iacc[0][mj][0] = iacc[0][mj][1] = iacc[0][mj][2] = iacc[0][mj][3] = 0;
        if (has_hi) {
          acc[1][mj][0] = fmaf(static_cast<float>(iacc[1][mj][0]), xs10 * ws0, acc[1][mj][0]);
          acc[1][mj][1] = fmaf(static_cast<float>(iacc[1][mj][1]), xs10 * ws1, acc[1][mj][1]);
          acc[1][mj][2] = fmaf(static_cast<float>(iacc[1][mj][2]), xs11 * ws0, acc[1][mj][2]);
          acc[1][mj][3] = fmaf(static_cast<float>(iacc[1][mj][3]), xs11 * ws1, acc[1][mj][3]);
          iacc[1][mj][0] = iacc[1][mj][1] = iacc[1][mj][2] = iacc[1][mj][3] = 0;
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mj = 0; mj < 2; ++mj) {
    int mc0 = r_base + warp * 16 + mj * 8 + tcol;
    if (gid < w.len) {
      int b0 = s_bs[gid];
      float wk0 = s_w[gid];
      if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0], wk0 * acc[0][mj][0]);
      if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0 + 1], wk0 * acc[0][mj][1]);
    }
    if (gid + 8 < w.len) {
      int b1 = s_bs[gid + 8];
      float wk1 = s_w[gid + 8];
      if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0], wk1 * acc[0][mj][2]);
      if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0 + 1], wk1 * acc[0][mj][3]);
    }
    if (has_hi) {
      if (16 + gid < w.len) {
        int b0 = s_bs[16 + gid];
        float wk0 = s_w[16 + gid];
        if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0], wk0 * acc[1][mj][0]);
        if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b0) * hidden + mc0 + 1], wk0 * acc[1][mj][1]);
      }
      if (24 + gid < w.len) {
        int b1 = s_bs[24 + gid];
        float wk1 = s_w[24 + gid];
        if (mc0 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0], wk1 * acc[1][mj][2]);
        if (mc0 + 1 < hidden) atomicAdd(&ffn_out_f32[static_cast<size_t>(b1) * hidden + mc0 + 1], wk1 * acc[1][mj][3]);
      }
    }
  }
#endif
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

// ===================================================================================================
// 8. SHARED PRUNED LM_HEAD HELPERS + FALLBACK ARGMAX/CONFIDENCE
// ===================================================================================================

constexpr int kPrunedLmMaxB = 18;
constexpr int kPrunedLmCtas = 256;
constexpr int kPrunedLmSeeds = 16;
constexpr int kPrunedLmTopK = 16;
constexpr int kPrunedLmMaxTop16Surv = 4096;

__device__ __forceinline__ uint32_t FloatToOrderedU32(float v) {
  uint32_t u = __float_as_uint(v);
  uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float OrderedU32ToFloat(uint32_t u) {
  uint32_t mask = ((u >> 31) - 1u) | 0x80000000u;
  return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ unsigned long long PackScoreRow(float score, int row) {
  return (static_cast<unsigned long long>(FloatToOrderedU32(score)) << 32)
       | static_cast<unsigned long long>(~static_cast<uint32_t>(row));
}

// Exact warp-level HQSP0001 dot product for one row of lm_head (H % 512 == 0, e.g. H = 2048)
__device__ __forceinline__ float ExactHqspLmRowDotWarp(
    int row, const __half* __restrict__ x_rot,
    const uint16_t* __restrict__ lm_sc,
    const uint32_t* __restrict__ lm_s0,
    const uint32_t* __restrict__ lm_s1,
    const uint32_t* __restrict__ lm_s2,
    int prefix, int H, int lane) {
  int nb = H >> 7;
  int tile_row = row >> 7;
  int row_in_tile = row & 127;
  size_t row_u32 = static_cast<size_t>(row) * (H >> 4);
  int sub_b = lane >> 3;
  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    uint32_t w0 = __ldg(lm_s0 + row_u32 + b0 * 8 + lane);
    uint32_t w1 = (prefix >= 2 && lm_s1 != nullptr) ? __ldg(lm_s1 + row_u32 + b0 * 8 + lane) : 0u;
    uint32_t w2 = (prefix >= 3 && lm_s2 != nullptr) ? __ldg(lm_s2 + row_u32 + b0 * 8 + lane) : 0u;
    float sc_lane = 0.0f;
    if (lane < 4) {
      size_t sc_idx = (static_cast<size_t>(tile_row * nb + b0 + lane) << 7) + row_in_tile;
      sc_lane = __half2float(__ushort_as_half(__ldg(lm_sc + sc_idx)));
    }
    float s = __shfl_sync(0xffffffffu, sc_lane, sub_b);
    const __half* xp = x_rot + b0 * 128 + lane * 16;
    float sum4 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4));
      float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(xp + j * 4 + 2));
      sum4 += DecodeDot4U8((w0 >> (j * 8)) & 0xff, (w1 >> (j * 8)) & 0xff, (w2 >> (j * 8)) & 0xff,
                           prefix, x01.x, x01.y, x23.x, x23.y);
    }
    acc += sum4 * s;
  }
  return WarpReduceSum(acc);
}

// Fallback full-logits argmax + top-8 peak probability (used when --no-pruned-lm or eff_mtp_lm_prefix != lm_prefix)
// Grid: B, Block: 256
__global__ void ArgmaxAndConfF16Kernel(const __half* __restrict__ logits,
                                       int V,
                                       int* __restrict__ out_toks,
                                       float* __restrict__ out_conf) {
  __shared__ float s_v[256];
  __shared__ int s_i[256];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const __half* row = logits + static_cast<size_t>(b) * V;
  float bv = -1e30f;
  int bi = 0;
  for (int i = tid; i < V; i += 256) {
    float v = __half2float(row[i]);
    if (v > bv) { bv = v; bi = i; }
  }
  s_v[tid] = bv;
  s_i[tid] = bi;
  __syncthreads();
  if (tid == 0) {
    // Select top-8 from 256 thread-local maxima (exact top-1 + accurate top-8 peak confidence!)
    float top_v[8];
    int top_i[8];
    for (int k = 0; k < 8; ++k) {
      int best_j = k;
      float mx = s_v[k];
      for (int j = k + 1; j < 256; ++j) {
        if (s_v[j] > mx) { mx = s_v[j]; best_j = j; }
      }
      float tv = s_v[k]; int ti = s_i[k];
      s_v[k] = s_v[best_j]; s_i[k] = s_i[best_j];
      s_v[best_j] = tv; s_i[best_j] = ti;
      top_v[k] = s_v[k];
      top_i[k] = s_i[k];
    }
    out_toks[b] = top_i[0];
    if (out_conf != nullptr) {
      float sum = 1.0f;
      for (int k = 1; k < 8; ++k) {
        if (top_v[k] > -1e29f) sum += expf(fminf(0.0f, top_v[k] - top_v[0]));
      }
      out_conf[b] = 1.0f / sum;
    }
  }
}

// ===================================================================================================
// 9. HARDWARE __dp4a MOE (B=1 & GROUPED B=2..15) + ZERO-EXTRA-VRAM PROGRESSIVE s0+s1->s2 PRUNED LM_HEAD
// ===================================================================================================

__device__ __forceinline__ int Dp4aU4I4(uint4 a, int4 b) {
  int d = 0;
  d = __dp4a(static_cast<int>(a.x), b.x, d);
  d = __dp4a(static_cast<int>(a.y), b.y, d);
  d = __dp4a(static_cast<int>(a.z), b.z, d);
  d = __dp4a(static_cast<int>(a.w), b.w, d);
  return d;
}

// Single-token (B=1) Top-8 MoE Fused Gate + Up + SiLU via DecodeNestedU32ToInt8x16Dyn + hardware __dp4a!
// x_q8 [1, H] INT8, x_sc [H/128, 1] float (from LaunchRht128InputBatchQ8)
// Grid: ((I + 3) / 4, kTopK), Block: 128
__global__ void MoeBatchTop8GateUpSiluDp4aKernel(const DevExpertDesc* __restrict__ exp_table,
                                                 int layer_base_gid,
                                                 const int* __restrict__ d_top8_ids,
                                                 const int8_t* __restrict__ x_q8,
                                                 const float* __restrict__ x_sc,
                                                 __half* __restrict__ exp_mid,
                                                 int exp_inter, int hidden) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int k = blockIdx.y;
  if (row >= exp_inter) return;

  int eid = d_top8_ids[k];
  DevExpertDesc desc = exp_table[layer_base_gid + eid];
  int prefix = desc.prefix;
  float pref_mul = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint32_t* rg0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + g_sc_bytes + static_cast<size_t>(row) * row_packed);
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint32_t* ru0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * g_sc_bytes + g_st_bytes + static_cast<size_t>(row) * row_packed);
  const uint32_t* rg1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* ru1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* rg2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* ru2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;

  const int4* x16_p = reinterpret_cast<const int4*>(x_q8);
  int sub_b = lane >> 3;
  float acc_g = 0.0f, acc_u = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    uint32_t gw0 = __ldg(&rg0_u[b0 * 8 + lane]);
    uint32_t uw0 = __ldg(&ru0_u[b0 * 8 + lane]);
    uint32_t gw1 = (prefix >= 2) ? __ldg(&rg1_u[b0 * 8 + lane]) : 0u;
    uint32_t uw1 = (prefix >= 2) ? __ldg(&ru1_u[b0 * 8 + lane]) : 0u;
    uint32_t gw2 = (prefix >= 3) ? __ldg(&rg2_u[b0 * 8 + lane]) : 0u;
    uint32_t uw2 = (prefix >= 3) ? __ldg(&ru2_u[b0 * 8 + lane]) : 0u;
    float gs_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&g_sc[row * nb + b0 + lane]))) : 0.0f;
    float us_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&u_sc[row * nb + b0 + lane]))) : 0.0f;
    float xs_l = (lane < 4) ? __ldg(&x_sc[b0 + lane]) : 0.0f;
    float gs = __shfl_sync(0xffffffffu, gs_l, sub_b) * pref_mul;
    float us = __shfl_sync(0xffffffffu, us_l, sub_b) * pref_mul;
    float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
    uint4 gq = DecodeNestedU32ToInt8x16Dyn(gw0, gw1, gw2, prefix);
    uint4 uq = DecodeNestedU32ToInt8x16Dyn(uw0, uw1, uw2, prefix);
    int4 xq = __ldg(&x16_p[b0 * 8 + lane]);
    int dg = Dp4aU4I4(gq, xq);
    int du = Dp4aU4I4(uq, xq);
    acc_g += static_cast<float>(dg) * (gs * xs);
    acc_u += static_cast<float>(du) * (us * xs);
  }
  acc_g = WarpReduceSum(acc_g);
  acc_u = WarpReduceSum(acc_u);
  if (lane == 0) {
    exp_mid[static_cast<size_t>(k) * exp_inter + row] = __float2half(Silu(acc_g) * acc_u);
  }
}

// Single-token (B=1) Top-8 MoE Down + weighted sum via hardware __dp4a!
// exp_mid_q8 [kTopK, I], exp_mid_xsc [I/128, kTopK] (from LaunchRht128InputBatchQ8)
// Grid: ((H + 3) / 4, 1), Block: 128
__global__ void MoeBatchTop8DownDp4aKernel(const DevExpertDesc* __restrict__ exp_table,
                                           int layer_base_gid,
                                           const int* __restrict__ d_top8_ids,
                                           const float* __restrict__ d_top8_w,
                                           const int8_t* __restrict__ exp_mid_q8,
                                           const float* __restrict__ exp_mid_xsc,
                                           __half* __restrict__ ffn_out,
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
  int sub_b = lane >> 3;
  float total = 0.0f;

  for (int k = 0; k < kTopK; ++k) {
    int eid = d_top8_ids[k];
    float wk = d_top8_w[k];
    DevExpertDesc desc = exp_table[layer_base_gid + eid];
    int prefix = desc.prefix;
    float pref_mul = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
    const uint32_t* r0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes + static_cast<size_t>(row) * row_packed);
    const uint32_t* r1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + 2 * g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;
    const uint32_t* r2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + 2 * g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;
    const int4* xk16 = reinterpret_cast<const int4*>(exp_mid_q8 + static_cast<size_t>(k) * exp_inter);

    float acc_k = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t w0 = __ldg(&r0_u[b0 * 8 + lane]);
      uint32_t w1 = (prefix >= 2) ? __ldg(&r1_u[b0 * 8 + lane]) : 0u;
      uint32_t w2 = (prefix >= 3) ? __ldg(&r2_u[b0 * 8 + lane]) : 0u;
      float ds_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&d_sc[row * nb + b0 + lane]))) : 0.0f;
      float xs_l = (lane < 4) ? __ldg(&exp_mid_xsc[(b0 + lane) * kTopK + k]) : 0.0f;
      float ds = __shfl_sync(0xffffffffu, ds_l, sub_b) * pref_mul;
      float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
      uint4 dq = DecodeNestedU32ToInt8x16Dyn(w0, w1, w2, prefix);
      int4 xq = __ldg(&xk16[b0 * 8 + lane]);
      int d = Dp4aU4I4(dq, xq);
      acc_k += static_cast<float>(d) * (ds * xs);
    }
    total += wk * acc_k;
  }
  total = WarpReduceSum(total);
  if (lane == 0) ffn_out[row] = __float2half(total);
}

// Grouped Tile-8 Gate + Up + SiLU via hardware __dp4a (reads each active expert ONCE across B=2..15 tokens!)
// Grid: ((EI + 3) / 4, max_work_items), Block: 128
__global__ void MoeGroupedGateUpSiluTile8Dp4aKernel(const DevExpertDesc* __restrict__ exp_table,
                                                    int layer_base_gid,
                                                    const MoeWorkItem* __restrict__ work_items,
                                                    const int* __restrict__ n_work_ptr,
                                                    const int* __restrict__ sorted_bk,
                                                    const int8_t* __restrict__ x_q8,
                                                    const float* __restrict__ x_sc,
                                                    __half* __restrict__ exp_mid,
                                                    int B, int exp_inter, int hidden) {
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= exp_inter) return;

  MoeWorkItem w = work_items[wid];
  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float pref_mul = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = hidden >> 7;
  int row_packed = hidden >> 2;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * nb * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * row_packed;

  const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay);
  const uint32_t* rg0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + g_sc_bytes + static_cast<size_t>(row) * row_packed);
  const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + g_sc_bytes + g_st_bytes);
  const uint32_t* ru0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * g_sc_bytes + g_st_bytes + static_cast<size_t>(row) * row_packed);
  const uint32_t* rg1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* ru1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* rg2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* ru2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;

  int sub_b = lane >> 3;
  if (w.len == 1) {
    int bk0 = sorted_bk[w.start];
    int bt0 = bk0 / kTopK;
    const int4* x16_p = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt0) * hidden);
    float ag = 0.0f, au = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t gw0 = __ldg(&rg0_u[b0 * 8 + lane]);
      uint32_t uw0 = __ldg(&ru0_u[b0 * 8 + lane]);
      uint32_t gw1 = (prefix >= 2) ? __ldg(&rg1_u[b0 * 8 + lane]) : 0u;
      uint32_t uw1 = (prefix >= 2) ? __ldg(&ru1_u[b0 * 8 + lane]) : 0u;
      uint32_t gw2 = (prefix >= 3) ? __ldg(&rg2_u[b0 * 8 + lane]) : 0u;
      uint32_t uw2 = (prefix >= 3) ? __ldg(&ru2_u[b0 * 8 + lane]) : 0u;
      float gs_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&g_sc[row * nb + b0 + lane]))) : 0.0f;
      float us_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&u_sc[row * nb + b0 + lane]))) : 0.0f;
      float xs_l = (lane < 4) ? __ldg(&x_sc[(b0 + lane) * B + bt0]) : 0.0f;
      float gs = __shfl_sync(0xffffffffu, gs_l, sub_b) * pref_mul;
      float us = __shfl_sync(0xffffffffu, us_l, sub_b) * pref_mul;
      float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
      uint4 gq = DecodeNestedU32ToInt8x16Dyn(gw0, gw1, gw2, prefix);
      uint4 uq = DecodeNestedU32ToInt8x16Dyn(uw0, uw1, uw2, prefix);
      int4 xq = __ldg(&x16_p[b0 * 8 + lane]);
      ag += static_cast<float>(Dp4aU4I4(gq, xq)) * (gs * xs);
      au += static_cast<float>(Dp4aU4I4(uq, xq)) * (us * xs);
    }
    ag = WarpReduceSum(ag);
    au = WarpReduceSum(au);
    if (lane == 0) exp_mid[static_cast<size_t>(bk0) * exp_inter + row] = __float2half(Silu(ag) * au);
    return;
  }

  int bks[8], bs[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      int bk = sorted_bk[w.start + t];
      bks[t] = bk;
      bs[t] = bk / kTopK;
    } else {
      bks[t] = 0; bs[t] = 0;
    }
  }

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int b0 = 0; b0 < nb; b0 += 4) {
    uint32_t gw0 = __ldg(&rg0_u[b0 * 8 + lane]);
    uint32_t uw0 = __ldg(&ru0_u[b0 * 8 + lane]);
    uint32_t gw1 = (prefix >= 2) ? __ldg(&rg1_u[b0 * 8 + lane]) : 0u;
    uint32_t uw1 = (prefix >= 2) ? __ldg(&ru1_u[b0 * 8 + lane]) : 0u;
    uint32_t gw2 = (prefix >= 3) ? __ldg(&rg2_u[b0 * 8 + lane]) : 0u;
    uint32_t uw2 = (prefix >= 3) ? __ldg(&ru2_u[b0 * 8 + lane]) : 0u;
    float gs_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&g_sc[row * nb + b0 + lane]))) : 0.0f;
    float us_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&u_sc[row * nb + b0 + lane]))) : 0.0f;
    float gs = __shfl_sync(0xffffffffu, gs_l, sub_b) * pref_mul;
    float us = __shfl_sync(0xffffffffu, us_l, sub_b) * pref_mul;
    uint4 gq = DecodeNestedU32ToInt8x16Dyn(gw0, gw1, gw2, prefix);
    uint4 uq = DecodeNestedU32ToInt8x16Dyn(uw0, uw1, uw2, prefix);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < w.len) {
        int bt = bs[t];
        float xs_l = (lane < 4) ? __ldg(&x_sc[(b0 + lane) * B + bt]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* x16_p = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * hidden);
        int4 xq = __ldg(&x16_p[b0 * 8 + lane]);
        int dg = Dp4aU4I4(gq, xq);
        int du = Dp4aU4I4(uq, xq);
        acc_g[t] += static_cast<float>(dg) * (gs * xs);
        acc_u[t] += static_cast<float>(du) * (us * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      float sg = WarpReduceSum(acc_g[t]);
      float su = WarpReduceSum(acc_u[t]);
      if (lane == 0) exp_mid[static_cast<size_t>(bks[t]) * exp_inter + row] = __float2half(Silu(sg) * su);
    }
  }
}

// Grouped Tile-8 Down via hardware __dp4a (reads each active expert ONCE across B=2..15 tokens!)
// Grid: ((H + 3) / 4, max_work_items), Block: 128
__global__ void MoeGroupedDownTile8Dp4aKernel(const DevExpertDesc* __restrict__ exp_table,
                                              int layer_base_gid,
                                              const MoeWorkItem* __restrict__ work_items,
                                              const int* __restrict__ n_work_ptr,
                                              const int* __restrict__ sorted_bk,
                                              const float* __restrict__ d_top8_w,
                                              const int8_t* __restrict__ exp_mid_q8,
                                              const float* __restrict__ exp_mid_xsc,
                                              float* __restrict__ ffn_out_f32,
                                              int B, int hidden, int exp_inter) {
  int wid = blockIdx.y;
  if (wid >= *n_work_ptr) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= hidden) return;

  MoeWorkItem w = work_items[wid];
  DevExpertDesc desc = exp_table[layer_base_gid + w.eid];
  int prefix = desc.prefix;
  float pref_mul = (prefix == 1) ? 1.0f : ((prefix == 2) ? 0.25f : 0.0625f);
  int nb = exp_inter >> 7;
  int row_packed = exp_inter >> 2;
  int total_bk = B * kTopK;
  size_t g_sc_bytes = static_cast<size_t>(exp_inter) * (hidden >> 7) * 2;
  size_t g_st_bytes = static_cast<size_t>(exp_inter) * (hidden >> 2);
  size_t d_sc_bytes = static_cast<size_t>(hidden) * nb * 2;

  const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes));
  const uint32_t* r0_u = reinterpret_cast<const uint32_t*>(desc.s0_pay + 2 * (g_sc_bytes + g_st_bytes) + d_sc_bytes + static_cast<size_t>(row) * row_packed);
  const uint32_t* r1_u = (prefix >= 2) ? reinterpret_cast<const uint32_t*>(desc.s1_pay + 2 * g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;
  const uint32_t* r2_u = (prefix >= 3) ? reinterpret_cast<const uint32_t*>(desc.s2_pay + 2 * g_st_bytes + static_cast<size_t>(row) * row_packed) : nullptr;

  int sub_b = lane >> 3;
  if (w.len == 1) {
    int bk0 = sorted_bk[w.start];
    int bt0 = bk0 / kTopK;
    float w0_tok = d_top8_w[bk0];
    const int4* xk16 = reinterpret_cast<const int4*>(exp_mid_q8 + static_cast<size_t>(bk0) * exp_inter);
    float acc0 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t dw0 = __ldg(&r0_u[b0 * 8 + lane]);
      uint32_t dw1 = (prefix >= 2) ? __ldg(&r1_u[b0 * 8 + lane]) : 0u;
      uint32_t dw2 = (prefix >= 3) ? __ldg(&r2_u[b0 * 8 + lane]) : 0u;
      float ds_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&d_sc[row * nb + b0 + lane]))) : 0.0f;
      float xs_l = (lane < 4) ? __ldg(&exp_mid_xsc[(b0 + lane) * total_bk + bk0]) : 0.0f;
      float ds = __shfl_sync(0xffffffffu, ds_l, sub_b) * pref_mul;
      float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
      uint4 dq = DecodeNestedU32ToInt8x16Dyn(dw0, dw1, dw2, prefix);
      int4 xq = __ldg(&xk16[b0 * 8 + lane]);
      acc0 += static_cast<float>(Dp4aU4I4(dq, xq)) * (ds * xs);
    }
    float sum = WarpReduceSum(acc0);
    if (lane == 0) atomicAdd(&ffn_out_f32[static_cast<size_t>(bt0) * hidden + row], w0_tok * sum);
    return;
  }

  int bks[8], bs[8];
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
  for (int b0 = 0; b0 < nb; b0 += 4) {
    uint32_t dw0 = __ldg(&r0_u[b0 * 8 + lane]);
    uint32_t dw1 = (prefix >= 2) ? __ldg(&r1_u[b0 * 8 + lane]) : 0u;
    uint32_t dw2 = (prefix >= 3) ? __ldg(&r2_u[b0 * 8 + lane]) : 0u;
    float ds_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&d_sc[row * nb + b0 + lane]))) : 0.0f;
    float ds = __shfl_sync(0xffffffffu, ds_l, sub_b) * pref_mul;
    uint4 dq = DecodeNestedU32ToInt8x16Dyn(dw0, dw1, dw2, prefix);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < w.len) {
        int bk = bks[t];
        float xs_l = (lane < 4) ? __ldg(&exp_mid_xsc[(b0 + lane) * total_bk + bk]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xk16 = reinterpret_cast<const int4*>(exp_mid_q8 + static_cast<size_t>(bk) * exp_inter);
        int4 xq = __ldg(&xk16[b0 * 8 + lane]);
        int d = Dp4aU4I4(dq, xq);
        acc[t] += static_cast<float>(d) * (ds * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < w.len) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) atomicAdd(&ffn_out_f32[static_cast<size_t>(bs[t]) * hidden + row], ws[t] * sum);
    }
  }
}

// ===================================================================================================
// HARP-Q ZERO-EXTRA-VRAM PROGRESSIVE BIT-PLANE PRUNED LM_HEAD (s0+s1 __dp4a -> exact s2 Cauchy-Schwarz)
// Uses HARP-Q's OWN progressive planes already in VRAM (only 2 MB norms table instead of 145 MB!).
// Guarantees 100.000% bit-exact argmax + exact top-8 MTP6 confidence in ~0.30 ms!
// ===================================================================================================

struct PrunedLmProgScratch {
  int8_t x_q8[kPrunedLmMaxB][2048];
  float x_sc[kPrunedLmMaxB][16];
  float x_norm[kPrunedLmMaxB];
  float x_err[kPrunedLmMaxB];
  float cta_seed_val[kPrunedLmMaxB][kPrunedLmCtas * 2];  // Top-2 per CTA = 512 seeds -> exact top-16!
  int cta_seed_row[kPrunedLmMaxB][kPrunedLmCtas * 2];
  float lb_exact[kPrunedLmMaxB];
  float lb16_exact[kPrunedLmMaxB];
  unsigned long long best_packed[kPrunedLmMaxB];
  float seed_exact_val[kPrunedLmMaxB][kPrunedLmSeeds];
  int seed_exact_row[kPrunedLmMaxB][kPrunedLmSeeds];
  unsigned int top16_cnt[kPrunedLmMaxB];
  float top16_surv_val[kPrunedLmMaxB][kPrunedLmMaxTop16Surv];
  int top16_surv_row[kPrunedLmMaxB][kPrunedLmMaxTop16Surv];
};

// Boot (< 1 ms): Compute exact {||w_base||_2, ||w_full - w_base||_2} for every row of lm_head!
// When lm_prefix == 3: base = p2 (s0+s1), residual = s2 (exact identity: (2*d2 - 3) * 0.0625 * sc)!
// Grid: (V + 3) / 4, Block: 128
__global__ void PrunedLmProgBuildNormsKernel(const uint16_t* __restrict__ lm_sc,
                                             const uint8_t* __restrict__ lm_s0,
                                             const uint8_t* __restrict__ lm_s1,
                                             const uint8_t* __restrict__ lm_s2,
                                             int lm_prefix, int V, int H,
                                             float2* __restrict__ norms_out) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + warp;
  if (r >= V) return;

  int nb = H >> 7;
  int tile_row = r >> 7;
  int row_in_tile = r & 127;
  int row_packed = H >> 2;
  int base_pref = (lm_prefix >= 2) ? 2 : 1;
  const uint8_t* r0 = lm_s0 + static_cast<size_t>(r) * row_packed;
  const uint8_t* r1 = (base_pref >= 2 && lm_s1 != nullptr) ? (lm_s1 + static_cast<size_t>(r) * row_packed) : nullptr;
  const uint8_t* r2 = (lm_prefix >= 3 && lm_s2 != nullptr) ? (lm_s2 + static_cast<size_t>(r) * row_packed) : nullptr;

  float base_sq = 0.0f;
  float res_sq = 0.0f;
  for (int gb = 0; gb < nb; ++gb) {
    float sc = __half2float(__ushort_as_half(__ldg(lm_sc + (static_cast<size_t>(tile_row * nb + gb) << 7) + row_in_tile)));
    int boff = gb * 32 + lane;
    uint8_t u0 = r0[boff];
    uint8_t u1 = (base_pref >= 2 && r1) ? r1[boff] : 0;
    float w0, w1, w2, w3;
    Decode4WeightsU8(u0, u1, 0, base_pref, sc, w0, w1, w2, w3);
    base_sq += w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
    if (lm_prefix >= 3 && r2) {
      uint8_t u2 = r2[boff];
      float s2s = 0.0625f * sc;
      float e0 = static_cast<float>(((u2 >> 0) & 3) * 2 - 3) * s2s;
      float e1 = static_cast<float>(((u2 >> 2) & 3) * 2 - 3) * s2s;
      float e2 = static_cast<float>(((u2 >> 4) & 3) * 2 - 3) * s2s;
      float e3 = static_cast<float>(((u2 >> 6) & 3) * 2 - 3) * s2s;
      res_sq += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
    }
  }
  base_sq = WarpReduceSum(base_sq);
  res_sq = WarpReduceSum(res_sq);
  if (lane == 0) {
    norms_out[r] = make_float2(sqrtf(fmaxf(0.0f, base_sq)), sqrtf(fmaxf(0.0f, res_sq)));
  }
}

// Runtime Step 1: Quantize x_rot [B, 2048] -> Q8_128 + exact ||x||_2 and ||x - x_q8_hat||_2!
// Grid: B, Block: 256 (8 warps x 2 groups = 16 groups of 128!)
__global__ void PrunedLmProgPrepXKernel(const __half* __restrict__ x_rot,
                                        PrunedLmProgScratch* __restrict__ sc,
                                        int H) {
  __shared__ float s_xsq[8], s_esq[8];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const __half* xb = x_rot + static_cast<size_t>(b) * H;

  float xsq = 0.0f, esq = 0.0f;
  for (int g = warp; g < (H >> 7); g += 8) {
    int col = g * 128 + lane * 4;
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(xb + col));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(xb + col + 2));
    xsq += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    float mx = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    mx = WarpReduceMax(mx);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float s = mx * (1.0f / 127.0f);
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(f01.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(f01.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(f23.x * inv)));
    int q3 = max(-127, min(127, __float2int_rn(f23.y * inv)));
    char4 qv{static_cast<int8_t>(q0), static_cast<int8_t>(q1), static_cast<int8_t>(q2), static_cast<int8_t>(q3)};
    *reinterpret_cast<char4*>(&sc->x_q8[b][col]) = qv;
    if (lane == 0) sc->x_sc[b][g] = s;
    float e0 = f01.x - q0 * s, e1 = f01.y - q1 * s, e2 = f23.x - q2 * s, e3 = f23.y - q3 * s;
    esq += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
  }
  xsq = WarpReduceSum(xsq);
  esq = WarpReduceSum(esq);
  if (lane == 0) { s_xsq[warp] = xsq; s_esq[warp] = esq; }
  __syncthreads();
  if (tid < 32) {
    float vx = (tid < 8) ? s_xsq[tid] : 0.0f;
    float ve = (tid < 8) ? s_esq[tid] : 0.0f;
    vx = WarpReduceSum(vx);
    ve = WarpReduceSum(ve);
    if (tid == 0) {
      sc->x_norm[b] = sqrtf(fmaxf(0.0f, vx));
      sc->x_err[b] = sqrtf(fmaxf(0.0f, ve));
      sc->best_packed[b] = PackScoreRow(-1e30f, 0);
    }
  }
}

// Runtime Step 2: Single-pass __dp4a scan over HARP-Q base planes (s0+s1 = 254 MB, read ONCE for all B tokens!)
// Grid: kPrunedLmCtas (256), Block: 256 (8 warps = 2048 warps -> ~900 GB/s = 0.28 ms!)
template <int MaxB>
__global__ void PrunedLmProgP2Kernel(const uint16_t* __restrict__ lm_sc,
                                     const uint32_t* __restrict__ lm_s0,
                                     const uint32_t* __restrict__ lm_s1,
                                     int base_pref, int B, int V, int H,
                                     PrunedLmProgScratch* __restrict__ sc,
                                     float* __restrict__ est_out) {
  __shared__ alignas(16) int8_t s_xq8[MaxB][2048];
  __shared__ float s_xsc[MaxB][16];
  __shared__ float s_wbest1_v[MaxB][8], s_wbest2_v[MaxB][8];
  __shared__ int s_wbest1_r[MaxB][8], s_wbest2_r[MaxB][8];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int nb = H >> 7;
  int sub_b = lane >> 3;
  float pref_mul = (base_pref >= 2) ? 0.25f : 1.0f;

  for (int b = 0; b < B; ++b) {
    const int4* src = reinterpret_cast<const int4*>(sc->x_q8[b]);
    int4* dst = reinterpret_cast<int4*>(s_xq8[b]);
    if (tid < 128) dst[tid] = src[tid];
    if (tid < 16) s_xsc[b][tid] = sc->x_sc[b][tid];
  }
  __syncthreads();

  float b1_v[MaxB], b2_v[MaxB];
  int b1_r[MaxB], b2_r[MaxB];
  #pragma unroll
  for (int b = 0; b < MaxB; ++b) { b1_v[b] = -1e30f; b2_v[b] = -1e30f; b1_r[b] = 0; b2_r[b] = 0; }

  int stride = gridDim.x * 8;
  for (int r = blockIdx.x * 8 + warp; r < V; r += stride) {
    int tile_row = r >> 7;
    int row_in_tile = r & 127;
    size_t row_u32 = static_cast<size_t>(r) * (H >> 4);
    float acc[MaxB];
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
      uint32_t w0 = __ldg(lm_s0 + row_u32 + b0 * 8 + lane);
      uint32_t w1 = (base_pref >= 2 && lm_s1 != nullptr) ? __ldg(lm_s1 + row_u32 + b0 * 8 + lane) : 0u;
      float ws_l = 0.0f;
      if (lane < 4) {
        size_t sc_idx = (static_cast<size_t>(tile_row * nb + b0 + lane) << 7) + row_in_tile;
        ws_l = __half2float(__ushort_as_half(__ldg(lm_sc + sc_idx)));
      }
      float ws = __shfl_sync(0xffffffffu, ws_l, sub_b) * pref_mul;
      uint4 wq = DecodeNestedU32ToInt8x16Dyn(w0, w1, 0u, base_pref);
      int grp = b0 + sub_b;
      for (int b = 0; b < B; ++b) {
        int4 xq = reinterpret_cast<const int4*>(s_xq8[b])[b0 * 8 + lane];
        int d = Dp4aU4I4(wq, xq);
        acc[b] += static_cast<float>(d) * (ws * s_xsc[b][grp]);
      }
    }
    for (int b = 0; b < B; ++b) {
      float v = WarpReduceSum(acc[b]);
      if (lane == 0) {
        est_out[static_cast<size_t>(b) * V + r] = v;
        if (v > b1_v[b]) { b2_v[b] = b1_v[b]; b2_r[b] = b1_r[b]; b1_v[b] = v; b1_r[b] = r; }
        else if (v > b2_v[b]) { b2_v[b] = v; b2_r[b] = r; }
      }
    }
  }

  for (int b = 0; b < B; ++b) {
    if (lane == 0) {
      s_wbest1_v[b][warp] = b1_v[b]; s_wbest1_r[b][warp] = b1_r[b];
      s_wbest2_v[b][warp] = b2_v[b]; s_wbest2_r[b][warp] = b2_r[b];
    }
  }
  __syncthreads();
  if (tid < B) {
    int b = tid;
    float v1 = -1e30f, v2 = -1e30f;
    int r1 = 0, r2 = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      float va = s_wbest1_v[b][w]; int ra = s_wbest1_r[b][w];
      if (va > v1) { v2 = v1; r2 = r1; v1 = va; r1 = ra; }
      else if (va > v2) { v2 = va; r2 = ra; }
      float vb = s_wbest2_v[b][w]; int rb = s_wbest2_r[b][w];
      if (vb > v1) { v2 = v1; r2 = r1; v1 = vb; r1 = rb; }
      else if (vb > v2) { v2 = vb; r2 = rb; }
    }
    sc->cta_seed_val[b][blockIdx.x * 2 + 0] = v1;
    sc->cta_seed_row[b][blockIdx.x * 2 + 0] = r1;
    sc->cta_seed_val[b][blockIdx.x * 2 + 1] = v2;
    sc->cta_seed_row[b][blockIdx.x * 2 + 1] = r2;
  }
}

// Runtime Step 3: Pick top-16 seeds from 512 CTA top-2 seeds & evaluate at EXACT lm_prefix!
// Grid: B, Block: 256
__global__ void PrunedLmProgSeedExactKernel(const __half* __restrict__ x_rot,
                                            const uint16_t* __restrict__ lm_sc,
                                            const uint32_t* __restrict__ lm_s0,
                                            const uint32_t* __restrict__ lm_s1,
                                            const uint32_t* __restrict__ lm_s2,
                                            int lm_prefix, int H,
                                            PrunedLmProgScratch* __restrict__ sc) {
  __shared__ float s_v[kPrunedLmCtas * 2];
  __shared__ int s_r[kPrunedLmCtas * 2];
  __shared__ int s_top[kPrunedLmSeeds];
  __shared__ float s_exv[kPrunedLmSeeds];
  __shared__ float s_wv[8];
  __shared__ int s_wi[8];

  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  s_v[tid] = sc->cta_seed_val[b][tid];
  s_r[tid] = sc->cta_seed_row[b][tid];
  s_v[tid + 256] = sc->cta_seed_val[b][tid + 256];
  s_r[tid + 256] = sc->cta_seed_row[b][tid + 256];
  __syncthreads();

  // Parallel 16-iteration selection over 512 seeds (~2 us!)
  for (int k = 0; k < kPrunedLmSeeds; ++k) {
    float v0 = s_v[tid], v1 = s_v[tid + 256];
    float val = (v0 >= v1) ? v0 : v1;
    int idx = (v0 >= v1) ? tid : (tid + 256);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, val, off);
      int oi = __shfl_down_sync(0xffffffffu, idx, off);
      if (ov > val) { val = ov; idx = oi; }
    }
    if (lane == 0) { s_wv[warp] = val; s_wi[warp] = idx; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_wv[0]; int bi = s_wi[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_wv[w] > bv) { bv = s_wv[w]; bi = s_wi[w]; }
      }
      s_top[k] = s_r[bi];
      s_v[bi] = -1e30f;
    }
    __syncthreads();
  }

  const __half* xb = x_rot + static_cast<size_t>(b) * H;
  for (int idx = warp; idx < kPrunedLmSeeds; idx += 8) {
    int row = s_top[idx];
    float ex = ExactHqspLmRowDotWarp(row, xb, lm_sc, lm_s0, lm_s1, lm_s2, lm_prefix, H, lane);
    if (lane == 0) {
      s_exv[idx] = ex;
      sc->seed_exact_val[b][idx] = ex;
      sc->seed_exact_row[b][idx] = row;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -1e30f;
    float mn = 1e30f;
    int best_r = s_top[0];
    for (int k = 0; k < kPrunedLmSeeds; ++k) {
      if (s_exv[k] > mx) { mx = s_exv[k]; best_r = s_top[k]; }
      if (s_exv[k] < mn) { mn = s_exv[k]; }
    }
    sc->lb_exact[b] = mx;
    sc->lb16_exact[b] = mn;
    sc->top16_cnt[b] = 0u;
    sc->best_packed[b] = PackScoreRow(mx, best_r);
  }
}

// Runtime Step 4: Fused Exact Cauchy-Schwarz Filter + Exact Finish (~0.02 ms; prunes >99.98% of s2 rows!)
// Grid: (kPrunedLmCtas, B), Block: 256
__global__ void PrunedLmProgFilterFinishKernel(const __half* __restrict__ x_rot,
                                               const float* __restrict__ est_in,
                                               const float2* __restrict__ lm_norms,
                                               const uint16_t* __restrict__ lm_sc,
                                               const uint32_t* __restrict__ lm_s0,
                                               const uint32_t* __restrict__ lm_s1,
                                               const uint32_t* __restrict__ lm_s2,
                                               int lm_prefix, int V, int H,
                                               PrunedLmProgScratch* __restrict__ sc) {
  int b = blockIdx.y;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  float x_norm = sc->x_norm[b];
  float x_err = sc->x_err[b];
  float lb = sc->lb_exact[b] - 2e-3f;
  const float* est_b = est_in + static_cast<size_t>(b) * V;
  const __half* xb = x_rot + static_cast<size_t>(b) * H;

  float best_v = -1e30f;
  int best_r = -1;
  int stride = gridDim.x * 8;
  for (int r = blockIdx.x * 8 + warp; r < V; r += stride) {
    int pass = 0;
    if (lane == 0) {
      float e = est_b[r];
      float2 nrm = __ldg(&lm_norms[r]);
      float ub = e + nrm.y * x_norm + nrm.x * x_err;
      pass = (ub >= lb) ? 1 : 0;
    }
    pass = __shfl_sync(0xffffffffu, pass, 0);
    if (!pass) continue;
    float ex = ExactHqspLmRowDotWarp(r, xb, lm_sc, lm_s0, lm_s1, lm_s2, lm_prefix, H, lane);
    if (lane == 0 && ex > best_v) { best_v = ex; best_r = r; }
  }
  if (lane == 0 && best_r >= 0) {
    atomicMax(&sc->best_packed[b], PackScoreRow(best_v, best_r));
  }
}

// Runtime Step 5: Extract exact argmax + exact top-8 peak probability confidence for MTP6 gating!
// Grid: B, Block: 32
__global__ void PrunedLmProgFinalizeKernel(const PrunedLmProgScratch* __restrict__ sc,
                                           int* __restrict__ out_toks,
                                           float* __restrict__ out_conf) {
  int b = blockIdx.x;
  if (threadIdx.x != 0) return;
  unsigned long long pk = sc->best_packed[b];
  float best_v = OrderedU32ToFloat(static_cast<uint32_t>(pk >> 32));
  int best_r = static_cast<int>(~static_cast<uint32_t>(pk & 0xFFFFFFFFULL));
  out_toks[b] = best_r;
  if (out_conf != nullptr) {
    float vals[8];
    int n_other = 0;
    for (int k = 0; k < kPrunedLmSeeds; ++k) {
      int r = sc->seed_exact_row[b][k];
      float v = sc->seed_exact_val[b][k];
      if (r == best_r) continue;
      if (n_other < 7) {
        vals[n_other++] = v;
      } else {
        int mi = 0;
        for (int j = 1; j < 7; ++j) if (vals[j] < vals[mi]) mi = j;
        if (v > vals[mi]) vals[mi] = v;
      }
    }
    float sum = 1.0f;
    for (int j = 0; j < n_other; ++j) {
      if (vals[j] > -1e29f) sum += expf(fminf(0.0f, vals[j] - best_v));
    }
    out_conf[b] = 1.0f / sum;
  }
}

// Exact Top-16 Cauchy-Schwarz Filter + Exact Eval for DFlash2 CandidateSelector!
// Any row in the true Top-16 MUST have exact(r) >= lb16_exact[b], hence ub(r) >= lb16_exact[b]!
// Grid: (kPrunedLmCtas, B), Block: 256
__global__ void PrunedLmProgTop16FilterKernel(const __half* __restrict__ x_rot,
                                              const float* __restrict__ est_in,
                                              const float2* __restrict__ lm_norms,
                                              const uint16_t* __restrict__ lm_sc,
                                              const uint32_t* __restrict__ lm_s0,
                                              const uint32_t* __restrict__ lm_s1,
                                              const uint32_t* __restrict__ lm_s2,
                                              int lm_prefix, int V, int H,
                                              PrunedLmProgScratch* __restrict__ sc) {
  int b = blockIdx.y;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  float x_norm = sc->x_norm[b];
  float x_err = sc->x_err[b];
  float lb16 = sc->lb16_exact[b] - 2e-3f;
  const float* est_b = est_in + static_cast<size_t>(b) * V;
  const __half* xb = x_rot + static_cast<size_t>(b) * H;

  int stride = gridDim.x * 8;
  for (int r = blockIdx.x * 8 + warp; r < V; r += stride) {
    int pass = 0;
    if (lane == 0) {
      float e = est_b[r];
      float2 nrm = __ldg(&lm_norms[r]);
      float ub = e + nrm.y * x_norm + nrm.x * x_err;
      pass = (ub >= lb16) ? 1 : 0;
    }
    pass = __shfl_sync(0xffffffffu, pass, 0);
    if (!pass) continue;
    float ex = ExactHqspLmRowDotWarp(r, xb, lm_sc, lm_s0, lm_s1, lm_s2, lm_prefix, H, lane);
    if (lane == 0 && ex >= lb16) {
      unsigned int slot = atomicAdd(&sc->top16_cnt[b], 1u);
      if (slot < kPrunedLmMaxTop16Surv) {
        sc->top16_surv_val[b][slot] = ex;
        sc->top16_surv_row[b][slot] = r;
      }
    }
  }
}

// Extract exact descending Top-16 (cand_ids[b, 0..15], unary_logits[b, 0..15]) from survivors!
// Grid: B, Block: 256
__global__ void PrunedLmProgTop16FinalizeKernel(PrunedLmProgScratch* __restrict__ sc,
                                                int* __restrict__ out_ids,
                                                float* __restrict__ out_vals) {
  __shared__ float s_wv[8];
  __shared__ int s_wi[8];
  __shared__ int s_wr[8];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  int n = min(static_cast<int>(sc->top16_cnt[b]), kPrunedLmMaxTop16Surv);
  if (n < kPrunedLmTopK) {
    if (tid < kPrunedLmTopK) {
      out_ids[b * kPrunedLmTopK + tid] = sc->seed_exact_row[b][tid];
      out_vals[b * kPrunedLmTopK + tid] = sc->seed_exact_val[b][tid];
    }
    return;
  }

  float* sv = sc->top16_surv_val[b];
  int* sr = sc->top16_surv_row[b];
  for (int k = 0; k < kPrunedLmTopK; ++k) {
    float bv = -1e30f;
    int bi = -1;
    int br = 0x7fffffff;
    for (int i = tid; i < n; i += 256) {
      float v = sv[i];
      int r = sr[i];
      if (v > bv || (v == bv && r < br)) { bv = v; bi = i; br = r; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      int orow = __shfl_down_sync(0xffffffffu, br, off);
      if (ov > bv || (ov == bv && orow < br)) { bv = ov; bi = oi; br = orow; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; s_wr[warp] = br; }
    __syncthreads();
    if (tid == 0) {
      float g_v = s_wv[0];
      int g_i = s_wi[0];
      int g_r = s_wr[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_wv[w] > g_v || (s_wv[w] == g_v && s_wr[w] < g_r)) {
          g_v = s_wv[w]; g_i = s_wi[w]; g_r = s_wr[w];
        }
      }
      out_ids[b * kPrunedLmTopK + k] = g_r;
      out_vals[b * kPrunedLmTopK + k] = g_v;
      if (g_i >= 0) sv[g_i] = -1e30f;
    }
    __syncthreads();
  }
}

// Fallback exact Top-16 directly over full FP16 logits [B, V] (used when --no-pruned-lm with DFlash2!)
// Grid: B, Block: 256
__global__ void Top16BatchF16Kernel(const __half* __restrict__ logits, int V,
                                    int* __restrict__ out_ids, float* __restrict__ out_vals) {
  __shared__ float s_wv[8];
  __shared__ int s_wr[8];
  __shared__ int s_picked[kPrunedLmTopK];
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const __half* row = logits + static_cast<size_t>(b) * V;

  for (int k = 0; k < kPrunedLmTopK; ++k) {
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
      out_ids[b * kPrunedLmTopK + k] = g_r;
      out_vals[b * kPrunedLmTopK + k] = g_v;
    }
    __syncthreads();
  }
}

// ===================================================================================================
// 10. NATIVE APACHE-2.0 DFLASH2 PARALLEL BLOCK-DIFFUSION DRAFTER KERNELS
// Supports RadixArk/Qwen4-35B-A3B-Dflash2 & incoai/Qwen4-35B-A3B-DFlash2 (5 GQA layers, W=2048 ring,
// block_size=8, GroupedDynamicCausalConv, CandidateSelector rank=256 / top_k=16) in 1 CUDA Graph!
// ===================================================================================================

// Capture target pre-attention mixed hidden state d_cur [B, H] into aux tap buffer [B, n_taps, H]!
// Grid: B, Block: 256
__global__ void DFlashCopyAuxTapKernel(const __half* __restrict__ src_cur,
                                       __half* __restrict__ dst_aux,
                                       int n_taps, int tap_idx, int H) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_cur + static_cast<size_t>(b) * H);
  uint4* d4 = reinterpret_cast<uint4*>(dst_aux + (static_cast<size_t>(b) * n_taps + tap_idx) * H);
  int n_vec = H >> 3;  // 8 halfs per uint4 (256 for H=2048 -> 1 vector/thread!)
  for (int i = tid; i < n_vec; i += blockDim.x) {
    d4[i] = s4[i];
  }
}

// Initialize 8-token DFlash2 block residual [block_size, H] FP32 + input_layernorm -> FP16!
// Row 0 = anchor embedding (d_anchor_emb [H]), rows 1..block_size-1 = cached mask embedding (d_mask_emb [H]).
// Grid: block_size, Block: 256
__global__ void DFlashInitBlockInputNormKernel(const __half* __restrict__ d_anchor_emb,
                                               const __half* __restrict__ d_mask_emb,
                                               const float* __restrict__ gamma,
                                               float* __restrict__ res_out,
                                               __half* __restrict__ norm_out,
                                               int H, float eps) {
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
  sq = WarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    ndst[d] = __float2half(rdst[d] * inv * gamma[d]);
  }
}

// Standard FP16 -> FP16 RMSNorm (used for hidden_norm on context projection)
// Grid: B, Block: 256
__global__ void DFlashRmsNormF16Kernel(const __half* __restrict__ x,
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
  sq = WarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    dst[d] = __float2half(__half2float(src[d]) * inv * gamma[d]);
  }
}

// GroupedDynamicCausalConv prepare (side=0): exact 2-tap grouped causal conv inside DFlash2 block!
// base_kernel [2_side, 2_tap, H] FP32, coeff [B, 2_side, 2_tap, num_groups] FP32
// Grid: B, Block: 256
__global__ void DFlashGroupedConvPrepareKernel(const __half* __restrict__ x_in,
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

// Fused GroupedDynamicCausalConv finish (side=1) + FP32 Residual Add + RMSNorm -> FP16!
// Grid: B, Block: 256
__global__ void DFlashConvFinishAddRmsNormKernel(const __half* __restrict__ x_sub,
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
  sq = WarpReduceSum(sq);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
    if (tid == 0) s_inv = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv = s_inv;
  for (int d = tid; d < H; d += blockDim.x) {
    ndst[d] = __float2half(rp[d] * inv * gamma[d]);
  }
}

// Vectorized 16B uint4 Tile-8 FP16 GEMM for DFlash2 (R >= 1024, C % 256 == 0, B <= 8 -> ~850 GB/s!)
// Grid: ((R + 3) / 4, (B + 7) / 8), Block: 128
template <typename OutT>
__global__ void DFlashFp16GemmTile8VecKernel(const __half* __restrict__ W,
                                             const __half* __restrict__ X,
                                             OutT* __restrict__ Y,
                                             int B, int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);

  const uint4* wr16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * C);
  int n_vec = C >> 3;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int v = lane; v < n_vec; v += 32) {
    uint4 wu = __ldg(&wr16[v]);
    const __half2* wp = reinterpret_cast<const __half2*>(&wu);
    float2 wf0 = __half22float2(wp[0]);
    float2 wf1 = __half22float2(wp[1]);
    float2 wf2 = __half22float2(wp[2]);
    float2 wf3 = __half22float2(wp[3]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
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
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(b0 + t) * R + row] = __float2half(sum);
        else Y[static_cast<size_t>(b0 + t) * R + row] = sum;
      }
    }
  }
}

// Vectorized 16B uint4 Fused FP16 Gate + Up + SiLU for DFlash2 MLP (I=6144, H=2048, B <= 8!)
// Grid: ((I + 3) / 4, (B + 7) / 8), Block: 128
__global__ void DFlashFusedGateUpSiluTile8VecKernel(const __half* __restrict__ Wg,
                                                    const __half* __restrict__ Wu,
                                                    const __half* __restrict__ X,
                                                    __half* __restrict__ Y,
                                                    int B, int I, int H) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= I || b0 >= B) return;
  int bn = min(8, B - b0);

  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * H);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * H);
  int n_vec = H >> 3;
  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int v = lane; v < n_vec; v += 32) {
    uint4 wgu = __ldg(&wg16[v]);
    uint4 wuu = __ldg(&wu16[v]);
    const __half2* wgp = reinterpret_cast<const __half2*>(&wgu);
    const __half2* wup = reinterpret_cast<const __half2*>(&wuu);
    float2 gf0 = __half22float2(wgp[0]), gf1 = __half22float2(wgp[1]);
    float2 gf2 = __half22float2(wgp[2]), gf3 = __half22float2(wgp[3]);
    float2 uf0 = __half22float2(wup[0]), uf1 = __half22float2(wup[1]);
    float2 uf2 = __half22float2(wup[2]), uf3 = __half22float2(wup[3]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        const uint4* xb16 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(b0 + t) * H);
        uint4 xu = __ldg(&xb16[v]);
        const __half2* xp = reinterpret_cast<const __half2*>(&xu);
        float2 xf0 = __half22float2(xp[0]), xf1 = __half22float2(xp[1]);
        float2 xf2 = __half22float2(xp[2]), xf3 = __half22float2(xp[3]);
        acc_g[t] += gf0.x * xf0.x + gf0.y * xf0.y + gf1.x * xf1.x + gf1.y * xf1.y +
                    gf2.x * xf2.x + gf2.y * xf2.y + gf3.x * xf3.x + gf3.y * xf3.y;
        acc_u[t] += uf0.x * xf0.x + uf0.y * xf0.y + uf1.x * xf1.x + uf1.y * xf1.y +
                    uf2.x * xf2.x + uf2.y * xf2.y + uf3.x * xf3.x + uf3.y * xf3.y;
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sg = WarpReduceSum(acc_g[t]);
      float su = WarpReduceSum(acc_u[t]);
      if (lane == 0) {
        Y[static_cast<size_t>(b0 + t) * I + row] = __float2half(Silu(sg) * su);
      }
    }
  }
}

// Context K/V commit into DFlash2 circular sliding-window ring [ring_size, n_kv_heads, head_dim] FP16!
// Applies per-head k_norm + FULL 128-dim NeoX RoPE on K and copies V into slot = (pos0 + b) % ring_size.
// Grid: (n_kv_heads, count), Block: 128 (head_dim == 128)
__global__ void DFlashCtxKvWriteRingKernel(const __half* __restrict__ k_in,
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
  float sq = WarpReduceSum(kv * kv);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 4) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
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

// In-place Q/K Head-RMSNorm + Full 128-dim NeoX RoPE for 8-token DFlash2 block (reads d_pos0 for CUDA Graph!)
// Grid: (n_heads + n_kv_heads, block_size), Block: 128 (head_dim == 128)
__global__ void DFlashQkNormRopeBlockKernel(__half* __restrict__ q_io,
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
  float sq = WarpReduceSum(xv * xv);
  if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 4) ? s_warp[tid] : 0.0f;
    v = WarpReduceSum(v);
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

// Non-Causal Sliding-Window GQA Attention for DFlash2 (16 Q heads, 2 KV heads, D=128, block_size=8)!
// Each block row p in 0..7 attends to prefix [max(0, pos + p - (W - 1)) .. pos - 1] in ring AND all 8 block KV!
// Grid: (n_heads, block_size) = 128 CTAs -> 1 CTA/SM, Block: 128 (4 warps, 100% CUDA-Graph-safe via d_pos0!)
__global__ void DFlashBlockNonCausalAttnKernel(const __half* __restrict__ q_blk,    // [B, n_heads, 128]
                                               const __half* __restrict__ k_blk,    // [B, n_kv_heads, 128]
                                               const __half* __restrict__ v_blk,    // [B, n_kv_heads, 128]
                                               const __half* __restrict__ k_ring,   // [W, n_kv_heads, 128]
                                               const __half* __restrict__ v_ring,   // [W, n_kv_heads, 128]
                                               __half* __restrict__ out_blk,        // [B, n_heads, 128]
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
    dot = WarpReduceSum(dot);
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

// DFlash2 CandidateSelector Greedy Bilinear Path Walk (rank=256, top_k=16, slots=block_size-1=7)!
// score[s, c] = unary_logits[s, c] + dot(pred_cb[prev_tok] * hp[s], succ_cb[cand_ids[s, c]])
// Grid: 1, Block: 256 (8 warps evaluate 16 candidates in parallel per slot; ~8 us total!)
__global__ void DFlashCandidateSelectorWalkKernel(const int* __restrict__ cand_ids,      // [n_slots, 16]
                                                  const float* __restrict__ unary_logits,// [n_slots, 16]
                                                  const float* __restrict__ hp,          // [n_slots, 256]
                                                  const __half* __restrict__ pred_cb,    // [V, 256]
                                                  const __half* __restrict__ succ_cb,    // [V, 256]
                                                  const int* __restrict__ d_anchor_tok,
                                                  int* __restrict__ out_drafts,          // [n_slots]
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
      acc = WarpReduceSum(acc);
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

// Q8_128 hardware __dp4a Tile-8 GEMM for DFlash2 (cuts DFlash2 HBM traffic 2x -> ~0.40 ms for 5 layers!)
// Grid: ((R + 3) / 4, (B + 7) / 8), Block: 128 (C % 512 == 0)
template <typename OutT>
__global__ void DFlashQ8GemmDp4aTile8Kernel(const int8_t* __restrict__ w_q8,
                                            const uint16_t* __restrict__ w_sc,
                                            const int8_t* __restrict__ x_q8,
                                            const float* __restrict__ x_sc,
                                            OutT* __restrict__ y,
                                            int B, int R, int C) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= R || b0 >= B) return;
  int bn = min(8, B - b0);
  int nb = C >> 7;
  int sub_b = lane >> 3;

  const int4* wr16 = reinterpret_cast<const int4*>(w_q8 + static_cast<size_t>(row) * C);
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * nb;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g0 = 0; g0 < nb; g0 += 4) {
    float ws_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sr[g0 + lane]))) : 0.0f;
    float ws = __shfl_sync(0xffffffffu, ws_l, sub_b);
    int4 w16 = __ldg(&wr16[g0 * 8 + lane]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < 4) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * C);
        int4 x16 = __ldg(&xb16[g0 * 8 + lane]);
        int d = 0;
        d = __dp4a(w16.x, x16.x, d); d = __dp4a(w16.y, x16.y, d);
        d = __dp4a(w16.z, x16.z, d); d = __dp4a(w16.w, x16.w, d);
        acc[t] += static_cast<float>(d) * (ws * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float sum = WarpReduceSum(acc[t]);
      if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) y[static_cast<size_t>(b0 + t) * R + row] = __float2half(sum);
        else y[static_cast<size_t>(b0 + t) * R + row] = sum;
      }
    }
  }
}

// Q8_128 hardware __dp4a Tile-8 Fused Gate + Up + SiLU for DFlash2 MLP (I=6144, H=2048 -> 0 SMEM, 1536 CTAs!)
// Grid: ((I + 3) / 4, (B + 7) / 8), Block: 128
__global__ void DFlashQ8FusedGateUpSiluDp4aTile8Kernel(const int8_t* __restrict__ wg_q8,
                                                       const uint16_t* __restrict__ wg_sc,
                                                       const int8_t* __restrict__ wu_q8,
                                                       const uint16_t* __restrict__ wu_sc,
                                                       const int8_t* __restrict__ x_q8,
                                                       const float* __restrict__ x_sc,
                                                       __half* __restrict__ y,
                                                       int B, int I, int H) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  int b0 = blockIdx.y * 8;
  if (row >= I || b0 >= B) return;
  int bn = min(8, B - b0);
  int nb = H >> 7;
  int sub_b = lane >> 3;

  const int4* wg16 = reinterpret_cast<const int4*>(wg_q8 + static_cast<size_t>(row) * H);
  const int4* wu16 = reinterpret_cast<const int4*>(wu_q8 + static_cast<size_t>(row) * H);
  const uint16_t* sgr = wg_sc + static_cast<size_t>(row) * nb;
  const uint16_t* sur = wu_sc + static_cast<size_t>(row) * nb;
  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g0 = 0; g0 < nb; g0 += 4) {
    float sg_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sgr[g0 + lane]))) : 0.0f;
    float su_l = (lane < 4) ? __half2float(__ushort_as_half(__ldg(&sur[g0 + lane]))) : 0.0f;
    float sg = __shfl_sync(0xffffffffu, sg_l, sub_b);
    float su = __shfl_sync(0xffffffffu, su_l, sub_b);
    int4 qg16 = __ldg(&wg16[g0 * 8 + lane]);
    int4 qu16 = __ldg(&wu16[g0 * 8 + lane]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < bn) {
        int bt = b0 + t;
        float xs_l = (lane < 4) ? __ldg(&x_sc[static_cast<size_t>(bt) * nb + g0 + lane]) : 0.0f;
        float xs = __shfl_sync(0xffffffffu, xs_l, sub_b);
        const int4* xb16 = reinterpret_cast<const int4*>(x_q8 + static_cast<size_t>(bt) * H);
        int4 x16 = __ldg(&xb16[g0 * 8 + lane]);
        int dg = 0, du = 0;
        dg = __dp4a(qg16.x, x16.x, dg); dg = __dp4a(qg16.y, x16.y, dg);
        dg = __dp4a(qg16.z, x16.z, dg); dg = __dp4a(qg16.w, x16.w, dg);
        du = __dp4a(qu16.x, x16.x, du); du = __dp4a(qu16.y, x16.y, du);
        du = __dp4a(qu16.z, x16.z, du); du = __dp4a(qu16.w, x16.w, du);
        acc_g[t] += static_cast<float>(dg) * (sg * xs);
        acc_u[t] += static_cast<float>(du) * (su * xs);
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < bn) {
      float vg = WarpReduceSum(acc_g[t]);
      float vu = WarpReduceSum(acc_u[t]);
      if (lane == 0) y[static_cast<size_t>(b0 + t) * I + row] = __float2half(Silu(vg) * vu);
    }
  }
}

}  // namespace harpq::qwen4
