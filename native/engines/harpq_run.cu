// G67: HARP-Q Pure C++17/CUDA Standalone Runtime (harpq_run).
//
// Zero Python, zero PyTorch, zero cuBLAS, zero third-party libraries.
// Directly boots HQSP0001 4096B-aligned progressive packs + HQSH0001 shared FP16 tensors via
// multi-threaded Linux O_DIRECT + hardware SSE4.2 CRC32C into RTX 4090 VRAM, then executes:
//   - Fused ResidualAdd + RMSNorm + RHT-128 (single kernel, 32 warp-register FWHT-128 blocks)
//   - Fused QKV / Gate+Up+SiLU / Down / O progressive sm_89 CUDA kernels (1-4 stages, p1..p4)
//   - Ada sm_89 Tensor Core WMMA prefill (pp=512) + Flash-GQA causal attention
//   - Fused RoPE + Static-KV write + Online-Softmax Flash-GQA decode reading ONLY 0..*d_pos
//   - Native cudaGraphExec_t decode across all 5 progressive operating points + dynamic p2->p3!

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "harpq/platform_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t _err = (expr);                                                         \
    if (_err != cudaSuccess) {                                                         \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                   cudaGetErrorString(_err));                                          \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

constexpr std::size_t kAlignment = 4096;
constexpr float kInvSqrt128 = 0.08838834764831844F;

// Hardware SSE4.2 Castagnoli CRC-32C matching harpq.integrity.crc32c bit-for-bit.
std::uint32_t Crc32cHardware(const void* data, std::size_t len, std::uint32_t init = 0U) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~init;
  while (len > 0 && (reinterpret_cast<std::uintptr_t>(p) & 7U) != 0U) {
    crc = _mm_crc32_u8(crc, *p++);
    --len;
  }
  std::uint64_t crc64 = crc;
  while (len >= 8U) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    crc64 = _mm_crc32_u64(crc64, v);
    p += 8U;
    len -= 8U;
  }
  crc = static_cast<std::uint32_t>(crc64);
  while (len > 0) {
    crc = _mm_crc32_u8(crc, *p++);
    --len;
  }
  return ~crc;
}

double PeakRssGb() {
  return harpq::platform::ReadPeakRssGb();
}

double ElapsedMs(std::chrono::steady_clock::time_point t0,
                 std::chrono::steady_clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return (n & 1U) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double Mean(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x;
  return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

// ============================================================================
// HQSP0001 + HQSH0001 Binary Structs & Minimal JSON Parsers
// ============================================================================
#pragma pack(push, 1)
struct HqspPacketHeader {
  char magic[8];
  std::uint16_t version;
  std::uint16_t stage_index;
  std::uint8_t mode_id;
  std::uint8_t rotated_flag;
  std::uint16_t reserved;
  std::uint32_t orig_rows;
  std::uint32_t orig_cols;
  std::uint32_t pad_rows;
  std::uint32_t pad_cols;
  std::uint64_t seed;
  std::uint64_t code_bytes;
  std::uint64_t scale_bytes;
  std::uint32_t payload_crc32c;
  std::uint32_t header_crc32c;
};
static_assert(sizeof(HqspPacketHeader) == 64, "HQSP0001 header must be 64 bytes");

struct HqshHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t hidden_size;
  std::uint32_t intermediate_size;
  std::uint32_t num_layers;
  std::uint32_t num_heads;
  std::uint32_t num_kv_heads;
  std::uint32_t head_dim;
  float rms_eps;
  float rope_theta;
  std::uint32_t has_p3_lm_head;
  std::uint64_t payload_bytes;
  std::uint32_t payload_crc32c;
};
static_assert(sizeof(HqshHeader) == 64, "HQSH0001 header must be 64 bytes");
#pragma pack(pop)

struct IndexRecord {
  std::string matrix_name;
  std::string file_name;
  int stage_index = 0;
  std::uint64_t offset = 0;
  std::uint64_t aligned_bytes = 0;
  std::uint64_t code_bytes = 0;
  std::uint64_t scale_bytes = 0;
  std::uint32_t crc32c = 0;
  std::uint32_t orig_rows = 0;
  std::uint32_t orig_cols = 0;
  std::uint32_t pad_rows = 0;
  std::uint32_t pad_cols = 0;
};

std::string ExtractJsonString(const std::string& js, const std::string& key) {
  const std::string pat = "\"" + key + "\":\"";
  auto pos = js.find(pat);
  if (pos == std::string::npos) throw std::runtime_error("missing json string key: " + key);
  pos += pat.size();
  auto end = js.find('"', pos);
  if (end == std::string::npos) throw std::runtime_error("unterminated json string: " + key);
  return js.substr(pos, end - pos);
}

std::uint64_t ExtractJsonUint(const std::string& js, const std::string& key) {
  const std::string pat = "\"" + key + "\":";
  auto pos = js.find(pat);
  if (pos == std::string::npos) throw std::runtime_error("missing json uint key: " + key);
  pos += pat.size();
  while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t')) ++pos;
  std::uint64_t val = 0;
  while (pos < js.size() && js[pos] >= '0' && js[pos] <= '9') {
    val = val * 10ULL + static_cast<std::uint64_t>(js[pos] - '0');
    ++pos;
  }
  return val;
}

std::vector<IndexRecord> ParseIndexBin(const std::string& index_path) {
  std::ifstream f(index_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open index.bin: " + index_path);
  char magic[8];
  std::uint32_t ver = 0, count = 0;
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(&ver), 4);
  f.read(reinterpret_cast<char*>(&count), 4);
  if (std::memcmp(magic, "HQSI0001", 8) != 0 || ver != 1) {
    throw std::runtime_error("invalid HQSI0001 index header");
  }
  std::vector<IndexRecord> out;
  out.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    std::uint32_t len = 0;
    f.read(reinterpret_cast<char*>(&len), 4);
    std::string js(len, '\0');
    f.read(js.data(), static_cast<std::streamsize>(len));
    IndexRecord rec;
    rec.matrix_name = ExtractJsonString(js, "matrix_name");
    rec.file_name = ExtractJsonString(js, "file_name");
    rec.stage_index = static_cast<int>(ExtractJsonUint(js, "stage_index"));
    rec.offset = ExtractJsonUint(js, "offset");
    rec.aligned_bytes = ExtractJsonUint(js, "aligned_bytes");
    rec.code_bytes = ExtractJsonUint(js, "code_bytes");
    rec.scale_bytes = ExtractJsonUint(js, "scale_bytes");
    rec.crc32c = static_cast<std::uint32_t>(ExtractJsonUint(js, "crc32c"));
    rec.orig_rows = static_cast<std::uint32_t>(ExtractJsonUint(js, "orig_rows"));
    rec.orig_cols = static_cast<std::uint32_t>(ExtractJsonUint(js, "orig_cols"));
    rec.pad_rows = static_cast<std::uint32_t>(ExtractJsonUint(js, "pad_rows"));
    rec.pad_cols = static_cast<std::uint32_t>(ExtractJsonUint(js, "pad_cols"));
    out.push_back(std::move(rec));
  }
  return out;
}

std::set<std::string> ParseQ6kTierMatrices(const std::string& manifest_path) {
  std::ifstream f(manifest_path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  std::set<std::string> out;
  auto pos = s.find("\"q6k_tier_matrices\"");
  if (pos == std::string::npos) return out;
  auto lb = s.find('[', pos);
  auto rb = s.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return out;
  std::size_t cur = lb + 1;
  while (cur < rb) {
    auto q1 = s.find('"', cur);
    if (q1 == std::string::npos || q1 >= rb) break;
    auto q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos || q2 >= rb) break;
    out.insert(s.substr(q1 + 1, q2 - q1 - 1));
    cur = q2 + 1;
  }
  return out;
}

void PreadExact(harpq::platform::DirectFile fd, void* buf, std::size_t n, std::uint64_t offset) {
  harpq::platform::PreadExactOrThrow(fd, buf, n, offset);
}

// ============================================================================
// Custom Fused sm_89 CUDA Kernels (Zero PyTorch, Zero cuBLAS!)
// ============================================================================

__global__ void EmbedLookupF16Kernel(const __half* __restrict__ embed_table,
                                     const int* __restrict__ d_tok,
                                     __half* __restrict__ out_h,
                                     int batch_size,
                                     int hidden_size) {
  const int b = blockIdx.y;
  if (b >= batch_size) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int vec_count = hidden_size >> 3;  // uint4 = 8 halfs
  if (tid >= vec_count) return;
  const int tok_id = d_tok[b];
  const auto* src = reinterpret_cast<const uint4*>(embed_table + static_cast<std::size_t>(tok_id) * hidden_size);
  auto* dst = reinterpret_cast<uint4*>(out_h + static_cast<std::size_t>(b) * hidden_size);
  dst[tid] = __ldg(src + tid);
}

// Fused (optional Residual Add h += delta) + exact FP32 RMSNorm + RHT-128 (signs + 32x FWHT-128)!
// Block = 512 threads (16 warps). For hidden_size = 4096 (32 blocks of 128), each warp handles 2 RHT blocks.
template <bool kDoAdd, bool kDoRht>
__global__ void FusedAddRmsNormRht128F16Kernel(__half* __restrict__ h,
                                               const __half* __restrict__ delta,
                                               const __half* __restrict__ norm_w,
                                               const std::int8_t* __restrict__ signs,
                                               __half* __restrict__ out_rot,
                                               int hidden_size,
                                               float eps) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;       // 0..511
  const int warp = tid >> 5;         // 0..15
  const int lane = tid & 31;         // 0..31
  const int rht_blocks = hidden_size >> 7;  // 32 for hidden=4096

  __half* h_row = h + static_cast<std::size_t>(b) * hidden_size;
  const __half* d_row = kDoAdd ? (delta + static_cast<std::size_t>(b) * hidden_size) : nullptr;
  __half* o_row = out_rot + static_cast<std::size_t>(b) * hidden_size;

  // Pass 1: residual add + sum of squares across all hidden_size elements
  float local_sq = 0.0F;
  for (int idx = tid; idx < hidden_size; idx += 512) {
    float v = __half2float(h_row[idx]);
    if constexpr (kDoAdd) {
      v += __half2float(d_row[idx]);
      h_row[idx] = __float2half(v);
    }
    local_sq = fmaf(v, v, local_sq);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sq += __shfl_down_sync(0xFFFFFFFFU, local_sq, offset);
  }
  __shared__ float s_warp_sq[16];
  if (lane == 0) s_warp_sq[warp] = local_sq;
  __syncthreads();

  __shared__ float s_inv_rms;
  if (tid == 0) {
    float tot = 0.0F;
    for (int w = 0; w < 16; ++w) tot += s_warp_sq[w];
    s_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  if constexpr (!kDoRht) {
    for (int idx = tid; idx < hidden_size; idx += 512) {
      const float v = __half2float(h_row[idx]) * inv_rms * __half2float(__ldg(norm_w + idx));
      o_row[idx] = __float2half(v);
    }
    return;
  }

  // Pass 2: each warp performs exact 128-point FWHT in per-warp SMEM (16 warps x 128 floats = 8 KB!)
  __shared__ float s_rht[16][128];
  float* wb = s_rht[warp];

  for (int blk = warp; blk < rht_blocks; blk += 16) {
    const int base = blk << 7;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = lane + (k << 5);
      const int idx = base + c;
      const float v = __half2float(h_row[idx]) * inv_rms * __half2float(__ldg(norm_w + idx));
      wb[c] = v * static_cast<float>(__ldg(signs + idx));
    }
    __syncwarp();

    // 7-stage butterfly FWHT-128 inside 1 warp (32 lanes handle 64 pairs -> 2 pairs/lane per stage!)
#pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
      const int mask = step - 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int pair = lane + (p << 5);  // 0..63
        const int group = pair & ~mask;
        const int off = pair & mask;
        const int i0 = (group << 1) + off;
        const int i1 = i0 + step;
        const float u = wb[i0];
        const float v = wb[i1];
        wb[i0] = u + v;
        wb[i1] = u - v;
      }
      __syncwarp();
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = lane + (k << 5);
      o_row[base + c] = __float2half(wb[c] * kInvSqrt128);
    }
    __syncwarp();
  }
}

// G77: Fused Residual Add + exact FP32 RMSNorm + RHT-128 + per-128-block symmetric INT8 (Q8_128)!
template <bool kDoAdd>
__global__ void FusedAddRmsNormRht128Q8Kernel(__half* __restrict__ h,
                                              const __half* __restrict__ delta,
                                              const __half* __restrict__ norm_w,
                                              const std::int8_t* __restrict__ signs,
                                              std::int8_t* __restrict__ out_q8,
                                              float* __restrict__ out_scales,
                                              int batch_size,
                                              int hidden_size,
                                              float eps) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rht_blocks = hidden_size >> 7;

  __half* h_row = h + static_cast<std::size_t>(b) * hidden_size;
  const __half* d_row = kDoAdd ? (delta + static_cast<std::size_t>(b) * hidden_size) : nullptr;
  std::int8_t* o_row = out_q8 + static_cast<std::size_t>(b) * hidden_size;

  float local_sq = 0.0F;
  for (int idx = tid; idx < hidden_size; idx += 512) {
    float v = __half2float(h_row[idx]);
    if constexpr (kDoAdd) {
      v += __half2float(d_row[idx]);
      h_row[idx] = __float2half(v);
    }
    local_sq = fmaf(v, v, local_sq);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sq += __shfl_down_sync(0xFFFFFFFFU, local_sq, offset);
  }
  __shared__ float s_warp_sq[16];
  if (lane == 0) s_warp_sq[warp] = local_sq;
  __syncthreads();

  __shared__ float s_inv_rms;
  if (tid == 0) {
    float tot = 0.0F;
    for (int w = 0; w < 16; ++w) tot += s_warp_sq[w];
    s_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  __shared__ float s_rht[16][128];
  float* wb = s_rht[warp];

  for (int blk = warp; blk < rht_blocks; blk += 16) {
    const int base = blk << 7;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = lane + (k << 5);
      const int idx = base + c;
      const float v = __half2float(h_row[idx]) * inv_rms * __half2float(__ldg(norm_w + idx));
      wb[c] = v * static_cast<float>(__ldg(signs + idx));
    }
    __syncwarp();

#pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
      const int mask = step - 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int pair = lane + (p << 5);
        const int group = pair & ~mask;
        const int off = pair & mask;
        const int i0 = (group << 1) + off;
        const int i1 = i0 + step;
        const float u = wb[i0];
        const float v = wb[i1];
        wb[i0] = u + v;
        wb[i1] = u - v;
      }
      __syncwarp();
    }

    float amax = 0.0F;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      amax = fmaxf(amax, fabsf(wb[lane + (k << 5)]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
    }
    const float inv_s = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
    if (lane == 0) {
      out_scales[static_cast<std::size_t>(blk) * batch_size + b] = amax * (kInvSqrt128 * (1.0F / 127.0F));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = lane + (k << 5);
      int q = __float2int_rn(wb[c] * inv_s);
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      o_row[base + c] = static_cast<std::int8_t>(q);
    }
    __syncwarp();
  }
}

// Fused RoPE (rotate_half) on Q and K + Static KV-Cache Scatter for B tokens!
// Grid = (n_heads + n_kv, B), Block = 64 threads (1 thread per (i, i+64) pair of head_dim=128).
__global__ void FusedRopeKvWriteF16Kernel(__half* __restrict__ q,
                                          const __half* __restrict__ k_in,
                                          const __half* __restrict__ v_in,
                                          __half* __restrict__ k_cache,
                                          __half* __restrict__ v_cache,
                                          const float* __restrict__ cos_table,
                                          const float* __restrict__ sin_table,
                                          const int* __restrict__ d_pos,
                                          int n_heads,
                                          int n_kv,
                                          int max_seq) {
  const int h_idx = blockIdx.x;
  const int b = blockIdx.y;
  const int i = threadIdx.x;  // 0..63
  const int pos = d_pos[b];
  const float c = __ldg(cos_table + pos * 64 + i);
  const float s = __ldg(sin_table + pos * 64 + i);

  if (h_idx < n_heads) {
    __half* qh = q + (static_cast<std::size_t>(b) * n_heads + h_idx) * 128;
    const float x1 = __half2float(qh[i]);
    const float x2 = __half2float(qh[i + 64]);
    qh[i] = __float2half(x1 * c - x2 * s);
    qh[i + 64] = __float2half(x2 * c + x1 * s);
  } else {
    const int kvh = h_idx - n_heads;
    const __half* kh = k_in + (static_cast<std::size_t>(b) * n_kv + kvh) * 128;
    const __half* vh = v_in + (static_cast<std::size_t>(b) * n_kv + kvh) * 128;
    const float x1 = __half2float(kh[i]);
    const float x2 = __half2float(kh[i + 64]);
    // KV cache layout: [n_kv, max_seq, 128]
    const std::size_t kv_off = (static_cast<std::size_t>(kvh) * max_seq + pos) * 128;
    k_cache[kv_off + i] = __float2half(x1 * c - x2 * s);
    k_cache[kv_off + i + 64] = __float2half(x2 * c + x1 * s);
    v_cache[kv_off + i] = vh[i];
    v_cache[kv_off + i + 64] = vh[i + 64];
  }
}

constexpr int kAttnSplitK = 16;

// Split-K GQA-4 FlashDecoding for B=1: lights up all 128 SMs (8 KV-heads x 16 splits),
// loads K/V once with 128-bit uint4 transactions into SMEM and shares across all 4 Q-heads!
__global__ void FlashGqaSplitKDecodeF16Kernel(const __half* __restrict__ q,
                                              const __half* __restrict__ k_cache,
                                              const __half* __restrict__ v_cache,
                                              float* __restrict__ partial_m,
                                              float* __restrict__ partial_l,
                                              float* __restrict__ partial_o,
                                              const int* __restrict__ d_pos,
                                              int n_heads,
                                              int n_kv,
                                              int max_seq) {
  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;     // 0..127
  const int warp = tid >> 5;       // 0..3 (4 Q-heads per KV-head)
  const int lane = tid & 31;       // 0..31 (4 contiguous dims per lane: lane*4 + 0..3)
  const int gqa_rep = n_heads / n_kv;  // 4 for Mistral-7B
  const int qh = kvh * gqa_rep + warp;
  const int len = d_pos[0] + 1;

  const int chunk = (len + kAttnSplitK - 1) / kAttnSplitK;
  const int t_start = split * chunk;
  const int t_end = (t_start + chunk < len) ? (t_start + chunk) : len;
  const int slot = qh * kAttnSplitK + split;

  if (t_start >= t_end) {
    if (lane == 0 && warp < gqa_rep) {
      partial_m[slot] = -1.0e30F;
      partial_l[slot] = 0.0F;
    }
    return;
  }

  // Load 4 contiguous Q values [lane*4 .. lane*4+3] via single 64-bit uint2 load
  float q0 = 0.0F, q1 = 0.0F, q2 = 0.0F, q3 = 0.0F;
  if (warp < gqa_rep) {
    const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + qh * 128) + lane);
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&qu.x));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&qu.y));
    q0 = fa.x; q1 = fa.y; q2 = fb.x; q3 = fb.y;
  }

  const __half* kc = k_cache + static_cast<std::size_t>(kvh) * max_seq * 128;
  const __half* vc = v_cache + static_cast<std::size_t>(kvh) * max_seq * 128;

  __shared__ __half s_k[4][128];
  __shared__ __half s_v[4][128];

  float m_w = -1.0e30F;
  float l_w = 0.0F;
  float o0 = 0.0F, o1 = 0.0F, o2 = 0.0F, o3 = 0.0F;

  const int is_v = tid >> 6;         // 0 -> load K, 1 -> load V
  const int local = tid & 63;        // 0..63
  const int load_r = local >> 4;     // 0..3 (which of the 4 KV rows)
  const int load_c8 = local & 15;    // 0..15 (8 halfs per thread = 128 halfs/row)

  for (int tb = t_start; tb < t_end; tb += 4) {
    const int nt = (tb + 4 <= t_end) ? 4 : (t_end - tb);
    if (load_r < nt) {
      const std::size_t src_off = static_cast<std::size_t>(tb + load_r) * 128 + load_c8 * 8;
      if (is_v == 0) {
        *reinterpret_cast<uint4*>(&s_k[load_r][load_c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(kc + src_off));
      } else {
        *reinterpret_cast<uint4*>(&s_v[load_r][load_c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(vc + src_off));
      }
    }
    __syncthreads();

    if (warp < gqa_rep) {
      for (int r = 0; r < nt; ++r) {
        const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
        const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kb.x, q3 * kb.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        const float score = dot * kInvSqrt128;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0F) ? expf(m_w - m_new) : 0.0F;
        const float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
        const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        o0 = fmaf(p, va.x, o0 * alpha);
        o1 = fmaf(p, va.y, o1 * alpha);
        o2 = fmaf(p, vb.x, o2 * alpha);
        o3 = fmaf(p, vb.y, o3 * alpha);
      }
    }
    __syncthreads();
  }

  if (warp < gqa_rep) {
    if (lane == 0) {
      partial_m[slot] = m_w;
      partial_l[slot] = l_w;
    }
    float* dst = partial_o + static_cast<std::size_t>(slot) * 128 + lane * 4;
    dst[0] = o0;
    dst[1] = o1;
    dst[2] = o2;
    dst[3] = o3;
  }
}

__global__ void FlashGqaSplitKReduceF16Kernel(const float* __restrict__ partial_m,
                                              const float* __restrict__ partial_l,
                                              const float* __restrict__ partial_o,
                                              __half* __restrict__ out_ao) {
  const int qh = blockIdx.x;
  const int c = threadIdx.x;  // 0..127
  __shared__ float s_sc[kAttnSplitK];
  __shared__ float s_inv_l;

  if (c == 0) {
    float m_all = -1.0e30F;
    const int base = qh * kAttnSplitK;
    for (int s = 0; s < kAttnSplitK; ++s) {
      if (partial_l[base + s] > 0.0F) m_all = fmaxf(m_all, partial_m[base + s]);
    }
    float l_all = 0.0F;
    for (int s = 0; s < kAttnSplitK; ++s) {
      const float lv = partial_l[base + s];
      const float sc = (lv > 0.0F) ? expf(partial_m[base + s] - m_all) : 0.0F;
      s_sc[s] = sc;
      l_all += lv * sc;
    }
    s_inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
  }
  __syncthreads();

  float acc = 0.0F;
  const std::size_t base_o = static_cast<std::size_t>(qh * kAttnSplitK) * 128 + c;
#pragma unroll
  for (int s = 0; s < kAttnSplitK; ++s) {
    const float sc = s_sc[s];
    if (sc != 0.0F) {
      acc = fmaf(partial_o[base_o + static_cast<std::size_t>(s) * 128], sc, acc);
    }
  }
  out_ao[qh * 128 + c] = __float2half(acc * s_inv_l);
}

// G76: Ada sm_89 In-Register Tensor Core FlashAttention-2 Prefill Kernel (Br=64, Bc=32, D=128)!
// Uses mma.sync.aligned.m16n8k16 + ldmatrix.x4(.trans) + zero-SMEM in-register online softmax!
// Grid = (n_heads, (B + 63) / 64), Block = 128 threads (4 warps; each warp owns 16 query tokens).
__device__ __forceinline__ void FaLdMatrixX4(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
    const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0U; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void FaLdMatrixX4Trans(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
    const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0U; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void FaMmaM16N8K16F32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__global__ __launch_bounds__(128, 2) void FlashGqaPrefillAttentionMmaSm89F16Kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out_ao,
    const int* __restrict__ d_pos,
    int B,
    int n_heads,
    int n_kv,
    int max_seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kLd = 136;

  __shared__ alignas(128) __half sQ[kBr][kLd];
  __shared__ alignas(128) __half sK[kBc][kLd];
  __shared__ alignas(128) __half sV[kBc][kLd];
  __shared__ int s_qpos[kBr];
  __shared__ int s_max_qpos;

  const int qh = blockIdx.x;
  const int b_base = static_cast<int>(blockIdx.y) * kBr;
  const int kvh = qh / (n_heads / n_kv);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kBr) {
    const int b = b_base + tid;
    s_qpos[tid] = (b < B) ? d_pos[b] : -1;
  }
  __syncthreads();

  if (tid == 0) {
    int mx = -1;
    for (int i = 0; i < kBr; ++i) {
      if (s_qpos[i] > mx) mx = s_qpos[i];
    }
    s_max_qpos = mx;
  }

  for (int idx = tid; idx < kBr * 16; idx += 128) {
    const int r = idx >> 4;
    const int c8 = (idx & 15) << 3;
    const int b = b_base + r;
    if (b < B) {
      *reinterpret_cast<uint4*>(&sQ[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(q + (static_cast<std::size_t>(b) * n_heads + qh) * 128 + c8));
    } else {
      *reinterpret_cast<uint4*>(&sQ[r][c8]) = make_uint4(0U, 0U, 0U, 0U);
    }
  }
  __syncthreads();

  const int max_qpos = s_max_qpos;
  if (max_qpos < 0) return;

  const __half* kc = k_cache + static_cast<std::size_t>(kvh) * max_seq * 128;
  const __half* vc = v_cache + static_cast<std::size_t>(kvh) * max_seq * 128;

  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;
  const int q_r0_local = warp * 16 + gid;
  const int q_r1_local = q_r0_local + 8;
  const int qpos0 = s_qpos[q_r0_local];
  const int qpos1 = s_qpos[q_r1_local];

  float m0 = -1.0e30F, l0 = 0.0F;
  float m1 = -1.0e30F, l1 = 0.0F;
  float acc_o[16][4];
#pragma unroll
  for (int dj = 0; dj < 16; ++dj) {
    acc_o[dj][0] = acc_o[dj][1] = acc_o[dj][2] = acc_o[dj][3] = 0.0F;
  }

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) << 3;
  const int bk_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int bk_c_hi = ((lane >> 3) & 1) << 3;
  const int bv_row_off = (((lane >> 3) & 1) << 3) + (lane & 7);
  const int bv_c_hi = (lane >> 4) << 3;

  for (int kv0 = 0; kv0 <= max_qpos; kv0 += kBc) {
    const int kv_lim = max_qpos + 1 - kv0;
    const int n_kv_valid = (kv_lim < kBc) ? kv_lim : kBc;

    for (int idx = tid; idx < kBc * 16; idx += 128) {
      const int r = idx >> 4;
      const int c8 = (idx & 15) << 3;
      if (r < n_kv_valid) {
        const std::size_t src = static_cast<std::size_t>(kv0 + r) * 128 + c8;
        *reinterpret_cast<uint4*>(&sK[r][c8]) = __ldg(reinterpret_cast<const uint4*>(kc + src));
        *reinterpret_cast<uint4*>(&sV[r][c8]) = __ldg(reinterpret_cast<const uint4*>(vc + src));
      } else {
        *reinterpret_cast<uint4*>(&sK[r][c8]) = make_uint4(0U, 0U, 0U, 0U);
        *reinterpret_cast<uint4*>(&sV[r][c8]) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    __syncthreads();

    float s_acc[4][4];
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
      s_acc[kj][0] = s_acc[kj][1] = s_acc[kj][2] = s_acc[kj][3] = 0.0F;
    }
#pragma unroll
    for (int kd = 0; kd < 128; kd += 16) {
      std::uint32_t qa0, qa1, qa2, qa3;
      FaLdMatrixX4(qa0, qa1, qa2, qa3, &sQ[warp * 16 + a_row_off][kd + a_c_hi]);
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        std::uint32_t kb0, kb1, kb2, kb3;
        FaLdMatrixX4(kb0, kb1, kb2, kb3, &sK[kp * 16 + bk_row_off][kd + bk_c_hi]);
        FaMmaM16N8K16F32(s_acc[kp * 2][0], s_acc[kp * 2][1], s_acc[kp * 2][2], s_acc[kp * 2][3],
                         qa0, qa1, qa2, qa3, kb0, kb1);
        FaMmaM16N8K16F32(s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1], s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3],
                         qa0, qa1, qa2, qa3, kb2, kb3);
      }
    }

    float rmax0 = -1.0e30F;
    float rmax1 = -1.0e30F;
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
      const int k_c0 = kv0 + kj * 8 + tcol;
      const int k_c1 = k_c0 + 1;
      s_acc[kj][0] = (k_c0 <= qpos0) ? (s_acc[kj][0] * kInvSqrt128) : -1.0e30F;
      s_acc[kj][1] = (k_c1 <= qpos0) ? (s_acc[kj][1] * kInvSqrt128) : -1.0e30F;
      s_acc[kj][2] = (k_c0 <= qpos1) ? (s_acc[kj][2] * kInvSqrt128) : -1.0e30F;
      s_acc[kj][3] = (k_c1 <= qpos1) ? (s_acc[kj][3] * kInvSqrt128) : -1.0e30F;
      rmax0 = fmaxf(rmax0, fmaxf(s_acc[kj][0], s_acc[kj][1]));
      rmax1 = fmaxf(rmax1, fmaxf(s_acc[kj][2], s_acc[kj][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFU, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFU, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFU, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFU, rmax1, 2));

    const float m0_new = (rmax0 > -1.0e20F) ? fmaxf(m0, rmax0) : m0;
    const float m1_new = (rmax1 > -1.0e20F) ? fmaxf(m1, rmax1) : m1;
    const float alpha0 = (l0 > 0.0F && rmax0 > -1.0e20F) ? __expf(m0 - m0_new) : ((l0 > 0.0F) ? 1.0F : 0.0F);
    const float alpha1 = (l1 > 0.0F && rmax1 > -1.0e20F) ? __expf(m1 - m1_new) : ((l1 > 0.0F) ? 1.0F : 0.0F);

    float rsum0 = 0.0F;
    float rsum1 = 0.0F;
    std::uint32_t p_reg[2][4];
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int j0 = kp * 2;
      const int j1 = j0 + 1;
      const float p00 = (s_acc[j0][0] > -1.0e20F) ? __expf(s_acc[j0][0] - m0_new) : 0.0F;
      const float p01 = (s_acc[j0][1] > -1.0e20F) ? __expf(s_acc[j0][1] - m0_new) : 0.0F;
      const float p02 = (s_acc[j0][2] > -1.0e20F) ? __expf(s_acc[j0][2] - m1_new) : 0.0F;
      const float p03 = (s_acc[j0][3] > -1.0e20F) ? __expf(s_acc[j0][3] - m1_new) : 0.0F;
      const float p10 = (s_acc[j1][0] > -1.0e20F) ? __expf(s_acc[j1][0] - m0_new) : 0.0F;
      const float p11 = (s_acc[j1][1] > -1.0e20F) ? __expf(s_acc[j1][1] - m0_new) : 0.0F;
      const float p12 = (s_acc[j1][2] > -1.0e20F) ? __expf(s_acc[j1][2] - m1_new) : 0.0F;
      const float p13 = (s_acc[j1][3] > -1.0e20F) ? __expf(s_acc[j1][3] - m1_new) : 0.0F;
      rsum0 += (p00 + p01 + p10 + p11);
      rsum1 += (p02 + p03 + p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_reg[kp][0] = *reinterpret_cast<const std::uint32_t*>(&h0);
      p_reg[kp][1] = *reinterpret_cast<const std::uint32_t*>(&h1);
      p_reg[kp][2] = *reinterpret_cast<const std::uint32_t*>(&h2);
      p_reg[kp][3] = *reinterpret_cast<const std::uint32_t*>(&h3);
    }
    rsum0 += __shfl_xor_sync(0xFFFFFFFFU, rsum0, 1);
    rsum0 += __shfl_xor_sync(0xFFFFFFFFU, rsum0, 2);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFU, rsum1, 1);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFU, rsum1, 2);

    l0 = l0 * alpha0 + rsum0;
    l1 = l1 * alpha1 + rsum1;
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int dj = 0; dj < 16; ++dj) {
      acc_o[dj][0] *= alpha0;
      acc_o[dj][1] *= alpha0;
      acc_o[dj][2] *= alpha1;
      acc_o[dj][3] *= alpha1;
    }
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int kv_sub = kp * 16;
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        std::uint32_t vb0, vb1, vb2, vb3;
        FaLdMatrixX4Trans(vb0, vb1, vb2, vb3, &sV[kv_sub + bv_row_off][dp * 16 + bv_c_hi]);
        FaMmaM16N8K16F32(acc_o[dp * 2][0], acc_o[dp * 2][1], acc_o[dp * 2][2], acc_o[dp * 2][3],
                         p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3], vb0, vb1);
        FaMmaM16N8K16F32(acc_o[dp * 2 + 1][0], acc_o[dp * 2 + 1][1], acc_o[dp * 2 + 1][2], acc_o[dp * 2 + 1][3],
                         p_reg[kp][0], p_reg[kp][1], p_reg[kp][2], p_reg[kp][3], vb2, vb3);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
  const float inv_l1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;
  const int b0 = b_base + q_r0_local;
  const int b1 = b_base + q_r1_local;
  if (b0 < B) {
    __half* dst0 = out_ao + (static_cast<std::size_t>(b0) * n_heads + qh) * 128;
#pragma unroll
    for (int dj = 0; dj < 16; ++dj) {
      *reinterpret_cast<__half2*>(dst0 + dj * 8 + tcol) =
          __floats2half2_rn(acc_o[dj][0] * inv_l0, acc_o[dj][1] * inv_l0);
    }
  }
  if (b1 < B) {
    __half* dst1 = out_ao + (static_cast<std::size_t>(b1) * n_heads + qh) * 128;
#pragma unroll
    for (int dj = 0; dj < 16; ++dj) {
      *reinterpret_cast<__half2*>(dst1 + dj * 8 + tcol) =
          __floats2half2_rn(acc_o[dj][2] * inv_l1, acc_o[dj][3] * inv_l1);
    }
  }
#endif
}

// Causal Flash-GQA Attention fallback for small B (< 16) or < sm_80.
// Grid = (n_heads, B), Block = 128 threads (4 warps per (qh, b)).
__global__ void FlashGqaPrefillAttentionF16Kernel(const __half* __restrict__ q,
                                                  const __half* __restrict__ k_cache,
                                                  const __half* __restrict__ v_cache,
                                                  __half* __restrict__ out_ao,
                                                  const int* __restrict__ d_pos,
                                                  int n_heads,
                                                  int n_kv,
                                                  int max_seq) {
  const int qh = blockIdx.x;
  const int b = blockIdx.y;
  const int kvh = qh / (n_heads / n_kv);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_pos = d_pos[b];

  const __half* q_ptr = q + (static_cast<std::size_t>(b) * n_heads + qh) * 128;
  const float q0 = __half2float(__ldg(q_ptr + lane));
  const float q1 = __half2float(__ldg(q_ptr + lane + 32));
  const float q2 = __half2float(__ldg(q_ptr + lane + 64));
  const float q3 = __half2float(__ldg(q_ptr + lane + 96));

  const __half* kc = k_cache + static_cast<std::size_t>(kvh) * max_seq * 128;
  const __half* vc = v_cache + static_cast<std::size_t>(kvh) * max_seq * 128;

  float m_w = -1.0e30F;
  float l_w = 0.0F;
  float o0 = 0.0F, o1 = 0.0F, o2 = 0.0F, o3 = 0.0F;

  for (int t = warp; t <= q_pos; t += 4) {
    const __half* kt = kc + static_cast<std::size_t>(t) * 128;
    float dot = q0 * __half2float(__ldg(kt + lane)) +
                q1 * __half2float(__ldg(kt + lane + 32)) +
                q2 * __half2float(__ldg(kt + lane + 64)) +
                q3 * __half2float(__ldg(kt + lane + 96));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
    }
    const float score = dot * kInvSqrt128;
    const float m_new = fmaxf(m_w, score);
    const float alpha = (l_w > 0.0F) ? expf(m_w - m_new) : 0.0F;
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    const __half* vt = vc + static_cast<std::size_t>(t) * 128;
    o0 = fmaf(p, __half2float(__ldg(vt + lane)), o0 * alpha);
    o1 = fmaf(p, __half2float(__ldg(vt + lane + 32)), o1 * alpha);
    o2 = fmaf(p, __half2float(__ldg(vt + lane + 64)), o2 * alpha);
    o3 = fmaf(p, __half2float(__ldg(vt + lane + 96)), o3 * alpha);
  }

  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][128];

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][lane] = o0;
  s_o[warp][lane + 32] = o1;
  s_o[warp][lane + 64] = o2;
  s_o[warp][lane + 96] = o3;
  __syncthreads();

  if (warp == 0) {
    float m_all = -1.0e30F;
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0F) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0F;
    float sc[4];
    for (int w = 0; w < 4; ++w) {
      sc[w] = (s_l[w] > 0.0F) ? expf(s_m[w] - m_all) : 0.0F;
      l_all += s_l[w] * sc[w];
    }
    const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
    __half* dst = out_ao + (static_cast<std::size_t>(b) * n_heads + qh) * 128;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = lane + (k << 5);
      const float val = (s_o[0][c] * sc[0] + s_o[1][c] * sc[1] + s_o[2][c] * sc[2] + s_o[3][c] * sc[3]) * inv_l;
      dst[c] = __float2half(val);
    }
  }
}

__global__ void ArgmaxSelfStepF16Kernel(const __half* __restrict__ logits,
                                        int vocab_size,
                                        int* __restrict__ d_tok,
                                        int* __restrict__ d_pos,
                                        int* __restrict__ d_out_hist,
                                        int* __restrict__ d_step_counter,
                                        bool advance_state) {
  const int tid = threadIdx.x;  // 0..255
  float best_v = -1.0e30F;
  int best_i = 0;
  for (int i = tid; i < vocab_size; i += 256) {
    const float v = __half2float(__ldg(logits + i));
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float s_v[256];
  __shared__ int s_i[256];
  s_v[tid] = best_v;
  s_i[tid] = best_i;
  __syncthreads();

  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (s_v[tid + s] > s_v[tid] || (s_v[tid + s] == s_v[tid] && s_i[tid + s] < s_i[tid])) {
        s_v[tid] = s_v[tid + s];
        s_i[tid] = s_i[tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int win = s_i[0];
    if (d_out_hist != nullptr && d_step_counter != nullptr) {
      const int st = *d_step_counter;
      d_out_hist[st] = win;
      if (advance_state) {
        *d_step_counter = st + 1;
      }
    }
    if (advance_state) {
      *d_tok = win;
      *d_pos = (*d_pos) + 1;
    }
  }
}

// ============================================================================
// Native Mistral-7B Engine
// ============================================================================
struct LayerViews {
  SymmetricGemvDeviceView q, k, v, o, gate, up, down;
  bool q_is_q6 = false, k_is_q6 = false, v_is_q6 = false, o_is_q6 = false;
  bool gate_is_q6 = false, up_is_q6 = false, down_is_q6 = false;
};

struct BootStats {
  double shared_odirect_ms = 0.0;
  double pack_odirect_ms = 0.0;
  double total_boot_ms = 0.0;
  std::uint64_t total_odirect_bytes = 0;
  std::uint64_t crc_verified_packets = 0;
  double peak_rss_gb = 0.0;
  double vram_used_gb = 0.0;
};

enum class OperatingMode { kP1, kP2, kQ4Tier, kQ4EqualAttn, kP3 };

const char* ModeName(OperatingMode m) {
  switch (m) {
    case OperatingMode::kP1: return "p1";
    case OperatingMode::kP2: return "p2";
    case OperatingMode::kQ4Tier: return "q4tier";
    case OperatingMode::kQ4EqualAttn: return "q4_equal_attn";
    case OperatingMode::kP3: return "p3";
  }
  return "p3";
}

std::size_t PrefixFor(OperatingMode m, bool is_attn, bool is_q6) {
  switch (m) {
    case OperatingMode::kP1: return 1;
    case OperatingMode::kP2: return 2;
    case OperatingMode::kQ4Tier: return is_q6 ? 3 : 2;
    case OperatingMode::kQ4EqualAttn: return (is_attn || is_q6) ? 3 : 2;
    case OperatingMode::kP3: return 3;
  }
  return 3;
}

class NativeHarpqEngine {
 public:
  HqshHeader cfg{};
  int max_seq = 2304;
  int max_batch = 512;

  // Device allocations (single contiguous slab for shared + pack weights!)
  __half* d_embed = nullptr;
  __half* d_in_norms = nullptr;
  __half* d_post_norms = nullptr;
  __half* d_final_norm = nullptr;
  std::int8_t* d_signs_h = nullptr;
  std::int8_t* d_signs_i = nullptr;
  SymmetricGemvDeviceView lm_head_view{};
  std::vector<void*> d_owned;

  std::vector<LayerViews> layers;
  std::vector<__half*> d_k_cache;
  std::vector<__half*> d_v_cache;
  float* d_cos = nullptr;
  float* d_sin = nullptr;

  // Runtime activation scratch buffers (sized for max_batch = 512!)
  __half* d_h = nullptr;
  __half* d_rot_h = nullptr;
  std::int8_t* d_rot_h_q8 = nullptr;
  float* d_rot_h_xs = nullptr;
  __half* d_q = nullptr;
  __half* d_k = nullptr;
  __half* d_v = nullptr;
  __half* d_ao = nullptr;
  __half* d_o = nullptr;
  __half* d_mid = nullptr;
  __half* d_rot_i = nullptr;
  std::int8_t* d_rot_i_q8 = nullptr;
  float* d_rot_i_xs = nullptr;
  __half* d_down = nullptr;
  bool use_int8_prefill = true;
  __half* d_logits = nullptr;
  float* d_attn_m = nullptr;
  float* d_attn_l = nullptr;
  float* d_attn_o = nullptr;

  int* d_tok = nullptr;
  int* d_pos = nullptr;
  int* d_out_hist = nullptr;
  int* d_step_counter = nullptr;

  cudaStream_t stream = nullptr;
  std::map<OperatingMode, cudaGraphExec_t> decode_graphs;

  ~NativeHarpqEngine() {
    for (auto& kv : decode_graphs) cudaGraphExecDestroy(kv.second);
    if (stream) cudaStreamDestroy(stream);
    for (void* p : d_owned) cudaFree(p);
  }

  template <typename T>
  T* AllocDev(std::size_t count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    d_owned.push_back(ptr);
    return ptr;
  }

  BootStats BootCold(const std::string& pack_dir, const std::string& shared_path, int io_threads = 4) {
    BootStats bs{};
    const auto t_boot0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. Load HQSH0001 shared FP16 + p3 lm_head via Direct I/O + SSE4.2 CRC32C!
    {
      const auto t0 = std::chrono::steady_clock::now();
      const std::size_t file_bytes = static_cast<std::size_t>(harpq::platform::FileSizeBytes(shared_path));
      if (file_bytes < kAlignment || (file_bytes % kAlignment) != 0) {
        throw std::runtime_error("shared_f16.bin is not 4096B aligned");
      }
      harpq::platform::DirectFile fd = harpq::platform::OpenDirectReadOnly(shared_path);
      if (!harpq::platform::IsValidDirectFile(fd)) throw std::runtime_error("Direct open failed on shared_f16.bin");
      void* pinned = nullptr;
      CUDA_CHECK(cudaHostAlloc(&pinned, file_bytes, cudaHostAllocDefault));
      PreadExact(fd, pinned, file_bytes, 0);
      harpq::platform::CloseDirectFile(fd);

      const auto* base_p = static_cast<const std::uint8_t*>(pinned);
      std::memcpy(&cfg, base_p, sizeof(HqshHeader));
      std::uint32_t stored_hcrc = 0;
      std::memcpy(&stored_hcrc, base_p + 64, 4);
      if (std::memcmp(cfg.magic, "HQSH0001", 8) != 0 || cfg.version != 1) {
        throw std::runtime_error("bad HQSH0001 magic/version");
      }
      if (Crc32cHardware(base_p, 64) != stored_hcrc) {
        throw std::runtime_error("HQSH0001 header CRC32C mismatch");
      }
      const std::uint8_t* pay = base_p + kAlignment;
      if (Crc32cHardware(pay, cfg.payload_bytes) != cfg.payload_crc32c) {
        throw std::runtime_error("HQSH0001 payload CRC32C mismatch");
      }
      bs.total_odirect_bytes += file_bytes;
      bs.crc_verified_packets += 1;

      std::size_t off = 0;
      auto upload = [&](void*& dst, std::size_t nbytes) {
        CUDA_CHECK(cudaMalloc(&dst, nbytes));
        d_owned.push_back(dst);
        CUDA_CHECK(cudaMemcpyAsync(dst, pay + off, nbytes, cudaMemcpyHostToDevice, stream));
        off += nbytes;
      };
      void* ptr = nullptr;
      upload(ptr, static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size * 2); d_embed = static_cast<__half*>(ptr);
      upload(ptr, static_cast<std::size_t>(cfg.num_layers) * cfg.hidden_size * 2); d_in_norms = static_cast<__half*>(ptr);
      upload(ptr, static_cast<std::size_t>(cfg.num_layers) * cfg.hidden_size * 2); d_post_norms = static_cast<__half*>(ptr);
      upload(ptr, static_cast<std::size_t>(cfg.hidden_size) * 2); d_final_norm = static_cast<__half*>(ptr);
      upload(ptr, cfg.hidden_size); d_signs_h = static_cast<std::int8_t*>(ptr);
      upload(ptr, cfg.intermediate_size); d_signs_i = static_cast<std::int8_t*>(ptr);

      const std::size_t lm_code_b = (static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size) / 4;
      const std::size_t lm_scale_cnt = (static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size) / 128;
      lm_head_view.original_rows = cfg.vocab_size;
      lm_head_view.original_columns = cfg.hidden_size;
      lm_head_view.padded_rows = cfg.vocab_size;
      lm_head_view.padded_columns = cfg.hidden_size;
      lm_head_view.rotated = true;
      lm_head_view.rht_signs = d_signs_h;
      lm_head_view.stage_count = 3;
      for (int s = 0; s < 3; ++s) {
        upload(ptr, lm_code_b);
        lm_head_view.stages[s].packed_codes = static_cast<const std::uint8_t*>(ptr);
        lm_head_view.stages[s].packed_code_bytes = lm_code_b;
      }
      upload(ptr, lm_scale_cnt * 2);
      lm_head_view.stages[0].scale_fp16_bits = static_cast<const std::uint16_t*>(ptr);
      lm_head_view.stages[0].scale_count = lm_scale_cnt;

      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaFreeHost(pinned));
      bs.shared_odirect_ms = ElapsedMs(t0, std::chrono::steady_clock::now());
    }

    // 2. Load ALL 224 x 3 = 672 HQSP0001 packets via multi-threaded O_DIRECT + SSE4.2 CRC32C!
    {
      const auto t0 = std::chrono::steady_clock::now();
      const auto records = ParseIndexBin(pack_dir + "/index.bin");
      const auto q6_set = ParseQ6kTierMatrices(pack_dir + "/manifest.json");

      // Group records by matrix_name and pre-allocate single contiguous device slabs per stage!
      std::map<std::string, SymmetricGemvDeviceView> mat_views;
      std::uint64_t max_pkt_bytes = 0;
      std::size_t total_code_b = 0, total_scale_b = 0;
      for (const auto& r : records) {
        max_pkt_bytes = std::max(max_pkt_bytes, r.aligned_bytes);
        total_code_b += r.code_bytes;
        total_scale_b += r.scale_bytes;
      }
      auto* d_code_slab = AllocDev<std::uint8_t>(total_code_b);
      auto* d_scale_slab = AllocDev<std::uint16_t>(total_scale_b / 2);

      struct CopyPlan {
        const IndexRecord* rec;
        std::uint8_t* dst_code;
        std::uint16_t* dst_scale;
      };
      std::vector<CopyPlan> plans;
      plans.reserve(records.size());
      std::size_t code_cur = 0, scale_cur = 0;
      for (const auto& r : records) {
        auto& mv = mat_views[r.matrix_name];
        mv.original_rows = r.orig_rows;
        mv.original_columns = r.orig_cols;
        mv.padded_rows = r.pad_rows;
        mv.padded_columns = r.pad_cols;
        mv.rotated = true;
        mv.rht_signs = (r.orig_cols == cfg.hidden_size) ? d_signs_h : d_signs_i;
        mv.stage_count = std::max(mv.stage_count, static_cast<std::size_t>(r.stage_index + 1));

        std::uint8_t* dc = d_code_slab + code_cur;
        code_cur += r.code_bytes;
        mv.stages[r.stage_index].packed_codes = dc;
        mv.stages[r.stage_index].packed_code_bytes = r.code_bytes;

        std::uint16_t* ds = nullptr;
        if (r.scale_bytes > 0) {
          ds = d_scale_slab + scale_cur;
          scale_cur += r.scale_bytes / 2;
          mv.stages[r.stage_index].scale_fp16_bits = ds;
          mv.stages[r.stage_index].scale_count = r.scale_bytes / 2;
        }
        plans.push_back({&r, dc, ds});
      }

      // Open the 3 stage files once with Direct I/O
      std::map<std::string, harpq::platform::DirectFile> fds;
      for (const auto& r : records) {
        if (fds.find(r.file_name) == fds.end()) {
          const std::string p = pack_dir + "/" + r.file_name;
          harpq::platform::DirectFile fd = harpq::platform::OpenDirectReadOnly(p);
          if (!harpq::platform::IsValidDirectFile(fd)) throw std::runtime_error("Direct open failed: " + p);
          fds[r.file_name] = fd;
        }
      }

      std::atomic<std::size_t> next_idx{0};
      std::atomic<std::uint64_t> od_bytes{0};
      std::atomic<std::uint64_t> crc_ok{0};
      std::vector<std::thread> workers;
      const int n_thr = std::max(1, std::min(io_threads, 8));
      workers.reserve(n_thr);

      for (int t_id = 0; t_id < n_thr; ++t_id) {
        workers.emplace_back([&]() {
          void* buf = nullptr;
          CUDA_CHECK(cudaHostAlloc(&buf, max_pkt_bytes, cudaHostAllocDefault));
          cudaStream_t t_stream = nullptr;
          CUDA_CHECK(cudaStreamCreate(&t_stream));

          while (true) {
            const std::size_t idx = next_idx.fetch_add(1);
            if (idx >= plans.size()) break;
            const auto& pl = plans[idx];
            const auto& rec = *pl.rec;
            const harpq::platform::DirectFile fd = fds.at(rec.file_name);
            PreadExact(fd, buf, rec.aligned_bytes, rec.offset);

            const auto* raw = static_cast<const std::uint8_t*>(buf);
            HqspPacketHeader hdr{};
            std::memcpy(&hdr, raw, sizeof(HqspPacketHeader));
            if (std::memcmp(hdr.magic, "HQSP0001", 8) != 0 || hdr.version != 1) {
              throw std::runtime_error("corrupt HQSP0001 magic on " + rec.matrix_name);
            }
            if (Crc32cHardware(raw, 60) != hdr.header_crc32c) {
              throw std::runtime_error("header CRC32C mismatch on " + rec.matrix_name);
            }
            const std::uint8_t* pay = raw + 64;
            const std::uint32_t calc_crc = Crc32cHardware(pay, rec.code_bytes + rec.scale_bytes);
            if (calc_crc != hdr.payload_crc32c || calc_crc != rec.crc32c) {
              throw std::runtime_error("payload CRC32C mismatch on " + rec.matrix_name);
            }
            CUDA_CHECK(cudaMemcpyAsync(pl.dst_code, pay, rec.code_bytes, cudaMemcpyHostToDevice, t_stream));
            if (pl.dst_scale != nullptr) {
              CUDA_CHECK(cudaMemcpyAsync(pl.dst_scale, pay + rec.code_bytes, rec.scale_bytes,
                                         cudaMemcpyHostToDevice, t_stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(t_stream));
            od_bytes.fetch_add(rec.aligned_bytes);
            crc_ok.fetch_add(1);
          }

          CUDA_CHECK(cudaStreamDestroy(t_stream));
          CUDA_CHECK(cudaFreeHost(buf));
        });
      }
      for (auto& th : workers) th.join();
      for (auto& kv : fds) harpq::platform::CloseDirectFile(kv.second);

      // Wire layer views in Mistral-7B naming convention
      layers.resize(cfg.num_layers);
      for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        auto bind = [&](const std::string& suf, SymmetricGemvDeviceView& dst, bool& is_q6) {
          const std::string nm = p + suf;
          auto it = mat_views.find(nm);
          if (it == mat_views.end()) throw std::runtime_error("missing matrix in pack: " + nm);
          dst = it->second;
          is_q6 = (q6_set.count(nm) > 0);
        };
        bind(".self_attn.q_proj", layers[l].q, layers[l].q_is_q6);
        bind(".self_attn.k_proj", layers[l].k, layers[l].k_is_q6);
        bind(".self_attn.v_proj", layers[l].v, layers[l].v_is_q6);
        bind(".self_attn.o_proj", layers[l].o, layers[l].o_is_q6);
        bind(".mlp.gate_proj", layers[l].gate, layers[l].gate_is_q6);
        bind(".mlp.up_proj", layers[l].up, layers[l].up_is_q6);
        bind(".mlp.down_proj", layers[l].down, layers[l].down_is_q6);
      }

      bs.total_odirect_bytes += od_bytes.load();
      bs.crc_verified_packets += crc_ok.load();
      bs.pack_odirect_ms = ElapsedMs(t0, std::chrono::steady_clock::now());
    }

    // 3. Allocate KV caches, RoPE cos/sin table, and activation scratch!
    const std::size_t kv_per_layer = static_cast<std::size_t>(cfg.num_kv_heads) * max_seq * cfg.head_dim;
    d_k_cache.resize(cfg.num_layers);
    d_v_cache.resize(cfg.num_layers);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      d_k_cache[l] = AllocDev<__half>(kv_per_layer);
      d_v_cache[l] = AllocDev<__half>(kv_per_layer);
    }

    std::vector<float> h_cos(static_cast<std::size_t>(max_seq) * 64);
    std::vector<float> h_sin(static_cast<std::size_t>(max_seq) * 64);
    for (int pos = 0; pos < max_seq; ++pos) {
      for (int i = 0; i < 64; ++i) {
        const double inv_freq = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), (2.0 * i) / 128.0);
        const double ang = static_cast<double>(pos) * inv_freq;
        h_cos[pos * 64 + i] = static_cast<float>(std::cos(ang));
        h_sin[pos * 64 + i] = static_cast<float>(std::sin(ang));
      }
    }
    d_cos = AllocDev<float>(h_cos.size());
    d_sin = AllocDev<float>(h_sin.size());
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    d_h = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_rot_h = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_rot_h_q8 = AllocDev<std::int8_t>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_rot_h_xs = AllocDev<float>(static_cast<std::size_t>(cfg.hidden_size / 128) * max_batch);
    d_q = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.num_heads * cfg.head_dim);
    d_k = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.num_kv_heads * cfg.head_dim);
    d_v = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.num_kv_heads * cfg.head_dim);
    d_ao = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_o = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_mid = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.intermediate_size);
    d_rot_i = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.intermediate_size);
    d_rot_i_q8 = AllocDev<std::int8_t>(static_cast<std::size_t>(max_batch) * cfg.intermediate_size);
    d_rot_i_xs = AllocDev<float>(static_cast<std::size_t>(cfg.intermediate_size / 128) * max_batch);
    d_down = AllocDev<__half>(static_cast<std::size_t>(max_batch) * cfg.hidden_size);
    d_logits = AllocDev<__half>(cfg.vocab_size);
    d_attn_m = AllocDev<float>(static_cast<std::size_t>(cfg.num_heads) * kAttnSplitK);
    d_attn_l = AllocDev<float>(static_cast<std::size_t>(cfg.num_heads) * kAttnSplitK);
    d_attn_o = AllocDev<float>(static_cast<std::size_t>(cfg.num_heads) * kAttnSplitK * cfg.head_dim);
    d_tok = AllocDev<int>(max_batch);
    d_pos = AllocDev<int>(max_batch);
    d_out_hist = AllocDev<int>(512);
    d_step_counter = AllocDev<int>(1);

    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    bs.vram_used_gb = static_cast<double>(total_b - free_b) / 1e9;
    bs.peak_rss_gb = PeakRssGb();
    bs.total_boot_ms = ElapsedMs(t_boot0, std::chrono::steady_clock::now());
    return bs;
  }

  void EnqueueStep(OperatingMode mode, int B, bool run_lm_head, bool advance_state) {
    const dim3 emb_grid((cfg.hidden_size / 8 + 255) / 256, B);
    EmbedLookupF16Kernel<<<emb_grid, 256, 0, stream>>>(d_embed, d_tok, d_h, B, cfg.hidden_size);

    const bool q8_path = use_int8_prefill && (B >= 16);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& ly = layers[l];
      const __half* in_w = d_in_norms + static_cast<std::size_t>(l) * cfg.hidden_size;
      const __half* post_w = d_post_norms + static_cast<std::size_t>(l) * cfg.hidden_size;

      if (q8_path) {
        if (l == 0) {
          FusedAddRmsNormRht128Q8Kernel<false><<<B, 512, 0, stream>>>(
              d_h, nullptr, in_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
        } else {
          FusedAddRmsNormRht128Q8Kernel<true><<<B, 512, 0, stream>>>(
              d_h, d_down, in_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
        }
        CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvQ8(
            d_rot_h_q8, d_rot_h_xs,
            reinterpret_cast<std::uint16_t*>(d_q),
            reinterpret_cast<std::uint16_t*>(d_k),
            reinterpret_cast<std::uint16_t*>(d_v),
            B,
            ly.q, PrefixFor(mode, true, ly.q_is_q6),
            ly.k, PrefixFor(mode, true, ly.k_is_q6),
            ly.v, PrefixFor(mode, true, ly.v_is_q6),
            stream));
      } else {
        // Layer 0: RMSNorm + RHT-128; Layer l > 0: Fused ResidualAdd(h += down) + RMSNorm + RHT-128!
        if (l == 0) {
          FusedAddRmsNormRht128F16Kernel<false, true><<<B, 512, 0, stream>>>(
              d_h, nullptr, in_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
        } else {
          FusedAddRmsNormRht128F16Kernel<true, true><<<B, 512, 0, stream>>>(
              d_h, d_down, in_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
        }
        // Fused Q/K/V projection
        CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
            reinterpret_cast<const std::uint16_t*>(d_rot_h),
            reinterpret_cast<std::uint16_t*>(d_q),
            reinterpret_cast<std::uint16_t*>(d_k),
            reinterpret_cast<std::uint16_t*>(d_v),
            B,
            ly.q, PrefixFor(mode, true, ly.q_is_q6),
            ly.k, PrefixFor(mode, true, ly.k_is_q6),
            ly.v, PrefixFor(mode, true, ly.v_is_q6),
            stream));
      }

      // Fused RoPE + Static-KV Scatter
      const dim3 rope_grid(cfg.num_heads + cfg.num_kv_heads, B);
      FusedRopeKvWriteF16Kernel<<<rope_grid, 64, 0, stream>>>(
          d_q, d_k, d_v, d_k_cache[l], d_v_cache[l], d_cos, d_sin, d_pos,
          cfg.num_heads, cfg.num_kv_heads, max_seq);

      // Split-K GQA-4 FlashDecoding (B=1, 128 SMs) / Causal Flash-GQA Prefill (B>1)
      if (B == 1) {
        const dim3 split_grid(cfg.num_kv_heads, kAttnSplitK);
        FlashGqaSplitKDecodeF16Kernel<<<split_grid, 128, 0, stream>>>(
            d_q, d_k_cache[l], d_v_cache[l], d_attn_m, d_attn_l, d_attn_o,
            d_pos, cfg.num_heads, cfg.num_kv_heads, max_seq);
        FlashGqaSplitKReduceF16Kernel<<<cfg.num_heads, 128, 0, stream>>>(
            d_attn_m, d_attn_l, d_attn_o, d_ao);
      } else if (B >= 16) {
        const dim3 attn_grid(cfg.num_heads, (B + 63) / 64);
        FlashGqaPrefillAttentionMmaSm89F16Kernel<<<attn_grid, 128, 0, stream>>>(
            d_q, d_k_cache[l], d_v_cache[l], d_ao, d_pos, B, cfg.num_heads, cfg.num_kv_heads, max_seq);
      } else {
        const dim3 attn_grid(cfg.num_heads, B);
        FlashGqaPrefillAttentionF16Kernel<<<attn_grid, 128, 0, stream>>>(
            d_q, d_k_cache[l], d_v_cache[l], d_ao, d_pos, cfg.num_heads, cfg.num_kv_heads, max_seq);
      }

      if (q8_path) {
        CUDA_CHECK(LaunchRht128InputBatchQ8(
            reinterpret_cast<const std::uint16_t*>(d_ao), d_signs_h,
            d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.hidden_size, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
            d_rot_h_q8, d_rot_h_xs, nullptr,
            reinterpret_cast<std::uint16_t*>(d_o), B, ly.o, PrefixFor(mode, true, ly.o_is_q6), stream));

        FusedAddRmsNormRht128Q8Kernel<true><<<B, 512, 0, stream>>>(
            d_h, d_o, post_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
        CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluQ8(
            d_rot_h_q8, d_rot_h_xs,
            reinterpret_cast<std::uint16_t*>(d_mid), B,
            ly.gate, PrefixFor(mode, false, ly.gate_is_q6),
            ly.up, PrefixFor(mode, false, ly.up_is_q6),
            stream));

        CUDA_CHECK(LaunchRht128InputBatchQ8(
            reinterpret_cast<const std::uint16_t*>(d_mid), d_signs_i,
            d_rot_i_q8, d_rot_i_xs, B, cfg.intermediate_size, cfg.intermediate_size, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
            d_rot_i_q8, d_rot_i_xs, nullptr,
            reinterpret_cast<std::uint16_t*>(d_down), B, ly.down, PrefixFor(mode, false, ly.down_is_q6), stream));
      } else {
        // O projection
        CUDA_CHECK(LaunchRht128InputBatchF16(
            reinterpret_cast<const std::uint16_t*>(d_ao), d_signs_h,
            reinterpret_cast<std::uint16_t*>(d_rot_h), B, cfg.hidden_size, cfg.hidden_size, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            reinterpret_cast<const std::uint16_t*>(d_rot_h), nullptr,
            reinterpret_cast<std::uint16_t*>(d_o), B, ly.o, PrefixFor(mode, true, ly.o_is_q6), stream));

        // Fused ResidualAdd(h += o) + Post-Attn RMSNorm + RHT-128!
        FusedAddRmsNormRht128F16Kernel<true, true><<<B, 512, 0, stream>>>(
            d_h, d_o, post_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);

        // Fused Gate + Up + SiLU
        CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
            reinterpret_cast<const std::uint16_t*>(d_rot_h),
            reinterpret_cast<std::uint16_t*>(d_mid),
            B,
            ly.gate, PrefixFor(mode, false, ly.gate_is_q6),
            ly.up, PrefixFor(mode, false, ly.up_is_q6),
            stream));

        // RHT-128(14336) + Down projection
        CUDA_CHECK(LaunchRht128InputBatchF16(
            reinterpret_cast<const std::uint16_t*>(d_mid), d_signs_i,
            reinterpret_cast<std::uint16_t*>(d_rot_i), B, cfg.intermediate_size, cfg.intermediate_size, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            reinterpret_cast<const std::uint16_t*>(d_rot_i), nullptr,
            reinterpret_cast<std::uint16_t*>(d_down), B, ly.down, PrefixFor(mode, false, ly.down_is_q6), stream));
      }
    }

    if (!run_lm_head) return;

    // Final Fused ResidualAdd(h += down) + Final RMSNorm + RHT-128 on last token [B-1]!
    __half* h_last = d_h + static_cast<std::size_t>(B - 1) * cfg.hidden_size;
    const __half* down_last = d_down + static_cast<std::size_t>(B - 1) * cfg.hidden_size;
    FusedAddRmsNormRht128F16Kernel<true, true><<<1, 512, 0, stream>>>(
        h_last, down_last, d_final_norm, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
    CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
        reinterpret_cast<const std::uint16_t*>(d_rot_h), nullptr,
        reinterpret_cast<std::uint16_t*>(d_logits), 1, lm_head_view, 3, stream));
    ArgmaxSelfStepF16Kernel<<<1, 256, 0, stream>>>(
        d_logits, cfg.vocab_size, d_tok, d_pos, d_out_hist, d_step_counter, advance_state);
  }

  void CaptureDecodeGraphs() {
    int init_tok = 1, init_pos = 0, zero = 0;
    CUDA_CHECK(cudaMemcpy(d_tok, &init_tok, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &init_pos, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_step_counter, &zero, sizeof(int), cudaMemcpyHostToDevice));

    for (OperatingMode m : {OperatingMode::kP1, OperatingMode::kP2, OperatingMode::kQ4Tier,
                            OperatingMode::kQ4EqualAttn, OperatingMode::kP3}) {
      // Warmup
      EnqueueStep(m, 1, true, false);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      cudaGraph_t graph = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      EnqueueStep(m, 1, true, true);
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
      cudaGraphExec_t exec = nullptr;
      CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphDestroy(graph));
      decode_graphs[m] = exec;
    }
  }

  void ProfilePrefill512(OperatingMode mode) {
    std::vector<int> ids(512), pos(512);
    for (int i = 0; i < 512; ++i) { ids[i] = 100 + (i * 37) % 19000; pos[i] = i; }
    CUDA_CHECK(cudaMemcpy(d_tok, ids.data(), 512 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), 512 * sizeof(int), cudaMemcpyHostToDevice));
    for (int w = 0; w < 3; ++w) EnqueueStep(mode, 512, true, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev[12];
    for (int i = 0; i < 12; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
    double acc_ms[11] = {0};
    const int B = 512;
    const int reps = 5;
    for (int r = 0; r < reps; ++r) {
      const dim3 emb_grid((cfg.hidden_size / 8 + 255) / 256, B);
      CUDA_CHECK(cudaEventRecord(ev[0], stream));
      EmbedLookupF16Kernel<<<emb_grid, 256, 0, stream>>>(d_embed, d_tok, d_h, B, cfg.hidden_size);
      CUDA_CHECK(cudaEventRecord(ev[1], stream));
      CUDA_CHECK(cudaEventSynchronize(ev[1]));
      float dt = 0;
      CUDA_CHECK(cudaEventElapsedTime(&dt, ev[0], ev[1]));
      acc_ms[0] += dt;

      for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& ly = layers[l];
        const __half* in_w = d_in_norms + static_cast<std::size_t>(l) * cfg.hidden_size;
        const __half* post_w = d_post_norms + static_cast<std::size_t>(l) * cfg.hidden_size;
        CUDA_CHECK(cudaEventRecord(ev[0], stream));
        if (use_int8_prefill) {
          if (l == 0) {
            FusedAddRmsNormRht128Q8Kernel<false><<<B, 512, 0, stream>>>(
                d_h, nullptr, in_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
          } else {
            FusedAddRmsNormRht128Q8Kernel<true><<<B, 512, 0, stream>>>(
                d_h, d_down, in_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
          }
          CUDA_CHECK(cudaEventRecord(ev[1], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvQ8(
              d_rot_h_q8, d_rot_h_xs,
              reinterpret_cast<std::uint16_t*>(d_q),
              reinterpret_cast<std::uint16_t*>(d_k),
              reinterpret_cast<std::uint16_t*>(d_v),
              B, ly.q, PrefixFor(mode, true, ly.q_is_q6),
              ly.k, PrefixFor(mode, true, ly.k_is_q6),
              ly.v, PrefixFor(mode, true, ly.v_is_q6), stream));
        } else {
          if (l == 0) {
            FusedAddRmsNormRht128F16Kernel<false, true><<<B, 512, 0, stream>>>(
                d_h, nullptr, in_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
          } else {
            FusedAddRmsNormRht128F16Kernel<true, true><<<B, 512, 0, stream>>>(
                d_h, d_down, in_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
          }
          CUDA_CHECK(cudaEventRecord(ev[1], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
              reinterpret_cast<const std::uint16_t*>(d_rot_h),
              reinterpret_cast<std::uint16_t*>(d_q),
              reinterpret_cast<std::uint16_t*>(d_k),
              reinterpret_cast<std::uint16_t*>(d_v),
              B, ly.q, PrefixFor(mode, true, ly.q_is_q6),
              ly.k, PrefixFor(mode, true, ly.k_is_q6),
              ly.v, PrefixFor(mode, true, ly.v_is_q6), stream));
        }
        CUDA_CHECK(cudaEventRecord(ev[2], stream));
        const dim3 rope_grid(cfg.num_heads + cfg.num_kv_heads, B);
        FusedRopeKvWriteF16Kernel<<<rope_grid, 64, 0, stream>>>(
            d_q, d_k, d_v, d_k_cache[l], d_v_cache[l], d_cos, d_sin, d_pos,
            cfg.num_heads, cfg.num_kv_heads, max_seq);
        CUDA_CHECK(cudaEventRecord(ev[3], stream));
        const dim3 attn_grid(cfg.num_heads, (B + 63) / 64);
        FlashGqaPrefillAttentionMmaSm89F16Kernel<<<attn_grid, 128, 0, stream>>>(
            d_q, d_k_cache[l], d_v_cache[l], d_ao, d_pos, B, cfg.num_heads, cfg.num_kv_heads, max_seq);
        CUDA_CHECK(cudaEventRecord(ev[4], stream));
        if (use_int8_prefill) {
          CUDA_CHECK(LaunchRht128InputBatchQ8(
              reinterpret_cast<const std::uint16_t*>(d_ao), d_signs_h,
              d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.hidden_size, true, stream));
          CUDA_CHECK(cudaEventRecord(ev[5], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
              d_rot_h_q8, d_rot_h_xs, nullptr,
              reinterpret_cast<std::uint16_t*>(d_o), B, ly.o, PrefixFor(mode, true, ly.o_is_q6), stream));
          CUDA_CHECK(cudaEventRecord(ev[6], stream));
          FusedAddRmsNormRht128Q8Kernel<true><<<B, 512, 0, stream>>>(
              d_h, d_o, post_w, d_signs_h, d_rot_h_q8, d_rot_h_xs, B, cfg.hidden_size, cfg.rms_eps);
          CUDA_CHECK(cudaEventRecord(ev[7], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluQ8(
              d_rot_h_q8, d_rot_h_xs,
              reinterpret_cast<std::uint16_t*>(d_mid), B,
              ly.gate, PrefixFor(mode, false, ly.gate_is_q6),
              ly.up, PrefixFor(mode, false, ly.up_is_q6), stream));
          CUDA_CHECK(cudaEventRecord(ev[8], stream));
          CUDA_CHECK(LaunchRht128InputBatchQ8(
              reinterpret_cast<const std::uint16_t*>(d_mid), d_signs_i,
              d_rot_i_q8, d_rot_i_xs, B, cfg.intermediate_size, cfg.intermediate_size, true, stream));
          CUDA_CHECK(cudaEventRecord(ev[9], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(
              d_rot_i_q8, d_rot_i_xs, nullptr,
              reinterpret_cast<std::uint16_t*>(d_down), B, ly.down, PrefixFor(mode, false, ly.down_is_q6), stream));
        } else {
          CUDA_CHECK(LaunchRht128InputBatchF16(
              reinterpret_cast<const std::uint16_t*>(d_ao), d_signs_h,
              reinterpret_cast<std::uint16_t*>(d_rot_h), B, cfg.hidden_size, cfg.hidden_size, true, stream));
          CUDA_CHECK(cudaEventRecord(ev[5], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
              reinterpret_cast<const std::uint16_t*>(d_rot_h), nullptr,
              reinterpret_cast<std::uint16_t*>(d_o), B, ly.o, PrefixFor(mode, true, ly.o_is_q6), stream));
          CUDA_CHECK(cudaEventRecord(ev[6], stream));
          FusedAddRmsNormRht128F16Kernel<true, true><<<B, 512, 0, stream>>>(
              d_h, d_o, post_w, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
          CUDA_CHECK(cudaEventRecord(ev[7], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
              reinterpret_cast<const std::uint16_t*>(d_rot_h),
              reinterpret_cast<std::uint16_t*>(d_mid), B,
              ly.gate, PrefixFor(mode, false, ly.gate_is_q6),
              ly.up, PrefixFor(mode, false, ly.up_is_q6), stream));
          CUDA_CHECK(cudaEventRecord(ev[8], stream));
          CUDA_CHECK(LaunchRht128InputBatchF16(
              reinterpret_cast<const std::uint16_t*>(d_mid), d_signs_i,
              reinterpret_cast<std::uint16_t*>(d_rot_i), B, cfg.intermediate_size, cfg.intermediate_size, true, stream));
          CUDA_CHECK(cudaEventRecord(ev[9], stream));
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
              reinterpret_cast<const std::uint16_t*>(d_rot_i), nullptr,
              reinterpret_cast<std::uint16_t*>(d_down), B, ly.down, PrefixFor(mode, false, ly.down_is_q6), stream));
        }
        CUDA_CHECK(cudaEventRecord(ev[10], stream));
        CUDA_CHECK(cudaEventSynchronize(ev[10]));
        for (int k = 0; k < 10; ++k) {
          CUDA_CHECK(cudaEventElapsedTime(&dt, ev[k], ev[k + 1]));
          acc_ms[k + 1] += dt;
        }
      }
    }
    const char* names[11] = {
        "embed", "in_norm_rht", "qkv_gemm", "rope_kv", "flash_attn",
        "rht_o", "o_gemm", "post_norm_rht", "gate_up_silu", "rht_down", "down_gemm"};
    double tot = 0.0;
    for (int k = 0; k < 11; ++k) { acc_ms[k] /= reps; tot += acc_ms[k]; }
    std::printf("\n=== PROFILE pp=512 [%s] (sum=%.2f ms -> %.1f tok/s) ===\n",
                ModeName(mode), tot, 512000.0 / tot);
    const double qkv_tf = (2.0 * 6144.0 * 4096.0 * 512.0 * 32.0) / (acc_ms[2] * 1e9);
    const double o_tf = (2.0 * 4096.0 * 4096.0 * 512.0 * 32.0) / (acc_ms[6] * 1e9);
    const double gu_tf = (2.0 * 28672.0 * 4096.0 * 512.0 * 32.0) / (acc_ms[8] * 1e9);
    const double dn_tf = (2.0 * 4096.0 * 14336.0 * 512.0 * 32.0) / (acc_ms[10] * 1e9);
    for (int k = 0; k < 11; ++k) {
      std::printf("  %-14s: %6.2f ms (%5.1f%%)", names[k], acc_ms[k], 100.0 * acc_ms[k] / tot);
      if (k == 2) std::printf("  [%.1f TFLOP/s]", qkv_tf);
      if (k == 6) std::printf("  [%.1f TFLOP/s]", o_tf);
      if (k == 8) std::printf("  [%.1f TFLOP/s]", gu_tf);
      if (k == 10) std::printf("  [%.1f TFLOP/s]", dn_tf);
      std::printf("\n");
    }
    std::fflush(stdout);
    for (int i = 0; i < 12; ++i) CUDA_CHECK(cudaEventDestroy(ev[i]));
  }

  double BenchPrefill512(OperatingMode mode, std::vector<double>& samples_ts) {
    std::vector<int> ids(512), pos(512);
    for (int i = 0; i < 512; ++i) { ids[i] = 100 + (i * 37) % 19000; pos[i] = i; }
    CUDA_CHECK(cudaMemcpy(d_tok, ids.data(), 512 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), 512 * sizeof(int), cudaMemcpyHostToDevice));
    for (int w = 0; w < 3; ++w) EnqueueStep(mode, 512, true, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    samples_ts.clear();
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int r = 0; r < 10; ++r) {
      CUDA_CHECK(cudaEventRecord(e0, stream));
      EnqueueStep(mode, 512, true, false);
      CUDA_CHECK(cudaEventRecord(e1, stream));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.0F;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      samples_ts.push_back(512000.0 / static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return Median(samples_ts);
  }

  // Prefill arbitrary prompt tokens (in chunks up to 512) then run N_gen self-stepping CUDA Graph replays!
  std::pair<std::vector<int>, double> GenerateGraph(const std::vector<int>& prompt_ids,
                                                    int gen_len,
                                                    OperatingMode mode,
                                                    OperatingMode switch_mode = OperatingMode::kP3,
                                                    int switch_at = -1) {
    const int n_p = static_cast<int>(prompt_ids.size());
    int zero = 0;
    CUDA_CHECK(cudaMemcpy(d_step_counter, &zero, sizeof(int), cudaMemcpyHostToDevice));

    // Prefill prompt in chunks of <= 512!
    for (int start = 0; start < n_p; start += 512) {
      const int B = std::min(512, n_p - start);
      std::vector<int> pos_v(B);
      for (int i = 0; i < B; ++i) pos_v[i] = start + i;
      CUDA_CHECK(cudaMemcpy(d_tok, prompt_ids.data() + start, B * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_pos, pos_v.data(), B * sizeof(int), cudaMemcpyHostToDevice));
      const bool is_last = (start + B == n_p);
      EnqueueStep(mode, B, is_last, false);
    }
    // Set d_tok = first generated token (stored at d_out_hist[0]), d_pos = n_p, d_step_counter = 1
    int first_tok = 0;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&first_tok, d_out_hist, sizeof(int), cudaMemcpyDeviceToHost));
    int cur_pos = n_p;
    int one = 1;
    CUDA_CHECK(cudaMemcpy(d_tok, &first_tok, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_step_counter, &one, sizeof(int), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int step = 0; step < gen_len - 1; ++step) {
      const OperatingMode cur_m = (switch_at >= 0 && step >= switch_at) ? switch_mode : mode;
      CUDA_CHECK(cudaGraphLaunch(decode_graphs.at(cur_m), stream));
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));

    std::vector<int> out_toks(gen_len);
    CUDA_CHECK(cudaMemcpy(out_toks.data(), d_out_hist, gen_len * sizeof(int), cudaMemcpyDeviceToHost));
    return {out_toks, static_cast<double>(ms)};
  }

  std::pair<double, double> EvalPplBin(const std::string& bin_path, OperatingMode mode) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open PPL bin: " + bin_path);
    int n_docs = 0, seq_len = 0;
    ifs.read(reinterpret_cast<char*>(&n_docs), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&seq_len), sizeof(int));
    if (n_docs <= 0 || seq_len < 2 || seq_len > max_batch) {
      throw std::runtime_error("Invalid PPL bin geometry");
    }
    std::vector<int> all_ids(static_cast<std::size_t>(n_docs) * seq_len);
    ifs.read(reinterpret_cast<char*>(all_ids.data()),
             static_cast<std::streamsize>(all_ids.size() * sizeof(int)));
    const int n_t = seq_len - 1;
    __half* d_all_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_all_logits, static_cast<std::size_t>(n_t) * cfg.vocab_size * sizeof(__half)));
    std::vector<__half> h_logits(static_cast<std::size_t>(n_t) * cfg.vocab_size);
    std::vector<int> pos_v(seq_len);
    for (int i = 0; i < seq_len; ++i) pos_v[i] = i;
    CUDA_CHECK(cudaMemcpy(d_pos, pos_v.data(), seq_len * sizeof(int), cudaMemcpyHostToDevice));

    double total_nll = 0.0;
    std::size_t total_toks = 0;
    for (int d = 0; d < n_docs; ++d) {
      const int* doc = all_ids.data() + static_cast<std::size_t>(d) * seq_len;
      CUDA_CHECK(cudaMemcpy(d_tok, doc, seq_len * sizeof(int), cudaMemcpyHostToDevice));
      EnqueueStep(mode, seq_len, false, false);
      FusedAddRmsNormRht128F16Kernel<true, true><<<n_t, 512, 0, stream>>>(
          d_h, d_down, d_final_norm, d_signs_h, d_rot_h, cfg.hidden_size, cfg.rms_eps);
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          reinterpret_cast<const std::uint16_t*>(d_rot_h), nullptr,
          reinterpret_cast<std::uint16_t*>(d_all_logits), n_t, lm_head_view, 3, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(h_logits.data(), d_all_logits,
                            h_logits.size() * sizeof(__half), cudaMemcpyDeviceToHost));
      for (int t = 0; t < n_t; ++t) {
        const __half* row = h_logits.data() + static_cast<std::size_t>(t) * cfg.vocab_size;
        double m = -1e30;
        for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
          const double lv = static_cast<double>(__half2float(row[v]));
          if (lv > m) m = lv;
        }
        double sum_exp = 0.0;
        for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
          sum_exp += std::exp(static_cast<double>(__half2float(row[v])) - m);
        }
        const int tgt = doc[t + 1];
        const double l_tgt = static_cast<double>(__half2float(row[tgt]));
        total_nll += (m + std::log(sum_exp) - l_tgt);
        ++total_toks;
      }
    }
    CUDA_CHECK(cudaFree(d_all_logits));
    const double mean_nll = total_nll / static_cast<double>(total_toks);
    return {mean_nll, std::exp(mean_nll)};
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  std::string shared_path;
  std::string out_json;
  std::string eval_ppl_bin;
  int io_threads = 4;
  bool profile_pp512 = false;
  bool pp512_only = false;
  bool fp16_prefill = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (arg == "--shared" && i + 1 < argc) shared_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
    else if (arg == "--eval-ppl" && i + 1 < argc) eval_ppl_bin = argv[++i];
    else if (arg == "--io-threads" && i + 1 < argc) io_threads = std::atoi(argv[++i]);
    else if (arg == "--profile-pp512") profile_pp512 = true;
    else if (arg == "--pp512-only") pp512_only = true;
    else if (arg == "--fp16-prefill") fp16_prefill = true;
  }
  if (pack_dir.empty() || shared_path.empty() || out_json.empty()) {
    std::fprintf(stderr, "Usage: harpq_run --pack-dir DIR --shared FILE --out JSON [--io-threads 4]\n");
    return 2;
  }

  // Self-test hardware SSE4.2 Castagnoli CRC32C vector ("123456789" -> 0xe3069283)
  if (Crc32cHardware("123456789", 9) != 0xE3069283U) {
    std::fprintf(stderr, "SSE4.2 CRC32C self-test FAILED!\n");
    return 1;
  }

  NativeHarpqEngine eng;
  eng.use_int8_prefill = !fp16_prefill;
  const BootStats bs = eng.BootCold(pack_dir, shared_path, io_threads);
  eng.CaptureDecodeGraphs();
  const double post_capture_rss_gb = PeakRssGb();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const double post_capture_vram_gb = static_cast<double>(total_b - free_b) / 1e9;

  std::printf(
      "=== HARP-Q PURE C++17/CUDA STANDALONE RUNTIME (harpq_run) ===\n"
      "Cold O_DIRECT Boot: %.1f ms (shared=%.1f ms, pack_672=%.1f ms, %.2f GB @ %.2f GB/s, %llu CRC32C packets)\n"
      "Host Peak RSS (VmHWM): %.3f GB | GPU VRAM: %.3f GB\n",
      bs.total_boot_ms, bs.shared_odirect_ms, bs.pack_odirect_ms,
      static_cast<double>(bs.total_odirect_bytes) / 1e9,
      (static_cast<double>(bs.total_odirect_bytes) / 1e9) / (bs.total_boot_ms / 1000.0),
      static_cast<unsigned long long>(bs.crc_verified_packets),
      post_capture_rss_gb, post_capture_vram_gb);
  std::fflush(stdout);

  if (profile_pp512) {
    eng.ProfilePrefill512(OperatingMode::kP1);
    eng.ProfilePrefill512(OperatingMode::kP2);
    eng.ProfilePrefill512(OperatingMode::kQ4Tier);
    eng.ProfilePrefill512(OperatingMode::kP3);
    return 0;
  }

  if (!eval_ppl_bin.empty()) {
    std::printf("=== PPL EVAL [%s] (%s) ===\n",
                eng.use_int8_prefill ? "G77 INT8 Q8_128" : "G76 FP16", eval_ppl_bin.c_str());
    for (OperatingMode m : {OperatingMode::kP2, OperatingMode::kQ4Tier,
                            OperatingMode::kQ4EqualAttn, OperatingMode::kP3}) {
      auto [nll, ppl] = eng.EvalPplBin(eval_ppl_bin, m);
      std::printf("  %-14s: mean_nll = %.6f | PPL = %.4f\n", ModeName(m), nll, ppl);
      std::fflush(stdout);
    }
    return 0;
  }

  // 1. Native C++ Tensor Core WMMA pp=512 prefill across all 5 progressive operating points
  std::map<std::string, std::pair<double, std::vector<double>>> pp512_res;
  for (OperatingMode m : {OperatingMode::kP1, OperatingMode::kP2, OperatingMode::kQ4Tier,
                          OperatingMode::kQ4EqualAttn, OperatingMode::kP3}) {
    std::vector<double> smp;
    const double med = eng.BenchPrefill512(m, smp);
    pp512_res[ModeName(m)] = {med, smp};
    std::printf("  [harpq_run pp=512] %-14s: median=%8.1f tok/s (%5.2f ms)\n",
                ModeName(m), med, 512000.0 / med);
    std::fflush(stdout);
  }

  // 2. Exclusive-GPU Context-Depth Scaling (d = 16, 256, 512, 1024, 2048; tg = 64 & 128)
  // Plus exact greedy token verification on Mistral prompt ("In computer architecture, ...")!
  const std::vector<int> base_prompt = {1, 560, 6267, 10687, 28725, 5584, 24041, 349, 2598, 272, 6258, 4399, 2948, 2889, 354, 4170};
  std::map<std::string, std::vector<int>> parity_tokens;
  for (OperatingMode m : {OperatingMode::kP2, OperatingMode::kQ4Tier, OperatingMode::kP3}) {
    auto [toks, _ms] = eng.GenerateGraph(base_prompt, 32, m);
    parity_tokens[ModeName(m)] = toks;
  }

  struct DepthRec {
    int depth;
    int gen_len;
    std::string mode;
    double median_ts;
    double avg_ts;
    double ms_per_tok;
    std::vector<double> samples_ts;
  };
  std::vector<DepthRec> decode_recs;

  if (!pp512_only) {
  for (int depth : {16, 256, 512, 1024, 2048}) {
    std::vector<int> pids(depth);
    for (int i = 0; i < depth; ++i) pids[i] = base_prompt[i % base_prompt.size()];
    const int gen_len = (depth == 16) ? 128 : 64;
    for (OperatingMode m : {OperatingMode::kP1, OperatingMode::kP2, OperatingMode::kQ4Tier,
                            OperatingMode::kQ4EqualAttn, OperatingMode::kP3}) {
      // Warmup
      for (int w = 0; w < 2; ++w) eng.GenerateGraph(pids, gen_len, m);
      std::vector<double> smp;
      for (int r = 0; r < 7; ++r) {
        auto [_toks, ms] = eng.GenerateGraph(pids, gen_len, m);
        smp.push_back(static_cast<double>(gen_len - 1) * 1000.0 / ms);
      }
      const double med = Median(smp);
      decode_recs.push_back({depth, gen_len, ModeName(m), med, Mean(smp), 1000.0 / med, smp});
      std::printf("  [harpq_run d=%4d tg=%3d] %-14s: median=%6.2f tok/s (%5.3f ms/tok)\n",
                  depth, gen_len, ModeName(m), med, 1000.0 / med);
      std::fflush(stdout);
    }
    // Dynamic mid-generation p2 -> p3 switch at d=16!
    if (depth == 16) {
      for (int w = 0; w < 2; ++w) eng.GenerateGraph(pids, gen_len, OperatingMode::kP2, OperatingMode::kP3, 64);
      std::vector<double> smp;
      for (int r = 0; r < 7; ++r) {
        auto [_toks, ms] = eng.GenerateGraph(pids, gen_len, OperatingMode::kP2, OperatingMode::kP3, 64);
        smp.push_back(static_cast<double>(gen_len - 1) * 1000.0 / ms);
      }
      const double med = Median(smp);
      decode_recs.push_back({depth, gen_len, "dynamic_p2_to_p3", med, Mean(smp), 1000.0 / med, smp});
      std::printf("  [harpq_run d=%4d tg=%3d] %-14s: median=%6.2f tok/s (%5.3f ms/tok)\n",
                  depth, gen_len, "dynamic_p2_to_p3", med, 1000.0 / med);
      std::fflush(stdout);
    }
  }
  }  // !pp512_only

  // Write clean JSON receipt
  std::ofstream jf(out_json);
  jf << std::fixed << std::setprecision(3);
  jf << "{\n";
  jf << "  \"runtime\": \"harpq_run_pure_cpp17_cuda_zero_python\",\n";
  jf << "  \"cold_boot\": {\n";
  jf << "    \"shared_odirect_ms\": " << bs.shared_odirect_ms << ",\n";
  jf << "    \"pack_odirect_ms\": " << bs.pack_odirect_ms << ",\n";
  jf << "    \"total_boot_ms\": " << bs.total_boot_ms << ",\n";
  jf << "    \"total_odirect_bytes\": " << bs.total_odirect_bytes << ",\n";
  jf << "    \"odirect_gb_s\": " << ((static_cast<double>(bs.total_odirect_bytes) / 1e9) / (bs.total_boot_ms / 1000.0)) << ",\n";
  jf << "    \"crc32c_verified_packets\": " << bs.crc_verified_packets << ",\n";
  jf << "    \"peak_rss_gb\": " << post_capture_rss_gb << ",\n";
  jf << "    \"vram_used_gb\": " << post_capture_vram_gb << "\n";
  jf << "  },\n";

  jf << "  \"pp512\": {\n";
  std::size_t idx = 0;
  for (const auto& [nm, pr] : pp512_res) {
    jf << "    \"" << nm << "\": {\"median_ts\": " << pr.first
       << ", \"ms_per_512\": " << (512000.0 / pr.first) << "}";
    if (++idx < pp512_res.size()) jf << ",";
    jf << "\n";
  }
  jf << "  },\n";

  jf << "  \"parity_tokens_d16\": {\n";
  idx = 0;
  for (const auto& [nm, tks] : parity_tokens) {
    jf << "    \"" << nm << "\": [";
    for (std::size_t j = 0; j < tks.size(); ++j) {
      jf << tks[j] << (j + 1 < tks.size() ? "," : "");
    }
    jf << "]" << (++idx < parity_tokens.size() ? "," : "") << "\n";
  }
  jf << "  },\n";

  jf << "  \"decode_scaling\": [\n";
  for (std::size_t i = 0; i < decode_recs.size(); ++i) {
    const auto& r = decode_recs[i];
    jf << "    {\"depth\": " << r.depth << ", \"gen_len\": " << r.gen_len
       << ", \"mode\": \"" << r.mode << "\", \"median_ts\": " << r.median_ts
       << ", \"avg_ts\": " << r.avg_ts << ", \"ms_per_tok\": " << r.ms_per_tok << "}";
    jf << (i + 1 < decode_recs.size() ? ",\n" : "\n");
  }
  jf << "  ]\n";
  jf << "}\n";
  jf.close();
  std::printf("Wrote G67 receipt to %s\n", out_json.c_str());
  return 0;
}
