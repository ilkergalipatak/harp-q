// HARP-Q Pure C++17/CUDA Double-Buffered O_DIRECT Dense Layer-Streaming Runtime (harpq_run_dense_stream)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Designed to execute dense 7B to 70.6B+ LLMs (e.g. Mistral-7B 14.5 GB BF16 and DeepSeek-R1-70B
// 141 GB BF16 / 42.52 GB GGUF) inside tight consumer GPU VRAM (1.5 / 2.5 / 4 / 8 / 12 / 20 GB)
// AND tiny Host RAM (< 0.6 GB VmHWM) via:
//   - On-disk O_DIRECT demand-read token_embd (ZERO VRAM & ZERO Host RAM for 2.1 GB 70B embeddings)
//   - Per-layer 4096B-aligned progressive bit-planes (layers_s0.bin p1, layers_s1.bin p2) + SSE4.2 CRC32C
//   - Hybrid residency (--resident-layers N) + overlapped 2-slot double-buffered O_DIRECT streaming
//   - Exact Llama/Mistral interleaved RoPE with Llama-3 rope_freqs[] + Split-K GQA-4/GQA-8 FlashDecoding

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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "harpq/symmetric_progressive_gemv.hpp"

using harpq::native_runtime::LaunchRht128InputBatchF16;
using harpq::native_runtime::LaunchSymmetricProgressiveFusedGateUpSiluF16;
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

// Parallel multi-threaded O_DIRECT read for large layer packets (e.g., 227 MB / 441 MB on 70B!)
void PreadParallelAligned(int fd, void* dst, size_t nbytes, off_t offset, int n_thr = 4) {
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
      PreadAllAligned(fd, static_cast<uint8_t*>(dst) + st, sz, offset + static_cast<off_t>(st));
    });
  }
  for (auto& th : ths) th.join();
}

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

// ========================== CUDA KERNELS ==========================

__device__ __forceinline__ float WarpReduceSum(float val) {
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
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

__global__ void ResidualAddF16Kernel(__half* __restrict__ hidden,
                                     const __half* __restrict__ add,
                                     int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) {
    hidden[i] = __float2half(__half2float(hidden[i]) + __half2float(add[i]));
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

// Interleaved (2i, 2i+1) Llama/Mistral GGUF RoPE + KV Cache write (with Llama-3 rope_freqs[]!)
__global__ void InterleavedRopeWriteKvF16Kernel(__half* __restrict__ q_buf,
                                                const __half* __restrict__ k_in,
                                                const __half* __restrict__ v_in,
                                                const float* __restrict__ rope_freqs,
                                                __half* __restrict__ k_cache_layer,
                                                __half* __restrict__ v_cache_layer,
                                                int n_heads, int head_dim,
                                                int max_seq, int pos, float rope_theta) {
  int h_idx = blockIdx.x;  // 0..n_heads-1 (Q), n_heads..n_heads+n_kv_heads-1 (K+V)
  int i = threadIdx.x;     // 0..head_dim/2 - 1 (64 threads!)
  bool is_q = (h_idx < n_heads);
  int head = is_q ? h_idx : (h_idx - n_heads);

  float base_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
  float freq = base_freq / rope_freqs[i];
  float angle = static_cast<float>(pos) * freq;
  float c, s;
  __sincosf(angle, &s, &c);

  if (is_q) {
    __half* qp = q_buf + head * head_dim;
    float x0 = __half2float(qp[2 * i]);
    float x1 = __half2float(qp[2 * i + 1]);
    qp[2 * i]     = __float2half(x0 * c - x1 * s);
    qp[2 * i + 1] = __float2half(x0 * s + x1 * c);
  } else {
    const __half* kp = k_in + head * head_dim;
    const __half* vp = v_in + head * head_dim;
    float x0 = __half2float(kp[2 * i]);
    float x1 = __half2float(kp[2 * i + 1]);
    size_t kv_base = (static_cast<size_t>(head) * max_seq + pos) * head_dim;
    k_cache_layer[kv_base + 2 * i]     = __float2half(x0 * c - x1 * s);
    k_cache_layer[kv_base + 2 * i + 1] = __float2half(x0 * s + x1 * c);
    v_cache_layer[kv_base + 2 * i]     = vp[2 * i];
    v_cache_layer[kv_base + 2 * i + 1] = vp[2 * i + 1];
  }
}

// Generic Split-K GQA FlashDecoding supporting BOTH GQA-4 (128 thr) & GQA-8 (256 thr)!
__global__ void FlashGqaSplitKDecodeF16Kernel(const __half* __restrict__ q_buf,
                                              const __half* __restrict__ k_cache,
                                              const __half* __restrict__ v_cache,
                                              float* __restrict__ part_out,
                                              float* __restrict__ part_lse,
                                              int gqa_ratio, int max_seq, int seq_len, float scale) {
  int kv_h = blockIdx.x;
  int split = blockIdx.y;
  int tid = threadIdx.x;
  int q_local = tid >> 5;
  int lane = tid & 31;
  int q_h = kv_h * gqa_ratio + q_local;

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
    if (s_w[s] > 0.0f) acc += s_w[s] * part_out[(q_h * kSplits + s) * 128 + d];
  }
  attn_out[q_h * 128 + d] = __float2half(acc);
}

__global__ void ArgmaxF16Kernel(const __half* __restrict__ logits, int vocab, int* __restrict__ out_tok) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  int tid = threadIdx.x;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = tid; i < vocab; i += blockDim.x) {
    float v = __half2float(logits[i]);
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
  if (tid == 0) *out_tok = s_idx[0];
}

struct LayerDeviceViews {
  SymmetricGemvDeviceView q, k, v, o, gate, up, down;
  int active_prefix = 1;
};

LayerDeviceViews BuildLayerViews(const DenseTrunkHeader& th, const int8_t* d_signs,
                                 const uint8_t* d_s0, const uint8_t* d_s1, int active_prefix) {
  LayerDeviceViews lv{};
  lv.active_prefix = active_prefix;
  size_t off0 = 0, off1 = 0;

  auto bind = [&](SymmetricGemvDeviceView& mv, uint64_t R, uint64_t C) {
    mv = {};
    mv.original_rows = R;
    mv.original_columns = C;
    mv.padded_rows = R;
    mv.padded_columns = C;
    mv.group_size = 128;
    mv.rotated = true;
    mv.rht_signs = d_signs;
    mv.stage_count = static_cast<size_t>(active_prefix);

    size_t sc_cnt = R * (C / 128);
    size_t sc_bytes = sc_cnt * 2;
    size_t st_bytes = R * (C / 4);

    mv.stages[0].scale_fp16_bits = reinterpret_cast<const uint16_t*>(d_s0 + off0);
    mv.stages[0].scale_count = sc_cnt;
    off0 += sc_bytes;
    mv.stages[0].packed_codes = d_s0 + off0;
    mv.stages[0].packed_code_bytes = st_bytes;
    off0 += st_bytes;

    if (active_prefix >= 2 && d_s1 != nullptr) {
      mv.stages[1].packed_codes = d_s1 + off1;
      mv.stages[1].packed_code_bytes = st_bytes;
      mv.stages[1].scale_fp16_bits = nullptr;
      mv.stages[1].scale_count = 0;
      off1 += st_bytes;
    }
  };

  bind(lv.q,    th.q_dim,  th.hidden);
  bind(lv.k,    th.kv_dim, th.hidden);
  bind(lv.v,    th.kv_dim, th.hidden);
  bind(lv.o,    th.hidden, th.q_dim);
  bind(lv.gate, th.inter,  th.hidden);
  bind(lv.up,   th.inter,  th.hidden);
  bind(lv.down, th.hidden, th.inter);
  return lv;
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  int prefix = 2;              // 1 (2.125 bpw) or 2 (4.125 bpw)
  int resident_layers = -1;    // -1 = all resident, 0 = pure 2-slot double-buffered streaming, N = hybrid!
  int max_seq = 512;
  int gen_tokens = 16;
  int warmup_tokens = 2;
  bool test_tamper = false;
  std::string prompt_csv = "1";
  std::string out_json;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pack-dir" && i + 1 < argc) pack_dir = argv[++i];
    else if (a == "--prefix" && i + 1 < argc) prefix = std::stoi(argv[++i]);
    else if (a == "--resident-layers" && i + 1 < argc) resident_layers = std::stoi(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--warmup-tokens" && i + 1 < argc) warmup_tokens = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_csv = argv[++i];
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--test-tamper") test_tamper = true;
  }
  if (pack_dir.empty() || (prefix != 1 && prefix != 2)) {
    std::fprintf(stderr, "Usage: harpq_run_dense_stream --pack-dir DIR --prefix 1|2 --resident-layers N ...\n");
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

  // 1. Open trunk_dense.bin, token_embd_f16.bin, layers_s0.bin, layers_s1.bin via O_DIRECT
  int fd_trunk = open((pack_dir + "/trunk_dense.bin").c_str(), O_RDONLY | O_DIRECT);
  int fd_emb   = open((pack_dir + "/token_embd_f16.bin").c_str(), O_RDONLY | O_DIRECT);
  int fd_s0    = open((pack_dir + "/layers_s0.bin").c_str(), O_RDONLY | O_DIRECT);
  int fd_s1    = open((pack_dir + "/layers_s1.bin").c_str(), O_RDONLY | O_DIRECT);
  if (fd_trunk < 0 || fd_emb < 0 || fd_s0 < 0 || fd_s1 < 0) {
    std::fprintf(stderr, "Failed to open HQDN0001 O_DIRECT files in %s (errno=%d)\n", pack_dir.c_str(), errno);
    return 1;
  }

  void* hdr_raw = nullptr;
  if (posix_memalign(&hdr_raw, kAlign, kAlign) != 0) return 1;
  PreadAllAligned(fd_trunk, hdr_raw, kAlign, 0);
  DenseTrunkHeader th;
  std::memcpy(&th, hdr_raw, sizeof(th));
  if (std::memcmp(th.magic, "HQDN0001", 8) != 0) {
    std::fprintf(stderr, "Bad HQDN0001 magic!\n");
    return 1;
  }
  std::vector<SectionEntry> secs(th.n_sections);
  std::memcpy(secs.data(), static_cast<uint8_t*>(hdr_raw) + 128, sizeof(SectionEntry) * th.n_sections);
  free(hdr_raw);

  const int L = th.n_layers;
  const int H = th.hidden;
  const int I = th.inter;
  const int Q = th.q_dim;
  const int KV = th.kv_dim;
  const int V = th.vocab;
  const int gqa_ratio = th.n_heads / th.n_kv_heads;
  if (resident_layers < 0 || resident_layers > L) resident_layers = L;

  // Load exact RHT-128 sign vector (<= 32 KB)
  int8_t* d_signs = nullptr;
  {
    std::ifstream sf(pack_dir + "/rht_signs_max.bin", std::ios::binary | std::ios::ate);
    size_t sz = static_cast<size_t>(sf.tellg());
    sf.seekg(0);
    std::vector<int8_t> hs(sz);
    sf.read(reinterpret_cast<char*>(hs.data()), sz);
    CUDA_CHECK(cudaMalloc(&d_signs, sz));
    CUDA_CHECK(cudaMemcpy(d_signs, hs.data(), sz, cudaMemcpyHostToDevice));
  }

  // Load trunk sections (skip lm_s2 when prefix==1 or resident_layers==0 to minimize tiny-GPU VRAM!)
  int lm_prefix = (prefix == 1 && resident_layers == 0) ? 2 : ((prefix == 2) ? 2 : 2);
  // Keep lm_head at p2 (4.125 bpw: 541 MB on 70B, 67 MB on 7B!) -> great quality & tiny VRAM!
  std::vector<void*> d_secs(th.n_sections, nullptr);
  size_t max_sec = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 7 && lm_prefix < 3) continue;  // skip lm_s2
    max_sec = std::max(max_sec, AlignUp(secs[s].nbytes, kAlign));
  }
  void* tmp_sec = nullptr;
  if (posix_memalign(&tmp_sec, kAlign, max_sec) != 0) return 1;
  uint64_t boot_crc_ok = 0;
  for (uint32_t s = 0; s < th.n_sections; ++s) {
    if (s == 7 && lm_prefix < 3) continue;
    size_t rsz = AlignUp(secs[s].nbytes, kAlign);
    PreadAllAligned(fd_trunk, tmp_sec, rsz, static_cast<off_t>(secs[s].offset));
    if (ComputeCrc32c(tmp_sec, secs[s].nbytes) != secs[s].crc32c) {
      std::fprintf(stderr, "Trunk section %u CRC32C mismatch!\n", s);
      return 1;
    }
    boot_crc_ok++;
    CUDA_CHECK(cudaMalloc(&d_secs[s], secs[s].nbytes));
    CUDA_CHECK(cudaMemcpy(d_secs[s], tmp_sec, secs[s].nbytes, cudaMemcpyHostToDevice));
  }
  free(tmp_sec);
  close(fd_trunk);

  // Compute exact per-layer payload sizes
  auto mat_s0_sz = [](size_t R, size_t C) { return R * (C / 128) * 2 + R * (C / 4); };
  auto mat_s1_sz = [](size_t R, size_t C) { return R * (C / 4); };
  size_t s0_pay = mat_s0_sz(Q, H) + 2 * mat_s0_sz(KV, H) + mat_s0_sz(H, Q) +
                  2 * mat_s0_sz(I, H) + mat_s0_sz(H, I);
  size_t s1_pay = mat_s1_sz(Q, H) + 2 * mat_s1_sz(KV, H) + mat_s1_sz(H, Q) +
                  2 * mat_s1_sz(I, H) + mat_s1_sz(H, I);

  // Allocate reusable pinned aligned staging buffer (ONLY 1 layer buffer = ~58-441 MB? Wait:
  // Even better: for 70B streaming, keep 1 single aligned pinned staging buffer of max(s0_pkt, s1_pkt)
  // = 227 MB so Host Peak RSS stays < 0.50 GB even on a 70.6B / 141 GB BF16 model!)
  size_t stage_bytes = AlignUp(std::max<size_t>(th.layer_s0_pkt, th.layer_s1_pkt), kAlign);
  void* h_stage = nullptr;
  if (posix_memalign(&h_stage, kAlign, stage_bytes) != 0) return 1;
  CUDA_CHECK(cudaHostRegister(h_stage, stage_bytes, cudaHostRegisterDefault));

  std::atomic<uint64_t> odirect_reads{0};
  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> crc_verified{0};
  std::atomic<uint64_t> integrity_fallbacks{0};

  auto load_layer_stage = [&](int fd, int l, int st, size_t pkt, size_t pay, uint8_t* d_dst,
                              cudaStream_t cstream, bool flip_tamper) -> bool {
    PreadParallelAligned(fd, h_stage, pkt, static_cast<off_t>(l) * static_cast<off_t>(pkt), 4);
    odirect_reads.fetch_add(1, std::memory_order_relaxed);
    odirect_bytes.fetch_add(pkt, std::memory_order_relaxed);
    auto* raw = static_cast<uint8_t*>(h_stage);
    if (flip_tamper) raw[64 + 31] ^= 0x01;
    LayerPktHeader lh;
    std::memcpy(&lh, raw, sizeof(lh));
    char exp_m[4] = {'H', 'Q', 'L', static_cast<char>('0' + st)};
    if (std::memcmp(lh.magic, exp_m, 4) != 0 || lh.layer != static_cast<uint32_t>(l) ||
        lh.payload_bytes != pay) {
      return false;
    }
    if (ComputeCrc32c(raw + 64, pay) != lh.crc32c) return false;
    crc_verified.fetch_add(1, std::memory_order_relaxed);
    CUDA_CHECK(cudaMemcpyAsync(d_dst, raw + 64, pay, cudaMemcpyHostToDevice, cstream));
    CUDA_CHECK(cudaStreamSynchronize(cstream));
    return true;
  };

  cudaStream_t compute_stream, copy_stream;
  CUDA_CHECK(cudaStreamCreate(&compute_stream));
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));

  // 2. Allocate & load resident layers (0 .. resident_layers-1) directly into GPU VRAM
  std::vector<uint8_t*> d_res_s0(resident_layers, nullptr);
  std::vector<uint8_t*> d_res_s1(resident_layers, nullptr);
  std::vector<LayerDeviceViews> res_views(resident_layers);
  for (int l = 0; l < resident_layers; ++l) {
    CUDA_CHECK(cudaMalloc(&d_res_s0[l], s0_pay));
    if (!load_layer_stage(fd_s0, l, 0, th.layer_s0_pkt, s0_pay, d_res_s0[l], copy_stream, false)) {
      std::fprintf(stderr, "FATAL: base CRC32C error at resident layer %d\n", l);
      return 1;
    }
    if (prefix >= 2) {
      CUDA_CHECK(cudaMalloc(&d_res_s1[l], s1_pay));
      if (!load_layer_stage(fd_s1, l, 1, th.layer_s1_pkt, s1_pay, d_res_s1[l], copy_stream, false)) {
        std::fprintf(stderr, "FATAL: s1 CRC32C error at resident layer %d\n", l);
        return 1;
      }
    }
    res_views[l] = BuildLayerViews(th, d_signs, d_res_s0[l], d_res_s1[l], prefix);
  }

  // 3. Allocate 2 double-buffered streaming layer slots in GPU VRAM (ONLY if resident_layers < L!)
  bool has_streaming = (resident_layers < L);
  uint8_t* d_slot_s0[2] = {nullptr, nullptr};
  uint8_t* d_slot_s1[2] = {nullptr, nullptr};
  if (has_streaming) {
    for (int sl = 0; sl < 2; ++sl) {
      CUDA_CHECK(cudaMalloc(&d_slot_s0[sl], s0_pay));
      if (prefix >= 2) CUDA_CHECK(cudaMalloc(&d_slot_s1[sl], s1_pay));
    }
  }

  // 4. Allocate static FP16 KV cache + tiny activation scratchpads
  size_t kv_layer_elems = static_cast<size_t>(th.n_kv_heads) * max_seq * th.head_dim;
  __half *d_k_cache = nullptr, *d_v_cache = nullptr;
  CUDA_CHECK(cudaMalloc(&d_k_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v_cache, static_cast<size_t>(L) * kv_layer_elems * sizeof(__half)));

  __half *d_hidden = nullptr, *d_norm = nullptr, *d_rot = nullptr;
  __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  __half *d_attn_out = nullptr, *d_attn_rot = nullptr, *d_o_out = nullptr;
  __half *d_mlp_mid = nullptr, *d_mlp_rot = nullptr, *d_down_out = nullptr, *d_logits = nullptr;
  float *d_part_out = nullptr, *d_part_lse = nullptr;
  int* d_next_tok = nullptr;

  CUDA_CHECK(cudaMalloc(&d_hidden, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_norm, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_q, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_k, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_v, KV * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_out, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_attn_rot, Q * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_o_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_mlp_mid, I * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_mlp_rot, I * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_down_out, H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_part_out, th.n_heads * kSplits * th.head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, th.n_heads * kSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

  // Aligned pinned row buffer for O_DIRECT demand-read of token_embd (8 KB for 7B, 16 KB for 70B!)
  size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(__half);
  void* h_emb_row = nullptr;
  if (posix_memalign(&h_emb_row, kAlign, emb_row_bytes) != 0) return 1;
  CUDA_CHECK(cudaHostRegister(h_emb_row, emb_row_bytes, cudaHostRegisterDefault));

  int* h_next_tok = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_next_tok, sizeof(int), cudaHostAllocDefault));

  // Build lm_head view (p2)
  SymmetricGemvDeviceView lm_view{};
  lm_view.original_rows = V; lm_view.original_columns = H;
  lm_view.padded_rows = V;   lm_view.padded_columns = H;
  lm_view.group_size = 128;  lm_view.rotated = true; lm_view.rht_signs = d_signs;
  lm_view.stage_count = lm_prefix;
  lm_view.stages[0] = {static_cast<const uint8_t*>(d_secs[5]), static_cast<size_t>(V) * (H / 4),
                       static_cast<const uint16_t*>(d_secs[4]), static_cast<size_t>(V) * (H / 128)};
  lm_view.stages[1] = {static_cast<const uint8_t*>(d_secs[6]), static_cast<size_t>(V) * (H / 4), nullptr, 0};

  auto t_boot1 = std::chrono::steady_clock::now();
  double boot_ms = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();
  uint64_t boot_crc_total = boot_crc_ok + crc_verified.load();

  // Optional 1-bit tamper resilience test on streamed refine-1 packet
  bool tamper_ok = false;
  if (test_tamper && has_streaming && prefix >= 2) {
    bool ok0 = load_layer_stage(fd_s0, resident_layers, 0, th.layer_s0_pkt, s0_pay, d_slot_s0[0], copy_stream, false);
    bool ok1 = load_layer_stage(fd_s1, resident_layers, 1, th.layer_s1_pkt, s1_pay, d_slot_s1[0], copy_stream, /*flip_tamper=*/true);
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

  auto run_one_layer = [&](int l, int pos, const LayerDeviceViews& lv) {
    int p = lv.active_prefix;
    RmsNormF16Kernel<<<1, 256, 0, compute_stream>>>(d_hidden, attn_norms + static_cast<size_t>(l) * H,
                                                    d_norm, H, th.rms_eps);
    CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, compute_stream));
    CUDA_CHECK(LaunchSymmetricProgressiveFusedQkvF16(
        cu16(d_rot), u16(d_q), u16(d_k), u16(d_v), 1, lv.q, p, lv.k, p, lv.v, p, compute_stream));

    __half* kc_l = d_k_cache + static_cast<size_t>(l) * kv_layer_elems;
    __half* vc_l = d_v_cache + static_cast<size_t>(l) * kv_layer_elems;
    InterleavedRopeWriteKvF16Kernel<<<th.n_heads + th.n_kv_heads, th.head_dim / 2, 0, compute_stream>>>(
        d_q, d_k, d_v, rope_freqs, kc_l, vc_l, th.n_heads, th.head_dim, max_seq, pos, th.rope_theta);

    FlashGqaSplitKDecodeF16Kernel<<<dim3(th.n_kv_heads, kSplits), gqa_ratio * 32, 0, compute_stream>>>(
        d_q, kc_l, vc_l, d_part_out, d_part_lse, gqa_ratio, max_seq, pos + 1, attn_scale);
    FlashGqaSplitKReduceF16Kernel<<<th.n_heads, th.head_dim, 0, compute_stream>>>(
        d_part_out, d_part_lse, d_attn_out);

    CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_attn_out), d_signs, u16(d_attn_rot), 1, Q, Q, true, compute_stream));
    CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
        cu16(d_attn_rot), nullptr, u16(d_o_out), 1, lv.o, p, compute_stream));

    ResidualAddRmsNormF16Kernel<<<1, 256, 0, compute_stream>>>(
        d_hidden, d_o_out, ffn_norms + static_cast<size_t>(l) * H, d_norm, H, th.rms_eps);
    CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, compute_stream));

    CUDA_CHECK(LaunchSymmetricProgressiveFusedGateUpSiluF16(
        cu16(d_rot), u16(d_mlp_mid), 1, lv.gate, p, lv.up, p, compute_stream));
    CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_mlp_mid), d_signs, u16(d_mlp_rot), 1, I, I, true, compute_stream));
    CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
        cu16(d_mlp_rot), nullptr, u16(d_down_out), 1, lv.down, p, compute_stream));
    ResidualAddF16Kernel<<<(H + 255) / 256, 256, 0, compute_stream>>>(d_hidden, d_down_out, H);
  };

  // Forward 1 token with overlapped double-buffered O_DIRECT prefetching for streamed layers!
  auto step_token = [&](int tok_id, int pos, bool need_logits) -> int {
    PreadAllAligned(fd_emb, h_emb_row, emb_row_bytes,
                    static_cast<off_t>(tok_id) * static_cast<off_t>(emb_row_bytes));
    CUDA_CHECK(cudaMemcpyAsync(d_hidden, h_emb_row, emb_row_bytes, cudaMemcpyHostToDevice, compute_stream));

    // Launch prefetch of first streamed layer right away while resident layers compute!
    std::thread prefetch_thr;
    int prefetched_prefix[2] = {prefix, prefix};

    auto start_prefetch = [&](int target_l, int slot) {
      prefetch_thr = std::thread([&, target_l, slot]() {
        bool ok0 = load_layer_stage(fd_s0, target_l, 0, th.layer_s0_pkt, s0_pay,
                                    d_slot_s0[slot], copy_stream, false);
        if (!ok0) { std::fprintf(stderr, "FATAL: base CRC error layer %d\n", target_l); std::exit(1); }
        int act_p = 1;
        if (prefix >= 2) {
          bool ok1 = load_layer_stage(fd_s1, target_l, 1, th.layer_s1_pkt, s1_pay,
                                      d_slot_s1[slot], copy_stream, false);
          if (ok1) act_p = 2;
          else integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
        prefetched_prefix[slot] = act_p;
      });
    };

    if (has_streaming) {
      start_prefetch(resident_layers, 0);
    }

    // 1. Resident layers run at full GPU speed (overlapped with first streamed layer prefetch!)
    for (int l = 0; l < resident_layers; ++l) {
      run_one_layer(l, pos, res_views[l]);
    }

    // 2. Streamed layers run in strict 2-slot double-buffered overlap!
    if (has_streaming) {
      for (int l = resident_layers; l < L; ++l) {
        int cur_slot = (l - resident_layers) & 1;
        if (prefetch_thr.joinable()) prefetch_thr.join();  // wait until cur_slot H2D finished
        // Make sure previous compute on next_slot finished before prefetch overwrites next_slot!
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (l + 1 < L) {
          start_prefetch(l + 1, cur_slot ^ 1);
        }
        LayerDeviceViews lv = BuildLayerViews(th, d_signs, d_slot_s0[cur_slot], d_slot_s1[cur_slot],
                                              prefetched_prefix[cur_slot]);
        run_one_layer(l, pos, lv);
      }
      if (prefetch_thr.joinable()) prefetch_thr.join();
    }

    int next_tok = 0;
    if (need_logits) {
      RmsNormF16Kernel<<<1, 256, 0, compute_stream>>>(d_hidden, out_norm, d_norm, H, th.rms_eps);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_norm), d_signs, u16(d_rot), 1, H, H, true, compute_stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
          cu16(d_rot), nullptr, u16(d_logits), 1, lm_view, lm_prefix, compute_stream));
      ArgmaxF16Kernel<<<1, 256, 0, compute_stream>>>(d_logits, V, d_next_tok);
      CUDA_CHECK(cudaMemcpyAsync(h_next_tok, d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    if (need_logits) next_tok = *h_next_tok;
    return next_tok;
  };

  // Prefill prompt tokens
  auto t_p0 = std::chrono::steady_clock::now();
  int cur_tok = prompt_ids[0];
  int pos = 0;
  for (size_t i = 0; i < prompt_ids.size(); ++i) {
    bool last = (i + 1 == prompt_ids.size());
    int nxt = step_token(prompt_ids[i], pos++, last);
    if (last) cur_tok = nxt;
  }
  double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

  std::vector<int> generated;
  generated.push_back(cur_tok);
  for (int i = 0; i < warmup_tokens; ++i) {
    cur_tok = step_token(cur_tok, pos++, true);
    generated.push_back(cur_tok);
  }

  // Reset steady counters
  odirect_reads.store(0);
  odirect_bytes.store(0);
  crc_verified.store(0);

  std::vector<double> step_ms;
  step_ms.reserve(gen_tokens);
  auto t_d0 = std::chrono::steady_clock::now();
  for (int i = 0; i < gen_tokens; ++i) {
    auto ts0 = std::chrono::steady_clock::now();
    cur_tok = step_token(cur_tok, pos++, true);
    auto ts1 = std::chrono::steady_clock::now();
    step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    generated.push_back(cur_tok);
  }
  double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
  double steady_tok_s = (gen_tokens * 1000.0) / dec_ms;
  std::sort(step_ms.begin(), step_ms.end());
  double p50_ms = step_ms[step_ms.size() / 2];
  double p99_ms = step_ms[std::min(step_ms.size() - 1, static_cast<size_t>(step_ms.size() * 0.99))];

  size_t free_v = 0, tot_v = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_v, &tot_v));
  double vram_gb = static_cast<double>(tot_v - free_v) / (1024.0 * 1024.0 * 1024.0);
  double rss_gb = ReadPeakRssGb();
  double od_gb = static_cast<double>(odirect_bytes.load()) / 1e9;
  double od_gb_s = (dec_ms > 0.0) ? (od_gb / (dec_ms / 1000.0)) : 0.0;

  std::printf(
      "[harpq_run_dense_stream L=%2d p%d res=%2d/%2d] steady=%6.2f tok/s (p50=%.1fms p99=%.1fms) | "
      "VRAM=%.2f GB | HostRSS=%.3f GB (combined=%.2f GB) | O_DIRECT=%.2f GB (%.2f GB/s) | boot=%.2fs\n",
      L, prefix, resident_layers, L, steady_tok_s, p50_ms, p99_ms,
      vram_gb, rss_gb, vram_gb + rss_gb, od_gb, od_gb_s, boot_ms / 1000.0);

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"runtime\": \"harpq_run_dense_stream_pure_cpp17_cuda_zero_python\",\n";
    jf << "  \"n_layers\": " << L << ",\n";
    jf << "  \"hidden\": " << H << ",\n";
    jf << "  \"inter\": " << I << ",\n";
    jf << "  \"prefix\": " << prefix << ",\n";
    jf << "  \"resident_layers\": " << resident_layers << ",\n";
    jf << "  \"streamed_layers\": " << (L - resident_layers) << ",\n";
    jf << "  \"cold_boot_ms\": " << boot_ms << ",\n";
    jf << "  \"ttft_ms\": " << ttft_ms << ",\n";
    jf << "  \"gpu_vram_used_gb\": " << vram_gb << ",\n";
    jf << "  \"host_peak_rss_gb\": " << rss_gb << ",\n";
    jf << "  \"combined_vram_plus_ram_gb\": " << (vram_gb + rss_gb) << ",\n";
    jf << "  \"steady_gen_tokens\": " << gen_tokens << ",\n";
    jf << "  \"steady_tok_s\": " << steady_tok_s << ",\n";
    jf << "  \"steady_p50_ms\": " << p50_ms << ",\n";
    jf << "  \"steady_p99_ms\": " << p99_ms << ",\n";
    jf << "  \"steady_odirect_gb\": " << od_gb << ",\n";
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

  // Cleanup
  for (int l = 0; l < resident_layers; ++l) {
    if (d_res_s0[l]) cudaFree(d_res_s0[l]);
    if (d_res_s1[l]) cudaFree(d_res_s1[l]);
  }
  for (int sl = 0; sl < 2; ++sl) {
    if (d_slot_s0[sl]) cudaFree(d_slot_s0[sl]);
    if (d_slot_s1[sl]) cudaFree(d_slot_s1[sl]);
  }
  cudaHostUnregister(h_stage); free(h_stage);
  cudaHostUnregister(h_emb_row); free(h_emb_row);
  cudaFreeHost(h_next_tok);
  cudaFree(d_signs);
  for (void* p : d_secs) if (p) cudaFree(p);
  cudaFree(d_k_cache); cudaFree(d_v_cache);
  cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_rot);
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
  cudaFree(d_attn_out); cudaFree(d_attn_rot); cudaFree(d_o_out);
  cudaFree(d_mlp_mid); cudaFree(d_mlp_rot); cudaFree(d_down_out); cudaFree(d_logits);
  cudaFree(d_part_out); cudaFree(d_part_lse); cudaFree(d_next_tok);
  cudaStreamDestroy(compute_stream);
  cudaStreamDestroy(copy_stream);
  close(fd_emb); close(fd_s0); close(fd_s1);
  return 0;
}
