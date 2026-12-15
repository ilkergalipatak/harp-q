// HARP-Q Pure C++17/CUDA Standalone Runtime for Qwen4-35B-A3B (qwen4exp / HQQW4001)
// Zero Python, Zero PyTorch, Zero cuBLAS, ZERO full-model Host RAM mirror!
//
// Complete native support for Qwen4-35B-A3B (35B backbone + 20B PLE n-gram table):
//   - 40 hybrid layers: 30 Gated DeltaNet linear-attention + 10 Qwen Sparse Attention (QSA)
//   - Hyper-Connections (hc_count=4, hc_lowrank=256) with FP32 parallel residual streams
//   - Zero-VRAM / Zero-Page-Cache O_DIRECT Per-Layer N-gram Embedding (PLE, 21.76 GB Q8_0 or 40.96 GB BF16)
//   - Q8_0 quantized QSA KV cache + kpool=4 Top-512 sparse indexer (450,560+ context in ~5.2 GB VRAM!)
//   - 256 routed experts (Top-8) + sigmoid-gated shared expert per layer
//   - G77 sm_89 INT8 Tensor Core (mma.m16n8k32) chunked prefill + Tile-8 Q8_128/FP16 GEMM
//   - Native blk.40 adaptive MTP3 speculative decoding + prompt/generation n-gram lookup
//   - Six Small-PC operating modes:
//       resident_p1     : all 10,240 experts at p1 (~10.5 GB VRAM + 450K KV fits 16-24 GB!)
//       resident_p2     : all 10,240 experts at p2 (~18.6 GB VRAM + 128K KV fits 24 GB!)
//       prog_p1_hot_p2  : all 10,240 experts at p1 + LFRU hot p2 pool (--vram-s1-mb; 450K KV on 24 GB, 0 stalls!)
//       paged_p1        : LFRU VRAM pool (--vram-expert-mb) + 8-thread O_DIRECT NVMe paging (8-12 GB GPUs!)
//       paged_p2        : LFRU VRAM pool + 8-thread O_DIRECT NVMe paging at p2
//       paged_prog_p1_p2: Split LFRU s0/s1 pools; hot experts run p2, cold run p1

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "harpq/platform_io.hpp"
#include "harpq/symmetric_progressive_gemv.hpp"
#include "qwen4_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using harpq::native_runtime::LaunchRht128InputBatchF16;
using harpq::native_runtime::LaunchRht128InputBatchQ8;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedF16;
using harpq::native_runtime::LaunchSymmetricProgressiveGemvPreRotatedQ8;
using harpq::native_runtime::SymmetricGemvDeviceView;
using namespace harpq::qwen4;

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
constexpr int kHeaderSecOff = 640;
constexpr int kWorkers = 8;
constexpr int kIdxRawRingSz = 512;

inline size_t AlignUp(size_t x, size_t a = kAlign) { return (x + a - 1) & ~(a - 1); }

inline uint16_t* u16(void* p) { return reinterpret_cast<uint16_t*>(p); }
inline const uint16_t* cu16(const void* p) { return reinterpret_cast<const uint16_t*>(p); }

// ========================== CUDA VMM ELASTIC SLAB ALLOCATOR (--kv-grow) ==========================
// Reserves contiguous virtual address space up to 1M+ tokens and commits physical 2 MiB slabs on demand
// WITHOUT moving any device pointers or recapturing CUDA Graphs! Zero link-time -lcuda dependency via dlopen.
struct CudaVmmLoader {
  struct MemLoc { int type; int id; };
  struct MemProp { int type; int req_handle; MemLoc loc; void* win32; unsigned long long flags; };
  struct AccessDesc { MemLoc loc; int flags; };

  using FnGran = int (*)(size_t*, const MemProp*, int);
  using FnRes  = int (*)(uint64_t*, size_t, size_t, uint64_t, uint64_t);
  using FnFree = int (*)(uint64_t, size_t);
  using FnCrt  = int (*)(uint64_t*, size_t, const MemProp*, uint64_t);
  using FnRel  = int (*)(uint64_t);
  using FnMap  = int (*)(uint64_t, size_t, size_t, uint64_t, uint64_t);
  using FnUnm  = int (*)(uint64_t, size_t);
  using FnAcc  = int (*)(uint64_t, size_t, const AccessDesc*, size_t);

  bool available = false;
  int dev_id = 0;
  size_t gran = 2ULL * 1024ULL * 1024ULL;
  MemProp prop{};
  AccessDesc acc{};
  FnGran fn_gran = nullptr;
  FnRes  fn_res  = nullptr;
  FnFree fn_free = nullptr;
  FnCrt  fn_crt  = nullptr;
  FnRel  fn_rel  = nullptr;
  FnMap  fn_map  = nullptr;
  FnUnm  fn_unm  = nullptr;
  FnAcc  fn_acc  = nullptr;

  void Init() {
    available = false;
    CUDA_CHECK(cudaGetDevice(&dev_id));
#if defined(__linux__) || defined(_WIN32)
#ifdef __linux__
    void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    auto load_sym = [&](const char* name) -> void* { return ::dlsym(lib, name); };
#else
    HMODULE lib = ::LoadLibraryA("nvcuda.dll");
    if (!lib) return;
    auto load_sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(::GetProcAddress(lib, name)); };
#endif
    using FnAttr = int (*)(int*, int, int);
    auto fn_attr = reinterpret_cast<FnAttr>(load_sym("cuDeviceGetAttribute"));
    int vmm_sup = 0;
    if (!fn_attr || fn_attr(&vmm_sup, 102 /* CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED */, dev_id) != 0 || !vmm_sup) {
      return;
    }
    fn_gran = reinterpret_cast<FnGran>(load_sym("cuMemGetAllocationGranularity"));
    fn_res  = reinterpret_cast<FnRes>(load_sym("cuMemAddressReserve"));
    fn_free = reinterpret_cast<FnFree>(load_sym("cuMemAddressFree"));
    fn_crt  = reinterpret_cast<FnCrt>(load_sym("cuMemCreate"));
    fn_rel  = reinterpret_cast<FnRel>(load_sym("cuMemRelease"));
    fn_map  = reinterpret_cast<FnMap>(load_sym("cuMemMap"));
    fn_unm  = reinterpret_cast<FnUnm>(load_sym("cuMemUnmap"));
    fn_acc  = reinterpret_cast<FnAcc>(load_sym("cuMemSetAccess"));
    if (!fn_gran || !fn_res || !fn_free || !fn_crt || !fn_rel || !fn_map || !fn_unm || !fn_acc) return;
    prop = MemProp{1, 0, MemLoc{1, dev_id}, nullptr, 0};  // PINNED, DEVICE
    acc  = AccessDesc{MemLoc{1, dev_id}, 3};              // PROT_READWRITE
    size_t g = 0;
    if (fn_gran(&g, &prop, 0) != 0 || g == 0) return;
    gran = g;
    available = true;
#endif
  }
};

struct VmmSlabArray {
  struct Slab { uint64_t va; size_t bytes; uint64_t hdl; };
  const CudaVmmLoader* api = nullptr;
  bool use_vmm = false;
  int n_layers = 0;
  size_t item_bytes = 0;
  size_t max_items = 0;
  size_t layer_stride_bytes = 0;
  size_t committed_bytes_per_layer = 0;
  size_t committed_items = 0;
  uint64_t va_base = 0;
  size_t total_va_bytes = 0;
  uint8_t* raw_ptr = nullptr;
  std::vector<Slab> slabs;

  void Init(const CudaVmmLoader& vmm, bool want_grow, int layers, size_t max_n, size_t elem_b,
            size_t init_items, bool zero_init) {
    api = &vmm;
    n_layers = layers;
    max_items = max_n;
    item_bytes = elem_b;
    size_t raw_layer = AlignUp(max_n * elem_b, 256);
    if (want_grow && vmm.available) {
      use_vmm = true;
      layer_stride_bytes = AlignUp(max_n * elem_b, vmm.gran);
      total_va_bytes = static_cast<size_t>(layers) * layer_stride_bytes;
      int rc = vmm.fn_res(&va_base, total_va_bytes, vmm.gran, 0, 0);
      if (rc != 0) {
        std::fprintf(stderr, "cuMemAddressReserve(%zu MB) failed rc=%d\n", total_va_bytes >> 20, rc);
        std::exit(1);
      }
      raw_ptr = reinterpret_cast<uint8_t*>(va_base);
      committed_bytes_per_layer = 0;
      committed_items = 0;
      EnsureItems(std::min(max_n, std::max<size_t>(init_items, 1)), init_items, zero_init);
    } else {
      use_vmm = false;
      layer_stride_bytes = raw_layer;
      total_va_bytes = static_cast<size_t>(layers) * layer_stride_bytes;
      CUDA_CHECK(cudaMalloc(&raw_ptr, total_va_bytes));
      if (zero_init) CUDA_CHECK(cudaMemset(raw_ptr, 0, total_va_bytes));
      committed_bytes_per_layer = layer_stride_bytes;
      committed_items = max_items;
    }
  }

  void EnsureItems(size_t need_items, size_t grow_quantum, bool zero_new) {
    if (!use_vmm || need_items <= committed_items) return;
    size_t clamped = std::min(max_items, need_items);
    size_t target_items = std::min(max_items, AlignUp(clamped, std::max<size_t>(grow_quantum, 1)));
    size_t target_bytes = std::min(layer_stride_bytes, AlignUp(target_items * item_bytes, api->gran));
    if (target_bytes <= committed_bytes_per_layer) {
      committed_items = committed_bytes_per_layer / item_bytes;
      return;
    }
    size_t delta = target_bytes - committed_bytes_per_layer;
    for (int fi = 0; fi < n_layers; ++fi) {
      uint64_t hdl = 0;
      int rc = api->fn_crt(&hdl, delta, &api->prop, 0);
      if (rc != 0) {
        std::fprintf(stderr, "cuMemCreate(delta=%zu MB, layer=%d) failed rc=%d (OOM during --kv-grow)\n",
                     delta >> 20, fi, rc);
        std::exit(1);
      }
      uint64_t dst_va = va_base + static_cast<size_t>(fi) * layer_stride_bytes + committed_bytes_per_layer;
      if (api->fn_map(dst_va, delta, 0, hdl, 0) != 0 || api->fn_acc(dst_va, delta, &api->acc, 1) != 0) {
        std::fprintf(stderr, "cuMemMap/SetAccess failed for layer=%d\n", fi);
        std::exit(1);
      }
      if (zero_new) CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(dst_va), 0, delta));
      slabs.push_back(Slab{dst_va, delta, hdl});
    }
    committed_bytes_per_layer = target_bytes;
    committed_items = committed_bytes_per_layer / item_bytes;
  }

  template <typename T>
  T* LayerPtr(int fi) const {
    return reinterpret_cast<T*>(raw_ptr + static_cast<size_t>(fi) * layer_stride_bytes);
  }

  size_t CommittedTotalBytes() const {
    return static_cast<size_t>(n_layers) * committed_bytes_per_layer;
  }

  void Destroy() {
    if (!raw_ptr) return;
    if (use_vmm && api && api->available) {
      for (const auto& s : slabs) {
        api->fn_unm(s.va, s.bytes);
        api->fn_rel(s.hdl);
      }
      slabs.clear();
      api->fn_free(va_base, total_va_bytes);
    } else {
      cudaFree(raw_ptr);
    }
    raw_ptr = nullptr;
    va_base = 0;
  }
};

// Runtime KV quant mode dispatchers (0: q8_0, 1: k8v4, 2: q4_0, 3: k4v2, 4: rht2/seal2)
void LaunchQsaPrepWriteKv(int kv_id, const __half* q_full, const __half* k_in, const __half* v_in,
                          const float* q_nw, const float* k_nw, __half* q_out, __half* gate_out,
                          uint8_t* kc, uint8_t* vc, int n_heads, int n_kv_heads, int head_dim,
                          int rope_dims, const int* d_pos0, float eps, float rope_theta, int B, cudaStream_t stream) {
  dim3 g(n_heads + n_kv_heads, B);
  switch (kv_id) {
    case 0: QsaPrepAndWriteKvKernel<0, 0><<<g, head_dim, 0, stream>>>(q_full, k_in, v_in, q_nw, k_nw, q_out, gate_out, kc, vc, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 1: QsaPrepAndWriteKvKernel<0, 1><<<g, head_dim, 0, stream>>>(q_full, k_in, v_in, q_nw, k_nw, q_out, gate_out, kc, vc, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 2: QsaPrepAndWriteKvKernel<1, 1><<<g, head_dim, 0, stream>>>(q_full, k_in, v_in, q_nw, k_nw, q_out, gate_out, kc, vc, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 3: QsaPrepAndWriteKvKernel<1, 2><<<g, head_dim, 0, stream>>>(q_full, k_in, v_in, q_nw, k_nw, q_out, gate_out, kc, vc, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    default: QsaPrepAndWriteKvKernel<2, 2><<<g, head_dim, 0, stream>>>(q_full, k_in, v_in, q_nw, k_nw, q_out, gate_out, kc, vc, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
  }
}

void LaunchQsaWriteKvOnly(int kv_id, const __half* k_in, const __half* v_in, const float* k_nw,
                          uint8_t* kc, uint8_t* vc, int n_kv_heads, int head_dim, int rope_dims,
                          const int* d_pos0, float eps, float rope_theta, int B, cudaStream_t stream) {
  dim3 g(n_kv_heads, B);
  switch (kv_id) {
    case 0: QsaWriteKvOnlyKernel<0, 0><<<g, head_dim, 0, stream>>>(k_in, v_in, k_nw, kc, vc, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 1: QsaWriteKvOnlyKernel<0, 1><<<g, head_dim, 0, stream>>>(k_in, v_in, k_nw, kc, vc, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 2: QsaWriteKvOnlyKernel<1, 1><<<g, head_dim, 0, stream>>>(k_in, v_in, k_nw, kc, vc, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    case 3: QsaWriteKvOnlyKernel<1, 2><<<g, head_dim, 0, stream>>>(k_in, v_in, k_nw, kc, vc, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
    default: QsaWriteKvOnlyKernel<2, 2><<<g, head_dim, 0, stream>>>(k_in, v_in, k_nw, kc, vc, n_kv_heads, head_dim, rope_dims, d_pos0, eps, rope_theta); break;
  }
}

void LaunchQsaMmaAttn(int kv_id, const __half* q_in, const uint8_t* kc, const uint8_t* vc,
                      const int* sel_ptr, const __half* gate_in, __half* direct_out,
                      float* part_out, float* part_lse, int n_heads, int n_kv_heads,
                      int n_splits, const int* d_pos0, int top_k_pools, float attn_scale, int B, cudaStream_t stream) {
  dim3 g(n_kv_heads, n_splits, B);
  switch (kv_id) {
    case 0: QsaMmaGqa8KvAttnKernel<0, 0><<<g, 128, 0, stream>>>(q_in, kc, vc, sel_ptr, gate_in, direct_out, part_out, part_lse, n_heads, n_kv_heads, n_splits, d_pos0, top_k_pools, attn_scale); break;
    case 1: QsaMmaGqa8KvAttnKernel<0, 1><<<g, 128, 0, stream>>>(q_in, kc, vc, sel_ptr, gate_in, direct_out, part_out, part_lse, n_heads, n_kv_heads, n_splits, d_pos0, top_k_pools, attn_scale); break;
    case 2: QsaMmaGqa8KvAttnKernel<1, 1><<<g, 128, 0, stream>>>(q_in, kc, vc, sel_ptr, gate_in, direct_out, part_out, part_lse, n_heads, n_kv_heads, n_splits, d_pos0, top_k_pools, attn_scale); break;
    case 3: QsaMmaGqa8KvAttnKernel<1, 2><<<g, 128, 0, stream>>>(q_in, kc, vc, sel_ptr, gate_in, direct_out, part_out, part_lse, n_heads, n_kv_heads, n_splits, d_pos0, top_k_pools, attn_scale); break;
    default: QsaMmaGqa8KvAttnKernel<2, 2><<<g, 128, 0, stream>>>(q_in, kc, vc, sel_ptr, gate_in, direct_out, part_out, part_lse, n_heads, n_kv_heads, n_splits, d_pos0, top_k_pools, attn_scale); break;
  }
}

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

inline float Fp16BitsToF32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

inline float Bf16BitsToF32(uint16_t b) {
  uint32_t f = static_cast<uint32_t>(b) << 16;
  float out;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

inline uint16_t F32ToFp16Bits(float v) {
  __half h = __float2half(v);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(uint16_t));
  return bits;
}

#pragma pack(push, 1)
struct TrunkHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t n_linear_layers;
  uint32_t n_full_layers;
  uint32_t full_attn_interval;
  uint32_t hidden;
  uint32_t hc_count;
  uint32_t hc_lowrank;
  uint32_t vocab;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t idx_n_heads;
  uint32_t idx_head_dim;
  uint32_t idx_top_k;
  uint32_t idx_kpool;
  uint32_t ssm_n_k_heads;
  uint32_t ssm_n_v_heads;
  uint32_t ssm_head_dim;
  uint32_t ssm_conv_kernel;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t exp_inter;
  uint32_t shared_inter;
  int32_t  ple_layer_id;
  uint32_t ple_ngram_size;
  uint32_t ple_heads_per_ngram;
  uint32_t ple_n_heads;
  uint32_t ple_head_dim;
  uint32_t ple_conv_kernel;
  uint32_t ple_eos_token_id;
  uint32_t ple_image_token_id;
  uint32_t ple_ttype;
  uint32_t ple_row_bytes;
  uint64_t ple_n_rows;
  uint64_t ple_data_offset;
  float    ple_scale;
  float    rms_eps;
  float    rope_theta;
  float    expert_weights_scale;
  uint32_t exp_s0_pkt;
  uint32_t exp_s1_pkt;
  uint32_t exp_s2_pkt;
  uint32_t has_mtp;
  uint32_t n_sections;
  uint64_t ple_multipliers[8];
  uint32_t ple_head_offsets[32];
  uint32_t ple_head_vocab_sizes[32];
};

struct MtpHeader {
  char magic[8];
  uint32_t version;
  uint32_t mtp_layer;
  uint32_t hidden;
  uint32_t hc_count;
  uint32_t hc_lowrank;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t idx_n_heads;
  uint32_t idx_head_dim;
  uint32_t idx_top_k;
  uint32_t idx_kpool;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t exp_inter;
  float    rms_eps;
  float    rope_theta;
  uint32_t shared_inter;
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

static_assert(sizeof(TrunkHeader) == 520, "TrunkHeader layout mismatch with qwen4_moe.py");

// Helper: parse simple string field `"table_path": "..."` from manifest.json without external JSON libs
std::string ReadPleTablePathFromManifest(const std::string& pack_dir) {
  std::ifstream f(pack_dir + "/manifest.json");
  if (!f.good()) return "";
  std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t p = txt.find("\"table_path\"");
  if (p == std::string::npos) return "";
  size_t q1 = txt.find('"', p + 12);
  if (q1 == std::string::npos) return "";
  size_t q2 = txt.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return txt.substr(q1 + 1, q2 - q1 - 1);
}

inline harpq::platform::DirectFile OpenDirectReadOrExit(const std::string& path) {
  auto fd = harpq::platform::OpenDirectReadOnly(path);
  if (!harpq::platform::IsValidDirectFile(fd)) {
    std::fprintf(stderr, "Failed to open direct file '%s' (err=%d)\n", path.c_str(),
                 harpq::platform::LastIoErrorCode());
    std::exit(1);
  }
  return fd;
}

// Native Linux Kernel AIO (SYS_io_setup/SYS_io_submit/SYS_io_getevents, QD=512, zero libaio!)
// O_DIRECT PLE n-gram reader (ZERO VRAM, ZERO Linux page cache!)
// - Decode (B < 16): wakes 1 single worker submitting all unique misses in ONE SYS_io_submit wave!
// - Prefill (B >= 16): wakes 4 head-partitioned workers (4 x QD=512 = 2048 in-flight NVMe ops!)
// - Full intra-gather deduplication + unified head-partitioned FP16 row cache (--ple-cache-mb)!
struct PleReader {
  static constexpr int kPrefillThreads = 4;
  static constexpr int kAioQd = 512;

  struct PendingMiss {
    uint64_t ridx;
    uint32_t head;
    uint32_t cache_slot;
    uint64_t aligned_off;
    size_t in_off;
    size_t read_len;
    int first_dst;
  };
  struct DstNode {
    uint16_t* dst_h;
    int next;
  };

  harpq::platform::DirectFile fd = harpq::platform::InvalidDirectFile();
  uint64_t data_offset = 0;
  uint32_t ttype = 8;
  uint32_t row_bytes = 136;
  uint32_t head_dim = 128;
  uint32_t n_heads = 16;
  uint32_t ngram_size = 3;
  uint32_t heads_per_ngram = 8;
  uint32_t eos_tok = 0;
  float scale = 1.0f;
  uint64_t mults[8]{};
  uint32_t offsets[32]{};
  uint32_t vocabs[32]{};

  uint32_t cache_slots = 0;
  uint32_t cache_mask = 0;
  std::vector<std::vector<uint64_t>> head_tags;
  std::vector<std::vector<uint16_t>> head_vals;

  size_t aio_slot_bytes = 8192;
  uint8_t* aio_bufs[kPrefillThreads]{};
  bool aio_ready[kPrefillThreads]{};
  bool aio_any_active = false;
#ifdef __linux__
  aio_context_t aio_ctx[kPrefillThreads]{};
  std::vector<struct iocb> aio_iocbs[kPrefillThreads];
  std::vector<struct iocb*> aio_ptrs[kPrefillThreads];
  std::vector<struct io_event> aio_events[kPrefillThreads];
#elif defined(_WIN32)
  harpq::platform::DirectFile win_fd[kPrefillThreads]{};
  HANDLE win_iocp[kPrefillThreads]{};
  std::vector<OVERLAPPED> win_ovs[kPrefillThreads];
  std::vector<OVERLAPPED_ENTRY> win_entries[kPrefillThreads];
#endif

  // Per-worker reusable scratch (zero heap allocations on hot path!)
  std::vector<PendingMiss> w_misses[kPrefillThreads];
  std::vector<DstNode> w_dsts[kPrefillThreads];
  std::unordered_map<uint64_t, int> w_dedup[kPrefillThreads];
  std::vector<uint16_t> w_tmp_f16[kPrefillThreads];

  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> row_reads{0};
  std::atomic<uint64_t> cache_hits{0};
  std::atomic<uint64_t> dedup_hits{0};

  void Init(const TrunkHeader& th, const std::string& table_path, size_t cache_mb = 32) {
    if (th.ple_layer_id < 0 || th.ple_n_heads == 0) return;
    data_offset = th.ple_data_offset;
    ttype = th.ple_ttype;
    row_bytes = th.ple_row_bytes;
    head_dim = th.ple_head_dim;
    n_heads = th.ple_n_heads;
    ngram_size = th.ple_ngram_size;
    heads_per_ngram = th.ple_heads_per_ngram;
    eos_tok = th.ple_eos_token_id;
    scale = th.ple_scale;
    std::memcpy(mults, th.ple_multipliers, sizeof(mults));
    std::memcpy(offsets, th.ple_head_offsets, sizeof(offsets));
    std::memcpy(vocabs, th.ple_head_vocab_sizes, sizeof(vocabs));
    fd = OpenDirectReadOrExit(table_path);

    // Unified per-head direct-mapped FP16 row cache (zero lock contention across decode & prefill!)
    cache_slots = 0;
    cache_mask = 0;
    if (cache_mb > 0 && n_heads > 0 && head_dim > 0) {
      size_t bytes_per_slot = static_cast<size_t>(head_dim) * sizeof(uint16_t) + sizeof(uint64_t);
      size_t budget = (cache_mb * 1024ULL * 1024ULL * 11ULL) / 10ULL;  // allow ~10% rounding headroom
      uint32_t slots = 1;
      while ((static_cast<size_t>(slots) << 1) * n_heads * bytes_per_slot <= budget && slots < (1u << 22)) {
        slots <<= 1;
      }
      if (static_cast<size_t>(slots) * n_heads * bytes_per_slot <= budget) {
        cache_slots = slots;
        cache_mask = slots - 1;
      }
    }
    head_tags.resize(n_heads);
    head_vals.resize(n_heads);
    for (uint32_t h = 0; h < n_heads; ++h) {
      if (cache_slots > 0) {
        head_tags[h].assign(cache_slots, ~0ULL);
        head_vals[h].assign(static_cast<size_t>(cache_slots) * head_dim, 0);
      }
    }

    aio_slot_bytes = AlignUp(static_cast<size_t>(row_bytes) + kAlign, kAlign);
    aio_any_active = false;
    for (int w = 0; w < kPrefillThreads; ++w) {
      aio_ready[w] = false;
      w_misses[w].reserve(2048);
      w_dsts[w].reserve(4096);
      w_dedup[w].reserve(4096);
      w_tmp_f16[w].assign(head_dim, 0);
#ifdef __linux__
      aio_ctx[w] = 0;
      if (::syscall(SYS_io_setup, kAioQd, &aio_ctx[w]) == 0) {
        aio_ready[w] = true;
        aio_any_active = true;
        aio_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, static_cast<size_t>(kAioQd) * aio_slot_bytes));
        aio_iocbs[w].resize(kAioQd);
        aio_ptrs[w].resize(kAioQd);
        aio_events[w].resize(kAioQd);
      } else {
        aio_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, aio_slot_bytes));
      }
#elif defined(_WIN32)
      win_fd[w] = harpq::platform::OpenDirectReadOnly(table_path);
      win_iocp[w] = nullptr;
      if (harpq::platform::IsValidDirectFile(win_fd[w])) {
        win_iocp[w] = ::CreateIoCompletionPort(win_fd[w], nullptr, 0, 1);
      }
      if (win_iocp[w] != nullptr) {
        aio_ready[w] = true;
        aio_any_active = true;
        aio_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, static_cast<size_t>(kAioQd) * aio_slot_bytes));
        win_ovs[w].resize(kAioQd);
        win_entries[w].resize(kAioQd);
      } else {
        if (harpq::platform::IsValidDirectFile(win_fd[w])) {
          harpq::platform::CloseDirectFile(win_fd[w]);
        }
        aio_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, aio_slot_bytes));
      }
#else
      aio_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, aio_slot_bytes));
#endif
    }
  }

  void Close() {
    StopWorkers();
    for (int w = 0; w < kPrefillThreads; ++w) {
#ifdef __linux__
      if (aio_ready[w]) {
        ::syscall(SYS_io_destroy, aio_ctx[w]);
        aio_ctx[w] = 0;
        aio_ready[w] = false;
      }
#elif defined(_WIN32)
      if (win_iocp[w] != nullptr) {
        ::CloseHandle(win_iocp[w]);
        win_iocp[w] = nullptr;
      }
      if (harpq::platform::IsValidDirectFile(win_fd[w])) {
        harpq::platform::CloseDirectFile(win_fd[w]);
      }
      aio_ready[w] = false;
#endif
      if (aio_bufs[w]) {
        harpq::platform::AlignedFree(aio_bufs[w]);
        aio_bufs[w] = nullptr;
      }
    }
    if (harpq::platform::IsValidDirectFile(fd)) {
      harpq::platform::CloseDirectFile(fd);
      fd = harpq::platform::InvalidDirectFile();
    }
  }

  // Dual-tier persistent worker pool:
  //   - Worker 0 waits on w_cv_decode (sole thread woken for B < 16 decode: ~3 us wake, 1 AIO submit!)
  //   - Workers 1..3 wait on w_cv_prefill (ONLY woken for B >= 16 prefill -> 4 x QD=512 parallel AIO!)
  std::mutex w_mu;
  std::condition_variable w_cv_decode;
  std::condition_variable w_cv_prefill;
  std::condition_variable w_done_cv;
  std::thread workers[kPrefillThreads];
  bool w_started = false;
  bool w_stop = false;
  uint64_t w_gen_decode = 0;
  uint64_t w_gen_prefill = 0;
  int w_remaining = 0;
  int w_active = 0;
  const int* w_tokens = nullptr;
  int w_B = 0;
  int w_pos0 = 0;
  const std::vector<int>* w_hist = nullptr;
  uint16_t* w_dst = nullptr;

  void StartWorkers() {
    if (w_started || !harpq::platform::IsValidDirectFile(fd)) return;
    w_started = true;
    for (int w = 0; w < kPrefillThreads; ++w) {
      bool is_dec = (w == 0);
      workers[w] = std::thread([this, w, is_dec]() {
        uint64_t my_gen = 0;
        for (;;) {
          std::unique_lock<std::mutex> lk(w_mu);
          if (is_dec) {
            w_cv_decode.wait(lk, [&]() { return w_stop || w_gen_decode > my_gen; });
            if (w_stop) break;
            my_gen = w_gen_decode;
          } else {
            w_cv_prefill.wait(lk, [&]() { return w_stop || w_gen_prefill > my_gen; });
            if (w_stop) break;
            my_gen = w_gen_prefill;
          }
          const int* toks = w_tokens;
          int B = w_B;
          int pos0 = w_pos0;
          int active = w_active;
          const std::vector<int>* hist = w_hist;
          uint16_t* dst = w_dst;
          lk.unlock();
          if (w < active) {
            int nh = static_cast<int>(n_heads);
            int h0 = (w * nh) / active;
            int h1 = ((w + 1) * nh) / active;
            FetchHeadsRange(w, h0, h1, toks, B, pos0, *hist, dst);
          }
          lk.lock();
          if (--w_remaining == 0) w_done_cv.notify_one();
        }
      });
    }
  }

  void StopWorkers() {
    if (!w_started) return;
    {
      std::lock_guard<std::mutex> lk(w_mu);
      w_stop = true;
    }
    w_cv_decode.notify_all();
    w_cv_prefill.notify_all();
    for (int w = 0; w < kPrefillThreads; ++w) {
      if (workers[w].joinable()) workers[w].join();
    }
    w_started = false;
  }

  void StartAsync(const int* tokens, int B, int pos0, const std::vector<int>& hist_tokens, uint16_t* dst_f16) {
    if (!harpq::platform::IsValidDirectFile(fd)) return;
    if (!w_started) StartWorkers();
    int nh = std::max(1, static_cast<int>(n_heads));
    bool use_prefill_pool = (B >= 4 && nh >= kPrefillThreads);
    int active = use_prefill_pool ? kPrefillThreads : 1;
    {
      std::lock_guard<std::mutex> lk(w_mu);
      w_tokens = tokens;
      w_B = B;
      w_pos0 = pos0;
      w_active = active;
      w_hist = &hist_tokens;
      w_dst = dst_f16;
      w_remaining = active;
      w_gen_decode++;
      if (use_prefill_pool) w_gen_prefill++;
    }
    w_cv_decode.notify_one();
    if (use_prefill_pool) w_cv_prefill.notify_all();
  }

  void WaitAsync() {
    if (!w_started) return;
    std::unique_lock<std::mutex> lk(w_mu);
    w_done_cv.wait(lk, [&]() { return w_remaining == 0; });
  }

  void DecodeRowToF16(const uint8_t* rp, uint16_t* dst_h) const {
    if (ttype == 8) {  // Q8_0: 34B per 32 floats
      uint32_t nblk = head_dim / 32;
      for (uint32_t bl = 0; bl < nblk; ++bl) {
        const uint8_t* bp = rp + bl * 34;
        uint16_t d_bits;
        std::memcpy(&d_bits, bp, 2);
        float d = Fp16BitsToF32(d_bits) * scale;
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        for (int j = 0; j < 32; ++j) {
          dst_h[bl * 32 + j] = F32ToFp16Bits(d * static_cast<float>(qs[j]));
        }
      }
    } else if (ttype == 30) {  // BF16
      const uint16_t* bf = reinterpret_cast<const uint16_t*>(rp);
      for (uint32_t j = 0; j < head_dim; ++j) {
        dst_h[j] = F32ToFp16Bits(Bf16BitsToF32(bf[j]) * scale);
      }
    } else if (ttype == 1) {  // F16
      if (scale == 1.0f) {
        std::memcpy(dst_h, rp, head_dim * 2);
      } else {
        const uint16_t* f16 = reinterpret_cast<const uint16_t*>(rp);
        for (uint32_t j = 0; j < head_dim; ++j) {
          dst_h[j] = F32ToFp16Bits(Fp16BitsToF32(f16[j]) * scale);
        }
      }
    } else if (ttype == 0) {  // F32
      const float* f32 = reinterpret_cast<const float*>(rp);
      for (uint32_t j = 0; j < head_dim; ++j) {
        dst_h[j] = F32ToFp16Bits(f32[j] * scale);
      }
    } else {
      std::fprintf(stderr, "Unsupported PLE ttype %u\n", ttype);
      std::exit(1);
    }
  }

  void FetchHeadsRange(int w, int h_begin, int h_end, const int* tokens, int B, int pos0,
                       const std::vector<int>& hist_tokens, uint16_t* dst_f16) {
    const size_t emb_dim = static_cast<size_t>(n_heads) * head_dim;
    auto& misses = w_misses[w];
    auto& dsts = w_dsts[w];
    auto& dedup = w_dedup[w];
    auto& tmp_f16 = w_tmp_f16[w];
    misses.clear();
    dsts.clear();
    dedup.clear();

    uint64_t local_od_bytes = 0, local_reads = 0, local_hits = 0, local_dedup = 0;

    // 1. Resolve all [B, h_begin..h_end) lookups: serve cache hits immediately & deduplicate misses!
    for (int b = 0; b < B; ++b) {
      int p = pos0 + b;
      uint64_t ctx[8];
      ctx[0] = static_cast<uint64_t>(tokens[b]);
      bool cut = false;
      for (uint32_t s = 1; s < ngram_size; ++s) {
        int prev_p = p - static_cast<int>(s);
        int t = (cut || prev_p < 0) ? -1 : ((prev_p >= pos0) ? tokens[prev_p - pos0] : hist_tokens[prev_p]);
        cut = cut || (t < 0) || (t == static_cast<int>(eos_tok));
        ctx[s] = cut ? static_cast<uint64_t>(eos_tok) : static_cast<uint64_t>(t);
      }
      uint16_t* row_out = dst_f16 + static_cast<size_t>(b) * emb_dim;
      for (uint32_t n = 2; n <= ngram_size; ++n) {
        uint32_t base = (n - 2) * heads_per_ngram;
        uint32_t end_g = base + heads_per_ngram;
        if (static_cast<int>(end_g) <= h_begin || static_cast<int>(base) >= h_end) continue;
        uint64_t mixed = ctx[0] * mults[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= ctx[j] * mults[j];
        for (uint32_t g = 0; g < heads_per_ngram; ++g) {
          uint32_t h_i = base + g;
          if (static_cast<int>(h_i) < h_begin || static_cast<int>(h_i) >= h_end) continue;
          uint64_t ridx = (mixed % static_cast<uint64_t>(vocabs[h_i])) + static_cast<uint64_t>(offsets[h_i]);
          uint16_t* dst_h = row_out + static_cast<size_t>(h_i) * head_dim;
          uint32_t slot = 0;
          if (cache_slots > 0) {
            slot = static_cast<uint32_t>((ridx * 11400714819323198485ULL) >> 42) & cache_mask;
            if (head_tags[h_i][slot] == ridx) {
              std::memcpy(dst_h, head_vals[h_i].data() + static_cast<size_t>(slot) * head_dim,
                          head_dim * sizeof(uint16_t));
              local_hits++;
              continue;
            }
          }
          auto it = dedup.find(ridx);
          if (it != dedup.end()) {
            int mi = it->second;
            int node_idx = static_cast<int>(dsts.size());
            dsts.push_back(DstNode{dst_h, misses[mi].first_dst});
            misses[mi].first_dst = node_idx;
            local_dedup++;
          } else {
            uint64_t byte_off = data_offset + ridx * static_cast<uint64_t>(row_bytes);
            uint64_t aligned_off = byte_off & ~static_cast<uint64_t>(kAlign - 1);
            size_t in_off = static_cast<size_t>(byte_off - aligned_off);
            size_t read_len = AlignUp(in_off + row_bytes, kAlign);
            int mi = static_cast<int>(misses.size());
            int node_idx = static_cast<int>(dsts.size());
            dsts.push_back(DstNode{dst_h, -1});
            misses.push_back(PendingMiss{ridx, h_i, slot, aligned_off, in_off, read_len, node_idx});
            dedup.emplace(ridx, mi);
          }
        }
      }
    }

    auto commit_miss = [&](const PendingMiss& pm, const uint8_t* raw_buf) {
      DecodeRowToF16(raw_buf + pm.in_off, tmp_f16.data());
      if (cache_slots > 0) {
        head_tags[pm.head][pm.cache_slot] = pm.ridx;
        std::memcpy(head_vals[pm.head].data() + static_cast<size_t>(pm.cache_slot) * head_dim,
                    tmp_f16.data(), head_dim * sizeof(uint16_t));
      }
      for (int di = pm.first_dst; di >= 0; di = dsts[di].next) {
        std::memcpy(dsts[di].dst_h, tmp_f16.data(), head_dim * sizeof(uint16_t));
      }
    };

    // 2. Dispatch unique misses via batched Linux Kernel AIO (QD=512) or cross-platform Pread fallback!
    const size_t M = misses.size();
    if (M > 0) {
#ifdef __linux__
      if (aio_ready[w]) {
        auto& iocbs = aio_iocbs[w];
        auto& ptrs = aio_ptrs[w];
        auto& evs = aio_events[w];
        uint8_t* base_buf = aio_bufs[w];
        for (size_t base = 0; base < M; base += kAioQd) {
          size_t wave = std::min(static_cast<size_t>(kAioQd), M - base);
          for (size_t j = 0; j < wave; ++j) {
            const auto& pm = misses[base + j];
            struct iocb& cb = iocbs[j];
            std::memset(&cb, 0, sizeof(cb));
            cb.aio_fildes = static_cast<uint32_t>(fd);
            cb.aio_lio_opcode = IOCB_CMD_PREAD;
            cb.aio_buf = reinterpret_cast<uint64_t>(base_buf + j * aio_slot_bytes);
            cb.aio_nbytes = pm.read_len;
            cb.aio_offset = static_cast<int64_t>(pm.aligned_off);
            cb.aio_data = static_cast<uint64_t>(j);
            ptrs[j] = &cb;
            local_od_bytes += pm.read_len;
          }
          local_reads += wave;
          size_t submitted = 0;
          while (submitted < wave) {
            long rc = ::syscall(SYS_io_submit, aio_ctx[w], static_cast<long>(wave - submitted), &ptrs[submitted]);
            if (rc > 0) {
              submitted += static_cast<size_t>(rc);
            } else if (rc < 0 && errno == EINTR) {
              continue;
            } else {
              std::fprintf(stderr, "PLE SYS_io_submit failed (rc=%ld errno=%d)\n", rc, errno);
              std::exit(1);
            }
          }
          size_t done = 0;
          while (done < wave) {
            long ne = ::syscall(SYS_io_getevents, aio_ctx[w], 1L, static_cast<long>(wave - done), evs.data(), nullptr);
            if (ne < 0) {
              if (errno == EINTR) continue;
              std::fprintf(stderr, "PLE SYS_io_getevents failed (rc=%ld errno=%d)\n", ne, errno);
              std::exit(1);
            }
            for (long ei = 0; ei < ne; ++ei) {
              size_t j = static_cast<size_t>(evs[ei].data);
              const auto& pm = misses[base + j];
              if (evs[ei].res != static_cast<int64_t>(pm.read_len)) {
                // Rare short read fallback via pread
                harpq::platform::PreadExactOrExit(fd, base_buf + j * aio_slot_bytes, pm.read_len, pm.aligned_off);
              }
              commit_miss(pm, base_buf + j * aio_slot_bytes);
            }
            done += static_cast<size_t>(ne);
          }
        }
      } else
#elif defined(_WIN32)
      if (aio_ready[w]) {
        auto& ovs = win_ovs[w];
        auto& entries = win_entries[w];
        uint8_t* base_buf = aio_bufs[w];
        for (size_t base = 0; base < M; base += kAioQd) {
          size_t wave = std::min(static_cast<size_t>(kAioQd), M - base);
          for (size_t j = 0; j < wave; ++j) {
            const auto& pm = misses[base + j];
            OVERLAPPED& ov = ovs[j];
            std::memset(&ov, 0, sizeof(ov));
            ov.Offset = static_cast<DWORD>(pm.aligned_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(pm.aligned_off >> 32);
            BOOL ok = ::ReadFile(
                win_fd[w],
                base_buf + j * aio_slot_bytes,
                static_cast<DWORD>(pm.read_len),
                nullptr,
                &ov);
            if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
              std::fprintf(stderr, "PLE Win32 ReadFile async failed (err=%lu)\n",
                           static_cast<unsigned long>(::GetLastError()));
              std::exit(1);
            }
            local_od_bytes += pm.read_len;
          }
          local_reads += wave;
          size_t done = 0;
          while (done < wave) {
            ULONG got = 0;
            BOOL gok = ::GetQueuedCompletionStatusEx(
                win_iocp[w],
                entries.data(),
                static_cast<ULONG>(wave - done),
                &got,
                INFINITE,
                FALSE);
            if (!gok || got == 0) {
              std::fprintf(stderr, "PLE GetQueuedCompletionStatusEx failed (err=%lu)\n",
                           static_cast<unsigned long>(::GetLastError()));
              std::exit(1);
            }
            for (ULONG ei = 0; ei < got; ++ei) {
              size_t j = static_cast<size_t>(entries[ei].lpOverlapped - ovs.data());
              const auto& pm = misses[base + j];
              if (entries[ei].dwNumberOfBytesTransferred != static_cast<DWORD>(pm.read_len)) {
                harpq::platform::PreadExactOrExit(fd, base_buf + j * aio_slot_bytes, pm.read_len, pm.aligned_off);
              }
              commit_miss(pm, base_buf + j * aio_slot_bytes);
            }
            done += static_cast<size_t>(got);
          }
        }
      } else
#endif
      {
        uint8_t* io_buf = aio_bufs[w];
        for (size_t i = 0; i < M; ++i) {
          const auto& pm = misses[i];
          harpq::platform::PreadExactOrExit(fd, io_buf, pm.read_len, pm.aligned_off);
          local_od_bytes += pm.read_len;
          local_reads++;
          commit_miss(pm, io_buf);
        }
      }
    }

    if (local_od_bytes) odirect_bytes.fetch_add(local_od_bytes, std::memory_order_relaxed);
    if (local_reads) row_reads.fetch_add(local_reads, std::memory_order_relaxed);
    if (local_hits) cache_hits.fetch_add(local_hits, std::memory_order_relaxed);
    if (local_dedup) dedup_hits.fetch_add(local_dedup, std::memory_order_relaxed);
  }
};

// ========================== VERTICAL x HORIZONTAL EXPERT MANAGER ==========================

struct RuntimeStats {
  uint64_t total_activations = 0;
  uint64_t vram_hits = 0;
  uint64_t sync_stalls = 0;
  uint64_t evictions = 0;
  uint64_t bg_promotions = 0;
  std::atomic<uint64_t> odirect_reads{0};
  std::atomic<uint64_t> odirect_bytes{0};
  std::atomic<uint64_t> crc32c_verified{0};
  std::atomic<uint64_t> integrity_fallbacks{0};
  uint64_t prefix_counts[4] = {0, 0, 0, 0};

  void Reset() {
    total_activations = vram_hits = sync_stalls = evictions = bg_promotions = 0;
    odirect_reads.store(0);
    odirect_bytes.store(0);
    crc32c_verified.store(0);
    integrity_fallbacks.store(0);
    std::memset(prefix_counts, 0, sizeof(prefix_counts));
  }
};

struct ExpertManager {
  std::string mode;
  int n_layers = 0;
  int n_experts = 0;
  int total_experts = 0;
  size_t s0_pkt = 0, s1_pkt = 0, s2_pkt = 0;
  size_t s0_pay = 0, s1_pay = 0;
  int default_prefix = 2;

  harpq::platform::DirectFile fd_s0 = harpq::platform::InvalidDirectFile();
  harpq::platform::DirectFile fd_s1 = harpq::platform::InvalidDirectFile();
  harpq::platform::DirectFile fd_s2 = harpq::platform::InvalidDirectFile();

  // Device table [total_experts]
  std::vector<DevExpertDesc> h_table;
  DevExpertDesc* d_table = nullptr;

  // Resident VRAM pools (for resident_p1, resident_p2, prog_p1_hot_p2)
  uint8_t* d_res_s0 = nullptr;
  uint8_t* d_res_s1 = nullptr;

  // Paged / LFRU VRAM pools
  uint8_t* d_pool_s0 = nullptr;
  uint8_t* d_pool_s1 = nullptr;
  int max_slots_s0 = 0;
  int max_slots_s1 = 0;
  std::vector<int> exp_to_slot_s0, slot_to_exp_s0;
  std::vector<int> exp_to_slot_s1, slot_to_exp_s1;
  std::vector<uint64_t> last_used_s0, last_used_s1;
  std::vector<uint32_t> freq;
  uint64_t tick = 1;
  size_t vram_bytes_allocated = 0;

  // Optional L2 Peer-GPU VRAM Expert Cache (--peer-gpus 1,2,...)
  struct PeerLoc { int dev = -1; uint8_t* ptr = nullptr; };
  struct PeerAlloc { int dev = -1; uint8_t* ptr = nullptr; size_t bytes = 0; };
  std::vector<PeerAlloc> peer_allocs;
  std::vector<PeerLoc> peer_s0;
  std::vector<PeerLoc> peer_s1;
  uint64_t peer_l2_hits = 0;
  size_t peer_vram_bytes = 0;

  // Pinned O_DIRECT worker buffers (8 workers x max(s0_pkt, s1_pkt))
  uint8_t* h_stage_bufs[kWorkers]{};
  size_t stage_buf_sz = 0;
  int tamper_gid = -1;
  int tamper_stage = -1;
  RuntimeStats stats;

  void Init(const std::string& pack_dir, const TrunkHeader& th, const std::string& run_mode,
            size_t vram_expert_mb, size_t vram_s1_mb,
            const std::vector<int>& peer_gpus = {}, size_t peer_vram_mb = 21504) {
    mode = run_mode;
    n_layers = static_cast<int>(th.n_layers);
    n_experts = static_cast<int>(th.n_experts);
    total_experts = n_layers * n_experts;
    s0_pkt = th.exp_s0_pkt;
    s1_pkt = th.exp_s1_pkt;
    s2_pkt = th.exp_s2_pkt;
    size_t g_sc = static_cast<size_t>(th.exp_inter) * (th.hidden / 128) * 2;
    size_t g_st = static_cast<size_t>(th.exp_inter) * (th.hidden / 4);
    size_t d_sc = static_cast<size_t>(th.hidden) * (th.exp_inter / 128) * 2;
    size_t d_st = static_cast<size_t>(th.hidden) * (th.exp_inter / 4);
    s0_pay = 2 * (g_sc + g_st) + (d_sc + d_st);
    s1_pay = 2 * g_st + d_st;

    fd_s0 = OpenDirectReadOrExit(pack_dir + "/experts_s0.bin");
    fd_s1 = OpenDirectReadOrExit(pack_dir + "/experts_s1.bin");
    if (s2_pkt > 0) {
      std::string p2 = pack_dir + "/experts_s2.bin";
      std::ifstream tf(p2);
      if (tf.good()) fd_s2 = OpenDirectReadOrExit(p2);
    }

    h_table.assign(total_experts, DevExpertDesc{nullptr, nullptr, nullptr, 0, 0});
    CUDA_CHECK(cudaMalloc(&d_table, total_experts * sizeof(DevExpertDesc)));
    freq.assign(total_experts, 0);

    stage_buf_sz = AlignUp(std::max(s0_pkt, s1_pkt), kAlign);
    for (int w = 0; w < kWorkers; ++w) {
      h_stage_bufs[w] = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, stage_buf_sz));
      // Pin for async DMA when supported (WSL2 may return invalid argument; unpinned aligned still works cleanly)
      cudaError_t reg_err = cudaHostRegister(h_stage_bufs[w], stage_buf_sz, cudaHostRegisterDefault);
      if (reg_err != cudaSuccess) cudaGetLastError();
    }

    // Stream-load resident stage into VRAM in 32-expert chunks (ZERO Host RAM mirror!)
    auto load_all_stage = [&](harpq::platform::DirectFile fd, size_t pkt_sz, size_t pay_sz,
                              uint8_t** d_out, int stage_idx) {
      size_t total_b = static_cast<size_t>(total_experts) * pay_sz;
      CUDA_CHECK(cudaMalloc(d_out, total_b));
      vram_bytes_allocated += total_b;
      constexpr int kChunk = 32;
      size_t chunk_io = static_cast<size_t>(kChunk) * pkt_sz;
      uint8_t* h_io = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, chunk_io));
      uint8_t* h_pay = nullptr;
      CUDA_CHECK(cudaMallocHost(&h_pay, static_cast<size_t>(kChunk) * pay_sz));
      for (int g0 = 0; g0 < total_experts; g0 += kChunk) {
        int ng = std::min(kChunk, total_experts - g0);
        size_t nb = static_cast<size_t>(ng) * pkt_sz;
        harpq::platform::PreadExactOrExit(fd, h_io, nb, static_cast<uint64_t>(g0) * pkt_sz);
        stats.odirect_reads.fetch_add(1, std::memory_order_relaxed);
        stats.odirect_bytes.fetch_add(nb, std::memory_order_relaxed);
        for (int i = 0; i < ng; ++i) {
          const uint8_t* pkt = h_io + static_cast<size_t>(i) * pkt_sz;
          ExpertPktHeader ph;
          std::memcpy(&ph, pkt, sizeof(ph));
          const uint8_t* pay = pkt + 64;
          uint32_t crc = ComputeCrc32c(pay, ph.payload_bytes);
          if (crc != ph.crc32c || ph.payload_bytes != pay_sz) {
            std::fprintf(stderr, "CRC32C mismatch on expert gid=%d stage=%d\n", g0 + i, stage_idx);
            std::exit(1);
          }
          stats.crc32c_verified.fetch_add(1, std::memory_order_relaxed);
          std::memcpy(h_pay + static_cast<size_t>(i) * pay_sz, pay, pay_sz);
        }
        CUDA_CHECK(cudaMemcpy(*d_out + static_cast<size_t>(g0) * pay_sz, h_pay,
                              static_cast<size_t>(ng) * pay_sz, cudaMemcpyHostToDevice));
      }
      cudaFreeHost(h_pay);
      harpq::platform::AlignedFree(h_io);
    };

    if (mode == "resident_p1") {
      default_prefix = 1;
      load_all_stage(fd_s0, s0_pkt, s0_pay, &d_res_s0, 0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = DevExpertDesc{d_res_s0 + static_cast<size_t>(g) * s0_pay, nullptr, nullptr, 1, 0};
      }
    } else if (mode == "resident_p2") {
      default_prefix = 2;
      load_all_stage(fd_s0, s0_pkt, s0_pay, &d_res_s0, 0);
      load_all_stage(fd_s1, s1_pkt, s1_pay, &d_res_s1, 1);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = DevExpertDesc{d_res_s0 + static_cast<size_t>(g) * s0_pay,
                                   d_res_s1 + static_cast<size_t>(g) * s1_pay, nullptr, 2, 0};
      }
    } else if (mode == "prog_p1_hot_p2") {
      // ALL 10,240 experts resident at p1 (0 stalls!) + hot s1 pool of size vram_s1_mb!
      default_prefix = 1;
      load_all_stage(fd_s0, s0_pkt, s0_pay, &d_res_s0, 0);
      for (int g = 0; g < total_experts; ++g) {
        h_table[g] = DevExpertDesc{d_res_s0 + static_cast<size_t>(g) * s0_pay, nullptr, nullptr, 1, 0};
      }
      size_t cap_b = vram_s1_mb * 1024ULL * 1024ULL;
      max_slots_s1 = std::min(total_experts, std::max(64, static_cast<int>(cap_b / s1_pay)));
      CUDA_CHECK(cudaMalloc(&d_pool_s1, static_cast<size_t>(max_slots_s1) * s1_pay));
      vram_bytes_allocated += static_cast<size_t>(max_slots_s1) * s1_pay;
      exp_to_slot_s1.assign(total_experts, -1);
      slot_to_exp_s1.assign(max_slots_s1, -1);
      last_used_s1.assign(max_slots_s1, 0);
    } else if (mode == "paged_p1" || mode == "paged_p2" || mode == "paged_prog_p1_p2") {
      size_t cap_b = vram_expert_mb * 1024ULL * 1024ULL;
      if (mode == "paged_p1") {
        default_prefix = 1;
        max_slots_s0 = std::min(total_experts, std::max(64, static_cast<int>(cap_b / s0_pay)));
        CUDA_CHECK(cudaMalloc(&d_pool_s0, static_cast<size_t>(max_slots_s0) * s0_pay));
        vram_bytes_allocated += static_cast<size_t>(max_slots_s0) * s0_pay;
      } else if (mode == "paged_p2") {
        default_prefix = 2;
        max_slots_s0 = std::min(total_experts, std::max(64, static_cast<int>(cap_b / (s0_pay + s1_pay))));
        max_slots_s1 = max_slots_s0;
        CUDA_CHECK(cudaMalloc(&d_pool_s0, static_cast<size_t>(max_slots_s0) * s0_pay));
        CUDA_CHECK(cudaMalloc(&d_pool_s1, static_cast<size_t>(max_slots_s1) * s1_pay));
        vram_bytes_allocated += static_cast<size_t>(max_slots_s0) * (s0_pay + s1_pay);
      } else {
        // Split vertical pool: 65% VRAM for base s0 slots, 35% for hot refine-1 s1 slots!
        default_prefix = 1;
        size_t s0_b = (cap_b * 65) / 100;
        size_t s1_b = cap_b - s0_b;
        max_slots_s0 = std::min(total_experts, std::max(64, static_cast<int>(s0_b / s0_pay)));
        max_slots_s1 = std::min(total_experts, std::max(32, static_cast<int>(s1_b / s1_pay)));
        CUDA_CHECK(cudaMalloc(&d_pool_s0, static_cast<size_t>(max_slots_s0) * s0_pay));
        CUDA_CHECK(cudaMalloc(&d_pool_s1, static_cast<size_t>(max_slots_s1) * s1_pay));
        vram_bytes_allocated += static_cast<size_t>(max_slots_s0) * s0_pay +
                                static_cast<size_t>(max_slots_s1) * s1_pay;
      }
      exp_to_slot_s0.assign(total_experts, -1);
      slot_to_exp_s0.assign(max_slots_s0, -1);
      last_used_s0.assign(max_slots_s0, 0);
      if (max_slots_s1 > 0) {
        exp_to_slot_s1.assign(total_experts, -1);
        slot_to_exp_s1.assign(max_slots_s1, -1);
        last_used_s1.assign(max_slots_s1, 0);
      }
    } else {
      std::fprintf(stderr, "Unknown --mode '%s'\n", mode.c_str());
      std::exit(1);
    }

    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), total_experts * sizeof(DevExpertDesc), cudaMemcpyHostToDevice));

    // Optional L2 Peer-GPU VRAM Expert Preload (zero Host-RAM mirror, 32-expert O_DIRECT+CRC32C streaming)
    if (!peer_gpus.empty() && (IsPaged() || IsProg()) && peer_vram_mb >= 256) {
      bool want_s0 = IsPaged();
      bool want_s1 = (mode == "paged_p2" || mode == "paged_prog_p1_p2" || IsProg());
      if (want_s0) peer_s0.assign(total_experts, PeerLoc{-1, nullptr});
      if (want_s1) peer_s1.assign(total_experts, PeerLoc{-1, nullptr});

      const size_t cap_per_peer = peer_vram_mb * 1024ULL * 1024ULL;
      std::vector<size_t> peer_rem(peer_gpus.size(), cap_per_peer);
      size_t cur_p = 0;

      auto preload_stage_to_peers = [&](harpq::platform::DirectFile fd, size_t pkt_sz, size_t pay_sz,
                                        std::vector<PeerLoc>& locs, int stage_idx) {
        constexpr int kChunk = 32;
        uint8_t* h_io = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, static_cast<size_t>(kChunk) * pkt_sz));
        uint8_t* h_pay = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h_pay, static_cast<size_t>(kChunk) * pay_sz, cudaHostAllocPortable));

        int g = 0;
        while (g < total_experts && cur_p < peer_gpus.size()) {
          int can_fit = static_cast<int>(peer_rem[cur_p] / pay_sz);
          if (can_fit <= 0) {
            cur_p++;
            continue;
          }
          int take = std::min(total_experts - g, can_fit);
          size_t alloc_b = static_cast<size_t>(take) * pay_sz;
          int pdev = peer_gpus[cur_p];
          CUDA_CHECK(cudaSetDevice(pdev));
          uint8_t* d_slab = nullptr;
          CUDA_CHECK(cudaMalloc(&d_slab, alloc_b));
          peer_allocs.push_back(PeerAlloc{pdev, d_slab, alloc_b});
          peer_vram_bytes += alloc_b;
          peer_rem[cur_p] -= alloc_b;

          for (int off = 0; off < take; off += kChunk) {
            int ng = std::min(kChunk, take - off);
            size_t nb = static_cast<size_t>(ng) * pkt_sz;
            harpq::platform::PreadExactOrExit(fd, h_io, nb, static_cast<uint64_t>(g + off) * pkt_sz);
            stats.odirect_reads.fetch_add(1, std::memory_order_relaxed);
            stats.odirect_bytes.fetch_add(nb, std::memory_order_relaxed);
            for (int i = 0; i < ng; ++i) {
              const uint8_t* pkt = h_io + static_cast<size_t>(i) * pkt_sz;
              ExpertPktHeader ph;
              std::memcpy(&ph, pkt, sizeof(ph));
              const uint8_t* pay = pkt + 64;
              uint32_t crc = ComputeCrc32c(pay, ph.payload_bytes);
              if (crc != ph.crc32c || ph.payload_bytes != pay_sz) {
                std::fprintf(stderr, "CRC32C mismatch on peer preload expert gid=%d stage=%d\n",
                             g + off + i, stage_idx);
                std::exit(1);
              }
              stats.crc32c_verified.fetch_add(1, std::memory_order_relaxed);
              std::memcpy(h_pay + static_cast<size_t>(i) * pay_sz, pay, pay_sz);
              locs[g + off + i] = PeerLoc{pdev, d_slab + static_cast<size_t>(off + i) * pay_sz};
            }
            CUDA_CHECK(cudaMemcpy(d_slab + static_cast<size_t>(off) * pay_sz, h_pay,
                                  static_cast<size_t>(ng) * pay_sz, cudaMemcpyHostToDevice));
          }
          g += take;
          if (peer_rem[cur_p] < pay_sz) cur_p++;
        }
        CUDA_CHECK(cudaSetDevice(0));
        cudaFreeHost(h_pay);
        harpq::platform::AlignedFree(h_io);
      };

      if (want_s0) preload_stage_to_peers(fd_s0, s0_pkt, s0_pay, peer_s0, 0);
      if (want_s1) preload_stage_to_peers(fd_s1, s1_pkt, s1_pay, peer_s1, 1);
    }
  }

  bool IsPaged() const {
    return mode == "paged_p1" || mode == "paged_p2" || mode == "paged_prog_p1_p2";
  }

  bool IsProg() const { return mode == "prog_p1_hot_p2"; }

  int PickEvictSlot(const std::vector<int>& slot_to_exp, const std::vector<uint64_t>& last_used,
                    const std::unordered_set<int>& pinned_gids) {
    int n = static_cast<int>(slot_to_exp.size());
    for (int s = 0; s < n; ++s) {
      if (slot_to_exp[s] < 0) return s;
    }
    int best_s = 0;
    uint64_t best_score = UINT64_MAX;
    for (int s = 0; s < n; ++s) {
      int g = slot_to_exp[s];
      if (pinned_gids.count(g)) continue;
      uint64_t sc = last_used[s] + static_cast<uint64_t>(freq[g]) * 16ULL;
      if (sc < best_score) {
        best_score = sc;
        best_s = s;
      }
    }
    stats.evictions++;
    return best_s;
  }

  bool ReadVerifyPacket(harpq::platform::DirectFile fd, int gid, int stage, size_t pkt_sz, size_t pay_sz,
                        uint8_t* io_buf) {
    harpq::platform::PreadExactOrExit(fd, io_buf, pkt_sz, static_cast<uint64_t>(gid) * pkt_sz);
    stats.odirect_reads.fetch_add(1, std::memory_order_relaxed);
    stats.odirect_bytes.fetch_add(pkt_sz, std::memory_order_relaxed);
    ExpertPktHeader ph;
    std::memcpy(&ph, io_buf, sizeof(ph));
    uint8_t* pay = io_buf + 64;
    if (gid == tamper_gid && stage == tamper_stage) pay[0] ^= 0x01;
    uint32_t crc = ComputeCrc32c(pay, ph.payload_bytes);
    if (crc != ph.crc32c || ph.payload_bytes != pay_sz) {
      stats.integrity_fallbacks.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    stats.crc32c_verified.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  void EnsureBatchPaged(int layer_base_gid, const int* eids, int count, cudaStream_t stream) {
    std::unordered_set<int> needed;
    for (int i = 0; i < count; ++i) needed.insert(layer_base_gid + eids[i]);
    std::vector<int> miss_s0;
    std::vector<int> miss_s1;
    ++tick;

    for (int g : needed) {
      stats.total_activations++;
      freq[g]++;
      if (exp_to_slot_s0[g] >= 0) {
        stats.vram_hits++;
        last_used_s0[exp_to_slot_s0[g]] = tick;
        if (mode == "paged_p2" && exp_to_slot_s1[g] >= 0) {
          last_used_s1[exp_to_slot_s1[g]] = tick;
        }
      } else {
        miss_s0.push_back(g);
      }
      if (mode == "paged_prog_p1_p2" && exp_to_slot_s1[g] < 0 && freq[g] >= 2) {
        miss_s1.push_back(g);
      }
    }

    if (miss_s0.empty() && miss_s1.empty()) {
      for (int i = 0; i < count; ++i) {
        int p = h_table[layer_base_gid + eids[i]].prefix;
        if (p >= 1 && p <= 3) stats.prefix_counts[p]++;
      }
      return;
    }

    if (!miss_s0.empty()) stats.sync_stalls++;

    // Process s0 misses in parallel chunks of kWorkers
    for (size_t m0 = 0; m0 < miss_s0.size(); m0 += kWorkers) {
      size_t nm = std::min(static_cast<size_t>(kWorkers), miss_s0.size() - m0);
      std::vector<int> slots_s0(nm), slots_s1(nm, -1);
      for (size_t i = 0; i < nm; ++i) {
        int g = miss_s0[m0 + i];
        int s0 = PickEvictSlot(slot_to_exp_s0, last_used_s0, needed);
        int old_g = slot_to_exp_s0[s0];
        if (old_g >= 0) {
          exp_to_slot_s0[old_g] = -1;
          h_table[old_g].s0_pay = nullptr;
          h_table[old_g].prefix = 0;
        }
        slot_to_exp_s0[s0] = g;
        exp_to_slot_s0[g] = s0;
        last_used_s0[s0] = tick;
        slots_s0[i] = s0;

        if (mode == "paged_p2") {
          int s1 = s0;  // 1-to-1 coupled slot
          int old_g1 = slot_to_exp_s1[s1];
          if (old_g1 >= 0) {
            exp_to_slot_s1[old_g1] = -1;
            h_table[old_g1].s1_pay = nullptr;
          }
          slot_to_exp_s1[s1] = g;
          exp_to_slot_s1[g] = s1;
          last_used_s1[s1] = tick;
          slots_s1[i] = s1;
        }
      }

      // Fetch s0 misses: prefer L2 Peer-GPU VRAM (0 SSD reads!), fall back to parallel O_DIRECT SSD
      std::vector<std::thread> ths;
      std::vector<bool> ok0(nm, false);
      std::vector<bool> from_peer0(nm, false);
      for (size_t i = 0; i < nm; ++i) {
        int g = miss_s0[m0 + i];
        bool use_peer = (!peer_s0.empty() && peer_s0[g].ptr != nullptr && !(g == tamper_gid && tamper_stage == 0));
        if (use_peer) {
          from_peer0[i] = true;
          ok0[i] = true;
          uint8_t* dst0 = d_pool_s0 + static_cast<size_t>(slots_s0[i]) * s0_pay;
          CUDA_CHECK(cudaMemcpyPeerAsync(dst0, 0, peer_s0[g].ptr, peer_s0[g].dev, s0_pay, stream));
          peer_l2_hits++;
        } else {
          ths.emplace_back([&, i]() {
            ok0[i] = ReadVerifyPacket(fd_s0, miss_s0[m0 + i], 0, s0_pkt, s0_pay, h_stage_bufs[i]);
          });
        }
      }
      for (auto& t : ths) t.join();
      for (size_t i = 0; i < nm; ++i) {
        if (!ok0[i]) {
          std::fprintf(stderr, "FATAL: base s0 packet corrupted for gid=%d\n", miss_s0[m0 + i]);
          std::exit(1);
        }
        int g = miss_s0[m0 + i];
        uint8_t* dst0 = d_pool_s0 + static_cast<size_t>(slots_s0[i]) * s0_pay;
        if (!from_peer0[i]) {
          CUDA_CHECK(cudaMemcpyAsync(dst0, h_stage_bufs[i] + 64, s0_pay, cudaMemcpyHostToDevice, stream));
        }
        h_table[g].s0_pay = dst0;
        h_table[g].prefix = 1;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // If paged_p2, also fetch s1 (prefer L2 Peer-GPU VRAM; fail-closed fallback to p1 if SSD s1 CRC fails!)
      if (mode == "paged_p2") {
        ths.clear();
        std::vector<bool> ok1(nm, false);
        std::vector<bool> from_peer1(nm, false);
        for (size_t i = 0; i < nm; ++i) {
          int g = miss_s0[m0 + i];
          bool use_peer = (!peer_s1.empty() && peer_s1[g].ptr != nullptr && !(g == tamper_gid && tamper_stage == 1));
          if (use_peer) {
            from_peer1[i] = true;
            ok1[i] = true;
            uint8_t* dst1 = d_pool_s1 + static_cast<size_t>(slots_s1[i]) * s1_pay;
            CUDA_CHECK(cudaMemcpyPeerAsync(dst1, 0, peer_s1[g].ptr, peer_s1[g].dev, s1_pay, stream));
            peer_l2_hits++;
          } else {
            ths.emplace_back([&, i]() {
              ok1[i] = ReadVerifyPacket(fd_s1, miss_s0[m0 + i], 1, s1_pkt, s1_pay, h_stage_bufs[i]);
            });
          }
        }
        for (auto& t : ths) t.join();
        for (size_t i = 0; i < nm; ++i) {
          int g = miss_s0[m0 + i];
          if (ok1[i]) {
            uint8_t* dst1 = d_pool_s1 + static_cast<size_t>(slots_s1[i]) * s1_pay;
            if (!from_peer1[i]) {
              CUDA_CHECK(cudaMemcpyAsync(dst1, h_stage_bufs[i] + 64, s1_pay, cudaMemcpyHostToDevice, stream));
            }
            h_table[g].s1_pay = dst1;
            h_table[g].prefix = 2;
          } else {
            h_table[g].s1_pay = nullptr;
            h_table[g].prefix = 1;
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
    }

    // Optional hot s1 promotions for paged_prog_p1_p2
    if (!miss_s1.empty() && max_slots_s1 > 0) {
      PromoteS1Batch(miss_s1, needed, stream);
    }

    CUDA_CHECK(cudaMemcpyAsync(d_table, h_table.data(), total_experts * sizeof(DevExpertDesc),
                               cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < count; ++i) {
      int p = h_table[layer_base_gid + eids[i]].prefix;
      if (p >= 1 && p <= 3) stats.prefix_counts[p]++;
    }
  }

  void PromoteS1Batch(const std::vector<int>& gids, const std::unordered_set<int>& pinned, cudaStream_t stream) {
    for (size_t m0 = 0; m0 < gids.size(); m0 += kWorkers) {
      size_t nm = std::min(static_cast<size_t>(kWorkers), gids.size() - m0);
      std::vector<int> slots(nm);
      for (size_t i = 0; i < nm; ++i) {
        int g = gids[m0 + i];
        int s1 = PickEvictSlot(slot_to_exp_s1, last_used_s1, pinned);
        int old_g = slot_to_exp_s1[s1];
        if (old_g >= 0) {
          exp_to_slot_s1[old_g] = -1;
          h_table[old_g].s1_pay = nullptr;
          if (h_table[old_g].prefix > 1) h_table[old_g].prefix = 1;
        }
        slot_to_exp_s1[s1] = g;
        exp_to_slot_s1[g] = s1;
        last_used_s1[s1] = tick;
        slots[i] = s1;
      }
      std::vector<std::thread> ths;
      std::vector<bool> ok1(nm, false);
      std::vector<bool> from_peer1(nm, false);
      for (size_t i = 0; i < nm; ++i) {
        int g = gids[m0 + i];
        bool use_peer = (!peer_s1.empty() && peer_s1[g].ptr != nullptr && !(g == tamper_gid && tamper_stage == 1));
        if (use_peer) {
          from_peer1[i] = true;
          ok1[i] = true;
          uint8_t* dst1 = d_pool_s1 + static_cast<size_t>(slots[i]) * s1_pay;
          CUDA_CHECK(cudaMemcpyPeerAsync(dst1, 0, peer_s1[g].ptr, peer_s1[g].dev, s1_pay, stream));
          peer_l2_hits++;
        } else {
          ths.emplace_back([&, i]() {
            ok1[i] = ReadVerifyPacket(fd_s1, gids[m0 + i], 1, s1_pkt, s1_pay, h_stage_bufs[i]);
          });
        }
      }
      for (auto& t : ths) t.join();
      for (size_t i = 0; i < nm; ++i) {
        int g = gids[m0 + i];
        if (ok1[i] && h_table[g].s0_pay != nullptr) {
          uint8_t* dst1 = d_pool_s1 + static_cast<size_t>(slots[i]) * s1_pay;
          if (!from_peer1[i]) {
            CUDA_CHECK(cudaMemcpyAsync(dst1, h_stage_bufs[i] + 64, s1_pay, cudaMemcpyHostToDevice, stream));
          }
          h_table[g].s1_pay = dst1;
          h_table[g].prefix = 2;
          stats.bg_promotions++;
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

  // Promote genuinely hot experts (freq >= 2) observed on a token trace for prog_p1_hot_p2
  // Capped to 4 promotions/step (single parallel NVMe wave) to keep decode jitter < 0.4 ms!
  void ObserveAndPromoteProg(const int* all_top8, int L, cudaStream_t stream, int max_promote_per_step = 4) {
    if (!IsProg() || max_slots_s1 <= 0) return;
    ++tick;
    std::vector<int> cands;
    std::unordered_set<int> pinned;
    for (int l = 0; l < L; ++l) {
      for (int k = 0; k < kTopK; ++k) {
        int g = l * n_experts + all_top8[l * kTopK + k];
        stats.total_activations++;
        stats.vram_hits++;
        freq[g]++;
        pinned.insert(g);
        int p = h_table[g].prefix;
        if (p >= 1 && p <= 3) stats.prefix_counts[p]++;
        if (exp_to_slot_s1[g] >= 0) {
          last_used_s1[exp_to_slot_s1[g]] = tick;
        } else if (freq[g] >= 2 && static_cast<int>(cands.size()) < max_promote_per_step) {
          cands.push_back(g);
        }
      }
    }
    if (!cands.empty()) {
      // Deduplicate cands
      std::sort(cands.begin(), cands.end());
      cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
      PromoteS1Batch(cands, pinned, stream);
      CUDA_CHECK(cudaMemcpyAsync(d_table, h_table.data(), total_experts * sizeof(DevExpertDesc),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  void Shutdown() {
    for (int w = 0; w < kWorkers; ++w) {
      if (h_stage_bufs[w]) {
        if (cudaHostUnregister(h_stage_bufs[w]) != cudaSuccess) cudaGetLastError();
        harpq::platform::AlignedFree(h_stage_bufs[w]);
        h_stage_bufs[w] = nullptr;
      }
    }
    if (harpq::platform::IsValidDirectFile(fd_s0)) harpq::platform::CloseDirectFile(fd_s0);
    if (harpq::platform::IsValidDirectFile(fd_s1)) harpq::platform::CloseDirectFile(fd_s1);
    if (harpq::platform::IsValidDirectFile(fd_s2)) harpq::platform::CloseDirectFile(fd_s2);
    for (const auto& pa : peer_allocs) {
      if (pa.ptr) {
        cudaSetDevice(pa.dev);
        cudaFree(pa.ptr);
      }
    }
    if (!peer_allocs.empty()) {
      cudaSetDevice(0);
      peer_allocs.clear();
    }
    if (d_table) cudaFree(d_table);
    if (d_res_s0) cudaFree(d_res_s0);
    if (d_res_s1) cudaFree(d_res_s1);
    if (d_pool_s0) cudaFree(d_pool_s0);
    if (d_pool_s1) cudaFree(d_pool_s1);
  }
};

// ========================== DFLASH2 BLOCK-DIFFUSION DRAFTER ==========================
// Pure C++17 Apache-2.0 loader & state for public HuggingFace DFlash2 checkpoints
// (e.g. RadixArk/Qwen4-35B-A3B-Dflash2, incoai/Qwen4-35B-A3B-DFlash2).
// Streams 790 MB model.safetensors directly to GPU in 4 MB chunks (zero Host RAM spike!).

struct DFlash2Model {
  bool loaded = false;
  std::string dir;
  int n_layers = 5;
  int hidden = 2048;
  int inter = 6144;
  int n_heads = 16;
  int n_kv_heads = 2;
  int head_dim = 128;
  int q_dim = 2048;
  int kv_dim = 256;
  int sliding_window = 2048;
  int block_size = 8;
  int mask_token_id = 248077;
  int conv_kernel_size = 2;
  int conv_group_size = 16;
  int num_groups = 128;
  int sel_rank = 256;
  int sel_top_k = 16;
  int vocab = 248320;
  float rms_eps = 1e-6f;
  float rope_theta = 10000000.0f;
  float attn_scale = 0.0883883476f;
  std::vector<int> target_layer_ids;
  int n_taps = 5;
  size_t vram_bytes = 0;

  // Device weights (Q8_128 for large linear projections -> 2x less HBM traffic & -135 MB VRAM!)
  int8_t* fc_q8 = nullptr;
  uint16_t* fc_sc = nullptr;
  float* hidden_norm_w = nullptr;
  float* final_norm_w = nullptr;

  struct LayerW {
    float* input_ln = nullptr;
    float* post_ln = nullptr;
    float* attn_conv_base = nullptr;
    __half* attn_conv_proj = nullptr;
    int8_t* q_q8 = nullptr;
    uint16_t* q_sc = nullptr;
    __half* k_proj = nullptr;
    __half* v_proj = nullptr;
    int8_t* o_q8 = nullptr;
    uint16_t* o_sc = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* mlp_conv_base = nullptr;
    __half* mlp_conv_proj = nullptr;
    int8_t* gate_q8 = nullptr;
    uint16_t* gate_sc = nullptr;
    int8_t* up_q8 = nullptr;
    uint16_t* up_sc = nullptr;
    int8_t* down_q8 = nullptr;
    uint16_t* down_sc = nullptr;
  };
  std::vector<LayerW> layers;

  // CandidateSelector weights
  __half* sel_hidden_proj = nullptr;
  __half* sel_pred_cb = nullptr;
  __half* sel_succ_cb = nullptr;

  // Circular sliding-window KV ring [n_layers, sliding_window, n_kv_heads, head_dim] FP16 (~10.5 MB total!)
  __half* d_k_ring = nullptr;
  __half* d_v_ring = nullptr;
  size_t ring_layer_elems = 0;

  // Cached <|MASK|> embedding + workspaces
  __half* d_mask_emb = nullptr;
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
  int* d_anchor_tok = nullptr;
  int* d_drafts = nullptr;          // [block_size - 1]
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

  void Load(const std::string& df_dir, int target_H, int target_V, int max_B,
            harpq::platform::DirectFile fd_emb, size_t emb_row_bytes, uint8_t* h_emb_io) {
    dir = df_dir;
    std::ifstream cf(df_dir + "/config.json");
    if (!cf.good()) {
      std::fprintf(stderr, "Missing %s/config.json\n", df_dir.c_str());
      std::exit(1);
    }
    std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    n_layers = JsonInt(cfg, "num_hidden_layers", 5);
    hidden = JsonInt(cfg, "hidden_size", target_H);
    inter = JsonInt(cfg, "intermediate_size", 6144);
    n_heads = JsonInt(cfg, "num_attention_heads", 16);
    n_kv_heads = JsonInt(cfg, "num_key_value_heads", 2);
    head_dim = JsonInt(cfg, "head_dim", 128);
    sliding_window = JsonInt(cfg, "sliding_window", 2048);
    block_size = JsonInt(cfg, "block_size", 8);
    mask_token_id = JsonInt(cfg, "mask_token_id", 248077);
    conv_kernel_size = JsonInt(cfg, "conv_kernel_size", 2);
    conv_group_size = JsonInt(cfg, "conv_group_size", 16);
    sel_rank = JsonInt(cfg, "selector_rank", 256);
    sel_top_k = JsonInt(cfg, "selector_top_k", 16);
    vocab = JsonInt(cfg, "draft_vocab_size", target_V);
    rms_eps = static_cast<float>(JsonDouble(cfg, "rms_norm_eps", 1e-6));
    rope_theta = static_cast<float>(JsonDouble(cfg, "rope_theta", 10000000.0));
    target_layer_ids = JsonIntArray(cfg, "target_layer_ids");
    if (target_layer_ids.empty()) target_layer_ids = {19, 23, 27, 31, 35};
    n_taps = static_cast<int>(target_layer_ids.size());
    q_dim = n_heads * head_dim;
    kv_dim = n_kv_heads * head_dim;
    num_groups = hidden / conv_group_size;
    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (hidden != target_H || head_dim != 128 || conv_kernel_size != 2 || sel_top_k != 16) {
      std::fprintf(stderr, "Unsupported DFlash2 geometry (H=%d, head_dim=%d, conv_k=%d, top_k=%d)\n",
                   hidden, head_dim, conv_kernel_size, sel_top_k);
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
    constexpr size_t kChunkElems = 2ULL * 1024ULL * 1024ULL;  // 2M elems = 4 MB BF16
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
      CUDA_CHECK(cudaMalloc(&dp, n_el * sizeof(__half)));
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
        CUDA_CHECK(cudaMemcpy(dp + done, f16_chunk.data(), cnt * sizeof(__half), cudaMemcpyHostToDevice));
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
      CUDA_CHECK(cudaMalloc(&dp, n_el * sizeof(float)));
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
        CUDA_CHECK(cudaMemcpy(dp + done, f32_chunk.data(), cnt * sizeof(float), cudaMemcpyHostToDevice));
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
      CUDA_CHECK(cudaMalloc(&dp_q8, R * C * sizeof(int8_t)));
      CUDA_CHECK(cudaMalloc(&dp_sc, R * nb * sizeof(uint16_t)));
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
        CUDA_CHECK(cudaMemcpy(dp_q8 + r0 * C, q8_buf.data(), cnt * sizeof(int8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dp_sc + r0 * nb, sc_buf.data(), nr * nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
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
      lw.attn_conv_proj = load_f16(p + "attention_conv.kernel_projection.weight", static_cast<size_t>(4) * num_groups * hidden);
      load_q8(p + "self_attn.q_proj.weight", static_cast<size_t>(q_dim), static_cast<size_t>(hidden), &lw.q_q8, &lw.q_sc);
      lw.k_proj = load_f16(p + "self_attn.k_proj.weight", static_cast<size_t>(kv_dim) * hidden);
      lw.v_proj = load_f16(p + "self_attn.v_proj.weight", static_cast<size_t>(kv_dim) * hidden);
      load_q8(p + "self_attn.o_proj.weight", static_cast<size_t>(hidden), static_cast<size_t>(q_dim), &lw.o_q8, &lw.o_sc);
      lw.q_norm = load_f32(p + "self_attn.q_norm.weight", static_cast<size_t>(head_dim));
      lw.k_norm = load_f32(p + "self_attn.k_norm.weight", static_cast<size_t>(head_dim));
      lw.mlp_conv_base = load_f32(p + "mlp_conv.base_kernel", static_cast<size_t>(4) * hidden);
      lw.mlp_conv_proj = load_f16(p + "mlp_conv.kernel_projection.weight", static_cast<size_t>(4) * num_groups * hidden);
      load_q8(p + "mlp.gate_proj.weight", static_cast<size_t>(inter), static_cast<size_t>(hidden), &lw.gate_q8, &lw.gate_sc);
      load_q8(p + "mlp.up_proj.weight", static_cast<size_t>(inter), static_cast<size_t>(hidden), &lw.up_q8, &lw.up_sc);
      load_q8(p + "mlp.down_proj.weight", static_cast<size_t>(hidden), static_cast<size_t>(inter), &lw.down_q8, &lw.down_sc);
    }

    sel_hidden_proj = load_f16("candidate_selector.hidden_projection.weight", static_cast<size_t>(sel_rank) * hidden);
    sel_pred_cb = load_f16("candidate_selector.predecessor_codebook", static_cast<size_t>(vocab) * sel_rank);
    sel_succ_cb = load_f16("candidate_selector.successor_codebook", static_cast<size_t>(vocab) * sel_rank);

    // Circular KV ring (fixed 10.5 MB VRAM regardless of 1M target context!)
    ring_layer_elems = static_cast<size_t>(sliding_window) * n_kv_heads * head_dim;
    size_t ring_bytes = static_cast<size_t>(n_layers) * ring_layer_elems * sizeof(__half);
    CUDA_CHECK(cudaMalloc(&d_k_ring, ring_bytes));
    CUDA_CHECK(cudaMalloc(&d_v_ring, ring_bytes));
    CUDA_CHECK(cudaMemset(d_k_ring, 0, ring_bytes));
    CUDA_CHECK(cudaMemset(d_v_ring, 0, ring_bytes));
    vram_bytes += 2 * ring_bytes;

    // Cache <|MASK|> token embedding ONCE in VRAM (4 KB!)
    CUDA_CHECK(cudaMalloc(&d_mask_emb, static_cast<size_t>(hidden) * sizeof(__half)));
    harpq::platform::PreadExactOrExit(fd_emb, h_emb_io, emb_row_bytes,
                                      static_cast<uint64_t>(mask_token_id) * emb_row_bytes);
    CUDA_CHECK(cudaMemcpy(d_mask_emb, h_emb_io, static_cast<size_t>(hidden) * sizeof(__half), cudaMemcpyHostToDevice));

    // Workspaces
    int n_slots = block_size - 1;
    size_t df_q8_cols = static_cast<size_t>(std::max(n_taps * hidden, inter));
    CUDA_CHECK(cudaMalloc(&d_aux, static_cast<size_t>(max_B) * n_taps * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_df_q8, static_cast<size_t>(max_B) * df_q8_cols * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_df_xsc, static_cast<size_t>(max_B) * (df_q8_cols / 128) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ctx_fc, static_cast<size_t>(max_B) * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ctx_h, static_cast<size_t>(max_B) * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ctx_k, static_cast<size_t>(max_B) * kv_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ctx_v, static_cast<size_t>(max_B) * kv_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_res, static_cast<size_t>(block_size) * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_hnorm, static_cast<size_t>(block_size) * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_hin, static_cast<size_t>(block_size) * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_coeff, static_cast<size_t>(block_size) * 4 * num_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_q, static_cast<size_t>(block_size) * q_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_k, static_cast<size_t>(block_size) * kv_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_v, static_cast<size_t>(block_size) * kv_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_aout, static_cast<size_t>(block_size) * q_dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_sub, static_cast<size_t>(block_size) * hidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_blk_mlp_mid, static_cast<size_t>(block_size) * inter * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_sel_hp, static_cast<size_t>(n_slots) * sel_rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_cids, static_cast<size_t>(n_slots) * sel_top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sel_ulogs, static_cast<size_t>(n_slots) * sel_top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_anchor_tok, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_drafts, static_cast<size_t>(n_slots) * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_anchor_tok, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_drafts, static_cast<size_t>(n_slots) * sizeof(int)));
    loaded = true;
  }

  void Destroy() {
    if (!loaded) return;
    if (draft_graph) cudaGraphExecDestroy(draft_graph);
    cudaFree(fc_q8); cudaFree(fc_sc); cudaFree(hidden_norm_w); cudaFree(final_norm_w);
    for (auto& lw : layers) {
      cudaFree(lw.input_ln); cudaFree(lw.post_ln);
      cudaFree(lw.attn_conv_base); cudaFree(lw.attn_conv_proj);
      cudaFree(lw.q_q8); cudaFree(lw.q_sc); cudaFree(lw.k_proj); cudaFree(lw.v_proj); cudaFree(lw.o_q8); cudaFree(lw.o_sc);
      cudaFree(lw.q_norm); cudaFree(lw.k_norm);
      cudaFree(lw.mlp_conv_base); cudaFree(lw.mlp_conv_proj);
      cudaFree(lw.gate_q8); cudaFree(lw.gate_sc); cudaFree(lw.up_q8); cudaFree(lw.up_sc);
      cudaFree(lw.down_q8); cudaFree(lw.down_sc);
    }
    cudaFree(sel_hidden_proj); cudaFree(sel_pred_cb); cudaFree(sel_succ_cb);
    cudaFree(d_k_ring); cudaFree(d_v_ring); cudaFree(d_mask_emb);
    cudaFree(d_aux); cudaFree(d_df_q8); cudaFree(d_df_xsc); cudaFree(d_ctx_fc); cudaFree(d_ctx_h); cudaFree(d_ctx_k); cudaFree(d_ctx_v);
    cudaFree(d_blk_res); cudaFree(d_blk_hnorm); cudaFree(d_blk_hin); cudaFree(d_blk_coeff);
    cudaFree(d_blk_q); cudaFree(d_blk_k); cudaFree(d_blk_v); cudaFree(d_blk_aout);
    cudaFree(d_blk_sub); cudaFree(d_blk_mlp_mid);
    cudaFree(d_sel_hp); cudaFree(d_sel_cids); cudaFree(d_sel_ulogs);
    cudaFree(d_anchor_tok); cudaFree(d_drafts);
    cudaFreeHost(h_anchor_tok); cudaFreeHost(h_drafts);
    loaded = false;
  }
};

// ========================== PROMPT / GEN N-GRAM LOOKUP ==========================

struct NgramDrafter {
  // Fast 3-gram -> next tokens lookup (matches RDNA-FAST / llama.cpp prompt lookup!)
  std::unordered_map<uint64_t, int> last_pos;
  static uint64_t Key3(int a, int b, int c) {
    return (static_cast<uint64_t>(a & 0x1fffff) << 42) |
           (static_cast<uint64_t>(b & 0x1fffff) << 21) |
           static_cast<uint64_t>(c & 0x1fffff);
  }

  void IndexUpTo(const std::vector<int>& hist, int start_idx) {
    int n = static_cast<int>(hist.size());
    for (int i = std::max(2, start_idx); i < n - 1; ++i) {
      last_pos[Key3(hist[i - 2], hist[i - 1], hist[i])] = i;
    }
  }

  int Draft(const std::vector<int>& hist, int max_k, int* out_drafts) const {
    int n = static_cast<int>(hist.size());
    if (n < 4 || max_k <= 0) return 0;
    auto it = last_pos.find(Key3(hist[n - 3], hist[n - 2], hist[n - 1]));
    if (it == last_pos.end()) return 0;
    int idx = it->second;
    if (idx + 1 >= n - 1) return 0;
    int k = 0;
    while (k < max_k && idx + 1 + k < n - 1) {
      out_drafts[k] = hist[idx + 1 + k];
      ++k;
    }
    return k;
  }
};

// Helper to build SymmetricGemvDeviceView
SymmetricGemvDeviceView MakeView(uint64_t R, uint64_t C, const int8_t* d_signs,
                                 const uint16_t* sc, const uint8_t* s0, const uint8_t* s1, const uint8_t* s2) {
  SymmetricGemvDeviceView v{};
  v.original_rows = R;
  v.original_columns = C;
  v.padded_rows = R;
  v.padded_columns = C;
  v.group_size = 128;
  v.rotated = true;
  v.rht_signs = d_signs;
  v.stage_count = (s2 != nullptr) ? 3 : ((s1 != nullptr) ? 2 : 1);
  v.stages[0].scale_fp16_bits = sc;
  v.stages[0].scale_count = R * (C / 128);
  v.stages[0].packed_codes = s0;
  v.stages[0].packed_code_bytes = R * (C / 4);
  if (s1) {
    v.stages[1].packed_codes = s1;
    v.stages[1].packed_code_bytes = R * (C / 4);
  }
  if (s2) {
    v.stages[2].packed_codes = s2;
    v.stages[2].packed_code_bytes = R * (C / 4);
  }
  return v;
}

// Helper: dispatch Q8_128 GEMM (2 warps/CTA for small-R B=1 -> 130 CTAs on RTX 4090!)
template <typename OutT>
void LaunchQ8Gemm(const int8_t* w_q8, const uint16_t* w_sc, const __half* x, OutT* y,
                  int B, int R, int C, float out_scale, cudaStream_t stream) {
  if (B == 1) {
    if (R <= 512) {
      Q8_128GemmKernel<OutT, 2><<<dim3((R + 1) / 2, 1), 64, 0, stream>>>(w_q8, w_sc, x, y, R, C, out_scale);
    } else {
      Q8_128GemmKernel<OutT, 4><<<dim3((R + 3) / 4, 1), 128, 0, stream>>>(w_q8, w_sc, x, y, R, C, out_scale);
    }
  } else {
    Q8_128GemmTile8Kernel<OutT><<<dim3((R + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(w_q8, w_sc, x, y, B, R, C, out_scale);
  }
}

template <typename OutT>
void LaunchFp16Gemm(const __half* W, const __half* X, OutT* Y, int B, int R, int C, cudaStream_t stream) {
  if (B >= 16 && (C % 32 == 0)) {
    if (R <= 512) {
      Fp16MmaSmallRGemmKernel<OutT><<<dim3((B + 31) / 32, (R + 31) / 32), 128, 0, stream>>>(W, X, Y, B, R, C);
    } else {
      Fp16MmaGemmKernel<OutT><<<dim3((B + 63) / 64, (R + 63) / 64), 128, 0, stream>>>(W, X, Y, B, R, C);
    }
  } else if (R <= 512 && B <= 8) {
    Fp16Gemv8WarpTile8Kernel<OutT><<<dim3(R, (B + 7) / 8), 256, 0, stream>>>(W, X, Y, B, R, C);
  } else if (B <= 8 && (C % 256 == 0)) {
    DFlashFp16GemmTile8VecKernel<OutT><<<dim3((R + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(W, X, Y, B, R, C);
  } else if (B == 1) {
    if (R <= 512) {
      Fp16GemmKernel<OutT, 2><<<dim3((R + 1) / 2, 1), 64, 0, stream>>>(W, X, Y, R, C);
    } else {
      Fp16GemmKernel<OutT, 4><<<dim3((R + 3) / 4, 1), 128, 0, stream>>>(W, X, Y, R, C);
    }
  } else {
    Fp16GemmTile8Kernel<OutT><<<dim3((R + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(W, X, Y, B, R, C);
  }
}

// Load all CRC32C-verified sections from an aligned container into GPU memory (or keep selected on host)
uint64_t LoadContainerSections(const std::string& path, int sec_table_off, int n_sections,
                               std::vector<void*>& d_secs,
                               const std::unordered_set<int>& host_only,
                               std::unordered_map<int, std::vector<uint8_t>>& h_secs,
                               size_t& vram_bytes) {
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) {
    std::fprintf(stderr, "Failed to open container: %s\n", path.c_str());
    std::exit(1);
  }
  std::vector<uint8_t> hdr_page(kAlign);
  f.read(reinterpret_cast<char*>(hdr_page.data()), kAlign);
  d_secs.assign(n_sections, nullptr);
  uint64_t crc_ok = 0;

  for (int i = 0; i < n_sections; ++i) {
    SectionEntry se;
    std::memcpy(&se, hdr_page.data() + sec_table_off + i * sizeof(SectionEntry), sizeof(se));
    if (se.nbytes == 0) continue;
    std::vector<uint8_t> buf(se.nbytes);
    f.seekg(static_cast<std::streamoff>(se.offset));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(se.nbytes));
    uint32_t crc = ComputeCrc32c(buf.data(), buf.size());
    if (crc != se.crc32c) {
      std::fprintf(stderr, "CRC32C mismatch in %s section %d: got 0x%08x expect 0x%08x\n",
                   path.c_str(), i, crc, se.crc32c);
      std::exit(1);
    }
    crc_ok++;
    if (host_only.count(i)) {
      h_secs[i] = std::move(buf);
    } else {
      void* dp = nullptr;
      CUDA_CHECK(cudaMalloc(&dp, se.nbytes));
      CUDA_CHECK(cudaMemcpy(dp, buf.data(), se.nbytes, cudaMemcpyHostToDevice));
      d_secs[i] = dp;
      vram_bytes += se.nbytes;
    }
  }
  return crc_ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir;
  std::string mode = "prog_p1_hot_p2";
  std::string ple_table_override;
  std::string prompt_csv = "9707";
  std::string prompt_file;
  int repeat_prompt_to = 0;
  std::string out_json;
  std::string dump_logits_path;
  std::string ppl_csv;
  int max_seq = 8192;
  int gen_tokens = 64;
  int warmup_tokens = 8;
  int prefill_chunk = 512;
  int trunk_prefix = 3;
  int lm_prefix = 3;
  int mtp_lm_prefix = 0;  // 0 = use lm_prefix
  int mtp_steps = 0;
  float mtp_tau = 0.65f;
  bool mtp_adaptive = true;
  std::string dflash2_dir;
  bool ngram_lookup = false;
  int ngram_max = 6;
  int dump_topk = 0;
  size_t vram_expert_mb = 6144;
  size_t vram_s1_mb = 5120;
  std::string peer_gpus_csv;
  size_t peer_vram_mb = 21504;
  size_t ple_cache_mb = 32;
  std::string kv_quant = "q8_0";  // q8_0 | k8v4 | q4_0 | k4v2 | rht2 (alias seal2)
  bool kv_grow = false;
  int kv_grow_slab = 8192;
  bool use_pruned_lm = true;
  bool use_wy_gdn = true;
  bool serve_stdio = false;
  bool test_tamper = false;
  bool use_cuda_graph = true;
  bool profile_decode = false;
  bool profile_components = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--pack-dir") pack_dir = next();
    else if (a == "--mode") mode = next();
    else if (a == "--ple-table") ple_table_override = next();
    else if (a == "--ple-cache-mb") ple_cache_mb = std::stoull(next());
    else if (a == "--kv-quant") kv_quant = next();
    else if (a == "--kv-grow") kv_grow = true;
    else if (a == "--kv-grow-slab") kv_grow_slab = std::stoi(next());
    else if (a == "--prompt-ids") prompt_csv = next();
    else if (a == "--prompt-file") prompt_file = next();
    else if (a == "--repeat-prompt-to") repeat_prompt_to = std::stoi(next());
    else if (a == "--max-seq") max_seq = std::stoi(next());
    else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
    else if (a == "--warmup-tokens") warmup_tokens = std::stoi(next());
    else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next());
    else if (a == "--trunk-prefix") trunk_prefix = std::stoi(next());
    else if (a == "--lm-prefix") lm_prefix = std::stoi(next());
    else if (a == "--mtp-lm-prefix") mtp_lm_prefix = std::stoi(next());
    else if (a == "--vram-expert-mb") vram_expert_mb = std::stoull(next());
    else if (a == "--vram-s1-mb") vram_s1_mb = std::stoull(next());
    else if (a == "--peer-gpus") peer_gpus_csv = next();
    else if (a == "--peer-vram-mb") peer_vram_mb = std::stoull(next());
    else if (a == "--mtp") mtp_steps = std::stoi(next());
    else if (a == "--mtp-tau") mtp_tau = std::stof(next());
    else if (a == "--no-mtp-adaptive") mtp_adaptive = false;
    else if (a == "--dflash2-dir") dflash2_dir = next();
    else if (a == "--no-pruned-lm") use_pruned_lm = false;
    else if (a == "--no-wy-gdn") use_wy_gdn = false;
    else if (a == "--ngram-lookup") ngram_lookup = true;
    else if (a == "--ngram-max") ngram_max = std::stoi(next());
    else if (a == "--out-json") out_json = next();
    else if (a == "--dump-logits") dump_logits_path = next();
    else if (a == "--dump-topk") dump_topk = std::stoi(next());
    else if (a == "--eval-ppl-ids") ppl_csv = next();
    else if (a == "--serve-stdio") serve_stdio = true;
    else if (a == "--test-tamper") test_tamper = true;
    else if (a == "--no-cuda-graph") use_cuda_graph = false;
    else if (a == "--profile") profile_decode = true;
    else if (a == "--profile-components") profile_components = true;
    else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      return 1;
    }
  }
  if (mtp_steps < 0) mtp_steps = 0;
  if (mtp_steps > 8) mtp_steps = 8;
  if (ngram_max < 1) ngram_max = 1;
  if (ngram_max > 8) ngram_max = 8;
  int kv_quant_id = 0;
  int k_kv_mode = 0, v_kv_mode = 0;
  if (kv_quant == "q8_0") { kv_quant_id = 0; k_kv_mode = 0; v_kv_mode = 0; }
  else if (kv_quant == "k8v4") { kv_quant_id = 1; k_kv_mode = 0; v_kv_mode = 1; }
  else if (kv_quant == "q4_0") { kv_quant_id = 2; k_kv_mode = 1; v_kv_mode = 1; }
  else if (kv_quant == "k4v2") { kv_quant_id = 3; k_kv_mode = 1; v_kv_mode = 2; }
  else if (kv_quant == "rht2" || kv_quant == "seal2") { kv_quant_id = 4; k_kv_mode = 2; v_kv_mode = 2; }
  else {
    std::fprintf(stderr, "Unknown --kv-quant '%s' (expected q8_0|k8v4|q4_0|k4v2|rht2|seal2)\n", kv_quant.c_str());
    return 1;
  }
  if (kv_grow_slab < 1024) kv_grow_slab = 1024;
  if (pack_dir.empty()) {
    std::fprintf(stderr, "Usage: harpq_run_qwen4 --pack-dir <dir> [--mode prog_p1_hot_p2|resident_p2|resident_p1|paged_p2|paged_p1|paged_prog_p1_p2] [--max-seq 1048576] [--kv-quant q8_0|k8v4|q4_0|k4v2|rht2] [--kv-grow] [--mtp 0..8]\n");
    return 1;
  }

  auto t_boot0 = std::chrono::steady_clock::now();

  // 1. Read trunk_qwen4.bin header
  TrunkHeader th{};
  {
    std::ifstream tf(pack_dir + "/trunk_qwen4.bin", std::ios::binary);
    if (!tf.good()) {
      std::fprintf(stderr, "Missing %s/trunk_qwen4.bin\n", pack_dir.c_str());
      return 1;
    }
    tf.read(reinterpret_cast<char*>(&th), sizeof(th));
    if (std::memcmp(th.magic, "HQQW4001", 8) != 0) {
      std::fprintf(stderr, "Invalid trunk magic (expected HQQW4001)\n");
      return 1;
    }
  }

  const int L = static_cast<int>(th.n_layers);
  const int n_lin = static_cast<int>(th.n_linear_layers);
  const int n_full = static_cast<int>(th.n_full_layers);
  const int H = static_cast<int>(th.hidden);
  const int hc = static_cast<int>(th.hc_count);
  const int hc_dim = hc * H;
  const int lr = static_cast<int>(th.hc_lowrank);
  const int V = static_cast<int>(th.vocab);
  const int V_pad = static_cast<int>(AlignUp(V, 128));
  const int n_heads = static_cast<int>(th.n_heads);
  const int n_kv_heads = static_cast<int>(th.n_kv_heads);
  const int head_dim = static_cast<int>(th.head_dim);
  const int rope_dims = static_cast<int>(th.rope_dims);
  const int idx_n_heads = static_cast<int>(th.idx_n_heads);
  const int idx_head_dim = static_cast<int>(th.idx_head_dim);
  const int idx_top_pools = static_cast<int>(th.idx_top_k / th.idx_kpool);
  const int H_k = static_cast<int>(th.ssm_n_k_heads);
  const int H_v = static_cast<int>(th.ssm_n_v_heads);
  const int ssm_d = static_cast<int>(th.ssm_head_dim);
  const int conv_dim = 2 * H_k * ssm_d + H_v * ssm_d;  // 8192
  const int val_dim = H_v * ssm_d;                     // 4096
  const int qkvz_dim = conv_dim + val_dim;             // 12288
  const int E = static_cast<int>(th.n_experts);
  const int EI = static_cast<int>(th.exp_inter);
  const int SI = static_cast<int>(th.shared_inter);
  const int max_B = std::max(std::max(prefill_chunk, 16), (mtp_steps + ngram_max + 2));
  const int max_pools = static_cast<int>(AlignUp((max_seq + 3) / 4 + 4, 4));

  // 2. Load trunk sections to GPU (sections 0,1 stay on host)
  std::vector<void*> d_secs;
  std::unordered_map<int, std::vector<uint8_t>> h_secs;
  size_t trunk_vram_bytes = 0;
  uint64_t trunk_crc_ok = LoadContainerSections(
      pack_dir + "/trunk_qwen4.bin", kHeaderSecOff, static_cast<int>(th.n_sections),
      d_secs, {0, 1}, h_secs, trunk_vram_bytes);

  std::vector<int> lin_layers(n_lin), full_layers(n_full);
  std::memcpy(lin_layers.data(), h_secs[0].data(), n_lin * sizeof(int));
  std::memcpy(full_layers.data(), h_secs[1].data(), n_full * sizeof(int));
  std::vector<int> layer_lin_idx(L, -1), layer_full_idx(L, -1);
  for (int i = 0; i < n_lin; ++i) layer_lin_idx[lin_layers[i]] = i;
  for (int i = 0; i < n_full; ++i) layer_full_idx[full_layers[i]] = i;

  // Load RHT-128 signs
  int8_t* d_signs = nullptr;
  {
    std::ifstream sf(pack_dir + "/rht_signs.bin", std::ios::binary);
    if (!sf.good()) {
      std::fprintf(stderr, "Missing %s/rht_signs.bin\n", pack_dir.c_str());
      return 1;
    }
    std::vector<int8_t> sbuf((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    CUDA_CHECK(cudaMalloc(&d_signs, sbuf.size()));
    CUDA_CHECK(cudaMemcpy(d_signs, sbuf.data(), sbuf.size(), cudaMemcpyHostToDevice));
  }

  // Convenience typed pointers into d_secs
  auto sec_f32 = [&](int idx) { return reinterpret_cast<const float*>(d_secs[idx]); };
  auto sec_f16 = [&](int idx) { return reinterpret_cast<const __half*>(d_secs[idx]); };
  auto sec_u16 = [&](int idx) { return reinterpret_cast<const uint16_t*>(d_secs[idx]); };
  auto sec_i8  = [&](int idx) { return reinterpret_cast<const int8_t*>(d_secs[idx]); };
  auto sec_u8  = [&](int idx) { return reinterpret_cast<const uint8_t*>(d_secs[idx]); };

  // Build HQSP0001 views for GDN qkvz/out, QSA q/o, and lm_head
  std::vector<SymmetricGemvDeviceView> gdn_qkvz_views(n_lin), gdn_out_views(n_lin);
  for (int i = 0; i < n_lin; ++i) {
    size_t sc_s = static_cast<size_t>(qkvz_dim) * (H / 128);
    size_t st_s = static_cast<size_t>(qkvz_dim) * (H / 4);
    gdn_qkvz_views[i] = MakeView(qkvz_dim, H, d_signs,
                                 sec_u16(44) + i * sc_s, sec_u8(45) + i * st_s,
                                 sec_u8(46) + i * st_s, sec_u8(47) + i * st_s);
    size_t osc_s = static_cast<size_t>(H) * (val_dim / 128);
    size_t ost_s = static_cast<size_t>(H) * (val_dim / 4);
    gdn_out_views[i] = MakeView(H, val_dim, d_signs,
                                sec_u16(48) + i * osc_s, sec_u8(49) + i * ost_s,
                                sec_u8(50) + i * ost_s, sec_u8(51) + i * ost_s);
  }
  std::vector<SymmetricGemvDeviceView> qsa_q_views(n_full), qsa_o_views(n_full);
  const int q_full_dim = n_heads * 2 * head_dim;  // 8192
  const int q_dim = n_heads * head_dim;           // 4096
  const int kv_dim = n_kv_heads * head_dim;       // 512
  for (int i = 0; i < n_full; ++i) {
    size_t sc_s = static_cast<size_t>(q_full_dim) * (H / 128);
    size_t st_s = static_cast<size_t>(q_full_dim) * (H / 4);
    qsa_q_views[i] = MakeView(q_full_dim, H, d_signs,
                              sec_u16(52) + i * sc_s, sec_u8(53) + i * st_s,
                              sec_u8(54) + i * st_s, sec_u8(55) + i * st_s);
    size_t osc_s = static_cast<size_t>(H) * (q_dim / 128);
    size_t ost_s = static_cast<size_t>(H) * (q_dim / 4);
    qsa_o_views[i] = MakeView(H, q_dim, d_signs,
                              sec_u16(56) + i * osc_s, sec_u8(57) + i * ost_s,
                              sec_u8(58) + i * ost_s, sec_u8(59) + i * ost_s);
  }
  SymmetricGemvDeviceView lm_view = MakeView(V_pad, H, d_signs, sec_u16(60), sec_u8(61), sec_u8(62), sec_u8(63));

  // 3. Open O_DIRECT token_embd_f16.bin and PLE table (ZERO VRAM, ZERO OS Page Cache!)
  const size_t emb_row_bytes = AlignUp(static_cast<size_t>(H) * 2, kAlign);
  auto fd_emb = OpenDirectReadOrExit(pack_dir + "/token_embd_f16.bin");
  uint8_t* h_emb_io = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, emb_row_bytes));
  __half* h_emb_batch = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_emb_batch, static_cast<size_t>(max_B) * H * sizeof(__half)));

  PleReader ple_reader;
  __half* h_ple_batch[2] = {nullptr, nullptr};
  if (th.ple_layer_id >= 0 && th.ple_n_heads > 0) {
    std::string ple_path = ple_table_override;
    if (ple_path.empty()) {
      std::string local_ple = pack_dir + "/ple_table.bin";
      std::ifstream lf(local_ple);
      if (lf.good()) {
        ple_path = local_ple;
      } else {
        ple_path = ReadPleTablePathFromManifest(pack_dir);
      }
    }
    if (ple_path.empty()) {
      std::fprintf(stderr, "PLE layer blk.%d active but no PLE table found. Pass --ple-table <path>\n", th.ple_layer_id);
      return 1;
    }
    ple_reader.Init(th, ple_path, ple_cache_mb);
    size_t ple_buf_bytes = static_cast<size_t>(max_B) * th.ple_n_heads * th.ple_head_dim * sizeof(__half);
    CUDA_CHECK(cudaMallocHost(&h_ple_batch[0], ple_buf_bytes));
    CUDA_CHECK(cudaMallocHost(&h_ple_batch[1], ple_buf_bytes));
  }

  // 4. Optional native blk.40 MTP loader + CUDA VMM elastic allocator
  CudaVmmLoader vmm;
  vmm.Init();
  const size_t k_kv_row_bytes = static_cast<size_t>(n_kv_heads) * 8 * KvBlockBytesHostDev(k_kv_mode);
  const size_t v_kv_row_bytes = static_cast<size_t>(n_kv_heads) * 8 * KvBlockBytesHostDev(v_kv_mode);
  const size_t init_kv_seq = kv_grow ? std::min<size_t>(static_cast<size_t>(max_seq), static_cast<size_t>(kv_grow_slab))
                                     : static_cast<size_t>(max_seq);
  const size_t init_kv_pools = kv_grow ? std::min<size_t>(static_cast<size_t>(max_pools), (init_kv_seq + 3) / 4 + 4)
                                       : static_cast<size_t>(max_pools);

  bool use_dflash2 = !dflash2_dir.empty();
  bool use_mtp = (!use_dflash2 && mtp_steps > 0 && th.has_mtp != 0);
  DFlash2Model df;
  std::vector<int> df_tap_idx(L, -1);
  if (use_dflash2) {
    df.Load(dflash2_dir, H, V, max_B, fd_emb, emb_row_bytes, h_emb_io);
    for (int ti = 0; ti < df.n_taps; ++ti) {
      int cap_l = df.target_layer_ids[ti] + 1;
      if (cap_l < 0 || cap_l >= L) {
        std::fprintf(stderr, "Invalid DFlash2 target_layer_id %d for L=%d\n", df.target_layer_ids[ti], L);
        return 1;
      }
      df_tap_idx[cap_l] = ti;
    }
  }
  MtpHeader mh{};
  std::vector<void*> d_mtp_secs;
  DevExpertDesc* d_mtp_exp_table = nullptr;
  SymmetricGemvDeviceView mtp_q_view{}, mtp_o_view{};
  size_t mtp_vram_bytes = 0;
  VmmSlabArray mtp_k_vmm, mtp_v_vmm, mtp_idx_q8_vmm, mtp_idx_sc_vmm;
  float* d_mtp_idx_raw = nullptr;
  if (use_mtp) {
    std::string mp = pack_dir + "/mtp_qwen4.bin";
    std::ifstream mf(mp, std::ios::binary);
    if (!mf.good()) {
      std::fprintf(stderr, "Requested --mtp %d but %s missing\n", mtp_steps, mp.c_str());
      return 1;
    }
    mf.read(reinterpret_cast<char*>(&mh), sizeof(mh));
    if (std::memcmp(mh.magic, "HQMTP401", 8) != 0) {
      std::fprintf(stderr, "Invalid MTP magic in %s\n", mp.c_str());
      return 1;
    }
    std::unordered_map<int, std::vector<uint8_t>> dummy;
    trunk_crc_ok += LoadContainerSections(mp, 128, static_cast<int>(mh.n_sections), d_mtp_secs, {}, dummy, mtp_vram_bytes);
    mtp_q_view = MakeView(q_full_dim, H, d_signs,
                          reinterpret_cast<const uint16_t*>(d_mtp_secs[35]),
                          reinterpret_cast<const uint8_t*>(d_mtp_secs[36]),
                          reinterpret_cast<const uint8_t*>(d_mtp_secs[37]), nullptr);
    mtp_o_view = MakeView(H, q_dim, d_signs,
                          reinterpret_cast<const uint16_t*>(d_mtp_secs[38]),
                          reinterpret_cast<const uint8_t*>(d_mtp_secs[39]),
                          reinterpret_cast<const uint8_t*>(d_mtp_secs[40]), nullptr);
    // Build 256-expert descriptor table for blk.40
    size_t g_sc = static_cast<size_t>(EI) * (H / 128) * 2;
    size_t g_st = static_cast<size_t>(EI) * (H / 4);
    size_t d_sc = static_cast<size_t>(H) * (EI / 128) * 2;
    size_t d_st = static_cast<size_t>(H) * (EI / 4);
    size_t m_s0_pay = 2 * (g_sc + g_st) + (d_sc + d_st);
    size_t m_s1_pay = 2 * g_st + d_st;
    std::vector<DevExpertDesc> mtp_ht(E);
    const uint8_t* ms0 = reinterpret_cast<const uint8_t*>(d_mtp_secs[41]);
    const uint8_t* ms1 = reinterpret_cast<const uint8_t*>(d_mtp_secs[42]);
    for (int e = 0; e < E; ++e) {
      mtp_ht[e] = DevExpertDesc{ms0 + static_cast<size_t>(e) * m_s0_pay,
                                ms1 + static_cast<size_t>(e) * m_s1_pay, nullptr, 2, 0};
    }
    CUDA_CHECK(cudaMalloc(&d_mtp_exp_table, E * sizeof(DevExpertDesc)));
    CUDA_CHECK(cudaMemcpy(d_mtp_exp_table, mtp_ht.data(), E * sizeof(DevExpertDesc), cudaMemcpyHostToDevice));

    mtp_k_vmm.Init(vmm, kv_grow, 1, static_cast<size_t>(max_seq), k_kv_row_bytes, init_kv_seq, false);
    mtp_v_vmm.Init(vmm, kv_grow, 1, static_cast<size_t>(max_seq), v_kv_row_bytes, init_kv_seq, false);
    CUDA_CHECK(cudaMalloc(&d_mtp_idx_raw, static_cast<size_t>(kIdxRawRingSz) * idx_head_dim * sizeof(float)));
    mtp_idx_q8_vmm.Init(vmm, kv_grow, 1, static_cast<size_t>(max_pools), static_cast<size_t>(idx_head_dim), init_kv_pools, false);
    mtp_idx_sc_vmm.Init(vmm, kv_grow, 1, static_cast<size_t>(max_pools), sizeof(float), init_kv_pools, true);
    CUDA_CHECK(cudaMemset(d_mtp_idx_raw, 0, static_cast<size_t>(kIdxRawRingSz) * idx_head_dim * sizeof(float)));
  }

  // 5. Initialize Vertical x Horizontal ExpertManager
  ExpertManager mgr;
  std::vector<int> peer_gpus;
  if (!peer_gpus_csv.empty()) {
    int avail_devs = 0;
    CUDA_CHECK(cudaGetDeviceCount(&avail_devs));
    std::stringstream pss(peer_gpus_csv);
    std::string tok;
    while (std::getline(pss, tok, ',')) {
      if (tok.empty()) continue;
      int dev = std::stoi(tok);
      if (dev > 0 && dev < avail_devs &&
          std::find(peer_gpus.begin(), peer_gpus.end(), dev) == peer_gpus.end()) {
        peer_gpus.push_back(dev);
      }
    }
  }
  mgr.Init(pack_dir, th, mode, vram_expert_mb, vram_s1_mb, peer_gpus, peer_vram_mb);

  // 6. Allocate Compressed QSA KV caches + Indexer caches (VMM elastic slabs when --kv-grow!)
  VmmSlabArray k_vmm, v_vmm, idx_q8_vmm, idx_sc_vmm;
  k_vmm.Init(vmm, kv_grow, n_full, static_cast<size_t>(max_seq), k_kv_row_bytes, init_kv_seq, false);
  v_vmm.Init(vmm, kv_grow, n_full, static_cast<size_t>(max_seq), v_kv_row_bytes, init_kv_seq, false);

  float* d_idx_k_raw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_idx_k_raw, static_cast<size_t>(n_full) * kIdxRawRingSz * idx_head_dim * sizeof(float)));
  idx_q8_vmm.Init(vmm, kv_grow, n_full, static_cast<size_t>(max_pools), static_cast<size_t>(idx_head_dim), init_kv_pools, false);
  idx_sc_vmm.Init(vmm, kv_grow, n_full, static_cast<size_t>(max_pools), sizeof(float), init_kv_pools, true);
  CUDA_CHECK(cudaMemset(d_idx_k_raw, 0, static_cast<size_t>(n_full) * kIdxRawRingSz * idx_head_dim * sizeof(float)));

  auto ensure_kv_capacity = [&](int needed_seq) {
    if (!kv_grow || !vmm.available) return;
    size_t ns = std::min<size_t>(static_cast<size_t>(max_seq), static_cast<size_t>(std::max(needed_seq, 1)));
    size_t np = std::min<size_t>(static_cast<size_t>(max_pools), (ns + 3) / 4 + 4);
    size_t q_seq = static_cast<size_t>(kv_grow_slab);
    size_t q_pool = (q_seq + 3) / 4;
    k_vmm.EnsureItems(ns, q_seq, false);
    v_vmm.EnsureItems(ns, q_seq, false);
    idx_q8_vmm.EnsureItems(np, q_pool, false);
    idx_sc_vmm.EnsureItems(np, q_pool, true);
    if (use_mtp) {
      mtp_k_vmm.EnsureItems(ns, q_seq, false);
      mtp_v_vmm.EnsureItems(ns, q_seq, false);
      mtp_idx_q8_vmm.EnsureItems(np, q_pool, false);
      mtp_idx_sc_vmm.EnsureItems(np, q_pool, true);
    }
  };

  // Gated DeltaNet states: 30 layers x 32 heads x 128 x 128 FP32 = 62.9 MB!
  const size_t gdn_state_layer_elems = static_cast<size_t>(H_v) * ssm_d * ssm_d;
  const size_t gdn_conv_layer_elems = static_cast<size_t>(th.ssm_conv_kernel - 1) * conv_dim;
  float* d_gdn_state = nullptr;
  float* d_gdn_conv = nullptr;
  CUDA_CHECK(cudaMalloc(&d_gdn_state, static_cast<size_t>(n_lin) * gdn_state_layer_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gdn_conv, static_cast<size_t>(n_lin) * gdn_conv_layer_elems * sizeof(float)));

  // PLE dilated conv history: [hist=9, hc_dim] FP32
  const int ple_hist = (th.ple_layer_id >= 0) ? static_cast<int>((th.ple_conv_kernel - 1) * th.ple_ngram_size) : 0;
  float* d_ple_conv_hist = nullptr;
  if (ple_hist > 0) {
    CUDA_CHECK(cudaMalloc(&d_ple_conv_hist, static_cast<size_t>(ple_hist) * hc_dim * sizeof(float)));
  }

  // Speculative verify snapshot buffers (only allocated when --mtp > 0, --dflash2-dir, or --ngram-lookup!)
  const int max_spec_verify = (use_mtp || use_dflash2 || ngram_lookup)
                                  ? std::max(use_dflash2 ? df.block_size : 0, std::max(mtp_steps, ngram_max) + 1)
                                  : 0;
  float* d_gdn_state_snaps = nullptr;
  float* d_gdn_conv_snaps = nullptr;
  float* d_ple_hist_snaps = nullptr;
  if (max_spec_verify > 0) {
    CUDA_CHECK(cudaMalloc(&d_gdn_state_snaps, static_cast<size_t>(n_lin) * max_spec_verify * gdn_state_layer_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gdn_conv_snaps, static_cast<size_t>(n_lin) * max_spec_verify * gdn_conv_layer_elems * sizeof(float)));
    if (ple_hist > 0) {
      CUDA_CHECK(cudaMalloc(&d_ple_hist_snaps, static_cast<size_t>(max_spec_verify) * ple_hist * hc_dim * sizeof(float)));
    }
  }

  // Workspace buffers (sized for max_B)
  __half* d_emb = nullptr;
  float* d_res_hc = nullptr;
  __half* d_xn = nullptr;
  float* d_lo_inj = nullptr;
  __half* d_lo_silu = nullptr;
  float* d_inject = nullptr;
  float* d_hc_gate = nullptr;
  __half* d_cur = nullptr;
  __half* d_rot = nullptr;
  int8_t* d_rot_q8 = nullptr;
  float* d_rot_xsc = nullptr;

  __half* d_ple_emb = nullptr;
  float* d_ple_k = nullptr;
  float* d_ple_v = nullptr;
  float* d_ple_gated = nullptr;
  float* d_ple_cin = nullptr;

  __half* d_qkvz = nullptr;
  float* d_ba = nullptr;
  float* d_gdn_conv_out = nullptr;
  float* d_gdn_attn = nullptr;
  __half* d_gdn_norm_out = nullptr;
  __half* d_gdn_norm_rot = nullptr;
  int8_t* d_gdn_norm_q8 = nullptr;
  float* d_gdn_norm_xsc = nullptr;
  __half* d_gdn_wy_W = nullptr;
  float* d_gdn_wy_U = nullptr;
  __half* d_gdn_wy_Qg = nullptr;
  __half* d_gdn_wy_KT = nullptr;
  __half* d_gdn_wy_M = nullptr;
  float* d_gdn_wy_gend = nullptr;

  __half* d_qsa_qfull = nullptr;
  __half* d_qsa_q = nullptr;
  __half* d_qsa_gate = nullptr;
  __half* d_qsa_k = nullptr;
  __half* d_qsa_v = nullptr;
  __half* d_idx_q = nullptr;
  int8_t* d_idx_q_q8 = nullptr;
  float* d_idx_q_sc = nullptr;
  __half* d_idx_kraw = nullptr;
  float* d_idx_scores = nullptr;
  int* d_idx_sel = nullptr;
  unsigned int* d_top512_hist = nullptr;
  unsigned int* d_top512_fhist = nullptr;
  Top512Meta* d_top512_meta = nullptr;
  int* d_top512_cidx = nullptr;
  uint32_t* d_top512_ckey = nullptr;
  int8_t* d_hc_q8 = nullptr;
  float* d_hc_xsc = nullptr;
  int8_t* d_sh_q8 = nullptr;
  float* d_sh_xsc = nullptr;
  int8_t* d_exp_mid_q8 = nullptr;
  float* d_exp_mid_xsc = nullptr;
  float* d_part_out = nullptr;
  float* d_part_lse = nullptr;
  __half* d_qsa_out = nullptr;
  __half* d_qsa_rot = nullptr;
  int8_t* d_qsa_q8 = nullptr;
  float* d_qsa_xsc = nullptr;

  __half* d_block_out = nullptr;
  float* d_ffn_out_f32 = nullptr;
  int* d_moe_sorted_bk = nullptr;
  MoeWorkItem* d_moe_work = nullptr;
  int* d_moe_n_work = nullptr;
  float* d_router_logits = nullptr;
  int* d_top8_ids = nullptr;
  float* d_top8_w = nullptr;
  float* d_sh_sig = nullptr;
  __half* d_sh_mid = nullptr;
  __half* d_exp_mid = nullptr;
  __half* d_exp_mid_rot = nullptr;
  int* d_all_top8 = nullptr;
  __half* d_logits = nullptr;
  int* d_next_toks = nullptr;
  float* d_h_nextn = nullptr;
  float* d_mtp_h_a = nullptr;
  float* d_mtp_h_b = nullptr;
  __half* d_mtp_eh_in = nullptr;
  float* d_mtp_res_hc = nullptr;

  CUDA_CHECK(cudaMalloc(&d_emb, static_cast<size_t>(max_B) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_res_hc, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_xn, static_cast<size_t>(max_B) * hc_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_lo_inj, static_cast<size_t>(max_B) * (lr + hc) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_lo_silu, static_cast<size_t>(max_B) * lr * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_inject, static_cast<size_t>(max_B) * hc * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_hc_gate, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cur, static_cast<size_t>(max_B) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot, static_cast<size_t>(max_B) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_rot_q8, static_cast<size_t>(max_B) * H * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_rot_xsc, static_cast<size_t>(max_B) * (H / 128) * sizeof(float)));

  if (th.ple_layer_id >= 0) {
    CUDA_CHECK(cudaMalloc(&d_ple_emb, static_cast<size_t>(max_B) * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ple_k, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ple_v, static_cast<size_t>(max_B) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ple_gated, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ple_cin, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
  }

  CUDA_CHECK(cudaMalloc(&d_qkvz, static_cast<size_t>(max_B) * qkvz_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_ba, static_cast<size_t>(max_B) * 2 * H_v * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gdn_conv_out, static_cast<size_t>(max_B) * conv_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gdn_attn, static_cast<size_t>(max_B) * val_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gdn_norm_out, static_cast<size_t>(max_B) * val_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_gdn_norm_rot, static_cast<size_t>(max_B) * val_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_gdn_norm_q8, static_cast<size_t>(max_B) * val_dim * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_gdn_norm_xsc, static_cast<size_t>(max_B) * (val_dim / 128) * sizeof(float)));
  if (use_wy_gdn && max_B >= kGdnWyChunk && H_v == 32 && ssm_d == 128) {
    size_t max_ch = static_cast<size_t>((max_B + kGdnWyChunk - 1) / kGdnWyChunk) * static_cast<size_t>(H_v);
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_W, max_ch * 32 * 128 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_U, max_ch * 32 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_Qg, max_ch * 32 * 128 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_KT, max_ch * 128 * 32 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_M, max_ch * 32 * 32 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gdn_wy_gend, max_ch * sizeof(float)));
  }

  CUDA_CHECK(cudaMalloc(&d_qsa_qfull, static_cast<size_t>(max_B) * q_full_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_q, static_cast<size_t>(max_B) * q_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_gate, static_cast<size_t>(max_B) * q_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_k, static_cast<size_t>(max_B) * kv_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_v, static_cast<size_t>(max_B) * kv_dim * sizeof(__half)));
  const int kScoreSubB = std::min(max_B, (max_seq >= 524288) ? 64 : 128);
  const int kMaxSplitB = std::min(max_B, 16);
  const int kMaxHistB = std::min(max_B, 16);
  CUDA_CHECK(cudaMalloc(&d_idx_q, static_cast<size_t>(max_B) * idx_n_heads * idx_head_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_idx_q_q8, static_cast<size_t>(max_B) * idx_n_heads * idx_head_dim * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_idx_q_sc, static_cast<size_t>(max_B) * idx_n_heads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx_kraw, static_cast<size_t>(max_B) * idx_head_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_idx_scores, static_cast<size_t>(kScoreSubB) * max_pools * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx_sel, static_cast<size_t>(max_B) * idx_top_pools * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_top512_hist, static_cast<size_t>(kMaxHistB) * kTop512Bins * sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_top512_fhist, static_cast<size_t>(kMaxHistB) * kTop512FineBins * sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_top512_meta, static_cast<size_t>(kMaxHistB) * sizeof(Top512Meta)));
  CUDA_CHECK(cudaMalloc(&d_top512_cidx, static_cast<size_t>(kMaxHistB) * kMaxTopCands * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_top512_ckey, static_cast<size_t>(kMaxHistB) * kMaxTopCands * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_top512_hist, 0, static_cast<size_t>(kMaxHistB) * kTop512Bins * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(d_top512_fhist, 0, static_cast<size_t>(kMaxHistB) * kTop512FineBins * sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_hc_q8, static_cast<size_t>(max_B) * hc_dim * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_hc_xsc, static_cast<size_t>(max_B) * (hc_dim / 128) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sh_q8, static_cast<size_t>(max_B) * std::max(H, SI) * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_sh_xsc, static_cast<size_t>(max_B) * (std::max(H, SI) / 128) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_q8, static_cast<size_t>(max_B) * kTopK * EI * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_xsc, static_cast<size_t>(max_B) * kTopK * (EI / 128) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_out, static_cast<size_t>(kMaxSplitB) * n_heads * kMaxAttnSplits * head_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_lse, static_cast<size_t>(kMaxSplitB) * n_heads * kMaxAttnSplits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_qsa_out, static_cast<size_t>(max_B) * q_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_rot, static_cast<size_t>(max_B) * q_dim * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_qsa_q8, static_cast<size_t>(max_B) * q_dim * sizeof(int8_t)));
  CUDA_CHECK(cudaMalloc(&d_qsa_xsc, static_cast<size_t>(max_B) * (q_dim / 128) * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_block_out, static_cast<size_t>(max_B) * H * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_ffn_out_f32, static_cast<size_t>(max_B) * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_moe_sorted_bk, static_cast<size_t>(max_B) * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_moe_work, static_cast<size_t>(max_B) * kTopK * sizeof(MoeWorkItem)));
  CUDA_CHECK(cudaMalloc(&d_moe_n_work, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_router_logits, static_cast<size_t>(max_B) * E * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_top8_ids, static_cast<size_t>(max_B) * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_top8_w, static_cast<size_t>(max_B) * kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sh_sig, static_cast<size_t>(max_B) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sh_mid, static_cast<size_t>(max_B) * SI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid, static_cast<size_t>(max_B) * kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_exp_mid_rot, static_cast<size_t>(max_B) * kTopK * EI * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_all_top8, static_cast<size_t>(L) * kTopK * sizeof(int)));
  const int max_logits_B = std::max(10, max_spec_verify + 1);
  CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(max_logits_B) * V_pad * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_next_toks, static_cast<size_t>(max_logits_B) * sizeof(int)));
  float* d_next_conf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_next_conf, static_cast<size_t>(max_logits_B) * sizeof(float)));
  if (use_mtp) {
    CUDA_CHECK(cudaMalloc(&d_h_nextn, static_cast<size_t>(max_logits_B) * hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_h_a, static_cast<size_t>(hc_dim) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_h_b, static_cast<size_t>(hc_dim) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_eh_in, static_cast<size_t>(max_B) * hc * (2 * H) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mtp_res_hc, static_cast<size_t>(max_B) * hc_dim * sizeof(float)));
  }

  int* h_top8_pinned = nullptr;
  int* h_all_top8_pinned = nullptr;
  int* h_next_toks_pinned = nullptr;
  float* h_next_conf_pinned = nullptr;
  int* h_pos0_pinned = nullptr;
  int* d_pos0 = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_top8_pinned, static_cast<size_t>(max_B) * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&h_all_top8_pinned, static_cast<size_t>(L) * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&h_next_toks_pinned, static_cast<size_t>(max_logits_B) * sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&h_next_conf_pinned, static_cast<size_t>(max_logits_B) * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&h_pos0_pinned, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(int)));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // Zero-Extra-VRAM Progressive s0+s1 -> s2 Bit-Exact Pruned LM Head (only ~12 MB total scratch, saves 133 MB!)
  bool pruned_lm_ready = false;
  int pruned_lm_max_b = std::min(kPrunedLmMaxB, max_logits_B);
  float2* d_lm_norms = nullptr;
  float* d_lm_est1 = nullptr;
  PrunedLmProgScratch* d_lm_prog_scratch = nullptr;
  {
    size_t fv_chk = 0, tv_chk = 0;
    CUDA_CHECK(cudaMemGetInfo(&fv_chk, &tv_chk));
    size_t need_bytes = static_cast<size_t>(V) * sizeof(float2)
                      + static_cast<size_t>(pruned_lm_max_b) * V * sizeof(float)
                      + sizeof(PrunedLmProgScratch) + 32ULL * 1024ULL * 1024ULL;
    if (use_pruned_lm && H == 2048 && V >= 1024 && fv_chk > need_bytes) {
      CUDA_CHECK(cudaMalloc(&d_lm_norms, static_cast<size_t>(V) * sizeof(float2)));
      CUDA_CHECK(cudaMalloc(&d_lm_est1, static_cast<size_t>(pruned_lm_max_b) * V * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_lm_prog_scratch, sizeof(PrunedLmProgScratch)));
      PrunedLmProgBuildNormsKernel<<<(V + 3) / 4, 128, 0, stream>>>(
          sec_u16(60), sec_u8(61), sec_u8(62), sec_u8(63), lm_prefix, V, H, d_lm_norms);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      pruned_lm_ready = true;
    }
  }

  // CUDA Graph caches (eliminates ~900 WDDM/driver kernel launches per decode/MTP3 cycle!)
  struct FwdGraphPair {
    cudaGraphExec_t exec_l0 = nullptr;
    cudaGraphExec_t exec_rest = nullptr;
  };
  std::unordered_map<uint64_t, FwdGraphPair> fwd_graphs;
  std::unordered_map<uint64_t, cudaGraphExec_t> mtp_graphs;
  const int eff_mtp_lm_prefix = (mtp_lm_prefix > 0) ? mtp_lm_prefix : lm_prefix;

  // Tiny 4096-entry (~16 MB) direct-mapped hot token-embedding cache + Linux AIO batched miss reader!
  constexpr uint32_t kEmbCacheSlots = 4096;
  constexpr uint32_t kEmbCacheMask = kEmbCacheSlots - 1;
  std::vector<int> emb_cache_tags(kEmbCacheSlots, -1);
  std::vector<uint16_t> emb_cache_vals(static_cast<size_t>(kEmbCacheSlots) * H, 0);
  constexpr int kEmbAioQd = 64;
  uint8_t* h_emb_aio_buf = static_cast<uint8_t*>(harpq::platform::AlignedAlloc(kAlign, static_cast<size_t>(kEmbAioQd) * emb_row_bytes));
#ifdef __linux__
  aio_context_t emb_aio_ctx = 0;
  bool emb_aio_ready = (::syscall(SYS_io_setup, kEmbAioQd, &emb_aio_ctx) == 0);
  std::vector<struct iocb> emb_iocbs(kEmbAioQd);
  std::vector<struct iocb*> emb_iopt(kEmbAioQd);
  std::vector<struct io_event> emb_evs(kEmbAioQd);
#elif defined(_WIN32)
  harpq::platform::DirectFile fd_emb_win = harpq::platform::OpenDirectReadOnly(pack_dir + "/token_embd_f16.bin");
  HANDLE emb_win_iocp = harpq::platform::IsValidDirectFile(fd_emb_win)
                            ? ::CreateIoCompletionPort(fd_emb_win, nullptr, 0, 1)
                            : nullptr;
  bool emb_aio_ready = (emb_win_iocp != nullptr);
  std::vector<OVERLAPPED> emb_win_ovs(kEmbAioQd);
  std::vector<OVERLAPPED_ENTRY> emb_win_entries(kEmbAioQd);
#endif

  double prof_emb_ms = 0.0, prof_ple_wait_ms = 0.0, prof_gpu_ms = 0.0;
  double prof_df_draft_ms = 0.0, prof_df_commit_ms = 0.0;
  uint64_t prof_calls = 0, prof_df_calls = 0;

  auto reset_states = [&]() {
    CUDA_CHECK(cudaMemsetAsync(d_gdn_state, 0, static_cast<size_t>(n_lin) * gdn_state_layer_elems * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_gdn_conv, 0, static_cast<size_t>(n_lin) * gdn_conv_layer_elems * sizeof(float), stream));
    if (d_ple_conv_hist) {
      CUDA_CHECK(cudaMemsetAsync(d_ple_conv_hist, 0, static_cast<size_t>(ple_hist) * hc_dim * sizeof(float), stream));
    }
    if (use_dflash2) {
      size_t ring_bytes = static_cast<size_t>(df.n_layers) * df.ring_layer_elems * sizeof(__half);
      CUDA_CHECK(cudaMemsetAsync(df.d_k_ring, 0, ring_bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(df.d_v_ring, 0, ring_bytes, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };
  reset_states();

  // Helper: demand-read batch of token embeddings via batched Linux AIO O_DIRECT + tiny 16 MB hot token cache
  std::vector<std::pair<int, int>> emb_misses;
  emb_misses.reserve(64);
  auto load_emb_batch = [&](const int* tokens, int B) {
    auto te0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    emb_misses.clear();
    for (int b = 0; b < B; ++b) {
      int tid = tokens[b];
      uint32_t slot = static_cast<uint32_t>(tid) & kEmbCacheMask;
      uint16_t* dst = reinterpret_cast<uint16_t*>(h_emb_batch + static_cast<size_t>(b) * H);
      if (emb_cache_tags[slot] == tid) {
        std::memcpy(dst, emb_cache_vals.data() + static_cast<size_t>(slot) * H, static_cast<size_t>(H) * sizeof(uint16_t));
      } else {
        emb_misses.push_back({b, tid});
      }
    }
    size_t nm = emb_misses.size();
    if (nm > 0) {
#ifdef __linux__
      if (emb_aio_ready && nm > 1) {
        for (size_t base = 0; base < nm; base += kEmbAioQd) {
          size_t wave = std::min(static_cast<size_t>(kEmbAioQd), nm - base);
          for (size_t j = 0; j < wave; ++j) {
            struct iocb& cb = emb_iocbs[j];
            std::memset(&cb, 0, sizeof(cb));
            cb.aio_fildes = static_cast<uint32_t>(fd_emb);
            cb.aio_lio_opcode = IOCB_CMD_PREAD;
            cb.aio_buf = reinterpret_cast<uint64_t>(h_emb_aio_buf + j * emb_row_bytes);
            cb.aio_nbytes = emb_row_bytes;
            cb.aio_offset = static_cast<int64_t>(static_cast<uint64_t>(emb_misses[base + j].second) * emb_row_bytes);
            cb.aio_data = static_cast<uint64_t>(j);
            emb_iopt[j] = &cb;
          }
          size_t sub = 0;
          while (sub < wave) {
            long rc = ::syscall(SYS_io_submit, emb_aio_ctx, static_cast<long>(wave - sub), &emb_iopt[sub]);
            if (rc > 0) sub += static_cast<size_t>(rc);
            else if (rc < 0 && errno == EINTR) continue;
            else break;
          }
          size_t done = 0;
          while (done < sub) {
            long ne = ::syscall(SYS_io_getevents, emb_aio_ctx, 1L, static_cast<long>(sub - done), emb_evs.data(), nullptr);
            if (ne < 0) {
              if (errno == EINTR) continue;
              break;
            }
            for (long ei = 0; ei < ne; ++ei) {
              size_t j = static_cast<size_t>(emb_evs[ei].data);
              int b = emb_misses[base + j].first;
              int tid = emb_misses[base + j].second;
              uint8_t* rp = h_emb_aio_buf + j * emb_row_bytes;
              if (emb_evs[ei].res != static_cast<int64_t>(emb_row_bytes)) {
                harpq::platform::PreadExactOrExit(fd_emb, rp, emb_row_bytes, static_cast<uint64_t>(tid) * emb_row_bytes);
              }
              uint16_t* dst = reinterpret_cast<uint16_t*>(h_emb_batch + static_cast<size_t>(b) * H);
              std::memcpy(dst, rp, static_cast<size_t>(H) * sizeof(uint16_t));
              uint32_t slot = static_cast<uint32_t>(tid) & kEmbCacheMask;
              emb_cache_tags[slot] = tid;
              std::memcpy(emb_cache_vals.data() + static_cast<size_t>(slot) * H, rp, static_cast<size_t>(H) * sizeof(uint16_t));
            }
            done += static_cast<size_t>(ne);
          }
          for (size_t j = sub; j < wave; ++j) {
            int b = emb_misses[base + j].first;
            int tid = emb_misses[base + j].second;
            harpq::platform::PreadExactOrExit(fd_emb, h_emb_io, emb_row_bytes, static_cast<uint64_t>(tid) * emb_row_bytes);
            uint16_t* dst = reinterpret_cast<uint16_t*>(h_emb_batch + static_cast<size_t>(b) * H);
            std::memcpy(dst, h_emb_io, static_cast<size_t>(H) * sizeof(uint16_t));
            uint32_t slot = static_cast<uint32_t>(tid) & kEmbCacheMask;
            emb_cache_tags[slot] = tid;
            std::memcpy(emb_cache_vals.data() + static_cast<size_t>(slot) * H, h_emb_io, static_cast<size_t>(H) * sizeof(uint16_t));
          }
        }
      } else
#elif defined(_WIN32)
      if (emb_aio_ready && nm > 1) {
        for (size_t base = 0; base < nm; base += kEmbAioQd) {
          size_t wave = std::min(static_cast<size_t>(kEmbAioQd), nm - base);
          for (size_t j = 0; j < wave; ++j) {
            OVERLAPPED& ov = emb_win_ovs[j];
            std::memset(&ov, 0, sizeof(ov));
            uint64_t off = static_cast<uint64_t>(emb_misses[base + j].second) * emb_row_bytes;
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            BOOL ok = ::ReadFile(
                fd_emb_win,
                h_emb_aio_buf + j * emb_row_bytes,
                static_cast<DWORD>(emb_row_bytes),
                nullptr,
                &ov);
            if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
              std::fprintf(stderr, "EMB Win32 ReadFile async failed (err=%lu)\n",
                           static_cast<unsigned long>(::GetLastError()));
              std::exit(1);
            }
          }
          size_t done = 0;
          while (done < wave) {
            ULONG got = 0;
            BOOL gok = ::GetQueuedCompletionStatusEx(
                emb_win_iocp,
                emb_win_entries.data(),
                static_cast<ULONG>(wave - done),
                &got,
                INFINITE,
                FALSE);
            if (!gok || got == 0) {
              std::fprintf(stderr, "EMB GetQueuedCompletionStatusEx failed (err=%lu)\n",
                           static_cast<unsigned long>(::GetLastError()));
              std::exit(1);
            }
            for (ULONG ei = 0; ei < got; ++ei) {
              size_t j = static_cast<size_t>(emb_win_entries[ei].lpOverlapped - emb_win_ovs.data());
              int b = emb_misses[base + j].first;
              int tid = emb_misses[base + j].second;
              uint8_t* rp = h_emb_aio_buf + j * emb_row_bytes;
              if (emb_win_entries[ei].dwNumberOfBytesTransferred != static_cast<DWORD>(emb_row_bytes)) {
                harpq::platform::PreadExactOrExit(fd_emb, rp, emb_row_bytes, static_cast<uint64_t>(tid) * emb_row_bytes);
              }
              uint16_t* dst = reinterpret_cast<uint16_t*>(h_emb_batch + static_cast<size_t>(b) * H);
              std::memcpy(dst, rp, static_cast<size_t>(H) * sizeof(uint16_t));
              uint32_t slot = static_cast<uint32_t>(tid) & kEmbCacheMask;
              emb_cache_tags[slot] = tid;
              std::memcpy(emb_cache_vals.data() + static_cast<size_t>(slot) * H, rp, static_cast<size_t>(H) * sizeof(uint16_t));
            }
            done += static_cast<size_t>(got);
          }
        }
      } else
#endif
      {
        for (const auto& mv : emb_misses) {
          int b = mv.first;
          int tid = mv.second;
          uint32_t slot = static_cast<uint32_t>(tid) & kEmbCacheMask;
          uint16_t* dst = reinterpret_cast<uint16_t*>(h_emb_batch + static_cast<size_t>(b) * H);
          if (emb_cache_tags[slot] == tid) {
            std::memcpy(dst, emb_cache_vals.data() + static_cast<size_t>(slot) * H, static_cast<size_t>(H) * sizeof(uint16_t));
          } else {
            harpq::platform::PreadExactOrExit(fd_emb, h_emb_io, emb_row_bytes, static_cast<uint64_t>(tid) * emb_row_bytes);
            std::memcpy(dst, h_emb_io, static_cast<size_t>(H) * sizeof(uint16_t));
            emb_cache_tags[slot] = tid;
            std::memcpy(emb_cache_vals.data() + static_cast<size_t>(slot) * H, h_emb_io, static_cast<size_t>(H) * sizeof(uint16_t));
          }
        }
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_emb, h_emb_batch, static_cast<size_t>(B) * H * sizeof(__half),
                               cudaMemcpyHostToDevice, stream));
    if (profile_decode) {
      prof_emb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
    }
  };

  auto set_device_pos0 = [&](int pos0) {
    *h_pos0_pinned = pos0;
    CUDA_CHECK(cudaMemcpyAsync(d_pos0, h_pos0_pinned, sizeof(int), cudaMemcpyHostToDevice, stream));
  };

  // Helper: Run Hyper-Connection Pre-Mix on res_hc [B, hc, H] -> d_cur [B, H], optional d_inject [B, hc]
  // Uses sm_89 INT8 Tensor Core MMA for B >= 16 (14x faster prefill!) and 8-warp/row 16B int4 for B <= 8!
  auto run_hc_mix = [&](const float* res_in, const float* w_norm,
                        const uint16_t* di_sc, const int8_t* di_q8,
                        const uint16_t* up_sc, const int8_t* up_q8,
                        int B, bool has_inject, bool norm_already_in_xn = false) {
    if (!norm_already_in_xn) {
      HcGroupedRmsNormF32ToF16Kernel<<<dim3(B, hc), 256, 0, stream>>>(res_in, w_norm, d_xn, hc, H, th.rms_eps);
    }
    int r_di = lr + (has_inject ? hc : 0);
    float inv_hc = 1.0f / static_cast<float>(hc);
    if (B >= 16) {
      QuantizeF16ToQ8_128Kernel<<<dim3(hc_dim / 128, B), 32, 0, stream>>>(d_xn, d_hc_q8, d_hc_xsc, hc_dim);
      Q8_128MmaI8SmallRGemmKernel<1><<<dim3((B + 31) / 32, (r_di + 31) / 32), 128, 0, stream>>>(
          di_q8, di_sc, d_hc_q8, d_hc_xsc, d_lo_silu, has_inject ? d_inject : nullptr, nullptr,
          B, r_di, hc_dim, lr, inv_hc);
      QuantizeF16ToQ8_128Kernel<<<dim3(lr / 128, B), 32, 0, stream>>>(d_lo_silu, d_hc_q8, d_hc_xsc, lr);
      if (lr == 256) {
        Q8_128MmaI8HcUpGateMeanKernel<<<dim3((B + 63) / 64, (H + 63) / 64), 128, 0, stream>>>(
            up_q8, up_sc, d_hc_q8, d_hc_xsc, d_xn, d_cur, B, hc, H);
      } else {
        Q8_128MmaI8GemmKernel<0><<<dim3((B + 63) / 64, (hc_dim + 63) / 64), 128, 0, stream>>>(
            up_q8, up_sc, d_hc_q8, d_hc_xsc, d_hc_gate, nullptr, nullptr,
            B, hc_dim, lr, lr, 1.0f);
        HcGateMeanKernel<<<dim3(B, (H + 255) / 256), 256, 0, stream>>>(d_xn, d_hc_gate, d_cur, hc, H);
      }
    } else if ((hc_dim % 512) == 0) {
      QuantizeF16ToQ8_128Kernel<<<dim3(hc_dim / 128, B), 32, 0, stream>>>(d_xn, d_hc_q8, d_hc_xsc, hc_dim);
      HcDownInjectSilu8WarpDp4aTile8Kernel<<<dim3(r_di, (B + 7) / 8), 256, 0, stream>>>(
          di_q8, di_sc, d_hc_q8, d_hc_xsc, d_lo_silu, has_inject ? d_inject : nullptr, B, r_di, hc_dim, lr, inv_hc);
      if (lr == 256) {
        QuantizeF16ToQ8_128Kernel<<<dim3(lr / 128, B), 32, 0, stream>>>(d_lo_silu, d_hc_q8, d_hc_xsc, lr);
        HcUpGateMeanDp4aTile8Kernel<<<dim3((H + 7) / 8, (B + 7) / 8), 128, 0, stream>>>(
            up_q8, up_sc, d_hc_q8, d_hc_xsc, d_xn, d_cur, B, hc, H);
      } else {
        HcUpGateMeanTile8Kernel<<<dim3((H + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(
            up_q8, up_sc, d_lo_silu, d_xn, d_cur, B, hc, H, lr);
      }
    } else if (B <= 8) {
      HcDownInjectSilu8WarpTile4Kernel<<<dim3(r_di, (B + 3) / 4), 256, 0, stream>>>(
          di_q8, di_sc, d_xn, d_lo_silu, has_inject ? d_inject : nullptr, B, r_di, hc_dim, lr, inv_hc);
      if (B == 1) {
        HcUpGateMeanKernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(up_q8, up_sc, d_lo_silu, d_xn, d_cur, hc, H, lr);
      } else {
        HcUpGateMeanTile8Kernel<<<dim3((H + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(up_q8, up_sc, d_lo_silu, d_xn, d_cur, B, hc, H, lr);
      }
    } else {
      HcDownInjectSiluTile8Kernel<<<dim3((r_di + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(
          di_q8, di_sc, d_xn, d_lo_silu, has_inject ? d_inject : nullptr, B, r_di, hc_dim, lr, inv_hc);
      HcUpGateMeanTile8Kernel<<<dim3((H + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(up_q8, up_sc, d_lo_silu, d_xn, d_cur, B, hc, H, lr);
    }
  };

  // Helper: Run QSA block (100% CUDA-Graph-safe with FIXED grid for B<=8 via Q8_128 indexer + parallel Top-512
  // + sm_89 Tensor Core GQA-8 Q8_0 FlashAttention!)
  const float qsa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  auto run_qsa_layer = [&](int B, int sparse_flag, int prefill_max_nv,
                           const SymmetricGemvDeviceView& q_view, const SymmetricGemvDeviceView& o_view, int q_pref,
                           const __half* w_k, const __half* w_v,
                           const __half* w_iq, const __half* w_ik,
                           const float* q_nw, const float* k_nw,
                           const float* iq_nw, const float* ik_nw,
                           uint8_t* kc_q8, uint8_t* vc_q8,
                           float* idx_raw_ring, int8_t* idx_pool_q8, float* idx_pool_sc) {
    // 1. Q projection (HQSP0001: G77 sm_89 INT8 Tensor Core when B >= 16, else exact FP16 fused GEMV/MultiToken!)
    if (B >= 16) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_rot_q8, d_rot_xsc, nullptr, u16(d_qsa_qfull), B, q_view, q_pref, stream));
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), B, H, H, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_qsa_qfull), B, q_view, q_pref, stream));
    }
    // 2. K, V, Indexer K (FP16 Tensor Core when B >= 16, 8-warp GEMV when B <= 8!)
    LaunchFp16Gemm<__half>(w_k, d_cur, d_qsa_k, B, kv_dim, H, stream);
    LaunchFp16Gemm<__half>(w_v, d_cur, d_qsa_v, B, kv_dim, H, stream);
    LaunchFp16Gemm<__half>(w_ik, d_cur, d_idx_kraw, B, idx_head_dim, H, stream);

    // 3. Always update indexer raw ring & build newly completed Q8_128 4-token pools (fixed grid for CUDA Graph!)
    QsaIdxStoreRawKernel<<<B, idx_head_dim, 0, stream>>>(d_idx_kraw, idx_raw_ring, d_pos0, kIdxRawRingSz);
    QsaIdxBuildPoolsQ8Kernel<<<(B + 3) / 4 + 1, idx_head_dim, 0, stream>>>(
        idx_raw_ring, ik_nw, idx_pool_q8, idx_pool_sc, d_pos0, B, kIdxRawRingSz, rope_dims, th.rms_eps, th.rope_theta);

    // 4. QK-norm + NeoX partial IMRoPE + Compressed KV store (q8_0 | k8v4 | q4_0 | k4v2 | rht2)
    LaunchQsaPrepWriteKv(kv_quant_id, d_qsa_qfull, d_qsa_k, d_qsa_v, q_nw, k_nw, d_qsa_q, d_qsa_gate,
                         kc_q8, vc_q8, n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, th.rms_eps, th.rope_theta, B, stream);

    // 5. Sparse indexer selection (only when sparse_flag != 0, i.e., visible pools > idx_top_pools = 512!)
    const int* sel_ptr = nullptr;
    if (sparse_flag != 0) {
      LaunchFp16Gemm<__half>(w_iq, d_cur, d_idx_q, B, idx_n_heads * idx_head_dim, H, stream);
      QsaIdxQNormRopeQ8Kernel<<<dim3(idx_n_heads, B), idx_head_dim, 0, stream>>>(
          d_idx_q, iq_nw, d_idx_q_q8, d_idx_q_sc, idx_n_heads, rope_dims, d_pos0, th.rms_eps, th.rope_theta);
      if (B <= 16 && B <= kMaxHistB) {
        // Fixed-grid parallel __dp4a scoring + exact parallel radix Top-512 (128 CTAs for B=1 -> 100% SMs!)
        int n_ctas = (B == 1) ? 128 : kTop512Ctas;
        QsaIdxScoreAndHistQ8Kernel<<<dim3(n_ctas, B), 256, 0, stream>>>(
            d_idx_q_q8, d_idx_q_sc, idx_pool_q8, idx_pool_sc, d_idx_scores, d_top512_hist, d_pos0, max_pools, idx_top_pools);
        QsaTop512FindBinKernel<<<B, 256, 0, stream>>>(
            d_top512_hist, d_top512_fhist, d_top512_meta, d_idx_sel, d_pos0, idx_top_pools);
        QsaTop512GatherKernel<<<dim3(n_ctas, B), 256, 0, stream>>>(
            d_idx_scores, d_top512_meta, d_idx_sel, d_top512_cidx, d_top512_ckey, d_top512_fhist, max_pools, idx_top_pools);
        QsaTop512FinishTiesKernel<<<B, 256, 0, stream>>>(
            d_idx_scores, d_top512_meta, d_idx_sel, d_top512_cidx, d_top512_ckey, d_top512_fhist, max_pools, idx_top_pools);
      } else {
        // Prefill (B > 16): sub-batched INT8 Tensor Core Indexer GEMM + 2-pass float4 Histogram Top-512!
        int score_nv = (prefill_max_nv > 0) ? prefill_max_nv : max_pools;
        for (int b0 = 0; b0 < B; b0 += kScoreSubB) {
          int bsub = std::min(kScoreSubB, B - b0);
          QsaIdxScorePoolsMmaI8Kernel<<<dim3((bsub + 31) / 32, (score_nv + 63) / 64), 256, 0, stream>>>(
              d_idx_q_q8, d_idx_q_sc, idx_pool_q8, idx_pool_sc, d_idx_scores, bsub, b0, d_pos0, max_pools);
          QsaTop512PrefillHistKernel<<<bsub, 256, 0, stream>>>(
              d_idx_scores, d_idx_sel + static_cast<size_t>(b0) * idx_top_pools, b0, d_pos0, max_pools, idx_top_pools);
        }
      }
      sel_ptr = d_idx_sel;
    }

    // 6. Tensor Core GQA-8 Compressed-KV Flash-Attention + Sigmoid output gate + O projection (HQSP0001)!
    if (B >= 16) {
      LaunchQsaMmaAttn(kv_quant_id, d_qsa_q, kc_q8, vc_q8, sel_ptr, d_qsa_gate, d_qsa_out, nullptr, nullptr,
                       n_heads, n_kv_heads, 1, d_pos0, idx_top_pools, qsa_scale, B, stream);
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_qsa_out), d_signs, d_qsa_q8, d_qsa_xsc, B, q_dim, q_dim, true, stream));
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_qsa_q8, d_qsa_xsc, nullptr, u16(d_block_out), B, o_view, q_pref, stream));
    } else {
      int n_splits = (B == 1) ? 32 : ((B <= 4) ? 16 : 8);
      LaunchQsaMmaAttn(kv_quant_id, d_qsa_q, kc_q8, vc_q8, sel_ptr, nullptr, nullptr, d_part_out, d_part_lse,
                       n_heads, n_kv_heads, n_splits, d_pos0, idx_top_pools, qsa_scale, B, stream);
      QsaSplitKReduceGateFlexRht128F16Kernel<<<dim3(n_heads, B), head_dim, 0, stream>>>(
          d_part_out, d_part_lse, d_qsa_gate, d_signs, d_qsa_rot, n_heads, n_splits);
      CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_qsa_rot), nullptr, u16(d_block_out), B, o_view, q_pref, stream));
    }
  };

  // Token history (for PLE n-gram hashing & prompt/gen n-gram lookup)
  std::vector<int> hist_tokens;
  hist_tokens.reserve(static_cast<size_t>(max_seq));

  const size_t hc_di_sc_l = static_cast<size_t>(lr + hc) * (hc_dim / 128);
  const size_t hc_di_q8_l = static_cast<size_t>(lr + hc) * hc_dim;
  const size_t hc_up_sc_l = static_cast<size_t>(hc_dim) * (lr / 128);
  const size_t hc_up_q8_l = static_cast<size_t>(hc_dim) * lr;
  const size_t sh_g_sc_l  = static_cast<size_t>(SI) * (H / 128);
  const size_t sh_g_q8_l  = static_cast<size_t>(SI) * H;
  const size_t sh_d_sc_l  = static_cast<size_t>(H) * (SI / 128);
  const size_t sh_d_q8_l  = static_cast<size_t>(H) * SI;

  // Emit single layer `l` onto `stream` (100% CUDA-Graph-safe when !mgr.IsPaged()!)
  auto emit_layer = [&](int l, int B, int sparse_flag, int prefill_max_nv, bool record_snaps, bool& xn_ready) {
    run_hc_mix(d_res_hc,
               sec_f32(2) + static_cast<size_t>(l) * hc_dim,
               sec_u16(26) + l * hc_di_sc_l, sec_i8(27) + l * hc_di_q8_l,
               sec_u16(30) + l * hc_up_sc_l, sec_i8(31) + l * hc_up_q8_l,
               B, true, xn_ready);

    if (use_dflash2 && df_tap_idx[l] >= 0) {
      DFlashCopyAuxTapKernel<<<B, 256, 0, stream>>>(d_cur, df.d_aux, df.n_taps, df_tap_idx[l], H);
    }

    int li = layer_lin_idx[l];
    if (li >= 0) {
      if (B >= 16) {
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_rot_q8, d_rot_xsc, nullptr, u16(d_qkvz), B, gdn_qkvz_views[li], trunk_prefix, stream));
      } else {
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), B, H, H, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_qkvz), B, gdn_qkvz_views[li], trunk_prefix, stream));
      }
      LaunchFp16Gemm<float>(sec_f16(9) + static_cast<size_t>(li) * 2 * H_v * H, d_cur, d_ba, B, 2 * H_v, H, stream);

      float* c_st = d_gdn_conv + static_cast<size_t>(li) * gdn_conv_layer_elems;
      float* c_sn = record_snaps ? (d_gdn_conv_snaps + static_cast<size_t>(li) * max_spec_verify * gdn_conv_layer_elems) : nullptr;
      if (B >= 16 && !record_snaps) {
        GdnConv1dSiluParallelKernel<<<dim3((conv_dim + 255) / 256, (B + 7) / 8), 256, 0, stream>>>(
            d_qkvz, sec_f32(5) + static_cast<size_t>(li) * conv_dim * 4, c_st, d_gdn_conv_out, B, conv_dim, qkvz_dim);
        GdnConv1dUpdateStateKernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
            d_qkvz, c_st, B, conv_dim, qkvz_dim);
      } else {
        GdnConv1dSiluKernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
            d_qkvz, sec_f32(5) + static_cast<size_t>(li) * conv_dim * 4, c_st, d_gdn_conv_out, c_sn, B, conv_dim, qkvz_dim);
      }

      float* s_st = d_gdn_state + static_cast<size_t>(li) * gdn_state_layer_elems;
      float* s_sn = record_snaps ? (d_gdn_state_snaps + static_cast<size_t>(li) * max_spec_verify * gdn_state_layer_elems) : nullptr;
      if (use_wy_gdn && d_gdn_wy_W != nullptr && B >= kGdnWyChunk && !record_snaps && H_v == 32 && ssm_d == 128) {
        int n_ch = (B + kGdnWyChunk - 1) / kGdnWyChunk;
        GdnWyPrepKernel<<<dim3(n_ch, H_v), 128, 0, stream>>>(
            d_gdn_conv_out, d_ba,
            sec_f32(6) + static_cast<size_t>(li) * H_v,
            sec_f32(7) + static_cast<size_t>(li) * H_v,
            d_gdn_wy_W, d_gdn_wy_U, d_gdn_wy_Qg, d_gdn_wy_KT, d_gdn_wy_M, d_gdn_wy_gend,
            B, H_k, H_v, conv_dim, th.rms_eps);
        GdnWyScanKernel<<<dim3(H_v, 4), 128, 0, stream>>>(
            d_gdn_wy_W, d_gdn_wy_U, d_gdn_wy_Qg, d_gdn_wy_KT, d_gdn_wy_M, d_gdn_wy_gend,
            s_st, d_gdn_attn, B, H_v, n_ch);
      } else {
        GatedDeltaNetFusedKernel<<<dim3(H_v, 1, 8), dim3(32, 4), 0, stream>>>(
            d_gdn_conv_out, d_ba,
            sec_f32(6) + static_cast<size_t>(li) * H_v,
            sec_f32(7) + static_cast<size_t>(li) * H_v,
            s_st, d_gdn_attn, s_sn, B, H_k, H_v, conv_dim, th.rms_eps);
      }

      if (B >= 16) {
        GdnNormSigmoidGateF16Kernel<<<dim3(B, H_v), 128, 0, stream>>>(
            d_gdn_attn, d_qkvz, sec_f32(8) + static_cast<size_t>(li) * ssm_d, d_gdn_norm_out,
            H_v, conv_dim, qkvz_dim, th.rms_eps);
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_gdn_norm_out), d_signs, d_gdn_norm_q8, d_gdn_norm_xsc, B, val_dim, val_dim, true, stream));
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_gdn_norm_q8, d_gdn_norm_xsc, nullptr, u16(d_block_out), B, gdn_out_views[li], trunk_prefix, stream));
      } else {
        GdnNormSigmoidGateRht128F16Kernel<<<dim3(B, H_v), 128, 0, stream>>>(
            d_gdn_attn, d_qkvz, sec_f32(8) + static_cast<size_t>(li) * ssm_d, d_signs, d_gdn_norm_rot,
            H_v, conv_dim, qkvz_dim, th.rms_eps);
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_gdn_norm_rot), nullptr, u16(d_block_out), B, gdn_out_views[li], trunk_prefix, stream));
      }
    } else {
      int fi = layer_full_idx[l];
      run_qsa_layer(B, sparse_flag, prefill_max_nv, qsa_q_views[fi], qsa_o_views[fi], trunk_prefix,
                    sec_f16(14) + static_cast<size_t>(fi) * kv_dim * H,
                    sec_f16(15) + static_cast<size_t>(fi) * kv_dim * H,
                    sec_f16(16) + static_cast<size_t>(fi) * idx_n_heads * idx_head_dim * H,
                    sec_f16(17) + static_cast<size_t>(fi) * idx_head_dim * H,
                    sec_f32(10) + static_cast<size_t>(fi) * head_dim,
                    sec_f32(11) + static_cast<size_t>(fi) * head_dim,
                    sec_f32(12) + static_cast<size_t>(fi) * idx_head_dim,
                    sec_f32(13) + static_cast<size_t>(fi) * idx_head_dim,
                    k_vmm.LayerPtr<uint8_t>(fi),
                    v_vmm.LayerPtr<uint8_t>(fi),
                    d_idx_k_raw + static_cast<size_t>(fi) * kIdxRawRingSz * idx_head_dim,
                    idx_q8_vmm.LayerPtr<int8_t>(fi),
                    idx_sc_vmm.LayerPtr<float>(fi));
    }

    HcCombineAndGroupedRmsNormF32ToF16Kernel<<<dim3(B, hc), 256, 0, stream>>>(
        d_res_hc, d_block_out, d_inject, sec_f32(3) + static_cast<size_t>(l) * hc_dim, d_xn, hc, H, th.rms_eps);

    run_hc_mix(d_res_hc,
               sec_f32(3) + static_cast<size_t>(l) * hc_dim,
               sec_u16(28) + l * hc_di_sc_l, sec_i8(29) + l * hc_di_q8_l,
               sec_u16(32) + l * hc_up_sc_l, sec_i8(33) + l * hc_up_q8_l,
               B, true, true);

    int* ids_dst = (mgr.IsProg() && B == 1) ? (d_all_top8 + l * kTopK) : d_top8_ids;
    LaunchFp16Gemm<float>(sec_f16(18) + static_cast<size_t>(l) * E * H, d_cur, d_router_logits, B, E, H, stream);
    Qwen4RouterTopKAndShGateKernel<<<B, 256, 0, stream>>>(
        d_cur, d_router_logits,
        sec_f16(19) + static_cast<size_t>(l) * H,
        ids_dst, d_top8_w, d_sh_sig, H, E, th.expert_weights_scale);

    if (mgr.IsPaged()) {
      CUDA_CHECK(cudaMemcpyAsync(h_top8_pinned, ids_dst, static_cast<size_t>(B) * kTopK * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      mgr.EnsureBatchPaged(l * E, h_top8_pinned, B * kTopK, stream);
    }

    if (B >= 64) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, stream));
      int max_w = std::min(B * kTopK, E + (B * kTopK) / 32 + 1);
      MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(ids_dst, B, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 32);
      MoeGroupedGateUpSiluMmaI8Tile32Kernel<<<dim3((EI + 31) / 32, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, B, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc,
                                          static_cast<uint64_t>(B) * kTopK, EI, EI, true, stream));
      CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(B) * H * sizeof(float), stream));
      MoeGroupedDownMmaI8Tile32Kernel<<<dim3((H + 63) / 64, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, B, H, EI);
      CastF32ToF16Kernel<<<(B * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, B * H);
    } else if (B >= 16) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, stream));
      int max_w = std::min(B * kTopK, E + (B * kTopK) / 16 + 1);
      MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(ids_dst, B, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 16);
      MoeGroupedGateUpSiluMmaI8Kernel<<<dim3((EI + 31) / 32, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, B, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc,
                                          static_cast<uint64_t>(B) * kTopK, EI, EI, true, stream));
      CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(B) * H * sizeof(float), stream));
      MoeGroupedDownMmaI8Kernel<<<dim3((H + 63) / 64, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, B, H, EI);
      CastF32ToF16Kernel<<<(B * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, B * H);
    } else if (B >= 2 && (H % 512 == 0) && (EI % 512 == 0)) {
      // Grouped expert deduplication + hardware __dp4a for ALL speculative verify batches B = 2..15!
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, B, H, H, true, stream));
      int max_w = std::min(B * kTopK, E + (B * kTopK) / 8 + 1);
      MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(ids_dst, B, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 8);
      MoeGroupedGateUpSiluTile8Dp4aKernel<<<dim3((EI + 3) / 4, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, B, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc,
                                          static_cast<uint64_t>(B) * kTopK, EI, EI, true, stream));
      CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(B) * H * sizeof(float), stream));
      MoeGroupedDownTile8Dp4aKernel<<<dim3((H + 3) / 4, max_w), 128, 0, stream>>>(
          mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, B, H, EI);
      CastF32ToF16Kernel<<<(B * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, B * H);
    } else if (B == 1 && (H % 512 == 0) && (EI % 512 == 0)) {
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, 1, H, H, true, stream));
      MoeBatchTop8GateUpSiluDp4aKernel<<<dim3((EI + 3) / 4, kTopK), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_rot_q8, d_rot_xsc, d_exp_mid, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc,
                                          static_cast<uint64_t>(kTopK), EI, EI, true, stream));
      MoeBatchTop8DownDp4aKernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_block_out, H, EI);
    } else {
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), B, H, H, true, stream));
      MoeBatchTop8GateUpSiluF16Kernel<<<dim3((EI + 3) / 4, kTopK, B), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_rot, d_exp_mid, EI, H);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_exp_mid), d_signs, u16(d_exp_mid_rot),
                                           static_cast<uint64_t>(B) * kTopK, EI, EI, true, stream));
      MoeBatchTop8DownF16Kernel<<<dim3((H + 3) / 4, B), 128, 0, stream>>>(
          mgr.d_table, l * E, ids_dst, d_top8_w, d_exp_mid_rot, d_block_out, H, EI);
    }

    if (B >= 16) {
      QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, B), 32, 0, stream>>>(d_cur, d_sh_q8, d_sh_xsc, H);
      Q8_128FusedGateUpSiluMmaI8Kernel<<<dim3((B + 63) / 64, (SI + 31) / 32), 128, 0, stream>>>(
          sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l,
          sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l,
          d_sh_q8, d_sh_xsc, d_sh_mid, B, SI, H);
      QuantizeF16ToQ8_128Kernel<<<dim3(SI / 128, B), 32, 0, stream>>>(d_sh_mid, d_sh_q8, d_sh_xsc, SI);
      Q8_128MmaI8GemmKernel<2><<<dim3((B + 63) / 64, (H + 63) / 64), 128, 0, stream>>>(
          sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l,
          d_sh_q8, d_sh_xsc, d_block_out, nullptr, d_sh_sig, B, H, SI, 0, 1.0f);
    } else if ((H % 512 == 0) && (SI % 512 == 0)) {
      QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, B), 32, 0, stream>>>(d_cur, d_sh_q8, d_sh_xsc, H);
      Q8_128FusedGateUpSilu4WarpDp4aTile8Kernel<<<dim3(SI, (B + 7) / 8), 128, 0, stream>>>(
          sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l,
          sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l,
          d_sh_q8, d_sh_xsc, d_sh_mid, B, SI, H);
      QuantizeF16ToQ8_128Kernel<<<dim3(SI / 128, B), 32, 0, stream>>>(d_sh_mid, d_sh_q8, d_sh_xsc, SI);
      Q8_128SharedDownGatedAccumDp4aTile8Kernel<<<dim3((H + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(
          sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l,
          d_sh_q8, d_sh_xsc, d_sh_sig, d_block_out, B, H, SI);
    } else if (B <= 8) {
      Q8_128FusedGateUpSilu4WarpTile4Kernel<<<dim3(SI, (B + 3) / 4), 128, 0, stream>>>(
          sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l,
          sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l,
          d_cur, d_sh_mid, B, SI, H);
      Q8_128SharedDownGatedAccumTile4I4Kernel<<<dim3((H + 3) / 4, (B + 3) / 4), 128, 0, stream>>>(
          sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l,
          d_sh_mid, d_sh_sig, d_block_out, B, H, SI);
    } else {
      Q8_128FusedGateUpSiluTile8Kernel<<<dim3((SI + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(
          sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l,
          sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l,
          d_cur, d_sh_mid, B, SI, H);
      Q8_128SharedDownGatedAccumTile8Kernel<<<dim3((H + 3) / 4, (B + 7) / 8), 128, 0, stream>>>(
          sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l,
          d_sh_mid, d_sh_sig, d_block_out, B, H, SI);
    }

    if (l + 1 < L && (l + 1) != th.ple_layer_id) {
      HcCombineAndGroupedRmsNormF32ToF16Kernel<<<dim3(B, hc), 256, 0, stream>>>(
          d_res_hc, d_block_out, d_inject, sec_f32(2) + static_cast<size_t>(l + 1) * hc_dim, d_xn, hc, H, th.rms_eps);
      xn_ready = true;
    } else {
      HcCombineKernel<<<dim3(B, hc), 256, 0, stream>>>(d_res_hc, d_block_out, d_inject, hc, H);
      xn_ready = false;
    }
  };

  auto emit_ple_gpu = [&](int B, bool record_snaps) {
    LaunchFp16Gemm<float>(sec_f16(20), d_ple_emb, d_ple_k, B, hc_dim, H, stream);
    LaunchFp16Gemm<float>(sec_f16(21), d_ple_emb, d_ple_v, B, H, H, stream);
    PleGateAndNormKernel<<<dim3(B, hc), 256, 0, stream>>>(
        d_ple_k, d_ple_v, d_res_hc, sec_f32(22), sec_f32(23), sec_f32(24),
        d_ple_gated, d_ple_cin, hc, H, th.rms_eps);
    PleDilatedConvAndAddKernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        d_res_hc, d_ple_gated, d_ple_cin, sec_f32(25), d_ple_conv_hist,
        record_snaps ? d_ple_hist_snaps : nullptr, B, hc_dim,
        static_cast<int>(th.ple_conv_kernel), static_cast<int>(th.ple_ngram_size));
  };

  auto run_pruned_lm_head = [&](int B, bool need_conf) {
    const uint32_t* lm_s0_u32 = reinterpret_cast<const uint32_t*>(sec_u8(61));
    const uint32_t* lm_s1_u32 = (lm_prefix >= 2) ? reinterpret_cast<const uint32_t*>(sec_u8(62)) : nullptr;
    const uint32_t* lm_s2_u32 = (lm_prefix >= 3) ? reinterpret_cast<const uint32_t*>(sec_u8(63)) : nullptr;
    int base_pref = (lm_prefix >= 2) ? 2 : 1;
    PrunedLmProgPrepXKernel<<<B, 256, 0, stream>>>(d_rot, d_lm_prog_scratch, H);
    if (B == 1) {
      PrunedLmProgP2Kernel<1><<<kPrunedLmCtas, 256, 0, stream>>>(
          sec_u16(60), lm_s0_u32, lm_s1_u32, base_pref, 1, V, H, d_lm_prog_scratch, d_lm_est1);
    } else if (B <= 10) {
      PrunedLmProgP2Kernel<10><<<kPrunedLmCtas, 256, 0, stream>>>(
          sec_u16(60), lm_s0_u32, lm_s1_u32, base_pref, B, V, H, d_lm_prog_scratch, d_lm_est1);
    } else {
      PrunedLmProgP2Kernel<kPrunedLmMaxB><<<kPrunedLmCtas, 256, 0, stream>>>(
          sec_u16(60), lm_s0_u32, lm_s1_u32, base_pref, B, V, H, d_lm_prog_scratch, d_lm_est1);
    }
    PrunedLmProgSeedExactKernel<<<B, 256, 0, stream>>>(
        d_rot, sec_u16(60), lm_s0_u32, lm_s1_u32, lm_s2_u32, lm_prefix, H, d_lm_prog_scratch);
    PrunedLmProgFilterFinishKernel<<<dim3(kPrunedLmCtas, B), 256, 0, stream>>>(
        d_rot, d_lm_est1, d_lm_norms, sec_u16(60), lm_s0_u32, lm_s1_u32, lm_s2_u32, lm_prefix, V, H, d_lm_prog_scratch);
    PrunedLmProgFinalizeKernel<<<B, 32, 0, stream>>>(d_lm_prog_scratch, d_next_toks, need_conf ? d_next_conf : nullptr);
  };

  auto emit_tail = [&](int B, int logits_count, bool save_h_nextn, bool need_full_logits = false) {
    if (mgr.IsProg() && B == 1) {
      CUDA_CHECK(cudaMemcpyAsync(h_all_top8_pinned, d_all_top8, L * kTopK * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }
    if (logits_count > 0) {
      int off_b = B - logits_count;
      const float* res_tail = d_res_hc + static_cast<size_t>(off_b) * hc_dim;
      if (save_h_nextn && use_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(d_h_nextn, res_tail, static_cast<size_t>(logits_count) * hc_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
      run_hc_mix(res_tail, sec_f32(4),
                 sec_u16(34), sec_i8(35), sec_u16(36), sec_i8(37),
                 logits_count, false);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), logits_count, H, H, true, stream));
      if (pruned_lm_ready && !need_full_logits && logits_count <= pruned_lm_max_b) {
        run_pruned_lm_head(logits_count, false);
      } else {
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            cu16(d_rot), nullptr, u16(d_logits), logits_count, lm_view, lm_prefix, stream));
        ArgmaxBatchF16Kernel<<<logits_count, 256, 0, stream>>>(d_logits, V, d_next_toks);
      }
      CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, logits_count * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
    }
  };

  // Core forward pass over B tokens starting at pos0.
  // Automatically uses 2-stage CUDA Graph capture (Graph_L0 + Graph_L1_39) for B <= 10 on non-paged modes!
  auto forward_batch = [&](const int* tokens, int B, int pos0, int logits_count,
                           bool save_h_nextn, bool record_snaps,
                           int ple_buf_idx = 0, bool ple_already_started = false,
                           const int* next_ple_toks = nullptr, int next_ple_B = 0, int next_ple_pos0 = 0,
                           const std::vector<int>* ple_hist_src = nullptr,
                           bool need_full_logits = false) {
    const std::vector<int>& hsrc = ple_hist_src ? *ple_hist_src : hist_tokens;
    ensure_kv_capacity(pos0 + B + 16);
    int max_nv = (pos0 + B) / 4;
    int sparse_flag = (max_nv > idx_top_pools) ? 1 : 0;

    load_emb_batch(tokens, B);
    set_device_pos0(pos0);

    bool has_ple = (th.ple_layer_id >= 0 && th.ple_n_heads > 0);
    if (has_ple && !ple_already_started) {
      ple_reader.StartAsync(tokens, B, pos0, hsrc, reinterpret_cast<uint16_t*>(h_ple_batch[ple_buf_idx]));
    }

    bool can_graph = use_cuda_graph && !mgr.IsPaged() && (B <= 10) && (logits_count > 0) && (next_ple_toks == nullptr);
    if (can_graph) {
      // Single fixed-grid CUDA Graph covers ALL sparse context lengths from 2K to 450K with ZERO recapture!
      uint64_t gkey = static_cast<uint64_t>(B)
                    | (static_cast<uint64_t>(logits_count) << 8)
                    | (static_cast<uint64_t>(save_h_nextn ? 1 : 0) << 16)
                    | (static_cast<uint64_t>(record_snaps ? 1 : 0) << 17)
                    | (static_cast<uint64_t>(need_full_logits ? 1 : 0) << 18)
                    | (static_cast<uint64_t>(sparse_flag) << 20);
      auto it = fwd_graphs.find(gkey);
      if (it == fwd_graphs.end()) {
        FwdGraphPair pair{};
        int split_l = has_ple ? static_cast<int>(th.ple_layer_id) : 0;
        if (split_l > 0) {
          CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          HcInitFromEmbdKernel<<<dim3(B, hc), 256, 0, stream>>>(d_emb, d_res_hc, hc, H);
          bool xn_r = false;
          for (int l = 0; l < split_l; ++l) emit_layer(l, B, sparse_flag, 0, record_snaps, xn_r);
          cudaGraph_t g0 = nullptr;
          CUDA_CHECK(cudaStreamEndCapture(stream, &g0));
          CUDA_CHECK(cudaGraphInstantiate(&pair.exec_l0, g0, nullptr, nullptr, 0));
          CUDA_CHECK(cudaGraphDestroy(g0));
        }
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool xn_r = false;
        if (split_l == 0) {
          HcInitFromEmbdKernel<<<dim3(B, hc), 256, 0, stream>>>(d_emb, d_res_hc, hc, H);
        }
        if (has_ple) emit_ple_gpu(B, record_snaps);
        for (int l = split_l; l < L; ++l) emit_layer(l, B, sparse_flag, 0, record_snaps, xn_r);
        emit_tail(B, logits_count, save_h_nextn, need_full_logits);
        cudaGraph_t g1 = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &g1));
        CUDA_CHECK(cudaGraphInstantiate(&pair.exec_rest, g1, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g1));
        it = fwd_graphs.emplace(gkey, pair).first;
      }

      auto tg0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (it->second.exec_l0 != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(it->second.exec_l0, stream));
      }
      if (has_ple) {
        auto tp0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ple_reader.WaitAsync();
        if (profile_decode) {
          prof_ple_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_batch[ple_buf_idx], static_cast<size_t>(B) * H * sizeof(__half),
                                   cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaGraphLaunch(it->second.exec_rest, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (profile_decode) {
        prof_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        prof_calls++;
      }
      if (mgr.IsProg() && B == 1) {
        mgr.ObserveAndPromoteProg(h_all_top8_pinned, L, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      return;
    }

    // Non-graphed path (prefill B=512 or paged modes)
    HcInitFromEmbdKernel<<<dim3(B, hc), 256, 0, stream>>>(d_emb, d_res_hc, hc, H);
    bool xn_ready = false;
    for (int l = 0; l < L; ++l) {
      if (has_ple && l == th.ple_layer_id) {
        xn_ready = false;
        auto tp0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ple_reader.WaitAsync();
        if (profile_decode) {
          prof_ple_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_batch[ple_buf_idx], static_cast<size_t>(B) * H * sizeof(__half),
                                   cudaMemcpyHostToDevice, stream));
        if (next_ple_toks != nullptr && next_ple_B > 0) {
          ple_reader.StartAsync(next_ple_toks, next_ple_B, next_ple_pos0, hsrc,
                                reinterpret_cast<uint16_t*>(h_ple_batch[1 - ple_buf_idx]));
        }
        emit_ple_gpu(B, record_snaps);
      }
      emit_layer(l, B, sparse_flag, max_nv, record_snaps, xn_ready);
    }
    if (has_ple && next_ple_toks == nullptr) ple_reader.WaitAsync();
    emit_tail(B, logits_count, save_h_nextn, need_full_logits);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (mgr.IsProg() && B == 1) {
      mgr.ObserveAndPromoteProg(h_all_top8_pinned, L, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  };

  // Single-launch speculative snapshot restore (replaces 61 separate cudaMemcpyAsync calls on WDDM!)
  auto restore_snapshot = [&](int snap_idx) {
    RestoreSpecSnapsKernel<<<n_lin * 4 + 1, 256, 0, stream>>>(
        d_gdn_state, d_gdn_state_snaps,
        d_gdn_conv, d_gdn_conv_snaps,
        d_ple_conv_hist, d_ple_hist_snaps,
        n_lin, max_spec_verify, snap_idx,
        gdn_state_layer_elems, gdn_conv_layer_elems,
        static_cast<size_t>(ple_hist) * hc_dim);
  };

  // Single native blk.40 MTP draft step returning (next_token, top8_peak_confidence) (CUDA-Graph-accelerated!)
  auto mtp_step = [&](int tok, int pos, const float* d_h_in, float* d_h_out, bool need_next_tok) -> std::pair<int, float> {
    auto mf32 = [&](int idx) { return reinterpret_cast<const float*>(d_mtp_secs[idx]); };
    auto mf16 = [&](int idx) { return reinterpret_cast<const __half*>(d_mtp_secs[idx]); };
    auto mu16 = [&](int idx) { return reinterpret_cast<const uint16_t*>(d_mtp_secs[idx]); };
    auto mi8  = [&](int idx) { return reinterpret_cast<const int8_t*>(d_mtp_secs[idx]); };

    int max_nv = (pos + 1) / 4;
    int sparse_flag = (max_nv > idx_top_pools) ? 1 : 0;
    ensure_kv_capacity(pos + 16);

    load_emb_batch(&tok, 1);
    set_device_pos0(pos);

    auto emit_mtp = [&]() {
      MtpPrepEhInputKernel<<<1, 256, 0, stream>>>(d_emb, d_h_in, mf32(0), mf32(1), d_mtp_eh_in, hc, H, mh.rms_eps);
      LaunchQ8Gemm<float>(mi8(16), mu16(15), d_mtp_eh_in, d_mtp_res_hc, hc, H, 2 * H, 1.0f, stream);
      run_hc_mix(d_mtp_res_hc, mf32(3), mu16(21), mi8(22), mu16(23), mi8(24), 1, true);
      run_qsa_layer(1, sparse_flag, 0, mtp_q_view, mtp_o_view, 2,
                    mf16(9), mf16(10), mf16(11), mf16(12),
                    mf32(5), mf32(6), mf32(7), mf32(8),
                    mtp_k_vmm.LayerPtr<uint8_t>(0), mtp_v_vmm.LayerPtr<uint8_t>(0), d_mtp_idx_raw,
                    mtp_idx_q8_vmm.LayerPtr<int8_t>(0), mtp_idx_sc_vmm.LayerPtr<float>(0));
      HcCombineAndGroupedRmsNormF32ToF16Kernel<<<dim3(1, hc), 256, 0, stream>>>(
          d_mtp_res_hc, d_block_out, d_inject, mf32(4), d_xn, hc, H, mh.rms_eps);
      run_hc_mix(d_mtp_res_hc, mf32(4), mu16(25), mi8(26), mu16(27), mi8(28), 1, true, true);
      LaunchFp16Gemm<float>(mf16(13), d_cur, d_router_logits, 1, E, H, stream);
      Qwen4RouterTopKAndShGateKernel<<<1, 256, 0, stream>>>(d_cur, d_router_logits, mf16(14), d_top8_ids, d_top8_w, d_sh_sig, H, E, th.expert_weights_scale);
      if ((H % 512 == 0) && (EI % 512 == 0)) {
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, 1, H, H, true, stream));
        MoeBatchTop8GateUpSiluDp4aKernel<<<dim3((EI + 3) / 4, kTopK), 128, 0, stream>>>(
            d_mtp_exp_table, 0, d_top8_ids, d_rot_q8, d_rot_xsc, d_exp_mid, EI, H);
        CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc, kTopK, EI, EI, true, stream));
        MoeBatchTop8DownDp4aKernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            d_mtp_exp_table, 0, d_top8_ids, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_block_out, H, EI);
      } else {
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), 1, H, H, true, stream));
        MoeBatchTop8GateUpSiluF16Kernel<<<dim3((EI + 3) / 4, kTopK, 1), 128, 0, stream>>>(
            d_mtp_exp_table, 0, d_top8_ids, d_rot, d_exp_mid, EI, H);
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_exp_mid), d_signs, u16(d_exp_mid_rot), kTopK, EI, EI, true, stream));
        MoeBatchTop8DownF16Kernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            d_mtp_exp_table, 0, d_top8_ids, d_top8_w, d_exp_mid_rot, d_block_out, H, EI);
      }
      if ((H % 512 == 0) && (SI % 512 == 0)) {
        QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, 1), 32, 0, stream>>>(d_cur, d_sh_q8, d_sh_xsc, H);
        Q8_128FusedGateUpSilu4WarpDp4aTile8Kernel<<<dim3(SI, 1), 128, 0, stream>>>(
            mi8(30), mu16(29), mi8(32), mu16(31), d_sh_q8, d_sh_xsc, d_sh_mid, 1, SI, H);
        QuantizeF16ToQ8_128Kernel<<<dim3(SI / 128, 1), 32, 0, stream>>>(d_sh_mid, d_sh_q8, d_sh_xsc, SI);
        Q8_128SharedDownGatedAccumDp4aTile8Kernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            mi8(34), mu16(33), d_sh_q8, d_sh_xsc, d_sh_sig, d_block_out, 1, H, SI);
      } else {
        Q8_128FusedGateUpSiluKernel<<<dim3((SI + 3) / 4, 1), 128, 0, stream>>>(
            mi8(30), mu16(29), mi8(32), mu16(31), d_cur, d_sh_mid, SI, H);
        Q8_128SharedDownGatedAccumKernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            mi8(34), mu16(33), d_sh_mid, d_sh_sig, d_block_out, H, SI);
      }
      HcCombineKernel<<<dim3(1, hc), 256, 0, stream>>>(d_mtp_res_hc, d_block_out, d_inject, hc, H);
      if (d_h_out) {
        CUDA_CHECK(cudaMemcpyAsync(d_h_out, d_mtp_res_hc, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      if (need_next_tok) {
        run_hc_mix(d_mtp_res_hc, mf32(2), mu16(17), mi8(18), mu16(19), mi8(20), 1, false);
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), 1, H, H, true, stream));
        if (pruned_lm_ready && eff_mtp_lm_prefix == lm_prefix) {
          run_pruned_lm_head(1, true);
        } else {
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_logits), 1, lm_view, eff_mtp_lm_prefix, stream));
          ArgmaxAndConfF16Kernel<<<1, 256, 0, stream>>>(d_logits, V, d_next_toks, d_next_conf);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_next_conf_pinned, d_next_conf, sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
    };

    if (use_cuda_graph) {
      int in_tag = (d_h_in == d_h_nextn) ? 0 : ((d_h_in == d_mtp_h_a) ? 1 : 2);
      int out_tag = (d_h_out == nullptr) ? 0 : ((d_h_out == d_mtp_h_a) ? 1 : 2);
      uint64_t mkey = static_cast<uint64_t>(in_tag) | (static_cast<uint64_t>(out_tag) << 4)
                    | (static_cast<uint64_t>(need_next_tok ? 1 : 0) << 8)
                    | (static_cast<uint64_t>(sparse_flag) << 12);
      auto it = mtp_graphs.find(mkey);
      if (it == mtp_graphs.end()) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        emit_mtp();
        cudaGraph_t mg = nullptr;
        cudaGraphExec_t mexec = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &mg));
        CUDA_CHECK(cudaGraphInstantiate(&mexec, mg, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(mg));
        it = mtp_graphs.emplace(mkey, mexec).first;
      }
      CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    } else {
      emit_mtp();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return need_next_tok ? std::make_pair(h_next_toks_pinned[0], h_next_conf_pinned[0]) : std::make_pair(0, 0.0f);
  };

  // Ultra-fast batched MTP KV priming: populates d_mtp_k_cache, d_mtp_v_cache, and d_mtp_idx_pool
  auto mtp_prime_batch = [&](const int* toks, int pos0, const float* d_h_batch, int count) {
    if (!use_mtp || count <= 0) return;
    auto mf32 = [&](int idx) { return reinterpret_cast<const float*>(d_mtp_secs[idx]); };
    auto mf16 = [&](int idx) { return reinterpret_cast<const __half*>(d_mtp_secs[idx]); };
    auto mu16 = [&](int idx) { return reinterpret_cast<const uint16_t*>(d_mtp_secs[idx]); };
    auto mi8  = [&](int idx) { return reinterpret_cast<const int8_t*>(d_mtp_secs[idx]); };

    ensure_kv_capacity(pos0 + count + 16);
    load_emb_batch(toks, count);
    set_device_pos0(pos0);
    MtpPrepEhInputBatchKernel<<<count, 256, 0, stream>>>(d_emb, d_h_batch, mf32(0), mf32(1), d_mtp_eh_in, hc, H, mh.rms_eps);
    LaunchQ8Gemm<float>(mi8(16), mu16(15), d_mtp_eh_in, d_mtp_res_hc, count * hc, H, 2 * H, 1.0f, stream);
    run_hc_mix(d_mtp_res_hc, mf32(3), mu16(21), mi8(22), mu16(23), mi8(24), count, true);
    LaunchFp16Gemm<__half>(mf16(9), d_cur, d_qsa_k, count, kv_dim, H, stream);
    LaunchFp16Gemm<__half>(mf16(10), d_cur, d_qsa_v, count, kv_dim, H, stream);
    LaunchFp16Gemm<__half>(mf16(12), d_cur, d_idx_kraw, count, idx_head_dim, H, stream);
    QsaIdxStoreRawKernel<<<count, idx_head_dim, 0, stream>>>(d_idx_kraw, d_mtp_idx_raw, d_pos0, kIdxRawRingSz);
    QsaIdxBuildPoolsQ8Kernel<<<(count + 3) / 4 + 1, idx_head_dim, 0, stream>>>(
        d_mtp_idx_raw, mf32(8), mtp_idx_q8_vmm.LayerPtr<int8_t>(0), mtp_idx_sc_vmm.LayerPtr<float>(0),
        d_pos0, count, kIdxRawRingSz, rope_dims, mh.rms_eps, mh.rope_theta);
    LaunchQsaWriteKvOnly(kv_quant_id, d_qsa_k, d_qsa_v, mf32(6),
                         mtp_k_vmm.LayerPtr<uint8_t>(0), mtp_v_vmm.LayerPtr<uint8_t>(0),
                         n_kv_heads, head_dim, rope_dims, d_pos0, mh.rms_eps, mh.rope_theta, count, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  // DFlash2 helper 1: Project newly committed target aux features into DFlash2 sliding-window KV ring!
  auto dflash2_commit_ctx = [&](int pos0, int count, int aux_off) {
    if (!use_dflash2 || count <= 0) return;
    auto tc0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const __half* aux_src = df.d_aux + static_cast<size_t>(aux_off) * df.n_taps * H;
    const int fc_C = df.n_taps * H;
    QuantizeF16ToQ8_128Kernel<<<dim3(fc_C / 128, count), 32, 0, stream>>>(aux_src, df.d_df_q8, df.d_df_xsc, fc_C);
    if (count >= 16) {
      Q8_128MmaI8GemmKernel<3><<<dim3((count + 63) / 64, (H + 63) / 64), 128, 0, stream>>>(
          df.fc_q8, df.fc_sc, df.d_df_q8, df.d_df_xsc, df.d_ctx_fc, nullptr, nullptr, count, H, fc_C, 0, 1.0f);
    } else {
      DFlashQ8GemmDp4aTile8Kernel<__half><<<dim3((H + 3) / 4, (count + 7) / 8), 128, 0, stream>>>(
          df.fc_q8, df.fc_sc, df.d_df_q8, df.d_df_xsc, df.d_ctx_fc, count, H, fc_C);
    }
    DFlashRmsNormF16Kernel<<<count, 256, 0, stream>>>(df.d_ctx_fc, df.hidden_norm_w, df.d_ctx_h, H, df.rms_eps);
    for (int dl = 0; dl < df.n_layers; ++dl) {
      LaunchFp16Gemm<__half>(df.layers[dl].k_proj, df.d_ctx_h, df.d_ctx_k, count, df.kv_dim, H, stream);
      LaunchFp16Gemm<__half>(df.layers[dl].v_proj, df.d_ctx_h, df.d_ctx_v, count, df.kv_dim, H, stream);
      DFlashCtxKvWriteRingKernel<<<dim3(df.n_kv_heads, count), df.head_dim, 0, stream>>>(
          df.d_ctx_k, df.d_ctx_v, df.layers[dl].k_norm,
          df.LayerKRing(dl), df.LayerVRing(dl),
          df.n_kv_heads, df.head_dim, df.sliding_window, pos0, df.rms_eps, df.rope_theta);
    }
    if (profile_decode) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      prof_df_commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    }
  };

  // DFlash2 helper 2: 1-pass parallel 7-token block-diffusion draft (captured in ONE single CUDA Graph!)
  auto dflash2_draft = [&](int cur_tok, int pos, int want_k, int* drafts_out) {
    auto td0 = profile_decode ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int blk = df.block_size;
    const int n_slots = blk - 1;
    load_emb_batch(&cur_tok, 1);
    set_device_pos0(pos);
    *df.h_anchor_tok = cur_tok;
    CUDA_CHECK(cudaMemcpyAsync(df.d_anchor_tok, df.h_anchor_tok, sizeof(int), cudaMemcpyHostToDevice, stream));

    auto emit_df_draft = [&]() {
      DFlashInitBlockInputNormKernel<<<blk, 256, 0, stream>>>(
          d_emb, df.d_mask_emb, df.layers[0].input_ln, df.d_blk_res, df.d_blk_hnorm, H, df.rms_eps);
      for (int dl = 0; dl < df.n_layers; ++dl) {
        const auto& lw = df.layers[dl];
        LaunchFp16Gemm<float>(lw.attn_conv_proj, df.d_blk_hnorm, df.d_blk_coeff, blk, 4 * df.num_groups, H, stream);
        DFlashGroupedConvPrepareKernel<<<blk, 256, 0, stream>>>(
            df.d_blk_hnorm, lw.attn_conv_base, df.d_blk_coeff, df.d_blk_hin, H, blk, df.conv_group_size);
        QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, stream>>>(df.d_blk_hin, df.d_df_q8, df.d_df_xsc, H);
        DFlashQ8GemmDp4aTile8Kernel<__half><<<dim3((df.q_dim + 3) / 4, 1), 128, 0, stream>>>(
            lw.q_q8, lw.q_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_q, blk, df.q_dim, H);
        LaunchFp16Gemm<__half>(lw.k_proj, df.d_blk_hin, df.d_blk_k, blk, df.kv_dim, H, stream);
        LaunchFp16Gemm<__half>(lw.v_proj, df.d_blk_hin, df.d_blk_v, blk, df.kv_dim, H, stream);
        DFlashQkNormRopeBlockKernel<<<dim3(df.n_heads + df.n_kv_heads, blk), df.head_dim, 0, stream>>>(
            df.d_blk_q, df.d_blk_k, lw.q_norm, lw.k_norm,
            df.n_heads, df.n_kv_heads, df.head_dim, d_pos0, df.rms_eps, df.rope_theta);
        DFlashBlockNonCausalAttnKernel<<<dim3(df.n_heads, blk), 128, 0, stream>>>(
            df.d_blk_q, df.d_blk_k, df.d_blk_v, df.LayerKRing(dl), df.LayerVRing(dl),
            df.d_blk_aout, df.n_heads, df.n_kv_heads, blk, df.sliding_window, d_pos0, df.attn_scale);
        QuantizeF16ToQ8_128Kernel<<<dim3(df.q_dim / 128, blk), 32, 0, stream>>>(df.d_blk_aout, df.d_df_q8, df.d_df_xsc, df.q_dim);
        DFlashQ8GemmDp4aTile8Kernel<__half><<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            lw.o_q8, lw.o_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_sub, blk, H, df.q_dim);
        DFlashConvFinishAddRmsNormKernel<<<blk, 256, 0, stream>>>(
            df.d_blk_sub, lw.attn_conv_base, df.d_blk_coeff, lw.post_ln,
            df.d_blk_res, df.d_blk_hnorm, H, blk, df.conv_group_size, df.rms_eps);

        LaunchFp16Gemm<float>(lw.mlp_conv_proj, df.d_blk_hnorm, df.d_blk_coeff, blk, 4 * df.num_groups, H, stream);
        DFlashGroupedConvPrepareKernel<<<blk, 256, 0, stream>>>(
            df.d_blk_hnorm, lw.mlp_conv_base, df.d_blk_coeff, df.d_blk_hin, H, blk, df.conv_group_size);
        QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, blk), 32, 0, stream>>>(df.d_blk_hin, df.d_df_q8, df.d_df_xsc, H);
        DFlashQ8FusedGateUpSiluDp4aTile8Kernel<<<dim3((df.inter + 3) / 4, 1), 128, 0, stream>>>(
            lw.gate_q8, lw.gate_sc, lw.up_q8, lw.up_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_mlp_mid, blk, df.inter, H);
        QuantizeF16ToQ8_128Kernel<<<dim3(df.inter / 128, blk), 32, 0, stream>>>(df.d_blk_mlp_mid, df.d_df_q8, df.d_df_xsc, df.inter);
        DFlashQ8GemmDp4aTile8Kernel<__half><<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(
            lw.down_q8, lw.down_sc, df.d_df_q8, df.d_df_xsc, df.d_blk_sub, blk, H, df.inter);
        const float* next_ln = (dl + 1 < df.n_layers) ? df.layers[dl + 1].input_ln : df.final_norm_w;
        DFlashConvFinishAddRmsNormKernel<<<blk, 256, 0, stream>>>(
            df.d_blk_sub, lw.mlp_conv_base, df.d_blk_coeff, next_ln,
            df.d_blk_res, df.d_blk_hnorm, H, blk, df.conv_group_size, df.rms_eps);
      }
      // Target lm_head Top-16 unary candidates on masked rows 1..blk-1 (n_slots = 7)!
      const __half* pred_h = df.d_blk_hnorm + static_cast<size_t>(H);
      CUDA_CHECK(LaunchRht128InputBatchF16(cu16(pred_h), d_signs, u16(d_rot), n_slots, H, H, true, stream));
      if (pruned_lm_ready && n_slots <= pruned_lm_max_b) {
        const uint32_t* lm_s0_u32 = reinterpret_cast<const uint32_t*>(sec_u8(61));
        const uint32_t* lm_s1_u32 = (lm_prefix >= 2) ? reinterpret_cast<const uint32_t*>(sec_u8(62)) : nullptr;
        const uint32_t* lm_s2_u32 = (lm_prefix >= 3) ? reinterpret_cast<const uint32_t*>(sec_u8(63)) : nullptr;
        int base_pref = (lm_prefix >= 2) ? 2 : 1;
        PrunedLmProgPrepXKernel<<<n_slots, 256, 0, stream>>>(d_rot, d_lm_prog_scratch, H);
        PrunedLmProgP2Kernel<10><<<kPrunedLmCtas, 256, 0, stream>>>(
            sec_u16(60), lm_s0_u32, lm_s1_u32, base_pref, n_slots, V, H, d_lm_prog_scratch, d_lm_est1);
        PrunedLmProgSeedExactKernel<<<n_slots, 256, 0, stream>>>(
            d_rot, sec_u16(60), lm_s0_u32, lm_s1_u32, lm_s2_u32, lm_prefix, H, d_lm_prog_scratch);
        PrunedLmProgTop16FilterKernel<<<dim3(kPrunedLmCtas, n_slots), 256, 0, stream>>>(
            d_rot, d_lm_est1, d_lm_norms, sec_u16(60), lm_s0_u32, lm_s1_u32, lm_s2_u32, lm_prefix, V, H, d_lm_prog_scratch);
        PrunedLmProgTop16FinalizeKernel<<<n_slots, 256, 0, stream>>>(
            d_lm_prog_scratch, df.d_sel_cids, df.d_sel_ulogs);
      } else {
        CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(
            cu16(d_rot), nullptr, u16(d_logits), n_slots, lm_view, lm_prefix, stream));
        Top16BatchF16Kernel<<<n_slots, 256, 0, stream>>>(d_logits, V, df.d_sel_cids, df.d_sel_ulogs);
      }
      LaunchFp16Gemm<float>(df.sel_hidden_proj, pred_h, df.d_sel_hp, n_slots, df.sel_rank, H, stream);
      DFlashCandidateSelectorWalkKernel<<<1, 256, 0, stream>>>(
          df.d_sel_cids, df.d_sel_ulogs, df.d_sel_hp, df.sel_pred_cb, df.sel_succ_cb,
          df.d_anchor_tok, df.d_drafts, n_slots, df.sel_top_k, df.sel_rank);
      CUDA_CHECK(cudaMemcpyAsync(df.h_drafts, df.d_drafts, n_slots * sizeof(int), cudaMemcpyDeviceToHost, stream));
    };

    if (use_cuda_graph) {
      if (df.draft_graph == nullptr) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        emit_df_draft();
        cudaGraph_t dg = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &dg));
        CUDA_CHECK(cudaGraphInstantiate(&df.draft_graph, dg, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(dg));
      }
      CUDA_CHECK(cudaGraphLaunch(df.draft_graph, stream));
    } else {
      emit_df_draft();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int out_k = std::min(want_k, n_slots);
    for (int k = 0; k < out_k; ++k) drafts_out[k] = df.h_drafts[k];
    if (profile_decode) {
      prof_df_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      prof_df_calls++;
    }
  };

  // Chunked prefill helper (double-buffered PLE prefetch + batched blk.40 MTP / DFlash2 KV priming!)
  float* d_prev_h_tail = nullptr;
  if (use_mtp) CUDA_CHECK(cudaMalloc(&d_prev_h_tail, static_cast<size_t>(hc_dim) * sizeof(float)));

  auto prefill_prompt = [&](const std::vector<int>& prompt, bool need_final_logits, bool need_full_logits = false) -> int {
    hist_tokens.clear();
    reset_states();
    int n = static_cast<int>(prompt.size());
    int pos = 0;
    int prev_last_pos = -1;
    int cur_ple_buf = 0;
    bool next_ple_started = false;
    for (int i = 0; i < n; i += prefill_chunk) {
      int nb = std::min(prefill_chunk, n - i);
      bool last = (i + nb == n);
      const int* next_toks = last ? nullptr : (prompt.data() + i + nb);
      int next_nb = last ? 0 : std::min(prefill_chunk, n - (i + nb));
      forward_batch(prompt.data() + i, nb, pos, (last && need_final_logits) ? 1 : 0, last && use_mtp, false,
                    cur_ple_buf, next_ple_started, next_toks, next_nb, pos + nb, &prompt,
                    last && need_full_logits);
      if (use_mtp) {
        // Batched MTP KV prime for (prompt[t+1], h[t]) at MTP position t (~1000x faster than B=1!)
        if (prev_last_pos >= 0) {
          mtp_prime_batch(&prompt[i], prev_last_pos, d_prev_h_tail, 1);
        }
        if (nb > 1) {
          mtp_prime_batch(prompt.data() + i + 1, pos, d_res_hc, nb - 1);
        }
        if (!last) {
          CUDA_CHECK(cudaMemcpyAsync(d_prev_h_tail, d_res_hc + static_cast<size_t>(nb - 1) * hc_dim,
                                     static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          prev_last_pos = pos + nb - 1;
        }
        if (last) CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      if (use_dflash2) {
        int keep_start = std::max(pos, n - df.sliding_window);
        if (keep_start < pos + nb) {
          dflash2_commit_ctx(keep_start, (pos + nb) - keep_start, keep_start - pos);
          if (last) CUDA_CHECK(cudaStreamSynchronize(stream));
        }
      }
      cur_ple_buf = 1 - cur_ple_buf;
      next_ple_started = !last;
      pos += nb;
    }
    hist_tokens.assign(prompt.begin(), prompt.end());
    return need_final_logits ? h_next_toks_pinned[0] : 0;
  };

  size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double boot_vram_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double boot_rss_gb = harpq::platform::ReadPeakRssGb();
  double boot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_boot0).count();

  // ========================== SERVE STDIO MODE (OLLAMA / vLLM SERVER) ==========================
  if (serve_stdio) {
    std::printf("{\"event\":\"ready\",\"runtime\":\"harpq_run_qwen4\",\"mode\":\"%s\","
                "\"cold_boot_ms\":%.3f,\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f,\"max_seq\":%d}\n",
                mode.c_str(), boot_ms, boot_vram_gb, boot_rss_gb, max_seq);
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
        std::printf("{\"event\":\"error\",\"id\":\"%s\",\"error\":\"prompt exceeds max_seq\"}\n", req_id.c_str());
        std::fflush(stdout);
        continue;
      }
      mgr.stats.Reset();
      ple_reader.odirect_bytes.store(0);
      ple_reader.row_reads.store(0);
      ple_reader.cache_hits.store(0);
      ple_reader.dedup_hits.store(0);
      auto emit_trace = [&](const char* phase, int trace_pos, int trace_tok,
                            const char* drafter_name, int n_dr, int n_ac) {
        int ex_ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (d_top8_ids && h_top8_pinned) {
          CUDA_CHECK(cudaMemcpyAsync(h_top8_pinned, d_top8_ids, static_cast<size_t>(kTopK) * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          for (int ei = 0; ei < std::min(kTopK, 8); ++ei) ex_ids[ei] = h_top8_pinned[ei];
        }
        size_t kv_b = k_vmm.CommittedTotalBytes() + v_vmm.CommittedTotalBytes()
                    + idx_q8_vmm.CommittedTotalBytes() + idx_sc_vmm.CommittedTotalBytes()
                    + mtp_k_vmm.CommittedTotalBytes() + mtp_v_vmm.CommittedTotalBytes()
                    + mtp_idx_q8_vmm.CommittedTotalBytes() + mtp_idx_sc_vmm.CommittedTotalBytes();
        int kv_slabs = kv_grow ? std::max(1, (trace_pos + kv_grow_slab - 1) / kv_grow_slab)
                               : std::max(1, (max_seq + kv_grow_slab - 1) / kv_grow_slab);
        double hit_pct = (mgr.stats.total_activations > 0)
                             ? (100.0 * static_cast<double>(mgr.stats.vram_hits) / static_cast<double>(mgr.stats.total_activations))
                             : 100.0;
        std::printf(
            "{\"event\":\"trace\",\"id\":\"%s\",\"phase\":\"%s\",\"pos\":%d,\"max_seq\":%d,"
            "\"token_id\":%d,\"drafter\":\"%s\",\"n_draft\":%d,\"n_acc\":%d,"
            "\"experts\":[%d,%d,%d,%d,%d,%d,%d,%d],"
            "\"ple_odirect_mb\":%.4f,\"ple_rows\":%llu,\"ple_cache_hits\":%llu,\"ple_dedup_hits\":%llu,"
            "\"ssd_mb\":%.4f,\"evictions\":%llu,\"vram_hit_pct\":%.2f,\"crc_ok\":%llu,"
            "\"kv_mb\":%.2f,\"kv_slabs\":%d}\n",
            req_id.c_str(), phase, trace_pos, max_seq, trace_tok, drafter_name, n_dr, n_ac,
            ex_ids[0], ex_ids[1], ex_ids[2], ex_ids[3], ex_ids[4], ex_ids[5], ex_ids[6], ex_ids[7],
            static_cast<double>(ple_reader.odirect_bytes.load()) / 1e6,
            static_cast<unsigned long long>(ple_reader.row_reads.load()),
            static_cast<unsigned long long>(ple_reader.cache_hits.load()),
            static_cast<unsigned long long>(ple_reader.dedup_hits.load()),
            static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e6,
            static_cast<unsigned long long>(mgr.stats.evictions),
            hit_pct,
            static_cast<unsigned long long>(mgr.stats.crc32c_verified.load()),
            static_cast<double>(kv_b) / (1024.0 * 1024.0),
            kv_slabs);
        std::fflush(stdout);
      };
      auto rt0 = std::chrono::steady_clock::now();
      int cur_tok = prefill_prompt(req_prompt, true);
      int pos = static_cast<int>(req_prompt.size());
      double req_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();
      emit_trace("prefill", pos, cur_tok, use_dflash2 ? "dflash2" : (use_mtp ? "mtp" : "base"), 0, 0);

      mgr.stats.Reset();
      uint64_t req_spec_proposed = 0, req_spec_accepted = 0;
      int trace_pass_idx = 0;
      auto rd0 = std::chrono::steady_clock::now();
      std::string finish_reason = "length";
      int emitted = 0;
      if (req_max_tokens > 0) {
        if (stop_set.count(cur_tok)) {
          finish_reason = "stop";
        } else {
          std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n", req_id.c_str(), cur_tok, emitted);
          std::fflush(stdout);
          emitted++;
          NgramDrafter sng;
          if (ngram_lookup) sng.IndexUpTo(hist_tokens, 2);
          double s_ema_ng = 2.5, s_ema_mtp = 2.5;
          int s_ng_probe = 0;
          bool has_ple_tbl_srv = (th.ple_layer_id >= 0 && th.ple_n_heads > 0);
          while (emitted < req_max_tokens && pos < max_seq - 1) {
            if (!use_mtp && !use_dflash2 && !ngram_lookup) {
              forward_batch(&cur_tok, 1, pos, 1, false, false);
              hist_tokens.push_back(cur_tok);
              pos++;
              cur_tok = h_next_toks_pinned[0];
              if (stop_set.count(cur_tok)) {
                finish_reason = "stop";
                break;
              }
              std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n", req_id.c_str(), cur_tok, emitted);
              std::fflush(stdout);
              emitted++;
              if ((trace_pass_idx++ & 3) == 0) emit_trace("decode", pos, cur_tok, "base", 0, 0);
              continue;
            }
            int drafts[8];
            int n_draft = 0;
            bool drafted_by_mtp = false;
            bool drafted_by_df = false;
            bool ple_prefetched = false;
            int v_toks[10];
            v_toks[0] = cur_tok;
            int rem_toks = std::min(req_max_tokens - emitted - 1, max_seq - pos - 2);
            if (ngram_lookup && rem_toks > 0) {
              hist_tokens.push_back(cur_tok);
              int ng_k = sng.Draft(hist_tokens, std::min(ngram_max, rem_toks), drafts);
              hist_tokens.pop_back();
              bool take_ng = (!use_mtp && !use_dflash2 && ng_k > 0) ||
                             (use_dflash2
                                  ? ((ng_k >= 6) || (ng_k >= 4 && s_ema_ng >= s_ema_mtp * 0.90) || (ng_k >= 2 && s_ng_probe >= 24))
                                  : ((ng_k >= 4) || (ng_k >= 2 && (s_ema_ng >= s_ema_mtp * 0.85 || s_ng_probe >= 16))));
              if (take_ng) n_draft = ng_k;
            }
            if (n_draft == 0 && use_dflash2 && rem_toks > 0) {
              int want_k = std::min(df.block_size - 1, rem_toks);
              if (want_k > 0) {
                dflash2_draft(cur_tok, pos, want_k, drafts);
                n_draft = want_k;
                drafted_by_df = true;
              }
            }
            if (n_draft == 0 && use_mtp && rem_toks > 0) {
              int want_k = std::min(mtp_steps, rem_toks);
              if (want_k > 0) {
                int t_in = cur_tok;
                const float* h_in = d_h_nextn;
                float* h_out = d_mtp_h_a;
                for (int k = 0; k < want_k; ++k) {
                  if (has_ple_tbl_srv) {
                    ple_reader.StartAsync(&v_toks[k], 1, pos + k, hist_tokens,
                                          reinterpret_cast<uint16_t*>(h_ple_batch[0] + static_cast<size_t>(k) * H));
                  }
                  auto [dtok, conf] = mtp_step(t_in, (pos - 1) + k, h_in, h_out, true);
                  if (has_ple_tbl_srv) ple_reader.WaitAsync();
                  drafts[n_draft++] = dtok;
                  v_toks[1 + k] = dtok;
                  hist_tokens.push_back(v_toks[k]);
                  t_in = dtok;
                  h_in = h_out;
                  h_out = (h_out == d_mtp_h_a) ? d_mtp_h_b : d_mtp_h_a;
                  if (mtp_adaptive && mtp_tau > 0.0f && k + 1 < want_k && conf < mtp_tau) break;
                }
                if (has_ple_tbl_srv) {
                  ple_reader.StartAsync(&v_toks[n_draft], 1, pos + n_draft, hist_tokens,
                                        reinterpret_cast<uint16_t*>(h_ple_batch[0] + static_cast<size_t>(n_draft) * H));
                  ple_prefetched = true;
                }
                drafted_by_mtp = true;
              }
            }
            if (n_draft == 0) {
              if (use_mtp) mtp_prime_batch(&cur_tok, pos - 1, d_h_nextn, 1);
              forward_batch(&cur_tok, 1, pos, 1, use_mtp, false);
              if (use_dflash2) {
                dflash2_commit_ctx(pos, 1, 0);
                CUDA_CHECK(cudaStreamSynchronize(stream));
              }
              hist_tokens.push_back(cur_tok);
              pos++;
              cur_tok = h_next_toks_pinned[0];
              if (ngram_lookup) sng.IndexUpTo(hist_tokens, static_cast<int>(hist_tokens.size()) - 2);
              if (stop_set.count(cur_tok)) {
                finish_reason = "stop";
                break;
              }
              std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n", req_id.c_str(), cur_tok, emitted);
              std::fflush(stdout);
              emitted++;
              if ((trace_pass_idx++ & 3) == 0) emit_trace("decode", pos, cur_tok, "base", 0, 0);
              continue;
            }
            if (use_mtp && !drafted_by_mtp) {
              CUDA_CHECK(cudaMemcpyAsync(d_prev_h_tail, d_h_nextn, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            for (int k = 0; k < n_draft; ++k) v_toks[1 + k] = drafts[k];
            int vB = n_draft + 1;
            size_t pre_v_hist = drafted_by_mtp ? (hist_tokens.size() - static_cast<size_t>(n_draft)) : hist_tokens.size();
            forward_batch(v_toks, vB, pos, vB, use_mtp, true, 0, ple_prefetched);
            if (drafted_by_mtp) hist_tokens.resize(pre_v_hist);
            int n_acc = 0;
            while (n_acc < n_draft && h_next_toks_pinned[n_acc] == drafts[n_acc]) n_acc++;
            req_spec_proposed += static_cast<uint64_t>(n_draft);
            req_spec_accepted += static_cast<uint64_t>(n_acc);
            if (drafted_by_mtp || drafted_by_df) {
              s_ema_mtp = 0.8 * s_ema_mtp + 0.2 * static_cast<double>(n_acc);
              s_ng_probe++;
            } else {
              s_ema_ng = 0.8 * s_ema_ng + 0.2 * static_cast<double>(n_acc);
              s_ng_probe = 0;
            }
            if (n_acc < n_draft) restore_snapshot(n_acc);
            if (use_dflash2) {
              dflash2_commit_ctx(pos, n_acc + 1, 0);
            }
            if (use_mtp) {
              if (!drafted_by_mtp) mtp_prime_batch(&v_toks[0], pos - 1, d_prev_h_tail, 1);
              if (n_acc > 0) {
                mtp_prime_batch(&v_toks[1], pos, d_h_nextn, n_acc);
                CUDA_CHECK(cudaMemcpyAsync(d_h_nextn, d_h_nextn + static_cast<size_t>(n_acc) * hc_dim,
                                           hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              }
              CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            int old_hist = static_cast<int>(hist_tokens.size());
            bool hit_stop = false;
            for (int k = 0; k <= n_acc; ++k) {
              hist_tokens.push_back(v_toks[k]);
              int out_t = h_next_toks_pinned[k];
              cur_tok = out_t;
              if (stop_set.count(out_t)) {
                finish_reason = "stop";
                hit_stop = true;
                break;
              }
              std::printf("{\"event\":\"token\",\"id\":\"%s\",\"token_id\":%d,\"step\":%d}\n", req_id.c_str(), out_t, emitted);
              std::fflush(stdout);
              emitted++;
              if (emitted >= req_max_tokens) break;
            }
            pos += (n_acc + 1);
            if (ngram_lookup) sng.IndexUpTo(hist_tokens, std::max(2, old_hist - 2));
            if ((trace_pass_idx++ & 3) == 0) {
              const char* dname = drafted_by_df ? "dflash2" : (drafted_by_mtp ? "mtp" : "ngram");
              emit_trace("decode", pos, cur_tok, dname, n_draft, n_acc);
            }
            if (hit_stop) break;
          }
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd0).count();
      int dec_steps = std::max(0, emitted - 1);
      double tok_s = (dec_steps > 0 && dec_ms > 0.0) ? (dec_steps * 1000.0 / dec_ms) : 0.0;
      CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
      double cur_vram_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
      double cur_rss_gb = harpq::platform::ReadPeakRssGb();
      size_t done_kv_b = k_vmm.CommittedTotalBytes() + v_vmm.CommittedTotalBytes()
                       + idx_q8_vmm.CommittedTotalBytes() + idx_sc_vmm.CommittedTotalBytes()
                       + mtp_k_vmm.CommittedTotalBytes() + mtp_v_vmm.CommittedTotalBytes()
                       + mtp_idx_q8_vmm.CommittedTotalBytes() + mtp_idx_sc_vmm.CommittedTotalBytes();
      double done_hit_pct = (mgr.stats.total_activations > 0)
                                ? (100.0 * static_cast<double>(mgr.stats.vram_hits) / static_cast<double>(mgr.stats.total_activations))
                                : 100.0;
      double done_odir_gb_tok = (dec_steps > 0)
                                    ? ((static_cast<double>(mgr.stats.odirect_bytes.load() + ple_reader.odirect_bytes.load()) / 1e9) / dec_steps)
                                    : 0.0;
      std::printf("{\"event\":\"done\",\"id\":\"%s\",\"finish_reason\":\"%s\","
                  "\"prompt_tokens\":%zu,\"gen_tokens\":%d,\"ttft_ms\":%.3f,\"steady_tok_s\":%.4f,"
                  "\"gpu_vram_used_gb\":%.4f,\"host_peak_rss_gb\":%.4f,"
                  "\"steady_odirect_gb_per_tok\":%.6f,\"vram_hit_pct\":%.2f,"
                  "\"ple_odirect_mb\":%.4f,\"kv_committed_gb\":%.4f,"
                  "\"spec_proposed\":%llu,\"spec_accepted\":%llu}\n",
                  req_id.c_str(), finish_reason.c_str(), req_prompt.size(), emitted, req_ttft_ms,
                  tok_s, cur_vram_gb, cur_rss_gb, done_odir_gb_tok, done_hit_pct,
                  static_cast<double>(ple_reader.odirect_bytes.load()) / 1e6,
                  static_cast<double>(done_kv_b) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<unsigned long long>(req_spec_proposed),
                  static_cast<unsigned long long>(req_spec_accepted));
      std::fflush(stdout);
    }
    df.Destroy();
  mgr.Shutdown();
    ple_reader.Close();
    harpq::platform::CloseDirectFile(fd_emb);
    return 0;
  }

  // ========================== CLI / BENCHMARK / PARITY MODE ==========================
  std::vector<int> prompt_ids;
  if (!prompt_file.empty()) {
    std::ifstream pf(prompt_file);
    if (!pf.good()) {
      std::fprintf(stderr, "Failed to open --prompt-file '%s'\n", prompt_file.c_str());
      return 1;
    }
    std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    for (char& ch : content) {
      if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    }
    std::istringstream iss(content);
    int tid = 0;
    while (iss >> tid) prompt_ids.push_back(tid);
  } else {
    std::stringstream ss(prompt_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) prompt_ids.push_back(std::stoi(item));
    }
  }
  if (prompt_ids.empty()) prompt_ids.push_back(9707);
  if (repeat_prompt_to > 0 && static_cast<int>(prompt_ids.size()) < repeat_prompt_to) {
    size_t orig_len = prompt_ids.size();
    prompt_ids.reserve(static_cast<size_t>(repeat_prompt_to));
    while (static_cast<int>(prompt_ids.size()) < repeat_prompt_to) {
      prompt_ids.push_back(prompt_ids[prompt_ids.size() % orig_len]);
    }
  }

  // Optional tamper resilience test
  bool tamper_ok = false;
  if (test_tamper && mode == "paged_p2") {
    mgr.tamper_gid = 0;
    mgr.tamper_stage = 1;
    int test_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    mgr.EnsureBatchPaged(0, test_ids, 8, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tamper_ok = (mgr.stats.integrity_fallbacks.load() >= 1 && mgr.h_table[0].prefix == 1 && mgr.h_table[1].prefix == 2);
    mgr.tamper_gid = -1;
    mgr.tamper_stage = -1;
    mgr.stats.Reset();
    std::printf("  [Tamper Resilience Test] 1-bit flip on expert (0,0) s1: detected=%s, fallback_prefix=1, zero_crash=true\n",
                tamper_ok ? "true" : "false");
  }

  // Optional PPL eval
  double eval_ppl_val = -1.0, eval_nll_mean = -1.0;
  int eval_targets = 0;
  if (!ppl_csv.empty()) {
    std::vector<int> ppl_ids;
    std::stringstream pss(ppl_csv);
    std::string item;
    while (std::getline(pss, item, ',')) {
      if (!item.empty()) ppl_ids.push_back(std::stoi(item));
    }
    float* d_nll = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nll, sizeof(float)));
    hist_tokens.clear();
    reset_states();
    double sum_nll = 0.0;
    for (size_t i = 0; i + 1 < ppl_ids.size(); ++i) {
      int t = ppl_ids[i];
      forward_batch(&t, 1, static_cast<int>(i), 1, false, false, 0, false, nullptr, 0, 0, nullptr, /*need_full_logits=*/true);
      hist_tokens.push_back(t);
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
    std::printf("  [PPL Eval %-14s] targets=%d mean_nll=%.5f ppl=%.4f\n", mode.c_str(), eval_targets, eval_nll_mean, eval_ppl_val);
    mgr.stats.Reset();
  }

  // Optional exact CUDA-event per-component micro-profiler on real 35B weights!
  // Uses batched stream event recording (single sync at end) for zero WDDM sync distortion!
  if (profile_components) {
    struct ProfCase { int B; int pos0; };
    std::vector<ProfCase> cases;
    cases.push_back({1, 64});
    cases.push_back({4, 64});
    cases.push_back({7, 64});
    if (max_B >= 256) cases.push_back({256, 64});
    else if (max_B >= 128) cases.push_back({128, 64});
    if (max_B >= 512) cases.push_back({512, 64});
    if (max_B >= 1024) cases.push_back({1024, 64});
    if (max_seq >= 132000) {
      cases.push_back({1, 131072});
      if (max_B >= 256) cases.push_back({256, 131072});
      if (max_B >= 512) cases.push_back({512, 131072});
    }
    if (max_seq >= 445000) {
      cases.push_back({1, 440000});
      cases.push_back({4, 440000});
      if (max_B >= 256) cases.push_back({256, 440000});
      if (max_B >= 512) cases.push_back({512, 440000});
    }
    // Pre-allocate event pool: up to 12 events per layer * L + 4
    const int kMaxEv = L * 24 + 16;
    std::vector<cudaEvent_t> evs(kMaxEv);
    for (int i = 0; i < kMaxEv; ++i) CUDA_CHECK(cudaEventCreate(&evs[i]));
    for (const auto& pc : cases) {
      int testB = pc.B;
      int testPos = pc.pos0;
      if (testB > max_B || testPos + testB >= max_seq) continue;
      ensure_kv_capacity(testPos + testB + 16);
      int max_nv = (testPos + testB) / 4;
      int sparse_flag = (max_nv > idx_top_pools) ? 1 : 0;
      std::vector<int> toks(testB);
      for (int i = 0; i < testB; ++i) toks[i] = 1000 + (i * 37) % 20000;
      load_emb_batch(toks.data(), testB);
      set_device_pos0(testPos);
      HcInitFromEmbdKernel<<<dim3(testB, hc), 256, 0, stream>>>(d_emb, d_res_hc, hc, H);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      // Warmup passes so GPU clocks boost to full P0 before timing!
      if (&pc == &cases[0]) {
        int wb = std::min(max_B, 256);
        for (int wi = 0; wi < 4; ++wi) {
          bool wx = false;
          for (int wl = 0; wl < L; ++wl) emit_layer(wl, wb, 0, 0, false, wx);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        reset_states();
        HcInitFromEmbdKernel<<<dim3(testB, hc), 256, 0, stream>>>(d_emb, d_res_hc, hc, H);
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }

      struct Span { int cat; int e0; int e1; };
      // Categories: 0:HC, 1:GDN_p, 2:GDN_r, 3:QSA_p, 4:QSA_idx_sc, 5:QSA_top512, 6:QSA_attn, 7:Rtr, 8:MoE_gu, 9:MoE_dn, 10:Sh, 11:LM
      std::vector<Span> spans;
      spans.reserve(L * 10 + 4);
      int ei = 0;
      auto rec = [&](int cat, auto fn) {
        int a = ei++, b = ei++;
        CUDA_CHECK(cudaEventRecord(evs[a], stream));
        fn();
        CUDA_CHECK(cudaEventRecord(evs[b], stream));
        spans.push_back({cat, a, b});
      };

      bool xn_r = false;
      for (int l = 0; l < L; ++l) {
        rec(0, [&]() {
          run_hc_mix(d_res_hc, sec_f32(2) + static_cast<size_t>(l) * hc_dim,
                     sec_u16(26) + l * hc_di_sc_l, sec_i8(27) + l * hc_di_q8_l,
                     sec_u16(30) + l * hc_up_sc_l, sec_i8(31) + l * hc_up_q8_l, testB, true, xn_r);
        });
        int li = layer_lin_idx[l];
        if (li >= 0) {
          rec(1, [&]() {
            if (testB >= 16) {
              CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, testB, H, H, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_rot_q8, d_rot_xsc, nullptr, u16(d_qkvz), testB, gdn_qkvz_views[li], trunk_prefix, stream));
            } else {
              CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), testB, H, H, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_qkvz), testB, gdn_qkvz_views[li], trunk_prefix, stream));
            }
            LaunchFp16Gemm<float>(sec_f16(9) + static_cast<size_t>(li) * 2 * H_v * H, d_cur, d_ba, testB, 2 * H_v, H, stream);
          });
          rec(2, [&]() {
            float* c_st = d_gdn_conv + static_cast<size_t>(li) * gdn_conv_layer_elems;
            if (testB >= 16) {
              GdnConv1dSiluParallelKernel<<<dim3((conv_dim + 255) / 256, (testB + 7) / 8), 256, 0, stream>>>(
                  d_qkvz, sec_f32(5) + static_cast<size_t>(li) * conv_dim * 4, c_st, d_gdn_conv_out, testB, conv_dim, qkvz_dim);
              GdnConv1dUpdateStateKernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                  d_qkvz, c_st, testB, conv_dim, qkvz_dim);
            } else {
              GdnConv1dSiluKernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(d_qkvz, sec_f32(5) + static_cast<size_t>(li) * conv_dim * 4, c_st, d_gdn_conv_out, nullptr, testB, conv_dim, qkvz_dim);
            }
            float* s_st = d_gdn_state + static_cast<size_t>(li) * gdn_state_layer_elems;
            if (use_wy_gdn && d_gdn_wy_W != nullptr && testB >= kGdnWyChunk && H_v == 32 && ssm_d == 128) {
              int n_ch = (testB + kGdnWyChunk - 1) / kGdnWyChunk;
              GdnWyPrepKernel<<<dim3(n_ch, H_v), 128, 0, stream>>>(
                  d_gdn_conv_out, d_ba, sec_f32(6) + static_cast<size_t>(li) * H_v, sec_f32(7) + static_cast<size_t>(li) * H_v,
                  d_gdn_wy_W, d_gdn_wy_U, d_gdn_wy_Qg, d_gdn_wy_KT, d_gdn_wy_M, d_gdn_wy_gend, testB, H_k, H_v, conv_dim, th.rms_eps);
              GdnWyScanKernel<<<dim3(H_v, 4), 128, 0, stream>>>(
                  d_gdn_wy_W, d_gdn_wy_U, d_gdn_wy_Qg, d_gdn_wy_KT, d_gdn_wy_M, d_gdn_wy_gend, s_st, d_gdn_attn, testB, H_v, n_ch);
            } else {
              GatedDeltaNetFusedKernel<<<dim3(H_v, 1, 8), dim3(32, 4), 0, stream>>>(d_gdn_conv_out, d_ba, sec_f32(6) + static_cast<size_t>(li) * H_v, sec_f32(7) + static_cast<size_t>(li) * H_v, s_st, d_gdn_attn, nullptr, testB, H_k, H_v, conv_dim, th.rms_eps);
            }
            if (testB >= 16) {
              GdnNormSigmoidGateF16Kernel<<<dim3(testB, H_v), 128, 0, stream>>>(d_gdn_attn, d_qkvz, sec_f32(8) + static_cast<size_t>(li) * ssm_d, d_gdn_norm_out, H_v, conv_dim, qkvz_dim, th.rms_eps);
            } else {
              GdnNormSigmoidGateRht128F16Kernel<<<dim3(testB, H_v), 128, 0, stream>>>(d_gdn_attn, d_qkvz, sec_f32(8) + static_cast<size_t>(li) * ssm_d, d_signs, d_gdn_norm_rot, H_v, conv_dim, qkvz_dim, th.rms_eps);
            }
          });
          rec(1, [&]() {
            if (testB >= 16) {
              CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_gdn_norm_out), d_signs, d_gdn_norm_q8, d_gdn_norm_xsc, testB, val_dim, val_dim, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_gdn_norm_q8, d_gdn_norm_xsc, nullptr, u16(d_block_out), testB, gdn_out_views[li], trunk_prefix, stream));
            } else {
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_gdn_norm_rot), nullptr, u16(d_block_out), testB, gdn_out_views[li], trunk_prefix, stream));
            }
          });
        } else {
          int fi = layer_full_idx[l];
          rec(3, [&]() {
            if (testB >= 16) {
              CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, testB, H, H, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_rot_q8, d_rot_xsc, nullptr, u16(d_qsa_qfull), testB, qsa_q_views[fi], trunk_prefix, stream));
            } else {
              CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), testB, H, H, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_qsa_qfull), testB, qsa_q_views[fi], trunk_prefix, stream));
            }
            LaunchFp16Gemm<__half>(sec_f16(14) + static_cast<size_t>(fi) * kv_dim * H, d_cur, d_qsa_k, testB, kv_dim, H, stream);
            LaunchFp16Gemm<__half>(sec_f16(15) + static_cast<size_t>(fi) * kv_dim * H, d_cur, d_qsa_v, testB, kv_dim, H, stream);
            LaunchFp16Gemm<__half>(sec_f16(17) + static_cast<size_t>(fi) * idx_head_dim * H, d_cur, d_idx_kraw, testB, idx_head_dim, H, stream);
            QsaIdxStoreRawKernel<<<testB, idx_head_dim, 0, stream>>>(d_idx_kraw, d_idx_k_raw + static_cast<size_t>(fi) * kIdxRawRingSz * idx_head_dim, d_pos0, kIdxRawRingSz);
            QsaIdxBuildPoolsQ8Kernel<<<(testB + 3) / 4 + 1, idx_head_dim, 0, stream>>>(
                d_idx_k_raw + static_cast<size_t>(fi) * kIdxRawRingSz * idx_head_dim, sec_f32(13) + fi * idx_head_dim,
                idx_q8_vmm.LayerPtr<int8_t>(fi),
                idx_sc_vmm.LayerPtr<float>(fi),
                d_pos0, testB, kIdxRawRingSz, rope_dims, th.rms_eps, th.rope_theta);
            LaunchQsaPrepWriteKv(kv_quant_id, d_qsa_qfull, d_qsa_k, d_qsa_v, sec_f32(10) + fi * head_dim, sec_f32(11) + fi * head_dim,
                                 d_qsa_q, d_qsa_gate, k_vmm.LayerPtr<uint8_t>(fi), v_vmm.LayerPtr<uint8_t>(fi),
                                 n_heads, n_kv_heads, head_dim, rope_dims, d_pos0, th.rms_eps, th.rope_theta, testB, stream);
          });
          const int* sel_ptr = nullptr;
          if (sparse_flag != 0) {
            rec(4, [&]() {
              LaunchFp16Gemm<__half>(sec_f16(16) + static_cast<size_t>(fi) * idx_n_heads * idx_head_dim * H, d_cur, d_idx_q, testB, idx_n_heads * idx_head_dim, H, stream);
              QsaIdxQNormRopeQ8Kernel<<<dim3(idx_n_heads, testB), idx_head_dim, 0, stream>>>(
                  d_idx_q, sec_f32(12) + fi * idx_head_dim, d_idx_q_q8, d_idx_q_sc, idx_n_heads, rope_dims, d_pos0, th.rms_eps, th.rope_theta);
              if (testB <= 16 && testB <= kMaxHistB) {
                QsaIdxScoreAndHistQ8Kernel<<<dim3(kTop512Ctas, testB), 256, 0, stream>>>(
                    d_idx_q_q8, d_idx_q_sc,
                    idx_q8_vmm.LayerPtr<int8_t>(fi),
                    idx_sc_vmm.LayerPtr<float>(fi),
                    d_idx_scores, d_top512_hist, d_pos0, max_pools, idx_top_pools);
              } else {
                for (int b0 = 0; b0 < testB; b0 += kScoreSubB) {
                  int bsub = std::min(kScoreSubB, testB - b0);
                  QsaIdxScorePoolsMmaI8Kernel<<<dim3((bsub + 31) / 32, (max_nv + 63) / 64), 256, 0, stream>>>(
                      d_idx_q_q8, d_idx_q_sc,
                      idx_q8_vmm.LayerPtr<int8_t>(fi),
                      idx_sc_vmm.LayerPtr<float>(fi),
                      d_idx_scores, bsub, b0, d_pos0, max_pools);
                }
              }
            });
            rec(5, [&]() {
              if (testB <= 16 && testB <= kMaxHistB) {
                QsaTop512FindBinKernel<<<testB, 256, 0, stream>>>(d_top512_hist, d_top512_fhist, d_top512_meta, d_idx_sel, d_pos0, idx_top_pools);
                QsaTop512GatherKernel<<<dim3(kTop512Ctas, testB), 256, 0, stream>>>(d_idx_scores, d_top512_meta, d_idx_sel, d_top512_cidx, d_top512_ckey, d_top512_fhist, max_pools, idx_top_pools);
                QsaTop512FinishTiesKernel<<<testB, 256, 0, stream>>>(d_idx_scores, d_top512_meta, d_idx_sel, d_top512_cidx, d_top512_ckey, d_top512_fhist, max_pools, idx_top_pools);
              } else {
                for (int b0 = 0; b0 < testB; b0 += kScoreSubB) {
                  int bsub = std::min(kScoreSubB, testB - b0);
                  QsaTop512PrefillHistKernel<<<bsub, 256, 0, stream>>>(
                      d_idx_scores, d_idx_sel + static_cast<size_t>(b0) * idx_top_pools, b0, d_pos0, max_pools, idx_top_pools);
                }
              }
            });
            sel_ptr = d_idx_sel;
          }
          rec(6, [&]() {
            if (testB >= 16) {
              LaunchQsaMmaAttn(kv_quant_id, d_qsa_q, k_vmm.LayerPtr<uint8_t>(fi), v_vmm.LayerPtr<uint8_t>(fi), sel_ptr,
                               d_qsa_gate, d_qsa_out, nullptr, nullptr, n_heads, n_kv_heads, 1, d_pos0, idx_top_pools, qsa_scale, testB, stream);
            } else {
              int n_splits = (testB == 1) ? 32 : ((testB <= 4) ? 16 : 8);
              LaunchQsaMmaAttn(kv_quant_id, d_qsa_q, k_vmm.LayerPtr<uint8_t>(fi), v_vmm.LayerPtr<uint8_t>(fi), sel_ptr,
                               nullptr, nullptr, d_part_out, d_part_lse, n_heads, n_kv_heads, n_splits, d_pos0, idx_top_pools, qsa_scale, testB, stream);
              QsaSplitKReduceGateFlexRht128F16Kernel<<<dim3(n_heads, testB), head_dim, 0, stream>>>(
                  d_part_out, d_part_lse, d_qsa_gate, d_signs, d_qsa_rot, n_heads, n_splits);
            }
          });
          rec(3, [&]() {
            if (testB >= 16) {
              CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_qsa_out), d_signs, d_qsa_q8, d_qsa_xsc, testB, q_dim, q_dim, true, stream));
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedQ8(d_qsa_q8, d_qsa_xsc, nullptr, u16(d_block_out), testB, qsa_o_views[fi], trunk_prefix, stream));
            } else {
              CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_qsa_rot), nullptr, u16(d_block_out), testB, qsa_o_views[fi], trunk_prefix, stream));
            }
          });
        }
        rec(0, [&]() {
          HcCombineAndGroupedRmsNormF32ToF16Kernel<<<dim3(testB, hc), 256, 0, stream>>>(
              d_res_hc, d_block_out, d_inject, sec_f32(3) + static_cast<size_t>(l) * hc_dim, d_xn, hc, H, th.rms_eps);
          run_hc_mix(d_res_hc, sec_f32(3) + static_cast<size_t>(l) * hc_dim,
                     sec_u16(28) + l * hc_di_sc_l, sec_i8(29) + l * hc_di_q8_l,
                     sec_u16(32) + l * hc_up_sc_l, sec_i8(33) + l * hc_up_q8_l, testB, true, true);
        });
        rec(7, [&]() {
          LaunchFp16Gemm<float>(sec_f16(18) + static_cast<size_t>(l) * E * H, d_cur, d_router_logits, testB, E, H, stream);
          Qwen4RouterTopKAndShGateKernel<<<testB, 256, 0, stream>>>(d_cur, d_router_logits, sec_f16(19) + static_cast<size_t>(l) * H, d_top8_ids, d_top8_w, d_sh_sig, H, E, th.expert_weights_scale);
        });
        rec(8, [&]() {
          if (testB >= 64) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, testB, H, H, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 32 + 1);
            MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(d_top8_ids, testB, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 32);
            MoeGroupedGateUpSiluMmaI8Tile32Kernel<<<dim3((EI + 31) / 32, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, testB, EI, H);
          } else if (testB >= 16) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, testB, H, H, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 16 + 1);
            MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(d_top8_ids, testB, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 16);
            MoeGroupedGateUpSiluMmaI8Kernel<<<dim3((EI + 31) / 32, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, testB, EI, H);
          } else if (testB >= 2 && (H % 512 == 0) && (EI % 512 == 0)) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, testB, H, H, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 8 + 1);
            MoeBuildGroupedWorkKernel<<<1, 256, 0, stream>>>(d_top8_ids, testB, E, d_moe_sorted_bk, d_moe_work, d_moe_n_work, 8);
            MoeGroupedGateUpSiluTile8Dp4aKernel<<<dim3((EI + 3) / 4, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_rot_q8, d_rot_xsc, d_exp_mid, testB, EI, H);
          } else if (testB == 1 && (H % 512 == 0) && (EI % 512 == 0)) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_cur), d_signs, d_rot_q8, d_rot_xsc, 1, H, H, true, stream));
            MoeBatchTop8GateUpSiluDp4aKernel<<<dim3((EI + 3) / 4, kTopK), 128, 0, stream>>>(mgr.d_table, l * E, d_top8_ids, d_rot_q8, d_rot_xsc, d_exp_mid, EI, H);
          } else {
            CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), testB, H, H, true, stream));
            MoeBatchTop8GateUpSiluF16Kernel<<<dim3((EI + 3) / 4, kTopK, testB), 128, 0, stream>>>(mgr.d_table, l * E, d_top8_ids, d_rot, d_exp_mid, EI, H);
          }
        });
        rec(9, [&]() {
          if (testB >= 64) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc, static_cast<uint64_t>(testB) * kTopK, EI, EI, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 32 + 1);
            CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(testB) * H * sizeof(float), stream));
            MoeGroupedDownMmaI8Tile32Kernel<<<dim3((H + 63) / 64, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, testB, H, EI);
            CastF32ToF16Kernel<<<(testB * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, testB * H);
          } else if (testB >= 16) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc, static_cast<uint64_t>(testB) * kTopK, EI, EI, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 16 + 1);
            CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(testB) * H * sizeof(float), stream));
            MoeGroupedDownMmaI8Kernel<<<dim3((H + 63) / 64, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, testB, H, EI);
            CastF32ToF16Kernel<<<(testB * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, testB * H);
          } else if (testB >= 2 && (H % 512 == 0) && (EI % 512 == 0)) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc, static_cast<uint64_t>(testB) * kTopK, EI, EI, true, stream));
            int max_w = std::min(testB * kTopK, E + (testB * kTopK) / 8 + 1);
            CUDA_CHECK(cudaMemsetAsync(d_ffn_out_f32, 0, static_cast<size_t>(testB) * H * sizeof(float), stream));
            MoeGroupedDownTile8Dp4aKernel<<<dim3((H + 3) / 4, max_w), 128, 0, stream>>>(mgr.d_table, l * E, d_moe_work, d_moe_n_work, d_moe_sorted_bk, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_ffn_out_f32, testB, H, EI);
            CastF32ToF16Kernel<<<(testB * H + 255) / 256, 256, 0, stream>>>(d_ffn_out_f32, d_block_out, testB * H);
          } else if (testB == 1 && (H % 512 == 0) && (EI % 512 == 0)) {
            CUDA_CHECK(LaunchRht128InputBatchQ8(cu16(d_exp_mid), d_signs, d_exp_mid_q8, d_exp_mid_xsc, static_cast<uint64_t>(kTopK), EI, EI, true, stream));
            MoeBatchTop8DownDp4aKernel<<<dim3((H + 3) / 4, 1), 128, 0, stream>>>(mgr.d_table, l * E, d_top8_ids, d_top8_w, d_exp_mid_q8, d_exp_mid_xsc, d_block_out, H, EI);
          } else {
            CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_exp_mid), d_signs, u16(d_exp_mid_rot), static_cast<uint64_t>(testB) * kTopK, EI, EI, true, stream));
            MoeBatchTop8DownF16Kernel<<<dim3((H + 3) / 4, testB), 128, 0, stream>>>(mgr.d_table, l * E, d_top8_ids, d_top8_w, d_exp_mid_rot, d_block_out, H, EI);
          }
        });
        rec(10, [&]() {
          if (testB >= 16) {
            QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, testB), 32, 0, stream>>>(d_cur, d_sh_q8, d_sh_xsc, H);
            Q8_128FusedGateUpSiluMmaI8Kernel<<<dim3((testB + 63) / 64, (SI + 31) / 32), 128, 0, stream>>>(sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l, sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l, d_sh_q8, d_sh_xsc, d_sh_mid, testB, SI, H);
            QuantizeF16ToQ8_128Kernel<<<dim3(SI / 128, testB), 32, 0, stream>>>(d_sh_mid, d_sh_q8, d_sh_xsc, SI);
            Q8_128MmaI8GemmKernel<2><<<dim3((testB + 63) / 64, (H + 63) / 64), 128, 0, stream>>>(sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l, d_sh_q8, d_sh_xsc, d_block_out, nullptr, d_sh_sig, testB, H, SI, 0, 1.0f);
          } else if ((H % 512 == 0) && (SI % 512 == 0)) {
            QuantizeF16ToQ8_128Kernel<<<dim3(H / 128, testB), 32, 0, stream>>>(d_cur, d_sh_q8, d_sh_xsc, H);
            Q8_128FusedGateUpSilu4WarpDp4aTile8Kernel<<<dim3(SI, (testB + 7) / 8), 128, 0, stream>>>(sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l, sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l, d_sh_q8, d_sh_xsc, d_sh_mid, testB, SI, H);
            QuantizeF16ToQ8_128Kernel<<<dim3(SI / 128, testB), 32, 0, stream>>>(d_sh_mid, d_sh_q8, d_sh_xsc, SI);
            Q8_128SharedDownGatedAccumDp4aTile8Kernel<<<dim3((H + 3) / 4, (testB + 7) / 8), 128, 0, stream>>>(sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l, d_sh_q8, d_sh_xsc, d_sh_sig, d_block_out, testB, H, SI);
          } else {
            Q8_128FusedGateUpSilu4WarpTile4Kernel<<<dim3(SI, (testB + 3) / 4), 128, 0, stream>>>(sec_i8(39) + l * sh_g_q8_l, sec_u16(38) + l * sh_g_sc_l, sec_i8(41) + l * sh_g_q8_l, sec_u16(40) + l * sh_g_sc_l, d_cur, d_sh_mid, testB, SI, H);
            Q8_128SharedDownGatedAccumTile4I4Kernel<<<dim3((H + 3) / 4, (testB + 3) / 4), 128, 0, stream>>>(sec_i8(43) + l * sh_d_q8_l, sec_u16(42) + l * sh_d_sc_l, d_sh_mid, d_sh_sig, d_block_out, testB, H, SI);
          }
        });
        rec(0, [&]() {
          if (l + 1 < L) {
            HcCombineAndGroupedRmsNormF32ToF16Kernel<<<dim3(testB, hc), 256, 0, stream>>>(
                d_res_hc, d_block_out, d_inject, sec_f32(2) + static_cast<size_t>(l + 1) * hc_dim, d_xn, hc, H, th.rms_eps);
            xn_r = true;
          } else {
            HcCombineKernel<<<dim3(testB, hc), 256, 0, stream>>>(d_res_hc, d_block_out, d_inject, hc, H);
            xn_r = false;
          }
        });
      }
      int lc = (testB <= 8) ? testB : 1;
      rec(11, [&]() {
        run_hc_mix(d_res_hc + static_cast<size_t>(testB - lc) * hc_dim, sec_f32(4), sec_u16(34), sec_i8(35), sec_u16(36), sec_i8(37), lc, false);
        CUDA_CHECK(LaunchRht128InputBatchF16(cu16(d_cur), d_signs, u16(d_rot), lc, H, H, true, stream));
        if (pruned_lm_ready && lc <= pruned_lm_max_b) {
          run_pruned_lm_head(lc, false);
        } else {
          CUDA_CHECK(LaunchSymmetricProgressiveGemvPreRotatedF16(cu16(d_rot), nullptr, u16(d_logits), lc, lm_view, lm_prefix, stream));
          ArgmaxBatchF16Kernel<<<lc, 256, 0, stream>>>(d_logits, V, d_next_toks);
        }
      });
      CUDA_CHECK(cudaStreamSynchronize(stream));
      double cat_ms[12]{};
      for (const auto& sp : spans) {
        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, evs[sp.e0], evs[sp.e1]));
        cat_ms[sp.cat] += dt;
      }
      double tot = 0.0;
      for (int c = 0; c < 12; ++c) tot += cat_ms[c];
      std::printf("  [GPU-PROF B=%-3d pos=%-6d] TOT=%6.2fms (%6.1f t/s) | HC=%5.2f GDNp=%5.2f GDNr=%5.2f QSAp=%5.2f IdxSc=%5.2f Top512=%5.2f Attn=%5.2f Rtr=%4.2f MoEgu=%5.2f MoEdn=%5.2f Sh=%5.2f LM=%4.2f\n",
                  testB, testPos, tot, (testB * 1000.0) / std::max(tot, 1e-6),
                  cat_ms[0], cat_ms[1], cat_ms[2], cat_ms[3], cat_ms[4], cat_ms[5],
                  cat_ms[6], cat_ms[7], cat_ms[8], cat_ms[9], cat_ms[10], cat_ms[11]);
    }
    for (int i = 0; i < kMaxEv; ++i) cudaEventDestroy(evs[i]);
    reset_states();
  }

  // Prefill timing
  const bool need_prefill_full_logits = (!dump_logits_path.empty() || dump_topk > 0);
  auto t_pref0 = std::chrono::steady_clock::now();
  int cur_tok = prefill_prompt(prompt_ids, true, need_prefill_full_logits);
  auto t_pref1 = std::chrono::steady_clock::now();
  double ttft_ms = std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();
  double prefill_tok_s = (prompt_ids.size() * 1000.0) / std::max(ttft_ms, 1e-6);

  // Optional logit dump / top-k dump for exact parity check vs official llama.cpp!
  if (!dump_logits_path.empty() || dump_topk > 0) {
    std::vector<uint16_t> h_log_f16(V);
    CUDA_CHECK(cudaMemcpy(h_log_f16.data(), d_logits, V * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::vector<float> h_log(V);
    for (int i = 0; i < V; ++i) h_log[i] = Fp16BitsToF32(h_log_f16[i]);
    if (!dump_logits_path.empty()) {
      std::ofstream lf(dump_logits_path, std::ios::binary);
      lf.write(reinterpret_cast<const char*>(h_log.data()), V * sizeof(float));
    }
    if (dump_topk > 0) {
      std::vector<int> ord(V);
      for (int i = 0; i < V; ++i) ord[i] = i;
      int k = std::min(dump_topk, V);
      std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int a, int b) { return h_log[a] > h_log[b]; });
      std::printf("  [Top-%d Logits] ", k);
      for (int i = 0; i < k; ++i) {
        std::printf("%d:%.4f%s", ord[i], h_log[ord[i]], (i + 1 < k) ? ", " : "\n");
      }
    }
  }

  int pos = static_cast<int>(prompt_ids.size());
  std::vector<int> generated_tokens;
  generated_tokens.push_back(cur_tok);

  NgramDrafter ng;
  if (ngram_lookup) ng.IndexUpTo(hist_tokens, 2);

  // Warmup decode
  for (int i = 0; i < warmup_tokens && pos < max_seq - 1; ++i) {
    if (use_mtp) mtp_prime_batch(&cur_tok, pos - 1, d_h_nextn, 1);
    forward_batch(&cur_tok, 1, pos, 1, use_mtp, false);
    if (use_dflash2) {
      dflash2_commit_ctx(pos, 1, 0);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    hist_tokens.push_back(cur_tok);
    pos++;
    cur_tok = h_next_toks_pinned[0];
    generated_tokens.push_back(cur_tok);
    if (ngram_lookup) ng.IndexUpTo(hist_tokens, static_cast<int>(hist_tokens.size()) - 2);
  }

  uint64_t boot_crc_total = trunk_crc_ok + mgr.stats.crc32c_verified.load();
  mgr.stats.Reset();
  ple_reader.odirect_bytes.store(0);
  ple_reader.row_reads.store(0);
  prof_emb_ms = prof_ple_wait_ms = prof_gpu_ms = prof_df_draft_ms = prof_df_commit_ms = 0.0;
  prof_calls = prof_df_calls = 0;

  // Timed steady-state decode (supports plain, DFlash2 block-diffusion, confidence-gated MTP6, and n-gram hybrid!)
  uint64_t spec_proposed = 0;
  uint64_t spec_accepted = 0;
  uint64_t spec_verify_calls = 0;
  double ema_ng_acc = 2.5;
  double ema_mtp_acc = use_dflash2 ? 4.0 : 2.5;
  int rounds_since_ng_probe = 0;

  auto t_dec0 = std::chrono::steady_clock::now();
  int produced = 0;
  while (produced < gen_tokens && pos < max_seq - 1) {
    if (!use_mtp && !use_dflash2 && !ngram_lookup) {
      forward_batch(&cur_tok, 1, pos, 1, false, false);
      hist_tokens.push_back(cur_tok);
      pos++;
      cur_tok = h_next_toks_pinned[0];
      generated_tokens.push_back(cur_tok);
      produced++;
      continue;
    }

    int drafts[8];
    int n_draft = 0;
    bool drafted_by_mtp = false;
    bool drafted_by_df = false;
    bool ple_prefetched = false;
    int v_toks[10];
    v_toks[0] = cur_tok;
    bool has_ple_tbl = (th.ple_layer_id >= 0 && th.ple_n_heads > 0);
    // 1. Adaptive suffix n-gram lookup vs DFlash2 / MTP6 arbitration
    if (ngram_lookup) {
      hist_tokens.push_back(cur_tok);
      int ng_k = ng.Draft(hist_tokens, std::min(ngram_max, max_seq - pos - 2), drafts);
      hist_tokens.pop_back();
      bool take_ng = (!use_mtp && !use_dflash2 && ng_k > 0) ||
                     (use_dflash2
                          ? ((ng_k >= 6) || (ng_k >= 4 && ema_ng_acc >= ema_mtp_acc * 0.90) || (ng_k >= 2 && rounds_since_ng_probe >= 24))
                          : ((ng_k >= 4) || (ng_k >= 2 && (ema_ng_acc >= ema_mtp_acc * 0.85 || rounds_since_ng_probe >= 16))));
      if (take_ng) n_draft = ng_k;
    }
    // 2a. Native DFlash2 parallel block-diffusion drafter (7 drafts in 1 CUDA Graph!)
    if (n_draft == 0 && use_dflash2) {
      int want_k = std::min(df.block_size - 1, max_seq - pos - 2);
      if (want_k > 0) {
        dflash2_draft(cur_tok, pos, want_k, drafts);
        n_draft = want_k;
        drafted_by_df = true;
      }
    }
    // 2b. Confidence-gated native blk.40 MTP (1..mtp_steps, gated by tau) WITH OVERLAPPED AIO PLE PREFETCH!
    if (n_draft == 0 && use_mtp) {
      int want_k = std::min(mtp_steps, max_seq - pos - 2);
      if (want_k > 0) {
        int t_in = cur_tok;
        const float* h_in = d_h_nextn;
        float* h_out = d_mtp_h_a;
        for (int k = 0; k < want_k; ++k) {
          // Prefetch PLE row for v_toks[k] via 1-syscall native AIO while GPU runs mtp_step k!
          if (has_ple_tbl) {
            ple_reader.StartAsync(&v_toks[k], 1, pos + k, hist_tokens,
                                  reinterpret_cast<uint16_t*>(h_ple_batch[0] + static_cast<size_t>(k) * H));
          }
          auto [dtok, conf] = mtp_step(t_in, (pos - 1) + k, h_in, h_out, true);
          if (has_ple_tbl) ple_reader.WaitAsync();
          drafts[n_draft++] = dtok;
          v_toks[1 + k] = dtok;
          hist_tokens.push_back(v_toks[k]);
          t_in = dtok;
          h_in = h_out;
          h_out = (h_out == d_mtp_h_a) ? d_mtp_h_b : d_mtp_h_a;
          if (mtp_adaptive && mtp_tau > 0.0f && k + 1 < want_k && conf < mtp_tau) break;
        }
        // Start async PLE prefetch for the FINAL draft token v_toks[n_draft] right before forward_batch!
        if (has_ple_tbl) {
          ple_reader.StartAsync(&v_toks[n_draft], 1, pos + n_draft, hist_tokens,
                                reinterpret_cast<uint16_t*>(h_ple_batch[0] + static_cast<size_t>(n_draft) * H));
          ple_prefetched = true;
        }
        drafted_by_mtp = true;
      }
    }

    if (n_draft == 0) {
      if (use_mtp) mtp_prime_batch(&cur_tok, pos - 1, d_h_nextn, 1);
      forward_batch(&cur_tok, 1, pos, 1, use_mtp, false);
      if (use_dflash2) {
        dflash2_commit_ctx(pos, 1, 0);
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      hist_tokens.push_back(cur_tok);
      pos++;
      cur_tok = h_next_toks_pinned[0];
      generated_tokens.push_back(cur_tok);
      produced++;
      if (ngram_lookup) ng.IndexUpTo(hist_tokens, static_cast<int>(hist_tokens.size()) - 2);
      continue;
    }

    // If n-gram drafted (so MTP did not write pos-1 yet), save h(pos-1) before verify overwrites d_h_nextn!
    if (use_mtp && !drafted_by_mtp) {
      CUDA_CHECK(cudaMemcpyAsync(d_prev_h_tail, d_h_nextn, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    // Batched verify: [cur_tok, drafts[0], ..., drafts[n_draft-1]] -> B = n_draft + 1 tokens!
    for (int k = 0; k < n_draft; ++k) v_toks[1 + k] = drafts[k];
    int vB = n_draft + 1;
    size_t pre_verify_hist = drafted_by_mtp ? (hist_tokens.size() - static_cast<size_t>(n_draft)) : hist_tokens.size();
    forward_batch(v_toks, vB, pos, vB, use_mtp, /*record_snaps=*/true, /*ple_buf_idx=*/0, /*ple_already_started=*/ple_prefetched);
    if (drafted_by_mtp) hist_tokens.resize(pre_verify_hist);

    spec_proposed += static_cast<uint64_t>(n_draft);
    spec_verify_calls++;

    // Compare backbone argmax predictions against drafted tokens
    int n_acc = 0;
    while (n_acc < n_draft && h_next_toks_pinned[n_acc] == drafts[n_acc]) {
      n_acc++;
    }
    spec_accepted += static_cast<uint64_t>(n_acc);
    if (drafted_by_mtp || drafted_by_df) {
      ema_mtp_acc = 0.8 * ema_mtp_acc + 0.2 * static_cast<double>(n_acc);
      rounds_since_ng_probe++;
    } else {
      ema_ng_acc = 0.8 * ema_ng_acc + 0.2 * static_cast<double>(n_acc);
      rounds_since_ng_probe = 0;
    }

    // Roll back GDN & PLE conv states to snapshot index `n_acc` (if any draft rejected!)
    if (n_acc < n_draft) {
      restore_snapshot(n_acc);
    }
    // Commit newly accepted tokens' target aux hidden states into DFlash2 sliding-window KV ring!
    if (use_dflash2) {
      dflash2_commit_ctx(pos, n_acc + 1, 0);
    }
    // Keep blk.40 MTP KV 100% exact with true backbone hidden states (even across mixed n-gram + MTP3)!
    if (use_mtp) {
      if (!drafted_by_mtp) {
        mtp_prime_batch(&v_toks[0], pos - 1, d_prev_h_tail, 1);
      }
      if (n_acc > 0) {
        mtp_prime_batch(&v_toks[1], pos, d_h_nextn, n_acc);
        CUDA_CHECK(cudaMemcpyAsync(d_h_nextn, d_h_nextn + static_cast<size_t>(n_acc) * hc_dim,
                                   hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Advance history and emit all accepted tokens + 1 bonus token from backbone!
    int old_hist = static_cast<int>(hist_tokens.size());
    for (int k = 0; k <= n_acc; ++k) {
      hist_tokens.push_back(v_toks[k]);
      int out_t = h_next_toks_pinned[k];
      if (k > 0) {
        // v_toks[k] was already emitted as previous bonus/draft; emit newly confirmed out_t
      }
      generated_tokens.push_back(out_t);
      produced++;
      cur_tok = out_t;
      if (produced >= gen_tokens) break;
    }
    pos += (n_acc + 1);
    if (ngram_lookup) ng.IndexUpTo(hist_tokens, std::max(2, old_hist - 2));
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  auto t_dec1 = std::chrono::steady_clock::now();
  double decode_wall_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  double steady_tok_s = (produced * 1000.0) / std::max(decode_wall_ms, 1e-6);

  double peak_rss_gb = harpq::platform::ReadPeakRssGb();
  double cur_rss_gb = harpq::platform::ReadCurrentRssGb();
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  double vram_used_gb = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
  double hit_rate_pct = (mgr.stats.total_activations > 0)
                            ? (100.0 * mgr.stats.vram_hits / mgr.stats.total_activations)
                            : 100.0;
  double acc_pct = (spec_proposed > 0) ? (100.0 * spec_accepted / spec_proposed) : 0.0;

  size_t kv_committed_bytes = k_vmm.CommittedTotalBytes() + v_vmm.CommittedTotalBytes()
                            + idx_q8_vmm.CommittedTotalBytes() + idx_sc_vmm.CommittedTotalBytes()
                            + mtp_k_vmm.CommittedTotalBytes() + mtp_v_vmm.CommittedTotalBytes()
                            + mtp_idx_q8_vmm.CommittedTotalBytes() + mtp_idx_sc_vmm.CommittedTotalBytes();
  std::printf(
      "[harpq_run_qwen4 %-14s ctx=%zu/%d kv=%s%s %s ng=%d plm=%d aio=%d] prefill=%7.1f tok/s | decode=%6.2f tok/s | "
      "VRAM=%.2f GB (KV=%.2f GB) | HostRSS=%.3f GB (comb=%.2f GB) | spec_acc=%.1f%% (%llu/%llu, %.2f t/r) | PLE_OD=%.1f MB | boot=%.2fs\n",
      mode.c_str(), prompt_ids.size(), max_seq, kv_quant.c_str(), (kv_grow && vmm.available) ? "+vmm" : "",
      use_dflash2 ? "df2=1" : (std::string("mtp=") + std::to_string(use_mtp ? mtp_steps : 0)).c_str(),
      ngram_lookup ? 1 : 0,
      pruned_lm_ready ? 1 : 0, ple_reader.aio_any_active ? 1 : 0,
      prefill_tok_s, steady_tok_s, vram_used_gb, static_cast<double>(kv_committed_bytes) / (1024.0 * 1024.0 * 1024.0),
      peak_rss_gb, vram_used_gb + peak_rss_gb,
      acc_pct, static_cast<unsigned long long>(spec_accepted), static_cast<unsigned long long>(spec_proposed),
      spec_verify_calls ? (static_cast<double>(spec_accepted + spec_verify_calls) / static_cast<double>(spec_verify_calls)) : 1.0,
      static_cast<double>(ple_reader.odirect_bytes.load()) / 1e6, boot_ms / 1000.0);
  if (profile_decode && prof_calls > 0) {
    std::printf("  [Profile %llu calls] emb_ms=%.3f | ple_wait_ms=%.3f | gpu_graph_ms=%.3f | df_draft_ms=%.3f | df_commit_ms=%.3f | ple_hits=%llu/%llu | ple_dedup=%llu\n",
                static_cast<unsigned long long>(prof_calls),
                prof_emb_ms / prof_calls, prof_ple_wait_ms / prof_calls, prof_gpu_ms / prof_calls,
                prof_df_calls ? (prof_df_draft_ms / prof_df_calls) : 0.0,
                prof_df_calls ? (prof_df_commit_ms / prof_df_calls) : 0.0,
                static_cast<unsigned long long>(ple_reader.cache_hits.load()),
                static_cast<unsigned long long>(ple_reader.cache_hits.load() + ple_reader.row_reads.load()),
                static_cast<unsigned long long>(ple_reader.dedup_hits.load()));
  }

  if (!out_json.empty()) {
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"runtime\": \"harpq_run_qwen4_pure_cpp17_cuda_zero_python\",\n";
    jf << "  \"format\": \"HQQW4001\",\n";
    jf << "  \"mode\": \"" << mode << "\",\n";
    jf << "  \"max_seq\": " << max_seq << ",\n";
    jf << "  \"kv_quant\": \"" << kv_quant << "\",\n";
    jf << "  \"kv_grow_vmm\": " << ((kv_grow && vmm.available) ? "true" : "false") << ",\n";
    jf << "  \"kv_committed_gb\": " << (static_cast<double>(kv_committed_bytes) / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    jf << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
    jf << "  \"prefill_tok_s\": " << prefill_tok_s << ",\n";
    jf << "  \"ttft_ms\": " << ttft_ms << ",\n";
    jf << "  \"steady_gen_tokens\": " << produced << ",\n";
    jf << "  \"steady_tok_s\": " << steady_tok_s << ",\n";
    jf << "  \"cold_boot_ms\": " << boot_ms << ",\n";
    jf << "  \"gpu_vram_used_gb\": " << vram_used_gb << ",\n";
    jf << "  \"trunk_vram_gb\": " << (static_cast<double>(trunk_vram_bytes) / 1e9) << ",\n";
    jf << "  \"mtp_vram_gb\": " << (static_cast<double>(mtp_vram_bytes) / 1e9) << ",\n";
    jf << "  \"expert_vram_gb\": " << (static_cast<double>(mgr.vram_bytes_allocated) / 1e9) << ",\n";
    jf << "  \"peer_gpu_count\": " << peer_gpus.size() << ",\n";
    jf << "  \"peer_vram_gb\": " << (static_cast<double>(mgr.peer_vram_bytes) / 1e9) << ",\n";
    jf << "  \"peer_l2_hits\": " << mgr.peer_l2_hits << ",\n";
    jf << "  \"host_peak_rss_gb\": " << peak_rss_gb << ",\n";
    jf << "  \"host_boot_rss_gb\": " << boot_rss_gb << ",\n";
    jf << "  \"host_cur_rss_gb\": " << cur_rss_gb << ",\n";
    jf << "  \"combined_vram_plus_ram_gb\": " << (vram_used_gb + peak_rss_gb) << ",\n";
    jf << "  \"vram_hit_rate_pct\": " << hit_rate_pct << ",\n";
    jf << "  \"steady_sync_stalls\": " << mgr.stats.sync_stalls << ",\n";
    jf << "  \"steady_odirect_mb\": " << (static_cast<double>(mgr.stats.odirect_bytes.load()) / 1e6) << ",\n";
    jf << "  \"ple_odirect_mb\": " << (static_cast<double>(ple_reader.odirect_bytes.load()) / 1e6) << ",\n";
    jf << "  \"boot_crc32c_verified\": " << boot_crc_total << ",\n";
    jf << "  \"mtp_steps\": " << (use_mtp ? mtp_steps : 0) << ",\n";
    jf << "  \"mtp_tau\": " << mtp_tau << ",\n";
    jf << "  \"dflash2\": " << (use_dflash2 ? "true" : "false") << ",\n";
    jf << "  \"dflash2_vram_gb\": " << (static_cast<double>(df.vram_bytes) / 1e9) << ",\n";
    jf << "  \"pruned_lm\": " << (pruned_lm_ready ? "true" : "false") << ",\n";
    jf << "  \"ple_aio\": " << (ple_reader.aio_any_active ? "true" : "false") << ",\n";
    jf << "  \"ple_dedup_hits\": " << ple_reader.dedup_hits.load() << ",\n";
    jf << "  \"ngram_lookup\": " << (ngram_lookup ? "true" : "false") << ",\n";
    jf << "  \"spec_proposed\": " << spec_proposed << ",\n";
    jf << "  \"spec_accepted\": " << spec_accepted << ",\n";
    jf << "  \"spec_accept_pct\": " << acc_pct << ",\n";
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

  df.Destroy();
  mgr.Shutdown();
  ple_reader.Close();
#ifdef __linux__
  if (emb_aio_ready) ::syscall(SYS_io_destroy, emb_aio_ctx);
#elif defined(_WIN32)
  if (emb_win_iocp != nullptr) ::CloseHandle(emb_win_iocp);
  harpq::platform::CloseDirectFile(fd_emb_win);
#endif
  harpq::platform::CloseDirectFile(fd_emb);
  harpq::platform::AlignedFree(h_emb_io);
  harpq::platform::AlignedFree(h_emb_aio_buf);
  cudaFreeHost(h_emb_batch);
  if (h_ple_batch[0]) cudaFreeHost(h_ple_batch[0]);
  if (h_ple_batch[1]) cudaFreeHost(h_ple_batch[1]);
  cudaFreeHost(h_top8_pinned);
  cudaFreeHost(h_all_top8_pinned);
  cudaFreeHost(h_next_toks_pinned);
  cudaFreeHost(h_next_conf_pinned);
  cudaFree(d_next_conf);
  if (d_lm_norms) cudaFree(d_lm_norms);
  if (d_lm_est1) cudaFree(d_lm_est1);
  if (d_lm_prog_scratch) cudaFree(d_lm_prog_scratch);
  cudaFree(d_signs);
  for (void* p : d_secs) if (p) cudaFree(p);
  for (void* p : d_mtp_secs) if (p) cudaFree(p);
  if (d_mtp_exp_table) cudaFree(d_mtp_exp_table);
  mtp_k_vmm.Destroy();
  mtp_v_vmm.Destroy();
  if (d_mtp_idx_raw) cudaFree(d_mtp_idx_raw);
  mtp_idx_q8_vmm.Destroy();
  mtp_idx_sc_vmm.Destroy();
  k_vmm.Destroy();
  v_vmm.Destroy();
  cudaFree(d_idx_k_raw);
  idx_q8_vmm.Destroy();
  idx_sc_vmm.Destroy();
  cudaFree(d_gdn_state);
  cudaFree(d_gdn_conv);
  if (d_ple_conv_hist) cudaFree(d_ple_conv_hist);
  if (d_gdn_state_snaps) cudaFree(d_gdn_state_snaps);
  if (d_gdn_conv_snaps) cudaFree(d_gdn_conv_snaps);
  if (d_ple_hist_snaps) cudaFree(d_ple_hist_snaps);
  cudaFree(d_emb); cudaFree(d_res_hc); cudaFree(d_xn);
  cudaFree(d_lo_inj); cudaFree(d_lo_silu); cudaFree(d_inject); cudaFree(d_hc_gate);
  cudaFree(d_cur); cudaFree(d_rot); cudaFree(d_rot_q8); cudaFree(d_rot_xsc);
  if (d_ple_emb) cudaFree(d_ple_emb);
  if (d_ple_k) cudaFree(d_ple_k);
  if (d_ple_v) cudaFree(d_ple_v);
  if (d_ple_gated) cudaFree(d_ple_gated);
  if (d_ple_cin) cudaFree(d_ple_cin);
  cudaFree(d_qkvz); cudaFree(d_ba); cudaFree(d_gdn_conv_out); cudaFree(d_gdn_attn);
  cudaFree(d_gdn_norm_out); cudaFree(d_gdn_norm_rot); cudaFree(d_gdn_norm_q8); cudaFree(d_gdn_norm_xsc);
  if (d_gdn_wy_W) cudaFree(d_gdn_wy_W);
  if (d_gdn_wy_U) cudaFree(d_gdn_wy_U);
  if (d_gdn_wy_Qg) cudaFree(d_gdn_wy_Qg);
  if (d_gdn_wy_KT) cudaFree(d_gdn_wy_KT);
  if (d_gdn_wy_M) cudaFree(d_gdn_wy_M);
  if (d_gdn_wy_gend) cudaFree(d_gdn_wy_gend);
  cudaFree(d_qsa_qfull); cudaFree(d_qsa_q); cudaFree(d_qsa_gate); cudaFree(d_qsa_k); cudaFree(d_qsa_v);
  cudaFree(d_idx_q); cudaFree(d_idx_q_q8); cudaFree(d_idx_q_sc); cudaFree(d_idx_kraw);
  cudaFree(d_idx_scores); cudaFree(d_idx_sel);
  cudaFree(d_top512_hist); cudaFree(d_top512_fhist); cudaFree(d_top512_meta);
  cudaFree(d_top512_cidx); cudaFree(d_top512_ckey);
  cudaFree(d_hc_q8); cudaFree(d_hc_xsc); cudaFree(d_sh_q8); cudaFree(d_sh_xsc);
  cudaFree(d_exp_mid_q8); cudaFree(d_exp_mid_xsc);
  cudaFree(d_part_out); cudaFree(d_part_lse); cudaFree(d_qsa_out); cudaFree(d_qsa_rot);
  cudaFree(d_qsa_q8); cudaFree(d_qsa_xsc);
  cudaFree(d_block_out); cudaFree(d_ffn_out_f32); cudaFree(d_moe_sorted_bk); cudaFree(d_moe_work); cudaFree(d_moe_n_work);
  cudaFree(d_router_logits); cudaFree(d_top8_ids); cudaFree(d_top8_w); cudaFree(d_sh_sig);
  cudaFree(d_sh_mid); cudaFree(d_exp_mid); cudaFree(d_exp_mid_rot); cudaFree(d_all_top8);
  cudaFree(d_logits); cudaFree(d_next_toks);
  if (d_h_nextn) cudaFree(d_h_nextn);
  if (d_prev_h_tail) cudaFree(d_prev_h_tail);
  if (d_mtp_h_a) cudaFree(d_mtp_h_a);
  if (d_mtp_h_b) cudaFree(d_mtp_h_b);
  if (d_mtp_eh_in) cudaFree(d_mtp_eh_in);
  if (d_mtp_res_hc) cudaFree(d_mtp_res_hc);
  for (auto& kv : fwd_graphs) {
    if (kv.second.exec_l0) cudaGraphExecDestroy(kv.second.exec_l0);
    if (kv.second.exec_rest) cudaGraphExecDestroy(kv.second.exec_rest);
  }
  for (auto& kv : mtp_graphs) {
    if (kv.second) cudaGraphExecDestroy(kv.second);
  }
  cudaFreeHost(h_pos0_pinned);
  cudaFree(d_pos0);
  cudaStreamDestroy(stream);
  return 0;
}
