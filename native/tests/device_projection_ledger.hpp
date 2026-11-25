#pragma once
// Linux test linkage only. No runtime field is used to classify CUDA transfers.
#include "harpq/device_projection.hpp"
namespace harpq::projection_test {
using namespace native_runtime;
struct Ledger {
  std::uint64_t weights = 0, status = 0, activation_h2d = 0, activation_d2h = 0;
  std::size_t workspace_peak = 0, publication_bytes = 0;
  std::size_t delayed_copies = 0;
  std::size_t pitched_device_copies = 0;
};
std::unique_ptr<CachedChunkSession> Open(const std::string& path, WeightCacheConfig config);
// Bracket exactly one public operator (fixture copies happen outside).
void Begin(const ProgressiveGemvIoDeviceView& io, cudaStream_t caller, bool delay = false);
Ledger End();
void WatchIntermediate(const float* p, std::size_t count);
std::size_t FinishWatching();
void VerifyEmpty();
}  // namespace harpq::projection_test
