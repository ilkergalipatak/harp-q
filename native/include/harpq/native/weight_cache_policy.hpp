#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace harpq::native_runtime {

struct WeightCacheConfig {
  std::uint64_t packet_capacity_bytes = 256 * 1024;
  std::uint64_t gpu_cache_bytes = 0, ram_cache_bytes = 0;
  bool selective_base = false;  // Opt-in immutable catalog plan, not a new packet format.
  bool compact_ram = false;     // Variable-length slots only for statically selected bases.
  bool reuse_stage_source = false;  // No speculative reads; close at each matrix-stage boundary.
  bool extent_reads = false;        // Four pinned slots; only zero-cache or static base admission.
  bool second_ram = false;          // Optional second stage in unused compact RAM; never evict a base.
  void Validate() const;
};

// Matrix IDs come from the verified reader (valid UTF-8); byte ordering is unsigned.
struct CacheKey {
  std::string matrix_id;
  std::uint64_t chunk_index = 0, stage = 0;
  bool operator==(const CacheKey& other) const noexcept;
};
bool CacheKeyLess(const CacheKey& first, const CacheKey& second) noexcept;

struct CachePolicyCounters {
  std::uint64_t admissions = 0, dependency_bypasses = 0, capacity_bypasses = 0;
  std::uint64_t evictions = 0, cascade_victims = 0;
};
struct CachePolicyEntry {
  CacheKey key;
  std::size_t slot = 0;
  std::uint64_t logical_bytes = 0, last_use = 0, held = 0;
};
struct CachePolicySnapshot {
  // Modeled payload reservation; this policy allocates metadata, not weight bytes.
  std::uint64_t reserved_bytes = 0, occupied_bytes = 0, high_water_bytes = 0;
  CachePolicyCounters counters;
  std::vector<CachePolicyEntry> entries;
};

class WeightCacheTier;
class WeightCachePolicyTestAccess;
class CacheAdmission final {
 public:
  const CacheKey& key() const noexcept { return key_; }
  const char* reason() const noexcept;
  std::optional<std::size_t> slot() const noexcept { return slot_; }
  const std::vector<CacheKey>& evicted() const noexcept { return evicted_; }

 private:
  friend class WeightCacheTier;
  enum class Reason { kPresent, kAdmit, kDependency, kCapacity };
  CacheAdmission(CacheKey key, const WeightCacheTier* owner, std::uint64_t revision)
      : key_(std::move(key)), owner_(owner), revision_(revision) {}
  CacheKey key_;
  const WeightCacheTier* owner_;
  std::uint64_t revision_;
  Reason reason_ = Reason::kCapacity;
  std::optional<std::size_t> slot_;
  std::vector<CacheKey> evicted_;
};

// Owner-thread confined, no payload/IO/CUDA. Plans cannot outlive their tier.
// Plan is read-only; Commit rejects stale/foreign plans before any mutation.
// Caller must complete and release victim payload consumers before Commit.
class WeightCacheTier final {
 public:
  WeightCacheTier(std::uint64_t capacity_bytes, std::uint64_t packet_capacity_bytes);
  WeightCacheTier(const WeightCacheTier&) = delete;
  WeightCacheTier& operator=(const WeightCacheTier&) = delete;
  WeightCacheTier(WeightCacheTier&&) = delete;
  WeightCacheTier& operator=(WeightCacheTier&&) = delete;

  bool Contains(const CacheKey& key) const noexcept;
  void ValidatePacket(const CacheKey& key, std::uint64_t logical_bytes) const;
  CacheAdmission Plan(const CacheKey& key) const;
  void Commit(const CacheAdmission& plan, std::uint64_t sequence, std::uint64_t logical_bytes);
  void Hold(const CacheKey& key);
  void Release(const CacheKey& key);
  bool CanClear() const noexcept;
  // Full, non-mutating clear preflight for atomic multi-tier clears (owner-thread only).
  void ValidateClear() const;
  void Clear();
  CachePolicySnapshot Snapshot() const;

 private:
  friend class WeightCachePolicyTestAccess;
  std::optional<std::size_t> Find(const CacheKey& key) const noexcept;
  std::uint64_t capacity_, packet_capacity_, revision_ = 0, high_water_ = 0;
  CachePolicyCounters counters_;
  std::vector<std::optional<CachePolicyEntry>> slots_;
};

}  // namespace harpq::native_runtime
