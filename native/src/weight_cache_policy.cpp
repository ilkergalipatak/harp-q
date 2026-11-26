#include "harpq/native/weight_cache_policy.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace harpq::native_runtime {
namespace {
void CheckAdd(std::uint64_t value, std::uint64_t increment = 1) {
  if (increment > std::numeric_limits<std::uint64_t>::max() - value) {
    throw std::overflow_error("weight-cache counter overflow");
  }
}
void ValidateKey(const CacheKey& key) {
  if (key.matrix_id.empty() || key.stage > 3) { throw std::invalid_argument("invalid cache key"); }
}
bool SameChunk(const CacheKey& a, const CacheKey& b) noexcept {
  return a.matrix_id == b.matrix_id && a.chunk_index == b.chunk_index;
}
bool VictimLess(const CachePolicyEntry& a, const CachePolicyEntry& b) noexcept {
  if ((a.key.stage == 0) != (b.key.stage == 0)) { return a.key.stage != 0; }
  if (a.last_use != b.last_use) { return a.last_use < b.last_use; }
  return CacheKeyLess(a.key, b.key);
}
}  // namespace

void WeightCacheConfig::Validate() const {
  if (second_ram && !compact_ram) throw std::invalid_argument("second stage needs compact RAM");
  if (extent_reads && (!reuse_stage_source || (!selective_base && (gpu_cache_bytes || ram_cache_bytes)) ||
      packet_capacity_bytes > 262144)) throw std::invalid_argument("extent reads require bounded slots and stable cache membership");
  if (compact_ram && (!selective_base || !ram_cache_bytes)) {
    throw std::invalid_argument("compact RAM requires selective base retention and a RAM budget");
  }
  const auto cap = packet_capacity_bytes;
  if (!cap || cap % 4096 || gpu_cache_bytes % cap || ram_cache_bytes % cap) {
    throw std::invalid_argument("invalid packet alignment or nonintegral cache slots");
  }
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  const auto slots = extent_reads ? 5u : 2u; // registered host slots + streaming device slot
  if (cap > maximum / slots || gpu_cache_bytes > maximum - slots * cap ||
      ram_cache_bytes > maximum - slots * cap - gpu_cache_bytes) {
    throw std::invalid_argument("combined payload reservation overflow");
  }
}
bool CacheKey::operator==(const CacheKey& other) const noexcept {
  return matrix_id == other.matrix_id && chunk_index == other.chunk_index && stage == other.stage;
}
bool CacheKeyLess(const CacheKey& a, const CacheKey& b) noexcept {
  if (a.matrix_id != b.matrix_id) {
    return std::lexicographical_compare(a.matrix_id.begin(), a.matrix_id.end(),
        b.matrix_id.begin(), b.matrix_id.end(), [](unsigned char x, unsigned char y) { return x < y; });
  }
  if (a.chunk_index != b.chunk_index) { return a.chunk_index < b.chunk_index; }
  return a.stage < b.stage;
}
const char* CacheAdmission::reason() const noexcept {
  switch (reason_) {
    case Reason::kPresent: return "present";
    case Reason::kAdmit: return "admit";
    case Reason::kDependency: return "dependency";
    case Reason::kCapacity: return "capacity";
  }
  return "invalid";
}
WeightCacheTier::WeightCacheTier(std::uint64_t capacity, std::uint64_t cap)
    : capacity_(capacity), packet_capacity_(cap) {
  WeightCacheConfig{cap, capacity, 0}.Validate();
  const auto count = capacity / cap;
  if (count > slots_.max_size()) { throw std::length_error("cache metadata exceeds addressable size"); }
  slots_.resize(static_cast<std::size_t>(count));
}
std::optional<std::size_t> WeightCacheTier::Find(const CacheKey& key) const noexcept {
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i] && slots_[i]->key == key) { return i; }
  }
  return std::nullopt;
}
bool WeightCacheTier::Contains(const CacheKey& key) const noexcept { return Find(key).has_value(); }
void WeightCacheTier::ValidatePacket(const CacheKey& key, std::uint64_t bytes) const {
  ValidateKey(key);
  if (!bytes || bytes > packet_capacity_) { throw std::invalid_argument("packet exceeds capacity"); }
  const auto index = Find(key);
  if (index && slots_[*index]->logical_bytes != bytes) {
    throw std::invalid_argument("immutable packet length changed");
  }
}
CacheAdmission WeightCacheTier::Plan(const CacheKey& key) const {
  ValidateKey(key);
  CacheAdmission plan(key, this, revision_);
  if (const auto found = Find(key)) {
    plan.reason_ = CacheAdmission::Reason::kPresent;
    plan.slot_ = found;
    return plan;
  }
  for (std::uint64_t stage = 0; stage < key.stage; ++stage) {
    if (!Contains({key.matrix_id, key.chunk_index, stage})) {
      plan.reason_ = CacheAdmission::Reason::kDependency;
      return plan;
    }
  }
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i]) {
      plan.reason_ = CacheAdmission::Reason::kAdmit;
      plan.slot_ = i;
      return plan;
    }
  }
  // A suffix is protected iff it contains an active hold or an incoming ancestor.
  // Index the highest protected stage once, rather than rescanning all slots per victim.
  std::map<std::pair<std::string, std::uint64_t>, std::uint64_t> protected_stages;
  for (const auto& slot : slots_) {
    if (slot->held) {
      auto& stage = protected_stages[{slot->key.matrix_id, slot->key.chunk_index}];
      stage = std::max(stage, slot->key.stage);
    }
  }
  if (key.stage) {
    auto& stage = protected_stages[{key.matrix_id, key.chunk_index}];
    stage = std::max(stage, key.stage - 1);
  }
  const CachePolicyEntry* victim = nullptr;
  for (const auto& slot : slots_) {
    const auto held = protected_stages.find({slot->key.matrix_id, slot->key.chunk_index});
    if (held != protected_stages.end() && held->second >= slot->key.stage) { continue; }
    if (!victim || VictimLess(*slot, *victim)) { victim = &*slot; }
  }
  if (!victim) { return plan; }
  plan.reason_ = CacheAdmission::Reason::kAdmit;
  for (const auto& slot : slots_) {
    if (SameChunk(slot->key, victim->key) && slot->key.stage >= victim->key.stage) {
      plan.evicted_.push_back(slot->key);
      plan.slot_ = plan.slot_ ? std::min(*plan.slot_, slot->slot) : slot->slot;
    }
  }
  std::sort(plan.evicted_.begin(), plan.evicted_.end(), [](const CacheKey& a, const CacheKey& b) {
    return a.stage > b.stage;
  });
  return plan;
}
void WeightCacheTier::Commit(const CacheAdmission& plan, std::uint64_t sequence, std::uint64_t bytes) {
  ValidatePacket(plan.key_, bytes);
  if (!sequence || plan.owner_ != this || plan.revision_ != revision_) {
    throw std::invalid_argument("invalid sequence or stale/foreign plan");
  }
  CheckAdd(revision_);
  switch (plan.reason_) {
    case CacheAdmission::Reason::kPresent:
      slots_[*plan.slot_]->last_use = sequence;
      break;
    case CacheAdmission::Reason::kAdmit: {
      CheckAdd(counters_.admissions);
      CheckAdd(counters_.evictions, plan.evicted_.size());
      const auto cascade = plan.evicted_.empty() ? 0 : plan.evicted_.size() - 1;
      CheckAdd(counters_.cascade_victims, cascade);
      // Copy strings before removing victims; allocation failure leaves residency intact.
      CachePolicyEntry entry{plan.key_, *plan.slot_, bytes, sequence, 0};
      for (const auto& key : plan.evicted_) { slots_[*Find(key)].reset(); }
      slots_[*plan.slot_] = std::move(entry);
      ++counters_.admissions;
      counters_.evictions += plan.evicted_.size();
      counters_.cascade_victims += cascade;
      const auto occupied = std::count_if(slots_.begin(), slots_.end(), [](const auto& s) { return s.has_value(); });
      high_water_ = std::max(high_water_, static_cast<std::uint64_t>(occupied) * packet_capacity_);
      break;
    }
    case CacheAdmission::Reason::kDependency:
      CheckAdd(counters_.dependency_bypasses);
      ++counters_.dependency_bypasses;
      break;
    case CacheAdmission::Reason::kCapacity:
      CheckAdd(counters_.capacity_bypasses);
      ++counters_.capacity_bypasses;
      break;
  }
  ++revision_;
}
void WeightCacheTier::Hold(const CacheKey& key) {
  const auto index = Find(key);
  if (!index) { throw std::invalid_argument("cannot hold nonresident packet"); }
  CheckAdd(revision_);
  CheckAdd(slots_[*index]->held);
  ++slots_[*index]->held;
  ++revision_;
}
void WeightCacheTier::Release(const CacheKey& key) {
  const auto index = Find(key);
  if (!index || !slots_[*index]->held) { throw std::invalid_argument("packet has no active hold"); }
  CheckAdd(revision_);
  --slots_[*index]->held;
  ++revision_;
}
bool WeightCacheTier::CanClear() const noexcept {
  return std::none_of(slots_.begin(), slots_.end(), [](const auto& s) { return s && s->held; });
}
void WeightCacheTier::ValidateClear() const {
  if (!CanClear()) { throw std::invalid_argument("cannot clear held cache"); }
  CheckAdd(revision_);
}
void WeightCacheTier::Clear() {
  ValidateClear();
  for (auto& slot : slots_) { slot.reset(); }
  ++revision_;
}
CachePolicySnapshot WeightCacheTier::Snapshot() const {
  CachePolicySnapshot result{capacity_, 0, high_water_, counters_, {}};
  for (const auto& slot : slots_) { if (slot) { result.entries.push_back(*slot); } }
  result.occupied_bytes = result.entries.size() * packet_capacity_;
  std::sort(result.entries.begin(), result.entries.end(), [](const auto& a, const auto& b) {
    return CacheKeyLess(a.key, b.key);
  });
  return result;
}
}  // namespace harpq::native_runtime
