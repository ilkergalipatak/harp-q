#include "harpq/native/weight_cache_policy.hpp"
#include "nlohmann/json.hpp"
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

using namespace harpq::native_runtime;
using Json = nlohmann::json;

namespace harpq::native_runtime {
class WeightCachePolicyTestAccess final {
 public:
  static void ExhaustRevision(WeightCacheTier& tier) {
    tier.revision_ = std::numeric_limits<std::uint64_t>::max();
  }
  static void ExhaustAdmissions(WeightCacheTier& tier) {
    tier.counters_.admissions = std::numeric_limits<std::uint64_t>::max();
  }
};
}

std::uint64_t UInt(const Json& value) {
  if (!value.is_number_integer() || (value.is_number_integer() && !value.is_number_unsigned() &&
      value.get<std::int64_t>() < 0)) { throw std::invalid_argument("expected uint64"); }
  return value.get<std::uint64_t>();
}
CacheKey Key(const Json& j) {
  return {j.at("matrix_id").get<std::string>(), UInt(j.at("chunk_index")), UInt(j.at("stage"))};
}
Json KeyJson(const CacheKey& k) {
  return {{"matrix_id", k.matrix_id}, {"chunk_index", k.chunk_index}, {"stage", k.stage}};
}
Json PlanJson(const CacheAdmission& p) {
  Json victims = Json::array();
  for (const auto& key : p.evicted()) { victims.push_back(KeyJson(key)); }
  return {{"key", KeyJson(p.key())}, {"reason", p.reason()},
          {"slot", p.slot() ? Json(*p.slot()) : Json(nullptr)}, {"evicted", victims}};
}
Json TierJson(const WeightCacheTier& tier) {
  const auto state = tier.Snapshot();
  Json entries = Json::array();
  for (const auto& entry : state.entries) {
    entries.push_back({{"key", KeyJson(entry.key)}, {"slot", entry.slot},
        {"logical_bytes", entry.logical_bytes}, {"last_use", entry.last_use}, {"held", entry.held}});
  }
  const auto& c = state.counters;
  return {{"reserved_bytes", state.reserved_bytes}, {"occupied_bytes", state.occupied_bytes},
      {"high_water_bytes", state.high_water_bytes}, {"entries", entries},
      {"counters", {{"admissions", c.admissions}, {"dependency_bypasses", c.dependency_bypasses},
        {"capacity_bypasses", c.capacity_bypasses}, {"evictions", c.evictions},
        {"cascade_victims", c.cascade_victims}}}};
}
void Require(bool condition) {
  if (!condition) { throw std::runtime_error("native policy self-test failed"); }
}
template <class Function> void Reject(Function f) {
  bool failed = false;
  try { f(); } catch (const std::exception&) { failed = true; }
  Require(failed);
}
void SelfTest() {
  constexpr std::uint64_t c = 4096;
  WeightCacheTier first(c, c), second(c, c);
  const CacheKey a{"a", 0, 0};
  const auto plan = first.Plan(a);
  Reject([&] { second.Commit(plan, 1, 20); });
  first.Clear();
  Reject([&] { first.Commit(plan, 1, 20); });
  Reject([&] { first.Commit(first.Plan(a), 0, 20); });
  Reject([&] { first.Commit(first.Plan(a), 1, c + 1); });
  Require(first.Snapshot().occupied_bytes == 0);
  Reject([] { WeightCacheConfig{0, 0, 0}.Validate(); });
  Reject([] { WeightCacheConfig{262144,0,0,false,false,false,true}.Validate(); });
  Reject([] { WeightCacheConfig{262144,262144,0,false,false,true,true}.Validate(); });
  Reject([] { WeightCacheConfig{524288,0,0,false,false,true,true}.Validate(); });
  Reject([] { WeightCacheConfig{4096, 4097, 0}.Validate(); });
  Reject([] { WeightCacheConfig{std::uint64_t{1} << 63, 0, 0}.Validate(); });
  WeightCacheTier tied(3 * c, c);
  for (const CacheKey& k : {CacheKey{"İ", 0, 0}, CacheKey{"z", 10, 0}, CacheKey{"z", 2, 0}}) {
    tied.Commit(tied.Plan(k), 1, 20);
  }
  Require(tied.Plan(a).evicted() == std::vector<CacheKey>{{"z", 2, 0}});
  Reject([&] { first.Plan({"", 0, 0}); });
  Reject([&] { first.Plan({"a", 0, 4}); });
  first.Commit(first.Plan(a), 1, 20);
  const auto before_preflight = TierJson(first);
  first.ValidateClear();
  Require(TierJson(first) == before_preflight && first.Snapshot().occupied_bytes == c);
  auto stale = first.Plan({"b", 0, 0});
  first.Hold(a);
  const auto held_state = TierJson(first);
  Reject([&] { first.ValidateClear(); });
  Require(TierJson(first) == held_state);
  Reject([&] { first.Commit(stale, 2, 20); });
  first.Release(a);
  WeightCachePolicyTestAccess::ExhaustAdmissions(first);
  Reject([&] { first.Commit(first.Plan({"b", 0, 0}), 2, 20); });
  Require(first.Contains(a));
  WeightCachePolicyTestAccess::ExhaustRevision(first);
  const auto exhausted_state = TierJson(first);
  Require(first.CanClear());  // Held-only predicate is deliberately not full clear preflight.
  Reject([&] { first.ValidateClear(); });
  Reject([&] { first.Clear(); });
  Require(first.Contains(a) && TierJson(first) == exhausted_state);
}

int main(int argc, char**) {
  try {
    if (argc == 2) { SelfTest(); return 0; }
    const auto input = Json::parse(std::cin);
    const auto& c = input.at("config");
    const WeightCacheConfig config{UInt(c.at("packet_capacity_bytes")), UInt(c.at("gpu_cache_bytes")),
                                   UInt(c.at("ram_cache_bytes"))};
    config.Validate();
    WeightCacheTier gpu(config.gpu_cache_bytes, config.packet_capacity_bytes);
    WeightCacheTier ram(config.ram_cache_bytes, config.packet_capacity_bytes);
    std::uint64_t sequence = 0;
    std::map<std::string, std::uint64_t> counters{{"requests", 0}, {"gpu_hits", 0}, {"ram_hits", 0},
        {"ssd_attempts", 0}, {"gpu_demand_bytes", 0}, {"ram_demand_bytes", 0}, {"ssd_demand_bytes", 0},
        {"h2d_bytes", 0}, {"ram_copy_bytes", 0}};
    Json results = Json::array();
    for (const auto& op : input.at("operations")) {
      Json event = nullptr;
      bool error = false;
      try {
        const auto action = op.at("op").get<std::string>();
        if (action == "demand") {
          const auto key = Key(op.at("key"));
          const auto bytes = UInt(op.at("logical_bytes"));
          gpu.ValidatePacket(key, bytes);
          ram.ValidatePacket(key, bytes);
          const bool good = op.value("load_succeeded", true);
          const std::string source = gpu.Contains(key) ? "gpu" : ram.Contains(key) ? "ram" : "ssd";
          if ((!good && source == "gpu") || sequence == std::numeric_limits<std::uint64_t>::max()) {
            throw std::invalid_argument("invalid load result/sequence");
          }
          ++sequence;
          ++counters["requests"];
          ++counters[source == "ssd" ? "ssd_attempts" : source + "_hits"];
          counters[source + "_demand_bytes"] += bytes;
          event = {{"sequence", sequence}, {"source", source}, {"ram", nullptr}, {"gpu", nullptr}};
          if (good) {
            if (source != "gpu") {
              const auto plan = ram.Plan(key);
              ram.Commit(plan, sequence, bytes);
              event["ram"] = PlanJson(plan);
              counters["h2d_bytes"] += bytes;
              if (source == "ram") { counters["ram_copy_bytes"] += bytes; }
            }
            const auto plan = gpu.Plan(key);
            gpu.Commit(plan, sequence, bytes);
            event["gpu"] = PlanJson(plan);
          }
        } else if (action == "clear") {
          if (!gpu.CanClear() || !ram.CanClear()) { throw std::invalid_argument("held cache"); }
          gpu.Clear(); ram.Clear();
        } else if (action == "hold" || action == "release") {
          auto& tier = op.at("tier") == "gpu" ? gpu : ram;
          const auto key = Key(op.at("key"));
          if (action == "hold") { tier.Hold(key); } else { tier.Release(key); }
        } else { throw std::invalid_argument("unknown operation"); }
      } catch (const std::exception&) { error = true; }
      results.push_back({{"event", event}, {"error", error}, {"snapshot", {{"sequence", sequence},
          {"counters", counters}, {"gpu", TierJson(gpu)}, {"ram", TierJson(ram)}}}});
    }
    std::cout << results.dump() << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
