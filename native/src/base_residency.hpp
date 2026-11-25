#pragma once
#include "harpq/native/chunked_container_reader.hpp"
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace harpq::native_runtime::detail {
// Pointers identify chunks only within the immutable reader that owns this plan.
// Ranking uses lengths and stable catalog identities, never addresses or access order.
struct BaseResidency {
  struct CompactSlot { std::size_t offset, span; bool resident = false; };
  std::unordered_set<const ContainerChunk*> gpu, ram;
  std::unordered_map<const ContainerChunk*, CompactSlot> compact;
  std::size_t occupied = 0;
  CompactSlot* Compact(const ContainerChunk& chunk) {
    const auto it = compact.find(&chunk);
    return it == compact.end() ? nullptr : &it->second;
  }
  void ClearCompact() {
    for (auto& item : compact) item.second.resident = false;
    occupied = 0;
  }
};
inline BaseResidency SelectBaseResidency(const std::vector<ChunkedMatrix>& matrices,
                                         std::size_t gpu_slots, std::size_t ram_slots,
                                         std::size_t compact_bytes = 0) {
  struct Item { const std::string* matrix; const ContainerChunk* chunk; };
  BaseResidency result;
  if (!gpu_slots && !ram_slots && !compact_bytes) return result;
  std::vector<Item> bases;
  for (const auto& m : matrices) for (const auto& c : m.chunks) {
    if (c.stages[0] && c.stages[0]->available) bases.push_back({&m.id, &c});
  }
  std::sort(bases.begin(), bases.end(), [](const Item& a, const Item& b) {
    const auto n = a.chunk->stages[0]->request.logical_bytes;
    const auto m = b.chunk->stages[0]->request.logical_bytes;
    if (n != m) return n > m;
    if (*a.matrix != *b.matrix) return *a.matrix < *b.matrix;
    return a.chunk->index < b.chunk->index;
  });
  std::size_t offset = 0;
  for (const auto& item : bases) {
    if (result.gpu.size() < gpu_slots) result.gpu.insert(item.chunk);
    else if (compact_bytes) {
      const auto n = item.chunk->stages[0]->request.logical_bytes;
      const auto pad = (64 - n % 64) % 64;
      const auto remaining = compact_bytes - offset;
      if (!n || n > remaining || pad > remaining - n) continue;
      const auto span = static_cast<std::size_t>(n + pad);
      result.compact.emplace(item.chunk, BaseResidency::CompactSlot{offset, span});
      offset += span;
    }
    else if (result.ram.size() < ram_slots) result.ram.insert(item.chunk);
    else break;
  }
  return result;
}
}  // namespace harpq::native_runtime::detail
