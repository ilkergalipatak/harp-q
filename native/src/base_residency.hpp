#pragma once
#include "harpq/native/chunked_container_reader.hpp"
#include <algorithm>
#include <unordered_set>

namespace harpq::native_runtime::detail {
// Pointers identify chunks only within the immutable reader that owns this plan.
// Ranking uses lengths and stable catalog identities, never addresses or access order.
struct BaseResidency {
  std::unordered_set<const ContainerChunk*> gpu, ram;
};
inline BaseResidency SelectBaseResidency(const std::vector<ChunkedMatrix>& matrices,
                                         std::size_t gpu_slots, std::size_t ram_slots) {
  struct Item { const std::string* matrix; const ContainerChunk* chunk; };
  BaseResidency result;
  if (!gpu_slots && !ram_slots) return result;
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
  for (const auto& item : bases) {
    if (result.gpu.size() < gpu_slots) result.gpu.insert(item.chunk);
    else if (result.ram.size() < ram_slots) result.ram.insert(item.chunk);
    else break;
  }
  return result;
}
}  // namespace harpq::native_runtime::detail
