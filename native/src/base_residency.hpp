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
  std::unordered_map<const ContainerChunk*, CompactSlot> compact, second;
  std::size_t occupied = 0;
  CompactSlot* Compact(const ContainerChunk& chunk, std::size_t stage=0) {
    if (stage>1 || (stage==1 && second.empty())) return nullptr;
    auto& slots=stage==0 ? compact : second;
    const auto it = slots.find(&chunk);
    return it == slots.end() ? nullptr : &it->second;
  }
  void ClearCompact() {
    for (auto& item : compact) item.second.resident = false;
    for (auto& item : second) item.second.resident = false;
    occupied = 0;
  }
};
inline BaseResidency SelectBaseResidency(const std::vector<ChunkedMatrix>& matrices,
                                         std::size_t gpu_slots, std::size_t ram_slots,
                                         std::size_t compact_bytes = 0, bool spare_second=false) {
  struct Item { const std::string* matrix; const ContainerChunk* chunk; };
  BaseResidency result;
  if (!gpu_slots && !ram_slots && !compact_bytes) return result;
  std::vector<Item> bases;
  for (const auto& m : matrices) for (const auto& c : m.chunks) {
    if (c.stages[0] && c.stages[0]->available) bases.push_back({&m.id, &c});
  }
  auto rank=[&](std::size_t stage) { std::sort(bases.begin(), bases.end(), [stage](const Item& a, const Item& b) {
    const auto n = a.chunk->stages[stage]->request.logical_bytes;
    const auto m = b.chunk->stages[stage]->request.logical_bytes;
    if (n != m) return n > m;
    if (*a.matrix != *b.matrix) return *a.matrix < *b.matrix;
    return a.chunk->index < b.chunk->index;
  }); };
  rank(0);
  std::size_t offset = 0;
  auto reserve=[&](const Item& item,std::size_t stage,auto& slots) {
    const auto n=item.chunk->stages[stage]->request.logical_bytes;
    const auto pad=(64-n%64)%64;
    if (!n || n>compact_bytes-offset || pad>compact_bytes-offset-n) return;
    const auto span=static_cast<std::size_t>(n+pad);
    slots.emplace(item.chunk,BaseResidency::CompactSlot{offset,span});
    offset+=span;
  };
  for (const auto& item : bases) {
    if (result.gpu.size() < gpu_slots) result.gpu.insert(item.chunk);
    else if (compact_bytes) reserve(item,0,result.compact);
    else if (result.ram.size() < ram_slots) result.ram.insert(item.chunk);
    else break;
  }
  if (spare_second && offset<compact_bytes && result.gpu.size()+result.compact.size()==bases.size()) {
    bases.erase(std::remove_if(bases.begin(),bases.end(),[](const Item& i) {
      return !i.chunk->stages[1] || !i.chunk->stages[1]->available;
    }),bases.end());
    rank(1);
    for (const auto& item:bases) reserve(item,1,result.second);
  }
  return result;
}
}  // namespace harpq::native_runtime::detail
