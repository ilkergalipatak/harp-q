#include "../src/base_residency.hpp"
#include <stdexcept>

using namespace harpq::native_runtime;

int main() {
  std::vector<ChunkedMatrix> matrices(2);
  matrices[0].id = "z";
  matrices[1].id = "a";
  for (auto& matrix : matrices) {
    matrix.chunks.resize(3);
    for (std::size_t i = 0; i < 3; ++i) {
      auto& c = matrix.chunks[i];
      c.index = i;
      c.stages[0] = ContainerStage{};
      c.stages[0]->available = true;
      c.stages[0]->request.logical_bytes = i == 2 ? 8000 : 6000;
    }
  }
  const auto& a = matrices[1].chunks;
  const auto& z = matrices[0].chunks;
  auto p = detail::SelectBaseResidency(matrices, 1, 2);
  if (p.gpu.size()!=1 || p.ram.size()!=2 || !p.gpu.count(&a[2]) ||
      !p.ram.count(&z[2]) || !p.ram.count(&a[0]))
    throw std::runtime_error("incorrect rank, tie or tier partition");
  const auto empty = detail::SelectBaseResidency(matrices, 0, 0);
  if (!empty.gpu.empty() || !empty.ram.empty()) throw std::runtime_error("nonempty zero budget");
  matrices[1].chunks[2].stages[0]->available = false;
  auto ram_only = detail::SelectBaseResidency(matrices, 0, 20);
  if (!ram_only.gpu.empty() || ram_only.ram.size()!=5 || ram_only.ram.count(&a[2]))
    throw std::runtime_error("admitted unavailable base");
  // GPU wins the longest available base. RAM offsets are independent of matrix traversal.
  auto compact = detail::SelectBaseResidency(matrices, 1, 0, 2*6016);
  if (!compact.gpu.count(&z[2]) || !compact.ram.empty() || compact.compact.size()!=2 ||
      compact.compact.at(&a[0]).offset!=0 || compact.compact.at(&a[1]).offset!=6016 ||
      compact.compact.at(&a[1]).span!=6016 || compact.compact.at(&a[1]).resident)
    throw std::runtime_error("compact exact boundary, stable ties or cold state");
  matrices[0].chunks[0].stages[0]->request.logical_bytes=128;
  auto tail = detail::SelectBaseResidency(matrices,1,0,6016+129);
  if (tail.compact.size()!=2 || tail.compact.at(&z[0]).offset!=6016 ||
      tail.compact.at(&z[0]).span!=128 || tail.compact.count(&a[2]))
    throw std::runtime_error("compact gap must fit smaller available tail, not an unavailable packet");
  if (!detail::SelectBaseResidency(matrices,0,0,127).compact.empty())
    throw std::runtime_error("over-budget compact admission");
  matrices[1].chunks[2].stages[0]->available=true;
  matrices[0].chunks[0].stages[0]->request.logical_bytes=6000;
  for (auto& matrix:matrices) for (auto& c:matrix.chunks) {
    c.stages[1]=ContainerStage{}; c.stages[1]->available=true;
    c.stages[1]->request.logical_bytes=129;
  }
  matrices[1].chunks[0].stages[1]->available=false;
  constexpr std::size_t base_bytes=8000+4*6016;
  auto spare=detail::SelectBaseResidency(matrices,1,0,base_bytes+192,true);
  const auto* slot=spare.Compact(a[1],1);
  if (spare.occupied || !slot || slot->resident || slot->offset!=base_bytes || slot->span!=192 ||
      spare.Compact(a[0],1) || spare.Compact(a[2],1) || spare.Compact(a[1],2))
    throw std::runtime_error("wrong second stage, tie order, offset, or eager payload");
  for (auto budget:{base_bytes-1,base_bytes+191}) {
    auto no_credit=detail::SelectBaseResidency(matrices,1,0,budget,true);
    if (no_credit.Compact(a[1],1)) throw std::runtime_error("base first, second slot must fit exactly");
  }
  if (detail::SelectBaseResidency(matrices,1,0,base_bytes+192).Compact(a[1],1))
    throw std::runtime_error("second stage must be opt-in");
}
