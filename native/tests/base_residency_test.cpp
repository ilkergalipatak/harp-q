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
}
