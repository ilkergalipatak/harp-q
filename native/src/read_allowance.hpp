#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace harpq::native_runtime::detail {
// Reserve the full aligned extent before opening/submitting a miss. A failed or
// short read never returns credit, so completed bytes cannot exceed the allowance.
class ReadAllowance {
 public:
  void Begin(std::uint64_t limit) {
    if (limit_) throw std::logic_error("weight read budget already active");
    limit_=limit; charged_=0;
  }
  void Charge(std::uint64_t bytes) {
    if (!limit_) return;
    if (bytes>*limit_-charged_) throw std::runtime_error("aligned weight read budget exhausted before SSD request");
    charged_+=bytes;
  }
  std::uint64_t End() {
    if (!limit_) throw std::logic_error("no weight read budget active");
    limit_.reset();return charged_;
  }
 private:
  std::optional<std::uint64_t> limit_;
  std::uint64_t charged_=0;
};
}
