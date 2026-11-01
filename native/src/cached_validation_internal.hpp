#pragma once
namespace harpq::native_runtime::detail {
// Compiled in the runtime object, not inferred from the caller's build flags.
[[nodiscard]] bool BorrowedValidationEnabled() noexcept;
}
