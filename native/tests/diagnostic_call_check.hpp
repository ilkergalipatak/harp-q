#pragma once
#include "../src/cache_diagnostics_internal.hpp"
#include <cstdlib>
#include <cstdio>

// Test-only wrapper: an invalid observation cannot be mistaken for the injected runtime error.
template<class Operation>
auto ObservedRun(Operation operation) {
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  using namespace harpq::native_runtime::diagnostics;
  Collector collector;
  Binding binding(collector);
  const auto verify = [&](bool exception) {
    const auto& r = collector.result();
    if (!r.available || !r.valid || !r.closed || r.exception != exception) {
      std::fprintf(stderr, "invalid Run observation: available=%d valid=%d closed=%d exception=%d expected=%d\n",
                   r.available, r.valid, r.closed, r.exception, exception);
      std::abort();
    }
  };
  try {
    auto result = operation();
    verify(false);
    return result;
  } catch (...) { verify(true); throw; }
#else
  return operation();
#endif
}
