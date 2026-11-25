#include "../src/cache_diagnostics_internal.hpp"
#include <iostream>
#include <stdexcept>
#include <type_traits>

using namespace harpq::native_runtime::diagnostics;
void Require(bool ok) { if (!ok) { throw std::runtime_error("diagnostic assertion failed"); } }
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
std::int64_t tick = 0;
std::int64_t Now() noexcept { return tick; }
void Run(bool fail = false) {
  HARPQ_DIAG_CALL();
  tick += 2;
  HARPQ_DIAG_SCOPE(outer, Workspace);
  tick += 3;
  {
    HARPQ_DIAG_SCOPE(inner, Validate);
    tick += 5;
    if (fail) { throw std::runtime_error("original failure"); }
  }
  tick += 7;
  HARPQ_DIAG_SET(outer, Finalize);
  tick += 11;
}
#endif
int main() {
  try {
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
    static_assert(std::is_nothrow_destructible_v<Scope>);
    static_assert(std::is_nothrow_destructible_v<Call>);
    static_assert(sizeof(Collector) <= 16384);
    Collector c(Now);
    Require(!c.result().available);
    {
      Binding binding(c);
      Run();
      auto r = c.result();
      Require(r.available && r.valid && r.closed && !r.exception && r.total_ns == 28);
      Require(r.phases[static_cast<int>(Phase::Workspace)].ns == 10);
      Require(r.phases[static_cast<int>(Phase::Validate)].ns == 5);
      Require(r.phases[static_cast<int>(Phase::Finalize)].ns == 11);
      Require(r.phases[static_cast<int>(Phase::Other)].ns == 2);
      Require(r.phases[static_cast<int>(Phase::Workspace)].count == 1);
      {
        Call call;
        Scope parent(Phase::SsdWait);
        const auto t=tick;
        tick+=30;
        c.extent(t+1,t+18,t+24);
      }
      Require(c.result().valid && c.result().total_ns==30 && c.result().extent_groups==1);
      Require(c.result().extent_read_ns==17 && c.result().extent_crc_ns==6);
      { Call call; c.extent(tick,tick,tick); }
      Require(!c.result().valid);
      { Call call; Scope parent(Phase::SsdWait); c.extent(tick,tick+2,tick+1); }
      Require(!c.result().valid);
      Run(); Require(c.result().valid && c.result().extent_groups==0);
      try { Run(true); Require(false); }
      catch (const std::runtime_error& e) { Require(std::string(e.what()) == "original failure"); }
      r = c.result();
      Require(r.valid && r.closed && r.exception && r.total_ns == 10);
      Require(r.phases[static_cast<int>(Phase::Validate)].ns == 5);
      Require(r.phases[static_cast<int>(Phase::Finalize)].count == 0);
      Run(); Require(c.result().valid && c.result().total_ns == 28); // No stale exception/counts.
      {
        Call call;
        tick -= 1; // Regressing clock is not clamped into a passing zero.
      }
      Require(!c.result().valid);
      Run(); Require(c.result().valid);
      { Call outer; Call nested; }
      Require(!c.result().valid);
      Run(); Require(c.result().valid);
      {
        Call call;
        // Explicit low-level API tests invalid balance without allocating a stack.
        for (int i = 0; i < 17; ++i) { c.enter(Phase::Validate); }
      }
      Require(!c.result().valid);
      Run(); Require(c.result().valid);
    }
    Run(); Require(c.result().total_ns == 28); // Detached runtime cannot mutate the collector.
#else
    // Arguments are not evaluated in default-OFF builds, even without optimization.
    HARPQ_DIAG_CALL();
    HARPQ_DIAG_SCOPE(unused, NoSuchPhase);
    HARPQ_DIAG_SET(unused, NoSuchPhase);
#endif
    std::cout << "cache diagnostics checks passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
