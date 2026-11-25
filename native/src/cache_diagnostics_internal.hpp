#pragma once
// Private host-clock diagnostics. No packet storage, CUDA operations or public runtime API.
#include <array>
#include <cstdint>
#include <cstddef>
#ifndef HARPQ_ENABLE_CACHE_DIAGNOSTICS
#define HARPQ_ENABLE_CACHE_DIAGNOSTICS 0
#endif

namespace harpq::native_runtime::diagnostics {
enum class Phase : std::size_t {
  Other, Workspace, Seed, Policy, SourceSetup, SsdWait, Validate, RamCopy, Enqueue, Compute, Finalize, Count
};
inline constexpr std::array<const char*, static_cast<std::size_t>(Phase::Count)> names{
  "other", "workspace", "stage_seed", "policy_ownership", "ssd_source_setup", "ssd_submit_wait",
  "host_validation", "ram_copy", "transfer_enqueue", "compute_wait_finite", "finalization"};
struct Aggregate { std::uint64_t ns = 0, count = 0; };
struct Observation {
  bool available = false, valid = true, closed = false, exception = false;
  std::uint64_t total_ns = 0;
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  std::uint64_t extent_groups = 0, extent_read_ns = 0, extent_crc_ns = 0;
#endif
  std::array<Aggregate, names.size()> phases{};
};
}

#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
#include <chrono>
#include <exception>
#include <limits>
namespace harpq::native_runtime::diagnostics {
inline std::int64_t ClockNow() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
class Collector {
 public:
  using Clock = std::int64_t (*)() noexcept;
  struct Token { Phase previous = Phase::Other; unsigned depth = 0; bool active = false; };
  explicit Collector(Clock clock = ClockNow) noexcept : clock_(clock) {}
  const Observation& result() const noexcept { return result_; }
  bool running() const noexcept { return running_; }
  void invalidate() noexcept { result_.valid = false; }
  bool begin() noexcept {
    if (running_) { invalidate(); return false; }
    result_ = {};
    result_.available = running_ = true;
    depth_ = 0; current_ = Phase::Other;
    start_ = last_ = last_extent_end_ = clock_();
    if (start_ < 0) { invalidate(); }
    result_.phases[0].count = 1;
    return true;
  }
  Token enter(Phase phase) noexcept {
    if (!running_) { return {}; }
    if (depth_ == 16 || !legal(phase)) { invalidate(); return {}; }
    const Token token{current_, ++depth_, true};
    change(phase);
    return token;
  }
  void set(Phase phase, const Token& token) noexcept {
    if (!token.active) { return; }
    if (!running_ || depth_ != token.depth || !legal(phase)) { invalidate(); return; }
    change(phase);
  }
  void leave(const Token& token) noexcept {
    if (!token.active) { return; }
    if (!running_ || depth_ != token.depth) { invalidate(); return; }
    account(); current_ = token.previous; --depth_;
  }
  // A subdivision of SsdWait, never added to the exclusive phase ledger.
  void extent(std::int64_t start, std::int64_t read, std::int64_t checked) noexcept {
    if (!running_ || current_ != Phase::SsdWait || start < last_ || start < last_extent_end_ ||
        start < 0 || read < start || checked < read) { invalidate(); return; }
    add(result_.extent_groups, 1);
    add(result_.extent_read_ns, static_cast<std::uint64_t>(read-start));
    add(result_.extent_crc_ns, static_cast<std::uint64_t>(checked-read));
    last_extent_end_ = checked;
  }
  void finish(bool exception) noexcept {
    if (!running_) { invalidate(); return; }
    account();
    if (depth_ != 0 || last_ < start_) { invalidate(); }
    else { result_.total_ns = static_cast<std::uint64_t>(last_) - static_cast<std::uint64_t>(start_); }
    std::uint64_t sum = 0;
    for (const auto& phase : result_.phases) { add(sum, phase.ns); }
    if (sum != result_.total_ns) { invalidate(); }
    result_.exception = exception; result_.closed = true; running_ = false;
  }
 private:
  static bool legal(Phase phase) noexcept { return static_cast<std::size_t>(phase) < names.size(); }
  void add(std::uint64_t& destination, std::uint64_t amount) noexcept {
    if (amount > std::numeric_limits<std::uint64_t>::max() - destination) { invalidate(); }
    else { destination += amount; }
  }
  void account() noexcept {
    const auto now = clock_();
    if (now < 0 || now < last_ || now < last_extent_end_) { invalidate(); return; }
    add(result_.phases[static_cast<std::size_t>(current_)].ns,
        static_cast<std::uint64_t>(now) - static_cast<std::uint64_t>(last_));
    last_ = now;
  }
  void change(Phase phase) noexcept {
    account(); current_ = phase;
    add(result_.phases[static_cast<std::size_t>(phase)].count, 1);
  }
  Clock clock_;
  Observation result_{};
  std::int64_t start_ = 0, last_ = 0, last_extent_end_ = 0;
  Phase current_ = Phase::Other;
  unsigned depth_ = 0;
  bool running_ = false;
};
inline thread_local Collector* active = nullptr;
class Binding {
 public:
  explicit Binding(Collector& collector) noexcept : previous_(active) {
    if (active && active->running()) { active->invalidate(); collector.invalidate(); }
    else { active = &collector; attached_ = true; }
  }
  ~Binding() noexcept { if (attached_) { active = previous_; } }
  Binding(const Binding&) = delete;
  Binding& operator=(const Binding&) = delete;
 private:
  Collector* previous_;
  bool attached_ = false;
};
class Call {
 public:
  Call() noexcept : collector_(active), exceptions_(std::uncaught_exceptions()) {
    owned_ = collector_ && collector_->begin();
  }
  ~Call() noexcept { if (owned_) { collector_->finish(std::uncaught_exceptions() > exceptions_); } }
  Call(const Call&) = delete;
  Call& operator=(const Call&) = delete;
 private:
  Collector* collector_;
  int exceptions_;
  bool owned_;
};
class Scope {
 public:
  explicit Scope(Phase phase) noexcept : collector_(active) {
    if (collector_) { token_ = collector_->enter(phase); }
  }
  ~Scope() noexcept { if (collector_) { collector_->leave(token_); } }
  void set(Phase phase) noexcept { if (collector_) { collector_->set(phase, token_); } }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
 private:
  Collector* collector_;
  Collector::Token token_{};
};
static_assert(sizeof(Collector) + sizeof(Binding) + sizeof(Call) + 16 * sizeof(Scope) <= 16384);
}
#define HARPQ_DIAG_CALL() ::harpq::native_runtime::diagnostics::Call harpq_diag_call
#define HARPQ_DIAG_SCOPE(name, phase) ::harpq::native_runtime::diagnostics::Scope name( \
    ::harpq::native_runtime::diagnostics::Phase::phase)
#define HARPQ_DIAG_SET(name, phase) name.set(::harpq::native_runtime::diagnostics::Phase::phase)
#else
#define HARPQ_DIAG_CALL() ((void)0)
#define HARPQ_DIAG_SCOPE(name, phase) ((void)0)
#define HARPQ_DIAG_SET(name, phase) ((void)0)
#endif
