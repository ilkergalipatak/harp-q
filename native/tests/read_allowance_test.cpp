#include "../src/read_allowance.hpp"
#include <cstdint>
#include <limits>
using harpq::native_runtime::detail::ReadAllowance;
template<class F> bool throws(F f) { try { f(); } catch(const std::exception&) { return true; } return false; }
int main() {
  ReadAllowance a;
  a.Charge(4096);  // disabled
  if (!throws([&]{a.End();})) return 1;
  a.Begin(8191); a.Charge(4096);
  if (!throws([&]{a.Begin(999999);}) || !throws([&]{a.Charge(4096);}) || a.End()!=4096) return 2;
  a.Begin(0); if (!throws([&]{a.Charge(4096);}) || a.End()!=0) return 3;
  const auto max=std::numeric_limits<std::uint64_t>::max();
  a.Begin(max); a.Charge(max-4096); a.Charge(4096);
  if (!throws([&]{a.Charge(1);}) || a.End()!=max) return 4;
  a.Begin(4096); a.Charge(4096); return a.End()==4096 ? 0 : 5;
}
