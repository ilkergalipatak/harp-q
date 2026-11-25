#include "../src/extent_auth_worker.hpp"
#include <array>
#include <stdexcept>
#include <thread>

using harpq::native_runtime::detail::ExtentAuthWorker;
int main() {
  ExtentAuthWorker worker;
  const auto owner=std::this_thread::get_id();
  std::thread::id last;
  for (int mode : {0,1,2,3,4,0}) {
    struct State { int mode; std::array<std::thread::id,2> thread{}; } state{mode};
    bool pass=false,threw=false;
    try {
      pass=worker.Both(&state,[](void* data,bool second) {
        auto& s=*static_cast<State*>(data);
        s.thread[second]=std::this_thread::get_id();
        if (s.mode==(second?4:3)) throw std::runtime_error("fixture failure");
        return s.mode!=(second?2:1);
      });
    } catch(const std::runtime_error&) { threw=true; }
    if (state.thread[0]!=owner || state.thread[1]==owner || state.thread[1]==std::thread::id{} ||
        (last!=std::thread::id{} && last!=state.thread[1]) || threw!=(mode>=3) || pass!=(mode==0))
      return 1;
    last=state.thread[1];
  }
}
