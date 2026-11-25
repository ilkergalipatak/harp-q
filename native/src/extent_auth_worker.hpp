#pragma once
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace harpq::native_runtime::detail {
// One synchronous caller, one reusable helper. Never owns packet bytes or publishes a slot.
class ExtentAuthWorker final {
 public:
  using Job=bool (*)(void*,bool);
  ExtentAuthWorker() : thread_([this]{ Loop(); }) {}
  ~ExtentAuthWorker() {
    { std::lock_guard<std::mutex> lock(mu_); stopping_=true; }
    cv_.notify_one();
    thread_.join();
  }
  bool Both(void* state,Job job) {
    { std::lock_guard<std::mutex> lock(mu_); state_=state; job_=job; error_=nullptr; }
    cv_.notify_one();
    bool first=false;
    std::exception_ptr error;
    try { first=job(state,false); } catch (...) { error=std::current_exception(); }
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock,[this]{return !job_;});
    // Even when the caller throws, its stack and filling leases outlive both reads.
    if (error) std::rethrow_exception(error);
    if (error_) std::rethrow_exception(error_);
    return first && second_;
  }
 private:
  void Loop() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      cv_.wait(lock,[this]{return stopping_ || job_;});
      if (stopping_) return;
      auto job=job_; auto state=state_;
      lock.unlock();
      bool result=false;
      std::exception_ptr error;
      try { result=job(state,true); } catch (...) { error=std::current_exception(); }
      lock.lock();
      second_=result; error_=error; job_=nullptr; state_=nullptr;
      cv_.notify_one();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_=false,second_=false;
  void* state_=nullptr;
  Job job_=nullptr;
  std::exception_ptr error_;
  std::thread thread_;
};
}
