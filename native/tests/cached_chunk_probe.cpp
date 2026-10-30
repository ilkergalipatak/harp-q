#include "harpq/cached_chunk_session.hpp"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#ifdef HARPQ_CACHED_CUDA
#include <cuda_runtime_api.h>
#endif

using namespace harpq::native_runtime;
namespace {
void Require(bool condition, const char* message) {
  if (!condition) { throw std::runtime_error(message); }
}
template <typename Error, typename F> void Reject(F&& operation, const char* message) {
  bool rejected = false;
  try { operation(); } catch (const Error&) { rejected = true; }
  Require(rejected, message);
}
static_assert(!std::is_copy_constructible_v<CachedChunkSession>);
static_assert(!std::is_move_constructible_v<CachedChunkSession>);

#ifdef HARPQ_CACHED_CUDA
void Reservations(const std::string& path) {
  for (const auto config : {WeightCacheConfig{}, WeightCacheConfig{8192, 0, 0},
                           WeightCacheConfig{8192, 16384, 24576},
                           WeightCacheConfig{8192, 0, 8192}}) {
    CachedChunkSession session(path, config);
    auto initial = session.Stats();
    Require(initial.memory.gpu_reserved_bytes == config.gpu_cache_bytes &&
            initial.memory.ram_reserved_bytes == config.ram_cache_bytes &&
            initial.memory.registered_host_bytes == config.packet_capacity_bytes &&
            initial.memory.streaming_device_bytes == config.packet_capacity_bytes,
            "incorrect fixed payload reservation");
    Require(initial.memory.gpu_occupied_bytes == 0 && initial.memory.ram_occupied_bytes == 0 &&
            initial.memory.device_vector_bytes == 0 && initial.memory.host_validation_peak_bytes == 0 &&
            initial.counters.requests == 0 && !initial.poisoned, "new session is not empty");
    Require(initial.memory.bookkeeping_bytes > 0, "missing measurable bookkeeping");
    initial.memory.gpu_reserved_bytes = 1;
    Require(session.Stats().memory.gpu_reserved_bytes == config.gpu_cache_bytes,
            "stats snapshot aliases session");
    for (int i = 0; i < 3; ++i) { session.ClearWeights(); }
    Reject<std::logic_error>([&] { static_cast<void>(session.Run("a/İ", {}, 1)); },
                             "K4 unexpectedly executes Run");
    Require(session.Stats().counters.requests == 0 && !session.Stats().poisoned,
            "unavailable Run mutated session");
  }
}
#endif
}

int main(int argc, char** argv) {
  try {
#ifdef HARPQ_CACHED_CUDA
    if (argc != 2) { return 2; }
    int devices = 0;
    Require(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "K4 requires a working CUDA device");
    Reservations(argv[1]);
    std::cout << "session reservation and unavailable-Run checks pass\n";
    return 0;
#else
    static_cast<void>(argc); static_cast<void>(argv);
    Reject<ContainerDirectUnavailable>([] { CachedChunkSession unavailable("unused"); },
                                       "unsupported session silently constructed");
    std::cout << "SKIP: session requires Linux CUDA + io_uring; rejecting API stub verified\n";
    return 77;
#endif
  } catch (const std::exception& error) {
    std::cerr << "cached session test failed: " << error.what() << '\n';
    return 1;
  }
}
