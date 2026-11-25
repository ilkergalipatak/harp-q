// Optional budget-study instrumentation; absent from the ordinary prefix control.
#include <cuda_runtime_api.h>
#include <fstream>
#include <string>
static bool scope_probe() {
    for (const int mib : {16,2561,16}) {
        void *p=nullptr;
        auto rc=cudaMalloc(&p,static_cast<size_t>(mib)<<20);
        std::cerr << "scope_malloc " << mib << " " << rc << "\n";
        if (rc==cudaSuccess && cudaFree(p)!=cudaSuccess) return false;
        if (rc!=(mib==2561 ? cudaErrorMemoryAllocation : cudaSuccess)) return false;
        cudaGetLastError();
    }
    return true;
}
static void scope_io() {
    std::ifstream f("/proc/self/io"); std::string key; long long value;
    while (f>>key>>value) if (key=="read_bytes:") {
        std::cerr << "scope_read_bytes " << value << "\n"; return;
    }
    std::abort();
}
