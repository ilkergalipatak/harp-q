// Isolated one-slot H2D control for the pinned, archived Mistral W6 packet path.
// No model, kernels, disk I/O or direction other than H2D inside the profiler range.
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

int main() try {
    constexpr size_t cap = 256 * 1024;
    const std::map<size_t,size_t> expected{{139284,29184},{226324,3072},{261140,2048}};
    std::map<size_t,size_t> seen;
    std::vector<size_t> order;
    size_t size;
    while (std::cin >> size) {
        if (!expected.count(size) || ++seen[size] > expected.at(size))
            throw std::runtime_error("invalid packet size/count");
        order.push_back(size);
    }
    if (!std::cin.eof() || seen != expected) throw std::runtime_error("incomplete copy plan");
    cudaDeviceProp prop{};
    check(cudaSetDevice(0)); check(cudaGetDeviceProperties(&prop,0));
    if (std::string(prop.name) != "NVIDIA GeForce RTX 4090") throw std::runtime_error("wrong device");
    void *raw=nullptr;
    if (posix_memalign(&raw,4096,cap)) throw std::bad_alloc();
    std::unique_ptr<void,decltype(&std::free)> host(raw,&std::free);
    auto *src=static_cast<std::uint8_t*>(host.get());
    for (size_t i=0;i<cap;++i) src[i]=static_cast<std::uint8_t>((i*41)^(i>>9));
    void *dst=nullptr; cudaStream_t stream{};
    check(cudaHostRegister(src,cap,cudaHostRegisterDefault)); check(cudaMalloc(&dst,cap));
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto copy=[&](size_t n) {
        check(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
    };
    std::vector<std::uint8_t> back(cap);
    for (const auto &entry:expected) {
        const size_t n=entry.first;
        check(cudaMemset(dst,0,cap));check(cudaDeviceSynchronize());copy(n);
        check(cudaMemcpy(back.data(),dst,cap,cudaMemcpyDeviceToHost));
        if (!std::equal(back.begin(),back.begin()+n,src) ||
                !std::all_of(back.begin()+n,back.end(),[](auto v){return v==0;}))
            throw std::runtime_error("isolated copy failed byte/guard check");
    }
    check(cudaProfilerStart());
    for (size_t n:order) copy(n);
    check(cudaProfilerStop());
    check(cudaStreamDestroy(stream));check(cudaFree(dst));check(cudaHostUnregister(src));
    std::cout << "validated H2D calls: " << order.size() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';return 1;
}
