// Existing W6 READV backend, including CRC and host slot handoff, without H2D or compute.
#include "harpq/cuda_direct_packet_io.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace harpq::native_runtime;
using Clock = std::chrono::steady_clock;
struct Group { unsigned file{}, count{}; std::array<PacketReadRequest,4> req; };

static std::uint64_t block_reads() {
    std::ifstream io("/proc/self/io");
    std::string k; std::uint64_t v;
    while (io >> k >> v) if (k=="read_bytes:") return v;
    throw std::runtime_error("missing process block reads");
}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("usage: replay WEIGHTS < PLAN");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop,0)!=cudaSuccess || std::string(prop.name)!="NVIDIA GeForce RTX 4090")
        throw std::runtime_error("wrong CUDA device");
    std::vector<Group> groups(6328);
    std::size_t total=0, packets=0;
    for (auto& g:groups) {
        if (!(std::cin >> g.file >> g.count) || g.file>=3 || g.count<2 || g.count>4)
            throw std::runtime_error("bad extent");
        for (unsigned i=0;i<g.count;++i) {
            auto& r=g.req[i];
            if (!(std::cin >> r.file_offset >> r.logical_bytes >> r.physical_bytes >> r.expected_crc32c >> r.packet_id)
                    || !r.logical_bytes || r.logical_bytes>r.physical_bytes || r.physical_bytes>262144
                    || r.file_offset%4096 || r.physical_bytes%4096) throw std::runtime_error("bad packet");
            total+=r.physical_bytes; ++packets;
        }
    }
    std::string extra;
    if (total!=4048015360ULL || packets!=25311 || (std::cin>>extra) || !std::cin.eof())
        throw std::runtime_error("wrong forward");
    CudaPacketRing ring({4,262144,4096});
    std::array<std::unique_ptr<CudaDirectPackFile>,3> files;
    const char* names[]={"base.pack","refine-1.pack","refine-2.pack"};
    for (unsigned i=0;i<3;++i) {
        const auto path=std::filesystem::path(argv[1])/names[i];
        if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("not a pack file");
        files[i]=std::make_unique<CudaDirectPackFile>(ring,path.string(),std::filesystem::file_size(path),
                                                     DirectPacketIoConfig{1});
        if (!files[i]->direct_capability().supported) throw std::runtime_error("direct I/O unavailable");
    }
    std::uint64_t physical=0,logical=0;
    auto before=block_reads();
    auto start=Clock::now();
    for (const auto& g:groups) {
        std::array<const PacketReadRequest*,4> refs{};
        for (unsigned i=0;i<g.count;++i) refs[i]=&g.req[i];
        auto extent=files[g.file]->ReadExtent(refs,g.count);
        if (!extent.valid || extent.parallel_auth) throw std::runtime_error("short read or checksum failure");
        for (unsigned i=0;i<g.count;++i) if (!extent.packets[i]) throw std::runtime_error("missing ready slot");
        physical+=extent.physical; logical+=extent.logical;
    }
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    auto reads=block_reads()-before;
    if (physical!=total || reads!=total || ns<=0) throw std::runtime_error("incomplete storage replay");
    std::cout<<"{\"physical\":"<<physical<<",\"logical\":"<<logical<<",\"process_read_bytes\":"<<reads
             <<",\"extents\":"<<groups.size()<<",\"packets\":"<<packets<<",\"elapsed_ns\":"<<ns<<"}\n";
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
