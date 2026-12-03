// One authenticated Mistral common extent, driver API only. Not a model/latency benchmark.
#include <cuda.h>
#include "picosha2.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <link.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t input_bytes=33030144, output_bytes=58720256UL*4;
constexpr off_t offset=699392000, file_size=2253774848LL;
constexpr char input_pin[]="9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9";
constexpr char output_pin[]="60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1";
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void cuda(CUresult rc){if(rc!=CUDA_SUCCESS){const char* why=nullptr;cuGetErrorString(rc,&why);
    throw std::runtime_error(why?why:"CUDA driver failure");}}
int forbidden(dl_phdr_info* info,size_t,void*){
    const std::string name=info->dlpi_name;
    return name.find("libtorch")!=name.npos || name.find("libtriton")!=name.npos ||
           name.find("libpython")!=name.npos || name.find("libcublas")!=name.npos;
}
int run(const char* pack,const char* image,const char* seal){
    std::ifstream f(image,std::ios::binary|std::ios::ate);
    const auto len=f.tellg();require(len>0 && len<1048576,"invalid cubin size");
    std::vector<unsigned char> binary(static_cast<size_t>(len));
    f.seekg(0);require(bool(f.read(reinterpret_cast<char*>(binary.data()),len)),"cubin read");
    require(picosha2::hash256_hex_string(binary)==seal,"cubin seal");
    void* aligned=nullptr;require(posix_memalign(&aligned,4096,input_bytes)==0,"aligned scratch");
    std::unique_ptr<unsigned char,decltype(&std::free)> data(static_cast<unsigned char*>(aligned),&std::free);
    int fd=open(pack,O_RDONLY|O_DIRECT|O_NOFOLLOW|O_CLOEXEC);require(fd>=0,"O_DIRECT open");
    struct stat s{};require(fstat(fd,&s)==0 && S_ISREG(s.st_mode) && s.st_size==file_size,"pack identity");
    auto got=pread(fd,data.get(),input_bytes,offset);int closed=close(fd);
    require(got==static_cast<ssize_t>(input_bytes) && closed==0,"incomplete direct read");
    if(picosha2::hash256_hex_string(data.get(),data.get()+input_bytes)!=input_pin){
        std::cerr<<"input seal rejected before CUDA initialization\n";return 3;
    }
    cuda(cuInit(0));int count=0;cuda(cuDeviceGetCount(&count));require(count==1,"single visible device required");
    CUdevice dev;cuda(cuDeviceGet(&dev,0));CUuuid uuid{};cuda(cuDeviceGetUuid(&uuid,dev));
    const unsigned char expected[]={0xed,0x86,0x18,0xeb,0x07,0xd2,0xc1,0x3f,0x78,0xc3,0x19,0x64,0x8f,0xaf,0x90,0xb8};
    require(std::memcmp(uuid.bytes,expected,sizeof(expected))==0,"wrong physical GPU");
    CUcontext ctx;cuda(cuDevicePrimaryCtxRetain(&ctx,dev));cuda(cuCtxSetCurrent(ctx));
    CUmodule module;CUfunction kernel;cuda(cuModuleLoadData(&module,binary.data()));
    cuda(cuModuleGetFunction(&kernel,module,"emit"));
    CUdeviceptr src,dst,scratch=0;cuda(cuMemAlloc(&src,input_bytes));cuda(cuMemAlloc(&dst,output_bytes));
    cuda(cuMemcpyHtoD(src,data.get(),input_bytes));data.reset();
    void* args[]={&src,&dst,&scratch};cuda(cuLaunchKernel(kernel,58720256/1024,1,1,128,1,1,0,nullptr,args,nullptr));
    cuda(cuCtxSynchronize());
    std::vector<unsigned char> chunk(4<<20);picosha2::hash256_one_by_one hash;
    for(size_t i=0;i<output_bytes;i+=chunk.size()){
        const auto n=std::min(chunk.size(),output_bytes-i);cuda(cuMemcpyDtoH(chunk.data(),dst+i,n));
        hash.process(chunk.begin(),chunk.begin()+n);
    }
    hash.finish();const auto actual=picosha2::get_hash_hex_string(hash);
    require(actual==output_pin,"full expanded tensor differs from independent quantized oracle");
    require(!dl_iterate_phdr(forbidden,nullptr),"unexpected ML runtime dependency");
    cuda(cuMemFree(dst));cuda(cuMemFree(src));cuda(cuModuleUnload(module));cuda(cuDevicePrimaryCtxRelease(dev));
    std::cout<<"{\"direct_calls\":1,\"model_read\":"<<input_bytes<<",\"h2d\":"<<input_bytes
             <<",\"oracle_d2h\":"<<output_bytes<<",\"full_sha256\":\""<<actual<<"\"}\n";
    return 0;
}
}
int main(int argc,char** argv){
    try{require(argc==4,"expected pack, cubin and cubin SHA-256");return run(argv[1],argv[2],argv[3]);}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
