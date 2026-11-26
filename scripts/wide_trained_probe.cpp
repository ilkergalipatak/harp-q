// Offline Linux evidence only. One matrix from the authenticated Python reader on stdin.
#include "harpq/progressive_gemv.hpp"
#include <cuda_profiler_api.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace harpq::native_runtime;

static void cu(cudaError_t rc) {
  if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Buffers {
  std::vector<void*> owned;
  template<class T> T* alloc(std::size_t n) {
    void* p=nullptr;cu(cudaMalloc(&p,n*sizeof(T)));owned.push_back(p);return static_cast<T*>(p);
  }
  ~Buffers(){for(auto* p:owned)cudaFree(p);}
};
template<class T> static void read(std::vector<T>& v) {
  if (!std::cin.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T)))
    throw std::runtime_error("incomplete trained projection input");
}
template<class T> static void copy(T* dst,const std::vector<T>& v) {
  cu(cudaMemcpy(dst,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
}

int main(int argc,char** argv) try {
  if (argc!=3) throw std::runtime_error("expected registered rows and columns");
  const unsigned r=std::stoul(argv[1]),k=std::stoul(argv[2]);
  if (!((r==4096&&(k==4096||k==14336))||(r==14336&&k==4096)))
    throw std::runtime_error("wrong shape");
  const size_t n=size_t(r)*k;
  Buffers mem;std::vector<float> x(k),y(r);read(x);
  auto* aligned=mem.alloc<float>(k);auto* offset=mem.alloc<float>(k+1)+1;auto* dst=mem.alloc<float>(r);
  copy(aligned,x);copy(offset,x);
  ProgressiveGemvDeviceView v{};v.geometry={r,k,r,k,128,128,128};v.stage_count=4;
  std::vector<std::uint8_t> codes(n/4);std::vector<std::uint16_t> scales(n/128);
  for(auto& stage:v.stages){
    read(codes);read(scales);
    auto* c=mem.alloc<std::uint8_t>(codes.size());auto* s=mem.alloc<std::uint16_t>(scales.size());
    copy(c,codes);copy(s,scales);stage={c,codes.size(),s,scales.size()};
  }
  if(std::cin.peek()!=std::char_traits<char>::eof())throw std::runtime_error("trailing trained-matrix bytes");
  cu(cudaProfilerStart());
  for(unsigned p=1;p<=4;++p)for(auto* input:std::array<float*,2>{aligned,offset}){
    ProgressiveGemvIoDeviceView io{input,k,nullptr,0,dst,r};cu(LaunchProgressiveGemv(io,v,p,nullptr));
    cu(cudaMemcpy(y.data(),dst,r*sizeof(float),cudaMemcpyDeviceToHost));
    if(!std::cout.write(reinterpret_cast<const char*>(y.data()),r*sizeof(float)))
      throw std::runtime_error("could not emit projection");
  }
  cu(cudaProfilerStop());
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
