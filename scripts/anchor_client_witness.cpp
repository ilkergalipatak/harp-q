// Called by the live model after the last token, before freeing the model/context.
// Uses the installed CUDA ABI; no allocation or context creation for identity-only.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <unistd.h>

extern "C" int hq_client_witness() {
    const char *key=std::getenv("HARPQ_ADMISSION_FD");
    if (!key) return 0;
    char *end=nullptr;long fd=std::strtol(key,&end,10);
    if (*key=='\0' || *end || fd<3 || fd>65535) return 1;
    timeval timeout{30,0};
    if (setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout))) return 2;
    auto sendline=[&](const std::string &s){return send(fd,s.data(),s.size(),MSG_NOSIGNAL)==static_cast<ssize_t>(s.size());};
    auto driver=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    if (!driver) return 3;
    using IntFn=int(*)(int*);using UuidFn=int(*)(void*,int);
    auto current=reinterpret_cast<IntFn>(dlsym(driver,"cuCtxGetDevice"));
    auto count=reinterpret_cast<IntFn>(dlsym(driver,"cuDeviceGetCount"));
    auto uuid=reinterpret_cast<UuidFn>(dlsym(driver,"cuDeviceGetUuid"));
    int ordinal=-1,n=0;std::array<unsigned char,16> bytes{};
    if (!current || !count || !uuid || current(&ordinal) || ordinal!=0 || count(&n) || n!=1 || uuid(bytes.data(),ordinal)) return 4;
    std::string gpu="GPU-";char hex[3]{};
    for (size_t i=0;i<bytes.size();++i) {
        if (i==4 || i==6 || i==8 || i==10) gpu+='-';
        std::snprintf(hex,sizeof(hex),"%02x",static_cast<unsigned>(bytes[i]));gpu+=hex;
    }
    if (!sendline("CLIENT "+std::to_string(getpid())+" "+gpu)) return 5;
    char cmd[2]={};if (recv(fd,cmd,sizeof(cmd),MSG_TRUNC)!=1) return 6;
    if (*cmd=='I') return sendline("IDENTITY") ? 0 : 7;
    utsname kernel{};const char *limit=std::getenv("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT");
    if (*cmd!='C' || uname(&kernel) || std::strcmp(kernel.sysname,"Linux") ||
        strcasestr(kernel.release,"microsoft") || strcasestr(kernel.release,"wsl") ||
        !limit || gpu+"=2560M"!=limit || !std::getenv("CUDA_MPS_PIPE_DIRECTORY")) return 8;
    auto rt=dlopen("libcudart.so.12",RTLD_NOW|RTLD_LOCAL);if (!rt) return 9;
    auto alloc=reinterpret_cast<int(*)(void**,size_t)>(dlsym(rt,"cudaMalloc"));
    auto release=reinterpret_cast<int(*)(void*)>(dlsym(rt,"cudaFree"));
    auto clear=reinterpret_cast<int(*)()>(dlsym(rt,"cudaGetLastError"));
    if (!alloc || !release || !clear) return 10;
    std::string codes="CODES";
    for (int mib : {16,2561,16}) {
        void *p=nullptr;int rc=alloc(&p,static_cast<size_t>(mib)<<20);
        if (!rc && release(p)) return 11;
        clear();codes+=" "+std::to_string(rc);
        if (rc!=(mib==2561 ? 2 : 0)) {sendline(codes);return 12;}
    }
    return sendline(codes) ? 0 : 13;
}
