// Linux-only diagnostic sampled after synchronization, outside the forward timer.
#pragma once
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <sys/resource.h>

static long long pressure_field(const std::map<std::string,long long>& m,const char* k){
    return m.at(k);
}
static std::map<std::string,long long> pressure_read(const std::string& path){
    std::ifstream f(path);
    std::map<std::string,long long> m;
    std::string k; long long n;
    while(f>>k>>n)m[k]=n;
    return m;
}
static void pressure_sample(int rep,int q,int pos,long long ns,long long since){
    const char* group=std::getenv("GX_GROUP"); if(!group)std::abort();
    auto cg=pressure_read(std::string(group)+"/memory.stat"),io=pressure_read("/proc/self/io");
    rusage ru{}; if(getrusage(RUSAGE_SELF,&ru))std::abort();
    std::cerr<<"GXPRESS "<<rep<<" "<<q<<" "<<pos<<" "<<ns<<" "<<since<<" "
             <<pressure_field(io,"read_bytes:")<<" "<<ru.ru_majflt<<" "<<pressure_field(cg,"file")<<" "
             <<pressure_field(cg,"anon")<<" "<<pressure_field(cg,"workingset_refault_file")<<" "
             <<pressure_field(cg,"pgmajfault")<<"\n";
}
