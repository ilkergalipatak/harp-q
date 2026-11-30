// Independent Granite control using the unmodified pinned libllama.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#ifdef HARPQ_PRESSURE_CLOCK
#include "granite_pressure_observer.hpp"
#endif

constexpr int V=49152;
using Clock=std::chrono::steady_clock;
#ifdef HARPQ_GRANITE_CAP
extern "C" bool gx_probe();
extern "C" void gx_report();
#endif

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    const std::string mode=argv[3];
    const bool history=mode=="quality-past8";
    const bool quality=mode=="quality" || history,timed=mode=="clock";
    if(!quality && !timed && mode!="fixed") return 2;
    const std::string ngl=argv[2];
    if(ngl!="4" && ngl!="25") return 2;
    const int prefix=history?8:0,rows=quality?64:2,cols=quality?65+prefix:7;
    std::vector<llama_token> ids(rows*cols);
    for(auto &id:ids) if(!(std::cin>>id) || id<0 || id>=V) return 2;
    std::string extra;if(std::cin>>extra) return 2;
#ifdef HARPQ_GRANITE_CAP
    if(!gx_probe())return 8;
    struct FinalBudget {~FinalBudget(){gx_report();}} budget;
#endif
#ifdef HARPQ_PRESSURE_CLOCK
    if(!timed)return 2;
    const auto epoch=Clock::now(); pressure_sample(-2,-1,-1,0,0);
#endif
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=std::stoi(ngl);mp.use_mmap=true;
    auto *m=llama_model_load_from_file(argv[1],mp);
    if(!m || llama_vocab_n_tokens(llama_model_get_vocab(m))!=V || llama_model_n_layer(m)!=24 ||
       llama_model_n_embd(m)!=1024) return 3;
    auto cp=llama_context_default_params();
    cp.n_ctx=128;cp.n_batch=cp.n_ubatch=64;cp.n_threads=cp.n_threads_batch=2;
    auto *ctx=llama_init_from_model(m,cp);if(!ctx) return 3;
    auto batch=llama_batch_init(64,0,1);
#ifdef HARPQ_PRESSURE_CLOCK
    pressure_sample(-2,-1,0,0,std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-epoch).count());
#endif
    std::vector<float> reference(timed?14*V:0);
    for(int rep=-1;rep<(timed?4:0);rep++) {
        for(int pos=0;pos<rows;pos++) {
            const int q=timed && rep%2!=0 ? 1-pos : pos;
            llama_memory_clear(llama_get_memory(ctx),true);
            if(history) {
                batch.n_tokens=prefix;
                for(int i=0;i<prefix;i++){
                    batch.token[i]=ids[q*cols+i];batch.pos[i]=i;
                    batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=0;
                }
                if(llama_decode(ctx,batch))return 4;
            }
            for(int s=0;s<(quality?1:7);s++) {
                const int n=quality?64:1;
                batch.n_tokens=n;
                for(int i=0;i<n;i++) {
                    batch.token[i]=ids[q*cols+prefix+s+i];batch.pos[i]=prefix+s+i;
                    batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=1;
                }
                llama_synchronize(ctx);auto begin=Clock::now();
                if(llama_decode(ctx,batch)) return 4;
                llama_synchronize(ctx);
                auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
#ifdef HARPQ_PRESSURE_CLOCK
                pressure_sample(rep,q,s,ns,std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-epoch).count());
#endif
                for(int i=0;i<n;i++) {
                    const float *z=llama_get_logits_ith(ctx,i);
                    if(!z || !std::all_of(z,z+V,[](float x){return std::isfinite(x);})) return 5;
                    if(!quality) {
                        if(timed) {
                            auto *ref=reference.data()+(q*7+s)*V;
                            if(rep==-1) std::memcpy(ref,z,V*sizeof(float));
                            else if(std::memcmp(ref,z,V*sizeof(float))!=0) return 6;
                        }
                        if(rep==-1 && !timed && std::fwrite(z,sizeof(float),V,stdout)!=V) return 5;
                        if(timed && rep>=0) std::cerr<<"GXCLOCK "<<rep<<" "<<q<<" "<<s<<" "<<ns<<"\n";
                    } else {
                        int32_t pred=static_cast<int32_t>(std::max_element(z,z+V)-z);
                        double peak=z[pred],sum=0;
                        for(int v=0;v<V;v++) sum+=std::exp(double(z[v])-peak);
                        int32_t target=ids[q*cols+prefix+i+1];
                        double loss=std::log(sum)+peak-z[target];
                        if(std::fwrite(&target,sizeof(target),1,stdout)!=1 || std::fwrite(&pred,sizeof(pred),1,stdout)!=1 ||
                           std::fwrite(&loss,sizeof(loss),1,stdout)!=1) return 5;
                    }
                }
            }
        }
    }
    if(timed && std::fwrite(reference.data(),sizeof(float),reference.size(),stdout)!=reference.size()) return 5;
    llama_batch_free(batch);llama_free(ctx);llama_model_free(m);llama_backend_free();
    return std::fflush(stdout)==0?0:5;
}
