// Supplemental llama.cpp b6000 control. Model placement is checked from stderr.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

int main(int argc,char **argv) {
    if(argc!=3) return 2;
    const int layers=std::stoi(argv[2]);
    if(layers!=11 && layers!=23) return 2;
    std::array<llama_token,24> input;
    for(auto &i:input) if(!(std::cin>>i) || i<0 || i>=32000) return 2;
    std::string extra;
    if(std::cin>>extra) return 2;
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=layers;mp.use_mmap=true;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if(!model || llama_vocab_n_tokens(llama_model_get_vocab(model))!=32000) return 3;
    auto cp=llama_context_default_params();
    cp.n_ctx=256;cp.n_batch=cp.n_ubatch=128;cp.n_threads=cp.n_threads_batch=8;
    auto *ctx=llama_init_from_model(model,cp);
    if(!ctx) return 3;
    using clock=std::chrono::steady_clock;
    for(int panel=0;panel<2;++panel) {
        llama_memory_clear(llama_get_memory(ctx),true);llama_synchronize(ctx);
        for(int i=0;i<12;++i) {
            auto &fed=input[panel*12+i];
            auto begin=clock::now();
            if(llama_decode(ctx,llama_batch_get_one(&fed,1))) return 4;
            llama_synchronize(ctx);
            const auto *y=llama_get_logits_ith(ctx,-1);
            if(!y) return 5;
            auto chosen=std::max_element(y,y+32000)-y;
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-begin).count();
            if(!std::all_of(y,y+32000,[](float v){return std::isfinite(v);})) return 5;
            std::cout<<panel<<' '<<i<<' '<<fed<<' '<<chosen<<' '<<ns<<'\n';
        }
    }
    llama_free(ctx);llama_model_free(model);llama_backend_free();
}
