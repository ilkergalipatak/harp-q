// External conventional offload control. Build against the pinned llama.cpp tree in docs.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string>
#include <vector>
#ifdef HARPQ_HISTORY_IO
#include <fstream>
static uint64_t history_read_bytes() {
    std::ifstream f("/proc/self/io");
    std::string key; uint64_t count;
    while (f >> key >> count) if (key == "read_bytes:") return count;
    std::abort();
}
#endif
#ifdef HARPQ_ANCHOR_ADMISSION
extern "C" int hq_client_witness();
#endif
#ifdef HARPQ_SCOPE
#include "llama_scope.hpp"
#endif

static int64_t now_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t)) std::abort();
    return static_cast<int64_t>(t.tv_sec)*1000000000+t.tv_nsec;
}

// A separate, untimed score path. No label is fed as the input at the same position.
static int score(llama_context *ctx, int rows, int columns, bool history=false) {
    auto b = llama_batch_init(columns,0,1);
    for (int row=0; row<rows; ++row) {
        llama_memory_clear(llama_get_memory(ctx),true);
        for (int start=0; start<columns;) {
          b.n_tokens=history ? (start==0 ? 16 : 1) : columns;
          for (int i=0; i<b.n_tokens; ++i) {
            if (!(std::cin >> b.token[i]) || b.token[i]<0 || b.token[i]>=32000) return 2;
            b.pos[i]=start+i; b.n_seq_id[i]=1; b.seq_id[i][0]=0; b.logits[i]=1;
          }
#ifdef HARPQ_HISTORY_IO
          const auto before_io = history_read_bytes();
#endif
#ifdef HARPQ_HISTORY_PROFILE
          const auto begin = now_ns();
#endif
          if (llama_decode(ctx,b)) return 4;
          llama_synchronize(ctx);
#ifdef HARPQ_HISTORY_PROFILE
          if (history) {
            if (!llama_get_logits_ith(ctx,b.n_tokens-1)) return 5;
            std::cerr << "history_step " << start << ' ' << b.n_tokens << ' '
                      << now_ns()-begin << '\n';
          }
#endif
#ifdef HARPQ_HISTORY_IO
          const auto after_io = history_read_bytes();
          std::cerr << "history_io " << start << ' ' << before_io << ' ' << after_io << '\n';
#endif
          for (int i=0; i<b.n_tokens; ++i) {
            const auto *y=llama_get_logits_ith(ctx,i);
            if (!y || std::fwrite(y,sizeof(float),32000,stdout)!=32000) return 5;
          }
          start+=b.n_tokens;
        }
    }
    llama_batch_free(b);
    return std::fflush(stdout)==0 ? 0 : 5;
}

// Two independent KV sequences; width=1 interleaves their rounds, width=2 shares a decode.
static int cohort_run(llama_context *ctx, const std::vector<llama_token>& ids, int width) {
    if (ids.size()!=32 || (width!=1 && width!=2)) return 2;
    auto b=llama_batch_init(32,0,1);
    llama_token chosen[2]{};
    int result=0;
    for (int step=0; step<4 && !result; ++step) {
        const int cols=step ? 1 : 16;
        for (int first=0; first<2 && !result; first+=width) {
            b.n_tokens=width*cols;
            for (int lane=0; lane<width; ++lane) {
                int id=first+lane;
                for (int j=0; j<cols; ++j) {
                    int i=lane*cols+j;
                    b.token[i]=step ? chosen[id] : ids[id*16+j];
                    b.pos[i]=step ? 15+step : j;
                    b.n_seq_id[i]=1;b.seq_id[i][0]=id;b.logits[i]=(j==cols-1);
                }
            }
            if (llama_decode(ctx,b)) {result=4;break;}
            llama_synchronize(ctx);
            for (int lane=0; lane<width; ++lane) {
                auto *y=llama_get_logits_ith(ctx,(lane+1)*cols-1);
                if (!y || !std::all_of(y,y+32000,[](float v){return std::isfinite(v);})) {result=5;break;}
                int id=first+lane;
                chosen[id]=static_cast<llama_token>(std::max_element(y,y+32000)-y);
                std::cout << id << ' ' << chosen[id] << ' ' << now_ns() << std::endl;
                if (chosen[id]==2 && step<3) {result=7;break;} // this fixed study needs all eight events
            }
#ifdef HARPQ_SCOPE
            scope_io();
#endif
        }
    }
    llama_batch_free(b);
    return result;
}

int main(int argc, char **argv) {
    const bool short_quality = argc==4 && std::string(argv[3])=="quality64";
    const bool prompt_quality = argc==4 && std::string(argv[3])=="quality16";
    const bool history = argc==4 && std::string(argv[3])=="quality-history64";
    const bool quality = history || prompt_quality || short_quality || (argc==4 && std::string(argv[3])=="quality");
    const bool incremental = argc==4 && std::string(argv[3])=="quality-stream32";
    const bool common_wire=argc==6 && std::string(argv[5])=="--wire-common";
    const bool wire=common_wire || (argc==6 && std::string(argv[5])=="--wire-own");
    const bool sustained = argc==6 && std::string(argv[5])=="--sustained";
    const int cohort=argc==6 && std::string(argv[5])=="--cohort-1" ? 1 :
                     argc==6 && std::string(argv[5])=="--cohort-2" ? 2 : 0;
    if (!quality && !incremental && !sustained && !cohort && !wire && argc!=5) return 2; // GGUF, GPU layers, prefix length, parent launch timestamp
    const int layers = std::stoi(argv[2]), n = incremental ? 16 : quality ? 128 : std::stoi(argv[3]);
    const int64_t launch = quality || incremental ? 0 : std::stoll(argv[4]);
    if (layers<0 || layers>33 || (n != 16 && n != 32 && n != 64 && n != 128)) return 2;
#ifdef HARPQ_SCOPE
    if (!quality && !incremental && !scope_probe()) return 6;
#endif
    if (cohort && n!=16) return 2;
    std::vector<llama_token> prompt(cohort ? 2*n : n);
    int limit=sustained ? 32 : 4;
    if (wire && n!=16) return 2;
    if ((incremental || wire) && (!(std::cin >> limit) || limit<1 || (limit>32
#ifdef HARPQ_WIRE48
        && !(wire && limit==48)
#endif
#ifdef HARPQ_VERIFY48
        && !(incremental && limit<=48) // Untimed verifier accepts the observed length, including early EOS.
#endif
        ))) return 2;
    if (!quality)
        for (auto &id : prompt) if (!(std::cin >> id) || id < 0 || id >= 32000) return 2;
    std::vector<llama_token> fixed(common_wire ? limit-1 : 0);
    if (wire) {
        for (auto &id : fixed) if (!(std::cin>>id) || id<0 || id>=32000) return 2;
        std::string extra;
        if (std::cin>>extra) return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = layers;
    mp.use_mmap = true;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 32000) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 8;
    if (cohort) cp.n_seq_max=2;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    if (quality) {
        int result = history ? score(ctx,1,64,true) :
            score(ctx,short_quality ? 32 : 8,prompt_quality ? 16 : short_quality ? 64 : 128);
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        return result;
    }
    llama_synchronize(ctx);
    int64_t ready = now_ns();
    if (wire) std::cout << "READY " << ready << std::endl;
#ifdef HARPQ_SCOPE
    scope_io();
#endif
    llama_token token = 0;
    if (cohort) {
        int result=cohort_run(ctx,prompt,cohort);
        llama_free(ctx);llama_model_free(model);llama_backend_free();return result;
    }
    if ((sustained || wire) && llama_vocab_eos(llama_model_get_vocab(model))!=2) return 3;
    for (int step=0; step<limit; ++step) {
        if (incremental && step && (!(std::cin >> token) || token<0 || token>=32000)) return 2;
        auto batch = step ? llama_batch_get_one(&token,1) : llama_batch_get_one(prompt.data(),n);
        if (llama_decode(ctx,batch)) return 4;
        llama_synchronize(ctx);
        auto *logits = llama_get_logits_ith(ctx,-1);
        if (!logits || !std::all_of(logits,logits+32000,[](float v){return std::isfinite(v);})) return 5;
        if (incremental) {
            if (std::fwrite(logits,sizeof(float),32000,stdout)!=32000) return 5;
            continue;
        }
        const auto fed=step ? token : prompt.back();
        token = static_cast<llama_token>(std::max_element(logits,logits+32000)-logits);
        if (wire) {
            std::cout << "TOKEN " << step << ' ' << fed << ' ' << token << ' ' << now_ns() << std::endl;
            if (common_wire && step+1<limit) token=fixed[step];
            if (token==2) break;
            continue;
        }
        // Flush on each token, not after the whole continuation.
        std::cout << step << ' ' << token << ' ' << launch << ' ' << ready << ' ' << now_ns() << std::endl;
#ifdef HARPQ_SCOPE
        scope_io();
#endif
        if (sustained && token==2) break;
    }
    if (incremental) {
        std::string extra;
        if (std::cin >> extra) return 2;
        if (std::fflush(stdout)!=0) return 5;
    }
#ifdef HARPQ_ANCHOR_ADMISSION
    if (wire && hq_client_witness()) return 8;
#endif
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
