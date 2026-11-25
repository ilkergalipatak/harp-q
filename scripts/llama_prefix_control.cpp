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
#ifdef HARPQ_SCOPE
#include "llama_scope.hpp"
#endif

static int64_t now_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t)) std::abort();
    return static_cast<int64_t>(t.tv_sec)*1000000000+t.tv_nsec;
}

// A separate, untimed score path. No label is fed as the input at the same position.
static int score(llama_context *ctx) {
    auto b = llama_batch_init(128,0,1);
    for (int row=0; row<8; ++row) {
        llama_memory_clear(llama_get_memory(ctx),true);
        b.n_tokens=128;
        for (int i=0; i<128; ++i) {
            if (!(std::cin >> b.token[i]) || b.token[i]<0 || b.token[i]>=32000) return 2;
            b.pos[i]=i; b.n_seq_id[i]=1; b.seq_id[i][0]=0; b.logits[i]=1;
        }
        if (llama_decode(ctx,b)) return 4;
        llama_synchronize(ctx);
        for (int i=0; i<128; ++i) {
            const auto *y=llama_get_logits_ith(ctx,i);
            if (!y || std::fwrite(y,sizeof(float),32000,stdout)!=32000) return 5;
        }
    }
    llama_batch_free(b);
    return std::fflush(stdout)==0 ? 0 : 5;
}

int main(int argc, char **argv) {
    const bool quality = argc==4 && std::string(argv[3])=="quality";
    const bool sustained = argc==6 && std::string(argv[5])=="--sustained";
    if (!quality && !sustained && argc!=5) return 2; // GGUF, GPU layers, prefix length, parent launch timestamp
    const int layers = std::stoi(argv[2]), n = quality ? 128 : std::stoi(argv[3]);
    const int64_t launch = quality ? 0 : std::stoll(argv[4]);
    if (layers<0 || layers>33 || (n != 16 && n != 32 && n != 64 && n != 128)) return 2;
#ifdef HARPQ_SCOPE
    if (!quality && !scope_probe()) return 6;
#endif
    std::vector<llama_token> prompt(n);
    if (!quality)
        for (auto &id : prompt) if (!(std::cin >> id) || id < 0 || id >= 32000) return 2;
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
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    if (quality) {
        int result = score(ctx);
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        return result;
    }
    llama_synchronize(ctx);
    int64_t ready = now_ns();
#ifdef HARPQ_SCOPE
    scope_io();
#endif
    llama_token token = 0;
    if (sustained && llama_vocab_eos(llama_model_get_vocab(model))!=2) return 3;
    for (int step=0; step<(sustained ? 32 : 4); ++step) {
        auto batch = step ? llama_batch_get_one(&token,1) : llama_batch_get_one(prompt.data(),n);
        if (llama_decode(ctx,batch)) return 4;
        llama_synchronize(ctx);
        auto *logits = llama_get_logits_ith(ctx,-1);
        if (!logits || !std::all_of(logits,logits+32000,[](float v){return std::isfinite(v);})) return 5;
        token = static_cast<llama_token>(std::max_element(logits,logits+32000)-logits);
        // Flush on each token, not after the whole continuation.
        std::cout << step << ' ' << token << ' ' << launch << ' ' << ready << ' ' << now_ns() << std::endl;
#ifdef HARPQ_SCOPE
        scope_io();
#endif
        if (sustained && token==2) break;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
