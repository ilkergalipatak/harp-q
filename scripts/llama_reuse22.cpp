// Narrow experiment executable, leaving the pinned conventional control unchanged.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
#ifdef HARPQ_HISTORY64
    constexpr int positions=64;
#else
    constexpr int positions=22;
#endif
    std::array<llama_token,positions> ids;
    for (auto &id: ids) if (!(std::cin >> id) || id < 0 || id >= 32000) return 2;
    std::string extra;
    if (std::cin >> extra) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
#ifdef HARPQ_SMALLER_BOARD
    mp.n_gpu_layers=10;
#else
    mp.n_gpu_layers=14;
#endif
    mp.use_mmap=true;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model))!=32000) return 3;
    auto cp=llama_context_default_params(); cp.n_ctx=256; cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=8;
    auto *ctx=llama_init_from_model(model,cp);
    if (!ctx) return 3;
    auto b=llama_batch_init(1,0,1); b.n_tokens=1; b.n_seq_id[0]=1; b.seq_id[0][0]=0; b.logits[0]=1;
    for (int i=0;i<positions;++i) {
        b.token[0]=ids[i]; b.pos[0]=i;
        const auto start=std::chrono::steady_clock::now();
        if (llama_decode(ctx,b)) return 4;
        llama_synchronize(ctx);
        const float *y=llama_get_logits_ith(ctx,0);
        if (!y) return 5;
        const auto top=std::max_element(y,y+32000)-y;
        const auto stop=std::chrono::steady_clock::now();
        std::cerr << "reuse_step " << i << ' ' << top << ' '
                  << std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count() << '\n';
        if (std::fwrite(y,sizeof(float),32000,stdout)!=32000) return 5;
    }
    llama_batch_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return std::fflush(stdout)==0 ? 0 : 5;
}
