// Vocabulary-only cross-engine check, against the existing pinned llama.cpp headers.
#include "llama.h"
#include <iostream>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    auto p=llama_model_default_params();
    p.vocab_only=true; p.n_gpu_layers=0;
    auto *m=llama_model_load_from_file(argv[1],p);
    if(!m) return 3;
    auto *v=llama_model_get_vocab(m);
    if(llama_vocab_n_tokens(v)!=49152) return 4;
    std::string row;
    while(std::getline(std::cin,row,'\0')) {
        if(row.size()>65536) return 5;
        std::vector<llama_token> ids(row.size()+16);
        const auto n=llama_tokenize(v,row.data(),static_cast<int>(row.size()),ids.data(),
                                    static_cast<int>(ids.size()),false,false);
        if(n<0) return 6;
        for(int i=0;i<n;++i) std::cout << (i ? " " : "") << ids[i];
        std::cout << '\n';
    }
    llama_model_free(m);
    return std::cin.eof() && std::cout.good() ? 0 : 7;
}
