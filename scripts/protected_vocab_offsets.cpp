// Offline source-coordinate witness, not a model or an inference benchmark.
#include "llama.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    auto p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(
        llama_model_load_from_file(argv[1], p), llama_model_free);
    if (!m) return 3;
    auto *v = llama_model_get_vocab(m.get());
    if (llama_vocab_n_tokens(v) != 32000) return 4;
    std::string text(std::istreambuf_iterator<char>(std::cin), {});
    if (text.empty() || text.size() > (32U << 20)) return 5;
    std::vector<llama_token> ids(text.size() + 16);
    int n = llama_tokenize(v, text.data(), text.size(), ids.data(), ids.size(), false, true);
    if (n < 1) return 6;
    std::vector<int32_t> wire;
    wire.reserve(2*n);
    size_t pos = 0;
    for (int i = 0; i < n; ++i) {
        char buf[512];
        int size = llama_token_to_piece(v, ids[i], buf, sizeof(buf), 0, true);
        if (size < 0) return 7;
        const int skip = (i == 0 && size && buf[0] == ' ');  // SentencePiece dummy prefix.
        if (text.compare(pos, size-skip, buf+skip, size-skip) != 0) {
            std::cerr << "non-round-tripping source bytes at token " << i << '\n';
            return 8;
        }
        wire.push_back(ids[i]);
        wire.push_back(static_cast<int32_t>(pos));
        pos += size-skip;
    }
    if (pos != text.size()) return 9;
    std::cout.write(reinterpret_cast<const char *>(wire.data()), wire.size()*sizeof(int32_t));
    return std::cout.good() ? 0 : 10;
}
