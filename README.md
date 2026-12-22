# HARP-Q

**Run `7B` to `744B` LLMs on constrained VRAM budgets with zero Host-RAM weight mirroring and zero mandatory Python runtime dependencies.**

HARP-Q (*Hierarchy-Aware Residual Progressive Quantization*) stores model weights once on NVMe in 4096-byte aligned progressive `2+2+2+2` bit-plane packets (`p1 = 2.125 bpw`, `p2 = 4.125 bpw`, `p3 = 6.125 bpw`, `p4 = 8.125 bpw`) protected by hardware SSE4.2 CRC32C checksums. Pure C++17/CUDA engines stream required layers or MoE experts directly from SSD into GPU VRAM via `O_DIRECT` (and Linux `io_uring`), keeping Host RAM at **`0.17–0.56 GB`** — even for `70.6B`, `116.8B`, and `744B` models.

---

## Key Capabilities

- **Zero Host-RAM Weight Mirror:** Stream `DeepSeek-R1-70B` (`141 GB` BF16) in `3.8 GB` VRAM + `0.53 GB` RAM, `Qwen4-35B-A3B` (`56.4B` w/ 20B PLE) up to **`1M` native context (`1,048,576` tokens)** in **`19.1–22.7 GB` VRAM + `0.30–0.36 GB` RAM** (**`77×` less RAM**, **`2.41×` faster 440K prefill**, and **100% 128K & 512K Needle-in-a-Haystack passkey recall** on `k4v2`/`rht2` KV), `gpt-oss:120b` (`234 GB` BF16) in `4.2–12.4 GB` VRAM + `0.24 GB` RAM, and **`GLM-5.3` (`744B`, `1,488 GB` BF16)** in **`15.7 GB` VRAM + `0.27 GB` RAM**.
- **Single-Pack Progressive Precision (`2+2+2+2`):** Base 2-bit stage (`p1`) is always executable; residual stages (`p2`–`p4`) refine quality in place and fall back safely on corrupt or missing optional packets without crashing.
- **Ada `sm_89` Pipelined Tensor Core Engines:** Custom 2-stage `cp.async` FP16 & INT8 (`mma.m16n8k32.s8`) + fused `RHT-128→Q8_128` prefill (**`285.1 TFLOP/s`** warp-split zero-spill `Gate+Up+SiLU`, `244.7 TFLOP/s` GEMM), in-register FlashAttention-2 (`1.13 ms`), Split-K FlashGQA, and resident/paged MoE + absorbed-MLA runtimes.
- **Zero-Dependency Runtime & vLLM/OpenAI + Ollama Server:** `harpq run`, `harpq chat`, `harpq serve` (simultaneous OpenAI/vLLM `/v1/*`, `/tokenize`, `/metrics` and Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps` endpoints), GGUF BPE/SentencePiece tokenization, and SSE/NDJSON streaming run on bare Python 3.11+ stdlib (no PyTorch, no `transformers`, no FastAPI needed at runtime).
- **100% Lossless Speculative Decoding:** Pair a small resident draft pack (`--draft-pack`) with a large streamed dense model, attach GLM-5.3's native `blk.78` MTP sidecar (`HQMTP001`), or run Qwen4-35B-A3B with confidence-gated native `blk.40` `MTP6` (`HQMTP401`), native Apache-2.0 `DFlash2` parallel block-diffusion drafter (`--dflash2-dir`), and adaptive prompt/generation n-gram lookup.

---

## Verified Single-GPU & Multi-GPU Highlights (RTX 4090 `sm_89`)

| Model | Params (BF16) | Pack Format | VRAM + Host RAM | Verified Performance |
|---|---:|---|---:|---|
| **Mistral-7B** (`d=16..2048` decode) | `7.24B` (`14.5 GB`) | `HQSP0001` | `4.4 GB` + `0.44 GB` | **`194.5 tok/s`** (`q4tier`, `+18.4%` vs `llama.cpp Q4_K_M`) |
| **Mistral-7B** (`pp=512` prefill, ABBA) | `7.24B` (`14.5 GB`) | `HQSP0001` | `4.4 GB` + `0.44 GB` | **`13,868–17,362 tok/s`** (**`+10% to +38%`** vs `llama.cpp FA1`, `≤ 0.026%` PPL Δ) |
| **Qwen3-Coder-30B-A3B** (MoE) | `30.5B` (`61.1 GB`) | `HQMOE001` | `11.9 GB` + `0.20 GB` | **`142.9 tok/s`** (`prog_p1_hot_p2`, `3.71×` vs Colibri `12G`) |
| **Qwen4-35B-A3B** (Hybrid GDN+QSA+PLE) | `56.4B` (`35B`+`20B` PLE) | `HQQW4001`+`HQMTP401`+`DFlash2` | **`8.1–22.7 GB` + `0.30–0.36 GB`** | **`8,835–9,495 tok/s`** prefill (`128K`–`440K`, WY Tensor Core GDN) · **`5,554 tok/s`** prefill / **`219.9 tok/s` `DFlash2`** @ **`1M` native ctx** (`rht2` VMM, `21.4 GB` VRAM / `19.1 GB` w/ `MTP6`) · **`203 tok/s`** plain / **`252–290 tok/s` `MTP6`** / **`372 tok/s` `DFlash2` (`5.50 t/r`)** / **`399 tok/s` `MTP6+ng`** · **28/29 NIAH PASS to 1M (19/20 multi-depth + 3/3 BF16-MSE)** |
| **Muse-Glimmer-1.5-30B** (Dense SWA+NoPE) | `30.0B` (`60.0 GB`) | `HQDN0001` v2+`DFlash2` | **`8.8–19.0 GB` + `0.43 GB`** | **`140.9–157.3 tok/s`** `DFlash2` (**3.01×–3.34×** vs `47.1 tok/s` base, `133/133` bit-exact) · **`18.95 GB`** VRAM @ **`256K` ctx** (`Q8_0` KV `-1.56 GB`, `ΔPPL = -0.005`) · **Zero-repack 8 GB–12 GB Dual-EB RCO** (`62.9–63.2 tok/s` @ `32K–64K`, `0 GB/tok` SSD, **-30.6% PPL** @ 10 GB) |
| **DeepSeek-R1-70B** (Dense) | `70.6B` (`141 GB`) | `HQDN0001` | `3.8 GB` + `0.53 GB` | `0.16 tok/s` (`4G` standalone) · **`1.27 tok/s`** (`--draft-pack 8B`) |
| **OpenAI gpt-oss:120b** (MoE) | `116.8B` (`234 GB`) | `HQGOE001` | `4.2–19.6 GB` + `0.24 GB` | **`3.59–10.81 tok/s`** (`paged_prog`) · **`33.36 tok/s`** (`p1`) |
| **GLM-5.3** (MoE + MLA, 1× GPU) | `744B` (`1,488 GB`) | `HQGLM001` | **`15.7 GB` + `0.27 GB`** | **`0.63–0.89 tok/s`** (`3.76 s` boot, `2.80×` faster TTFT, live SSE) |
| **GLM-5.3** (4× RTX 4090 + MTP) | `744B` (`1,488 GB`) | `HQGLM001`+`HQMTP001` | `4×GPU` + `0.55 GB` | **`1.79 tok/s`** (`p50 = 512 ms`, `35/35` bit-exact) |

---

## Quick Installation

### 1. Install the Python Library & `harpq` CLI

Runtime execution (`run`, `chat`, `serve`, `inspect`, `verify`, `doctor`) requires **Python 3.11+ only** (zero pip dependencies):

```bash
git clone <repo-url> harpq
cd harpq
pip install -e .
```

If you also plan to convert `.gguf` models into HARP-Q packs on this machine, install the optional packing dependencies (`numpy` + `torch`):

```bash
pip install -e ".[pack]"
```

### 2. Build Native CUDA Engines (Linux / WSL2 / Native Windows)

**Linux / WSL2** (requires CUDA Toolkit 11.8+ and GCC 12+; CMake 3.24+ is used if installed, otherwise `make build` compiles directly with `nvcc`). Adjust `CUDA_ARCH` to your GPU (`80`=A100, `86`=RTX 3090, `89`=RTX 4090, `90`=H100):

```bash
make build CUDA_ARCH=89
# Optional: install binaries into ~/.local/bin and libharpq_sym_gemv.so into ~/.local/lib
make install-native
```

**Native Windows (PowerShell)** — builds all 6 cross-platform CUDA engines (`harpq_run`, `dense_stream`, `moe`, `gptoss`, `glm5`, `qwen4`) with `FILE_FLAG_NO_BUFFERING` direct NVMe I/O + `harpq_sym_gemv.dll` (requires Visual Studio Build Tools C++, CUDA Toolkit 11.8+, and CMake 3.24+; only `harpq_run_dense_neuron` is Linux `io_uring`-only):

```powershell
cmake -S . -B build -DHARPQ_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release --parallel
```

Verify your environment and discovered CUDA engines:

```bash
harpq doctor
```

---

## Usage in 60 Seconds

### Pack, Inspect, and Verify a GGUF Model

```bash
# Auto-detects architecture (Dense, Qwen3 MoE, Qwen4 Hybrid MoE+PLE, gpt-oss MoE, GLM-5.3 MoE+MLA) & exports tokenizer:
harpq pack /path/to/model.gguf -o ./my-model.hq

# Inspect model geometry and preview VRAM/RAM/SSD plan for a specific VRAM budget:
harpq inspect ./my-model.hq --vram 12G

# Verify 4096B sector alignment & hardware SSE4.2 CRC32C checksums:
harpq verify ./my-model.hq
```

### CLI Prompt, Interactive Chat, and OpenAI-Compatible Server

```bash
# Single prompt (streams live tokens):
harpq run ./my-model.hq --vram 12G --chat -p "Write a concise Python is_prime(n) function."

# Persistent warm terminal chat (/stats, /clear, /exit):
harpq chat ./my-model.hq --vram 12G

# Unified OpenAI/vLLM + Ollama HTTP server (works with openai SDK, ollama-python, Open WebUI, Continue.dev):
harpq serve ./my-model.hq --vram 12G --api-preset vllm --served-model-name my-model   # port 8000 (/v1/* + /api/*)
harpq serve ./my-model.hq --vram 12G --api-preset ollama --served-model-name my-model # port 11434 (/api/* + /v1/*)
```

### Python SDK

```python
from harpq import HarpqModel

with HarpqModel("./qwen3-coder-30b.hqsp", vram="12G") as model:
    res = model.chat("Explain progressive quantization in two sentences.")
    print(res.text)
    print(f"{res.steady_tok_s:.1f} tok/s | VRAM {res.gpu_vram_used_gb:.2f} GB | RAM {res.host_peak_rss_gb:.3f} GB")
```

See [examples/python_api.py](examples/python_api.py), [examples/openai_client.py](examples/openai_client.py), and [examples/ollama_client.py](examples/ollama_client.py) for SDK, OpenAI/vLLM, and Ollama streaming clients.

---

## Repository Structure

```text
.
├── CMakeLists.txt           # Top-level CMake build (CPU core + CUDA engines)
├── Makefile                 # Convenience targets: install, build, test, doctor, wheel
├── pyproject.toml           # Zero-dep runtime package + [quant]/[pack] extras
├── docs/
│   ├── QUICKSTART.md        # Complete build, pack, serve, speculative, and 744B guide
│   ├── FORMATS.md           # On-disk binary format specification (4096B aligned + CRC32C)
│   └── PYTHON_API.md        # Python SDK, vLLM/OpenAI & Ollama HTTP API reference
├── examples/
│   ├── python_api.py        # Direct Python SDK (sync & streaming)
│   ├── openai_client.py     # Calling `harpq serve` via OpenAI/vLLM SSE endpoint
│   └── ollama_client.py     # Calling `harpq serve` via Ollama `/api/chat` NDJSON endpoint
├── native/
│   ├── CMakeLists.txt       # Native library & engine targets
│   ├── include/harpq/       # Public C++17 / CUDA headers
│   ├── src/                 # Progressive codec, CRC32C, sm_89 GEMV/MMA kernels, C API
│   ├── engines/             # 7 standalone CUDA runtimes (dense, io_uring, MoE, Qwen4, gpt-oss, GLM-5.3)
│   └── tests/               # CUDA kernel parity test
├── src/harpq/
│   ├── __init__.py          # Public Python SDK (`HarpqModel`, sessions, server, tokenizer)
│   ├── cli.py               # `harpq` CLI entrypoint
│   ├── server.py            # Zero-dependency OpenAI HTTP/SSE server
│   ├── engine_session.py    # Warm persistent & lossless speculative engine sessions
│   ├── model_runtime.py     # Pack inspector, SSE4.2 verifier, VRAM budget planner
│   ├── gguf_tokenizer.py    # Pure-Python GGUF BPE/SentencePiece tokenizer & streaming decoder
│   ├── packers/             # Built-in GGUF packers (Dense, Neuron, Qwen3, Qwen4, gpt-oss, GLM-5.3, MTP)
│   └── ...                  # Core progressive quantization, Hadamard rotation, CRC32C
└── tests/                   # Core unit tests (CLI/server, tokenizer, formats, progressive codec)
```

---

## Documentation

- [Quickstart & Deployment Guide](docs/QUICKSTART.md)
- [On-Disk Pack Formats (`HQSP`, `HQDN`, `HQMOE`, `HQQW4`, `HQGOE`, `HQGLM`, `HQMTP`)](docs/FORMATS.md)
- [Python SDK, vLLM/OpenAI & Ollama API](docs/PYTHON_API.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
