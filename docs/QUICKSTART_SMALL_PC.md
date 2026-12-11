# HARP-Q Small-PC Quickstart (`S7`): Single-Command CLI & OpenAI-Compatible Server

Run `7B`, `20B`/`30.5B` MoE, `70.6B` dense, `116.8B` (`gpt-oss:120b`), and **`744B` frontier MoE (`GLM-5.3`, `1,488 GB` BF16)** LLMs on Linux/WSL2 NVIDIA GPU(s) with **zero Host-RAM weight mirror** (`0.20–0.56 GB` Host Peak RSS) and **zero runtime Python dependencies** (bare Python 3.11+ stdlib drives compiled pure C++17/CUDA engines — no PyTorch, no HuggingFace `transformers`, no FastAPI required at runtime!).

- **Sealed Clean-Host Verification:** [`docs/evidence/s7_product_cli_and_server.sha256`](evidence/s7_product_cli_and_server.sha256) (`50846662f52ade187459541df5631abb9aee61ede9f4f9c433479e57fede0361`, bare `/usr/bin/python3` `3.14.4` with `numpy=False` on exclusive `0 MiB / 0%` RTX 4090 GPU 0).
- **Architecture Decision Record:** `D-061` in [`docs/DECISIONS.md`](DECISIONS.md).

---

## 1. Build Native CUDA Engines (Linux / WSL2)

On an NVIDIA Linux host (e.g. RTX 4090 `sm_89`, CUDA 12.x, GCC/G++ 12):

```sh
cmake -S . -B build/native-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DHARPQ_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/native-cuda -j
```

Or compile the standalone streaming tools directly:

```sh
for tool in harpq_run_moe harpq_run_gptoss harpq_run_glm5 harpq_run_dense_stream harpq_run_dense_neuron; do
  nvcc -O3 -std=c++17 -arch=sm_89 --cudart static \
    -Xcompiler "-msse4.2 -pthread -Wall -Wextra" \
    -Inative/include \
    native/src/symmetric_progressive.cpp \
    native/src/symmetric_progressive_gemv.cu \
    native/tools/${tool}.cu \
    -o build/${tool} -lpthread
done
```

Point HARP-Q to your build directory once:

```sh
export HARPQ_NATIVE_BUILD="$PWD/build"
export PYTHONPATH="$PWD/src"
```

---

## 2. Single-Command Workflow: `pack → model-inspect → model-verify → run / chat / serve`

### 2.1 Pack a GGUF Model (Auto-Detects MoE vs Dense + Exports Portable Tokenizer)

```sh
# Dry-run preflight (architecture check, recommended format, disk-space check):
python3 -m harpq.cli pack /path/to/model.gguf --output ./my-model.hq --dry-run

# Full pack (auto-selects HQMOE001, HQGOE001 for gpt-oss, or HQDN0001 for Dense, writes tokenizer.hqtok.json):
python3 -m harpq.cli pack /path/to/model.gguf --output ./my-model.hq

# Per-neuron Linux io_uring sparse format (for Dense models with hidden % 4096 == 0, e.g. 7B / 70B):
python3 -m harpq.cli pack /path/to/deepseek-70b.gguf --output ./deepseek-70b.hqdn2 --format dense-neuron

# Attach portable tokenizer.hqtok.json to an existing pack in <1s without repacking weights:
python3 -m harpq.cli pack /path/to/model.gguf --output ./existing-pack --export-tokenizer-only
```

### 2.2 Inspect & Verify Integrity (Hardware SSE4.2 CRC32C)

```sh
# Inspect geometry, tokenizer status, and preview auto-tuned execution plan for a VRAM budget:
python3 -m harpq.cli model-inspect ./qwen3-coder-30b.hqsp --vram 12G

# Fast sampled CRC32C + 4096B sector-alignment check (<2s even on a 38 GB 70B pack with SSE4.2):
python3 -m harpq.cli model-verify ./qwen3-coder-30b.hqsp

# Exhaustive byte-for-byte CRC32C audit of every packet/neuron on disk:
python3 -m harpq.cli model-verify ./qwen3-coder-30b.hqsp --deep
```

### 2.3 Single-Prompt Run & Persistent Warm Terminal Chat

```sh
# Single prompt (auto-fits VRAM budget; streams tokens live):
python3 -m harpq.cli run ./qwen3-coder-30b.hqsp --vram 12G --chat \
  --prompt "Write a concise Python function is_prime(n) and state its complexity."

# DeepSeek-R1-70B (70.6B dense!) inside a 4 GB VRAM budget (<4.4 GB combined VRAM + RAM!):
python3 -m harpq.cli run ./deepseek-r1-70b.hqdn --vram 4G \
  --prompt "The capital of France is" --max-tokens 16

# 100% lossless open-ended speculative 70.6B (G72: Llama-3.2-1B or DeepSeek-R1-8B draft -> 70B):
python3 -m harpq.cli serve ./deepseek-r1-70b.hqdn --vram 13G \
  --draft-pack ./deepseek-r1-8b.hqdn --draft-vram 8G --draft-k 12 --port 8080

# OpenAI gpt-oss:120b (116.8B MoE, 234 GB BF16!) inside 4-12 GB VRAM + 0.24 GB Host RAM:
python3 -m harpq.cli serve ./gpt-oss-120b.hqgoe --vram 8G --mode paged_prog_p1_p2 --port 8080

# GLM-5.3 (744B MoE + MLA, 1,488 GB BF16!) inside <16 GB VRAM + 0.27 GB Host RAM:
python3 -m harpq.cli serve ./glm-5.3-744b.hqglm --vram 16G --mode paged_prog_p1_p2 --port 8080

# Optional: Pack native GLM-5.3 blk.78 MTP sidecar (27 s, ~5.1 GB additive) & run 4x RTX 4090 Full Layer-Pipeline:
python3 scripts/pack_glm5_mtp_sidecar.py --gguf-dir /path/to/glm53_gguf --pack-dir ./glm-5.3-744b.hqglm
build/harpq_run_glm5 --pack-dir ./glm-5.3-744b.hqglm --mode paged_p1 --batch-prefill \
  --peer-gpus 1,2,3 --vram-expert-mb 14336 --peer-vram-mb 18944 \
  --mtp-k 1 --mtp-mode resident_p1 --prompt-ids "..." --gen 32

# Interactive warm chat (boots GPU once; /stats, /clear, /exit):
python3 -m harpq.cli chat ./qwen3-coder-30b.hqsp --vram 12G
```

### 2.4 OpenAI-Compatible HTTP / SSE Server (`harpq serve`)

```sh
python3 -m harpq.cli serve ./qwen3-coder-30b.hqsp --host 127.0.0.1 --port 8080 --vram 12G
```

Compatible with `curl`, the official `openai` Python SDK, Open WebUI, and any OpenAI client:

```sh
# Health & live VRAM / Host RAM / SSD telemetry:
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/harpq/telemetry

# Non-streaming chat completion:
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3 Coder 30B A3B Instruct",
    "messages": [{"role": "user", "content": "Write a Python is_prime(n) function."}],
    "max_tokens": 96
  }'

# Streaming Server-Sent Events (SSE) chat completion (UTF-8 / Turkish safe):
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3 Coder 30B A3B Instruct",
    "messages": [{"role": "user", "content": "Kuantum bilgisayar nedir? 2 cümlede açıkla."}],
    "max_tokens": 80,
    "stream": true
  }'
```

---

## 3. Verified Clean-Host Live RTX 4090 Results (`S7`)

Measured on bare WSL2 `/usr/bin/python3` (`3.14.4`, `numpy=False`, zero pip dependencies) on exclusively idle RTX 4090 GPU 0 (`0 MiB / 0%`):

| Command & Model Pack | Format | Requested `--vram` | Actual VRAM + Host RSS | CRC32C Verify (`native_sse42`) | Live Throughput / SSD | Verified Output |
|---|---|---:|---:|---:|---:|---|
| `serve` `Qwen3-Coder-30B-A3B` (`30.5B` MoE) — `/v1/chat/completions` | `HQMOE001` | `12G` | **`11.93 + 0.20` (`12.12 GB`)** | `0.67 s` (`26` sec, `27` pkt) | **`59.29 tok/s`** *(cold)* | Clean Python `is_prime(n)` |
| `serve` `Qwen3-Coder-30B-A3B` — `/v1/chat/completions` (`stream: true`) | `HQMOE001` | `12G` | **`11.93 + 0.20` (`12.12 GB`)** | *(warm session)* | **`85.97 tok/s`** (`74` SSE chunks) | Fluent Turkish UTF-8 (`0` `` glitches) |
| `run` `Mistral-7B` (`7.24B`) | `HQDN0001` | `4G` | `4.12 + 0.22` (`4.34 GB`) | `0.62 s` (`8` sec, `18` pkt) | **`4.58 tok/s`** | `" Paris. The country is a member..."` |
| `run` `Mistral-7B` (`7.24B`, `io_uring`, `45%` skipped) | `HQDN0002` | `4G` | **`3.39 + 0.23` (`3.62 GB`)** | `0.47 s` (`7` sec, `9` pkt, `153` neur) | **`2.02 tok/s`** | `" Paris, and it is also the most..."` |
| `run` `DeepSeek-R1-70B` (`70.6B` Dense, `141 GB` BF16) | `HQDN0001` | `4G` | **`3.84 + 0.53` (`4.37 GB`!)** | `1.84 s` (`8` sec, `18` pkt) | `0.162 tok/s` (`34.4 GB/tok`) | `" Paris. The capital of Germany"` |
| `run` `DeepSeek-R1-70B` (`io_uring` + `--spec-mode lookup`) | `HQDN0002` | `20G` | **`17.99 + 0.54` (`18.53 GB`)** | `1.18 s` (`7` sec, `9` pkt, `153` neur) | **`1.27 tok/s` (`2.68 GB/tok`)** | Verbatim RAG (`4096-byte NVMe...`) |
| `serve` `gpt-oss:120b` (`116.8B` MoE, `234 GB` BF16 — `G73`) | `HQGOE001` | `4G` / `12G` | **`4.15–12.40 + 0.24 GB`** | `native_sse42` (`30` sec, `130` pkt) | **`3.59–10.81 tok/s`** (`prog_p1_p2`) / **`33.36`** (`p1` `20G`) | Coherent EN/Python/TR + live SSE (`58` chunks) |
| `serve` `GLM-5.3` (`744B` MoE + MLA, `1,488 GB` BF16 — `G74–G75` & live HTTP/SSE) | `HQGLM001` / `HQMTP001` | `16G` (1 GPU) / `4×24G` | **`15.68 GiB` (`16,054 MiB`) + `0.271 GB` RSS** (`3.76 s` boot) / `0.52–0.56 GB` (`4×GPU`) | `native_sse42` (`19,200` MoE + `256` MTP pkts) | **`0.50–0.58 tok/s`** live SSE (`--batch-prefill`, `0.63–0.89` bench) / **`1.79 tok/s`** (`4×GPU` + MTP) | Live EN `"The capital of France is Paris."` & TR `"Türkiye'nin başkenti Ankara'dır."` (`finish_reason: "stop"`, `0` UTF-8 glitches) |
