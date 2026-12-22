# HARP-Q Quickstart Guide

This guide walks through installing HARP-Q, compiling the native CUDA engines, converting any supported `.gguf` checkpoint into a 4096-byte aligned HARP-Q pack, and serving it via CLI, Python, or OpenAI HTTP/SSE.

---

## 1. Prerequisites

| Capability | Requirements |
|---|---|
| **Python Runtime / CLI / OpenAI Server** | Python 3.11+ (zero third-party pip packages required) |
| **Native CUDA Engines (Linux / WSL2 / Windows)** | NVIDIA GPU (Ampere `sm_80`/`86`, Ada `sm_89`, Hopper `sm_90`), CUDA Toolkit 11.8+, C++17 compiler (Linux: GCC 12+, CMake optional; Native Windows: Visual Studio 2022 C++ Build Tools + CMake 3.24+) |
| **GGUF Packing (`harpq pack`)** | `pip install -e ".[pack]"` (`numpy`, `torch`) + compiled `libharpq_sym_gemv.so` / `harpq_sym_gemv.dll` (and `libggml-base.so` / `ggml-base.dll` from `llama.cpp` for non-MXFP4 GGUF quants) |

---

## 2. Install & Build

### Linux / WSL2

```bash
# 1. Install Python package & `harpq` command
pip install -e .
# Or with optional GGUF packing dependencies:
pip install -e ".[pack]"

# 2. Build all native CUDA engines + libharpq_sym_gemv.so
# Set CUDA_ARCH to match your GPU (e.g. 80, 86, 89, 90)
make build CUDA_ARCH=89

# 3. (Optional) Install compiled binaries into ~/.local/bin & ~/.local/lib
make install-native

# 4. Verify installation and engine discovery
harpq doctor
```

### Native Windows (PowerShell, no WSL2 required)

All 6 core engines (`harpq_run`, `harpq_run_dense_stream`, `harpq_run_moe`, `harpq_run_qwen4`, `harpq_run_gptoss`, `harpq_run_glm5`) plus `harpq_sym_gemv.dll` build natively on Windows using `CreateFileA(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` for zero-Host-RAM-mirror NVMe streaming. *(Only `harpq_run_dense_neuron` uses Linux `io_uring` and is automatically skipped on Windows.)*

```powershell
# 1. Install Python package & `harpq` command (zero mandatory deps)
pip install -e .

# 2. Configure & build Release CUDA engines (set CUDA architecture for your GPU)
cmake -S . -B build -DHARPQ_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release --parallel

# 3. Verify GPU driver (nvcuda.dll) & auto-discovered .exe/.dll binaries
harpq doctor
```

> **Note:** `harpq` automatically discovers compiled engines in `./build/bin`, `./build/bin/Release`, `~/.local/bin`, `/usr/local/bin`, `PATH`, or via the `HARPQ_NATIVE_BUILD` environment variable (or `--native-build <dir>`).

To run the CUDA kernel parity self-test on Linux:

```bash
ctest --test-dir build --output-on-failure
```

---

## 3. Pull or Convert a Model (`harpq pull` / `harpq pack`)

`harpq pull` downloads pre-packed HARP-Q repositories directly from Hugging Face Hub, or automatically downloads & packs official **BF16 `.safetensors`** checkpoints (zero double-quantization, zero `libggml` required) and **`.gguf`** models:

```bash
# Direct single-pass BF16 .safetensors -> HARP-Q (zero double-quantization!):
# Reusing an existing Qwen4 PLE n-gram table skips downloading 38.4 GB of BF16 PLE shards:
harpq pull Qwen/Qwen4-35B-A3B --ple-gguf ./qwen4_ngram_q8.gguf -o ./qwen4-35b.hqqw4

# Pull a pre-packed HARP-Q repo directly (resumable HTTP Range + CRC32C verify):
harpq pull <org>/<model>-HARPQ

# Publish a verified local HARP-Q pack with auto-generated model card:
harpq push ./qwen4-35b.hqqw4 <user>/Qwen4-35B-A3B-HARPQ --base-model Qwen/Qwen4-35B-A3B --license apache-2.0
```

`harpq pack` converts either a local **HF BF16 `.safetensors` directory** or a **`.gguf` file** into a 4096-byte aligned HARP-Q pack + portable `tokenizer.hqtok.json`:

```bash
# Preview architecture detection, recommended format, and estimated disk size:
harpq pack /path/to/hf_bf16_dir -o ./model.hq --dry-run
harpq pack /path/to/model.gguf -o ./model.hq --dry-run

# Direct BF16 .safetensors single-pass pack (uses per-group MSE-optimal clipping + LS by default; pass --scale-mode absmax for legacy):
harpq pack /path/to/Qwen4-35B-A3B-BF16 -o ./qwen4.hqqw4 --ple-gguf ./qwen4_ngram_q8.gguf --scale-mode mse

# Auto-pack from GGUF (Llama/Mistral/DeepSeek dense, Qwen3 MoE, Qwen4 Hybrid MoE+PLE, gpt-oss MoE, GLM-5.3 MoE+MLA):
harpq pack /path/to/model.gguf -o ./model.hq

# Dense per-neuron Linux io_uring sparse format (requires hidden % 4096 == 0, e.g. 7B / 70B):
harpq pack /path/to/deepseek-70b.gguf -o ./deepseek-70b.hqdn2 --format dense-neuron

# Export only tokenizer.hqtok.json into an existing pack directory (<1s):
harpq pack /path/to/model.gguf -o ./existing-pack --export-tokenizer-only
```

---

## 4. Inspect & Verify Integrity

```bash
# Inspect pack geometry, memory envelope, and preview auto-tuned execution plan:
harpq inspect ./model.hq --vram 12G --max-seq 2048

# Fast sampled SSE4.2 CRC32C + 4096B sector-alignment check (<2s):
harpq verify ./model.hq

# Exhaustive byte-for-byte CRC32C verification of every packet on disk:
harpq verify ./model.hq --deep
```

---

## 5. Run, Chat, and Serve

### Single Prompt & Warm Terminal Chat

```bash
# Single prompt (chat-formatted):
harpq run ./qwen3-coder-30b.hqsp --vram 12G --chat \
  -p "Write a concise Python function is_prime(n) and state its complexity."

# Interactive persistent terminal chat (boots GPU once; supports /stats, /clear, /exit):
harpq chat ./qwen3-coder-30b.hqsp --vram 12G
```

### Unified vLLM / OpenAI + Ollama HTTP Server

Every `harpq serve` instance exposes both OpenAI/vLLM (`/v1/*`, `/tokenize`, `/metrics`) and Ollama (`/api/*`) APIs on the same port:

```bash
# vLLM / OpenAI drop-in (port 8000):
harpq serve ./qwen3-coder-30b.hqsp --vram 12G --api-preset vllm --served-model-name qwen3-coder-30b

# Ollama drop-in (port 11434 — works with Open WebUI, ollama-python, Continue.dev, LangChain):
harpq serve ./qwen3-coder-30b.hqsp --vram 12G --api-preset ollama --served-model-name qwen3-coder:30b
```

Test with `curl`:

```bash
# Health, Prometheus metrics & live VRAM / Host RAM / SSD telemetry:
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics
curl -s http://127.0.0.1:8000/v1/harpq/telemetry

# OpenAI / vLLM streaming SSE chat completion (UTF-8 safe):
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-coder-30b",
    "messages": [{"role": "user", "content": "What is progressive quantization? Explain in 2 sentences."}],
    "max_completion_tokens": 96,
    "stream": true
  }'

# Ollama /api/tags & NDJSON streaming /api/chat:
curl -s http://127.0.0.1:11434/api/tags
curl -N http://127.0.0.1:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-coder:30b",
    "messages": [{"role": "user", "content": "Explain progressive quantization in 2 sentences."}],
    "options": {"num_predict": 96}
  }'
```

---

## 6. Model-Specific Recipes

### `Qwen4-35B-A3B` (`35B` Hybrid GDN+QSA + `20B` PLE N-gram Table, up to `1M` Native Context)

```bash
# Pack from split GGUF (references 21.76 GB ngram-Q8_0 shard via Linux AIO O_DIRECT with zero VRAM/RAM mirror):
harpq pack /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -o ./qwen4-35b.hqqw4

# Serve on 24 GB GPU with confidence-gated blk.40 MTP6 + n-gram lookup (Ollama + vLLM/OpenAI unified):
harpq serve ./qwen4-35b.hqqw4 --vram 24G --max-seq 131072 --mtp 6 --mtp-tau 0.65 --ngram-lookup \
  --trunk-prefix 2 --api-preset ollama --served-model-name qwen4-35b-a3b

# Native Apache-2.0 DFlash2 parallel block-diffusion drafter (e.g. RadixArk/Qwen4-35B-A3B-Dflash2):
harpq serve ./qwen4-35b.hqqw4 --vram 24G --max-seq 131072 --dflash2-dir /path/to/dflash2_qwen4 \
  --trunk-prefix 2 --api-preset vllm --served-model-name qwen4-35b-a3b

# 1M native context (1,048,576 tokens, RHT-32 2.5 bpw KV + CUDA VMM --kv-grow) inside <20-21.4 GB VRAM + 0.30 GB Host RAM:
harpq serve ./qwen4-35b.hqqw4 --vram 24G --mode prog_p1_hot_p2 --max-seq 1048576 \
  --kv-quant rht2 --kv-grow --dflash2-dir /path/to/dflash2_qwen4 --trunk-prefix 2 --api-preset vllm

# 512K context with k4v2 (3.5 bpw, 7,339 tok/s prefill, 100% NIAH recall) or rht2 (2.5 bpw):
harpq serve ./qwen4-35b.hqqw4 --vram 24G --mode resident_p2 --max-seq 524288 \
  --kv-quant k4v2 --kv-grow --mtp 6 --trunk-prefix 2 --api-preset vllm

# Small-PC 8 GB GPU mode (~8.1 GB VRAM + 0.30 GB Host RAM, 1.2s boot, ~23 tok/s):
harpq serve ./qwen4-35b.hqqw4 --vram 8G --mode paged_p2 --max-seq 4096 --trunk-prefix 2
```

### Meta `Muse-Glimmer-1.5-30B` (`30B` Dense Hybrid 3:1 SWA-2048 + Global NoPE, `256K` Context)

```bash
# 1. Direct single-pass BF16 .safetensors -> HQDN0001 v2 pack (MSE-optimal clipping, skips vision shards):
harpq pull meta-models/Muse-Glimmer-1.5-30B -o ./muse-glimmer-1.5-30b_pack

# 2. Optional: Sensitivity-aware Dual-Endpoint Empirical Bayes RCO calibration (~58s on RTX 4090, writes sensitivity.json):
harpq calibrate ./muse-glimmer-1.5-30b_pack

# 3. 24 GB GPU (or 4x 24 GB auto-replicas): Full 4-bit + native DFlash-2 (141-157 tok/s) + 256K Q8_0 KV (~19.0 GB VRAM, 0.43 GB RAM):
# Place meta-models/Muse-Glimmer-1.5-30B-assistant inside ./muse-glimmer-1.5-30b_pack/dflash2 for automatic discovery.
harpq serve ./muse-glimmer-1.5-30b_pack --max-seq 262144 --kv-quant q8_0 --api-preset vllm

# 4. Zero-repack 8 GB - 12 GB GPU mode (100% VRAM-resident mixed p1+p2 via sensitivity.json, 0 GB/tok SSD, up to 64K Q8_0 KV):
harpq serve ./muse-glimmer-1.5-30b_pack --vram 8G --max-seq 65536 --kv-quant q8_0 --api-preset ollama
```

### DeepSeek-R1-70B (`70.6B` Dense, `141 GB` BF16)

```bash
# Ultra-small-PC mode (~3.8 GB VRAM + 0.53 GB Host RAM):
harpq run ./deepseek-r1-70b.hqdn --vram 4G -p "The capital of France is" -n 24

# 100% lossless open-ended speculative decoding with a small resident draft pack:
harpq serve ./deepseek-r1-70b.hqdn --vram 13G \
  --draft-pack ./deepseek-r1-8b.hqdn --draft-vram 8G --draft-k 12 --port 8080
```

### OpenAI `gpt-oss:120b` (`116.8B` MoE, `234 GB` BF16)

```bash
# Progressive Top-2 p2 + cold tail p1 inside 4-12 GB VRAM + 0.24 GB Host RAM:
harpq serve ./gpt-oss-120b.hqgoe --vram 8G --mode paged_prog_p1_p2 --port 8080
```

### `GLM-5.3` (`744B` MoE + Absorbed MLA, `1,488 GB` BF16)

```bash
# Single GPU (<16 GB VRAM + 0.27 GB Host RAM, automatic --batch-prefill):
harpq serve ./glm-5.3-744b.hqglm --vram 16G --mode paged_prog_p1_p2 --port 8080

# Optional: Pack native blk.78 MTP speculative sidecar (~5.1 GB additive):
harpq pack-mtp --gguf-dir /path/to/glm53_gguf --pack-dir ./glm-5.3-744b.hqglm

# Optional: 4x GPU full layer-pipeline with native MTP sidecar:
./build/bin/harpq_run_glm5 \
  --pack-dir ./glm-5.3-744b.hqglm --mode paged_p1 --batch-prefill \
  --peer-gpus 1,2,3 --vram-expert-mb 14336 --peer-vram-mb 18944 \
  --mtp-k 1 --mtp-mode resident_p1 --prompt-ids "154822,..." --gen 32
```
