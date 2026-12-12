# Python SDK, vLLM/OpenAI & Ollama API Reference

HARP-Q provides a zero-dependency Python SDK and a unified **OpenAI/vLLM + Ollama-compatible HTTP server** powered by Python's stdlib `ThreadingHTTPServer` (zero FastAPI/uvicorn overhead, keeping Host RAM flat).

Every `harpq serve` instance exposes **both** OpenAI/vLLM (`/v1/*`, `/tokenize`, `/metrics`) and Ollama (`/api/*`, `/`) endpoints simultaneously on the same port.

---

## 1. High-Level Python API (`HarpqModel`)

```python
from harpq import HarpqModel

with HarpqModel(
    "./qwen3-coder-30b.hqsp",
    vram="12G",            # "4G", "8G", "12G", "16G", or "auto"
    mode="auto",           # or "paged_prog_p1_p2", "prog_p1_hot_p2", "paged_p2", "resident_p2"
    max_seq=2048,
) as model:
    # Single-turn chat completion
    result = model.chat("Write a Python binary_search function.", max_tokens=128)
    print(result.text)
    print(result.to_dict())

    # Streaming token deltas (UTF-8 safe)
    for delta in model.stream_chat("Explain CRC32C in one sentence.", max_tokens=64):
        print(delta, end="", flush=True)
    print()

    # Live GPU VRAM / Host RSS / throughput telemetry
    print(model.telemetry())
```

### Lossless Speculative Decoding from Python

```python
from harpq import HarpqModel

with HarpqModel(
    "./deepseek-r1-70b.hqdn",
    vram="13G",
    draft_pack="./deepseek-r1-8b.hqdn",
    draft_vram="8G",
    draft_k=12,
) as model:
    res = model.chat("Derive the time complexity of merge sort.", max_tokens=128)
    print(res.text)
    print(f"avg_tokens_per_pass={res.avg_tokens_per_pass:.2f} | {res.steady_tok_s:.2f} tok/s")
```

### Qwen4-35B-A3B (`HQQW4001`, Up to `1M` Native Context, `rht2`/`k4v2` VMM KV, `MTP6` & `DFlash2`)

```python
from harpq import HarpqModel

with HarpqModel(
    "./qwen4-35b.hqqw4",
    vram="24G",
    mode="prog_p1_hot_p2",         # or "resident_p2", "resident_p1" (12G), "paged_p2" (8G)
    max_seq=1048576,               # up to 1M native context via CUDA VMM elastic KV slabs!
    kv_quant="rht2",               # q8_0 | k8v4 | q4_0 | k4v2 | rht2 (2.5 bpw Hadamard-2b)
    kv_grow=True,                  # allocate 2 MiB VMM physical slabs on demand
    ple_cache_mb=32,               # hot PLE head-row cache (0 OS page cache via Linux AIO O_DIRECT)
    mtp=6,                         # confidence-gated native blk.40 MTP6 (0..8)
    mtp_tau=0.65,                  # confidence gate threshold
    dflash2_dir=None,              # or "/path/to/dflash2_qwen4" (Apache-2.0 DFlash2 drafter)
    ngram_lookup=True,             # adaptive prompt/gen n-gram lookup
    trunk_prefix=2,                # 4.125 bpw RHT-128 attention/lm_head
) as model:
    res = model.chat("Implement a thread-safe LRU cache in Python.", max_tokens=256)
    print(res.text)
    print(f"{res.steady_tok_s:.1f} tok/s | VRAM {res.gpu_vram_used_gb:.2f} GB | RAM {res.host_peak_rss_gb:.3f} GB")
```

### Pack Inspection & Verification from Python

```python
from harpq import inspect_model_pack, verify_model_pack, plan_execution

info = inspect_model_pack("./glm-5.3-744b.hqglm")
print(info.model_name, info.format, info.n_layers, info.n_experts)

report = verify_model_pack("./glm-5.3-744b.hqglm", deep=False)
assert report.verified, report.errors

plan = plan_execution("./glm-5.3-744b.hqglm", vram_budget="16G", mode="paged_prog_p1_p2")
print(plan.binary_name, plan.engine_args)
```

---

## 2. Unified vLLM / OpenAI + Ollama Server (`harpq serve`)

Start the server with your preferred port preset (all endpoints are active regardless of preset):

```bash
# Default port 8080:
harpq serve ./my-model.hq --vram 12G

# Drop-in vLLM / OpenAI preset (port 8000, custom model alias, optional API key):
harpq serve ./my-model.hq --vram 12G --api-preset vllm --served-model-name qwen3-coder-30b --api-key secret

# Drop-in Ollama preset (port 11434, works with Open WebUI / ollama-python / Continue.dev / LangChain):
harpq serve ./my-model.hq --vram 12G --api-preset ollama --served-model-name qwen3-coder:30b
```

### Endpoint Reference

#### OpenAI / vLLM Endpoints

| Method & Path | Description |
|---|---|
| `GET/HEAD /health` | Readiness status, model ID, format, active VRAM & Host RSS. |
| `GET /version` | Server version (`{"version": "0.1.0", "backend": "harpq"}`). |
| `GET /metrics` | Prometheus text exposition metrics (VRAM, Host RSS, requests, tokens, TTFT, tok/s). |
| `GET /v1/models` | OpenAI/vLLM model list with `max_model_len` and HARP-Q memory metadata. |
| `GET /v1/models/{id}` | Retrieve a specific model object (accepts model ID, Ollama tag, or `default`). |
| `GET /v1/harpq/telemetry` | Cold boot latency, live VRAM, Host Peak RSS, cumulative counts, and last request metrics. |
| `POST /v1/chat/completions` | Chat completions (`messages` string or multimodal content parts, `max_tokens` / `max_completion_tokens`, `stream`, `stop`). |
| `POST /v1/completions` | Text completions (`prompt` string or single-element list, `max_tokens`, `stream`, `stop`). |
| `POST /tokenize` | vLLM-compatible tokenizer endpoint (`prompt` or `messages` → `tokens`, `count`, `max_model_len`). |
| `POST /detokenize` | vLLM-compatible detokenizer endpoint (`tokens` → `prompt`). |

#### Ollama REST Endpoints

| Method & Path | Description |
|---|---|
| `GET/HEAD /` | Ollama liveness probe (`"Ollama is running"`). |
| `GET /api/version` | Ollama-format version (`{"version": "0.1.0-harpq"}`). |
| `GET /api/tags` | List available model with size, digest, family, parameter estimate, and quantization level. |
| `GET /api/ps` | List active loaded model with live `size_vram` in bytes. |
| `POST /api/show` | Model metadata (`modelfile`, `parameters`, `template`, `details`, `model_info`). |
| `POST /api/chat` | Ollama chat completion (**NDJSON `stream: true` default**, or `stream: false`; supports `options.num_predict`, `options.stop`). |
| `POST /api/generate` | Ollama text generation (**NDJSON `stream: true` default**, or `stream: false`; supports `system`, `raw`, `options`). |

> **Authentication:** Pass `--api-key <secret>` (or set `HARPQ_API_KEY`) to require `Authorization: Bearer <secret>` (or `X-API-Key: <secret>`) on `/v1/*`, `/api/*`, `/tokenize`, `/detokenize`, and `/metrics`. Liveness probes (`/`, `/health`, `/version`, `/api/version`) remain open.

---

## 3. Client Examples

### Official `openai` Python SDK (vLLM / OpenAI Mode)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="qwen3-coder-30b",
    messages=[{"role": "user", "content": "Hello from HARP-Q!"}],
    max_completion_tokens=128,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

### Official `ollama` Python SDK / `curl` (Ollama Mode)

```python
import ollama

client = ollama.Client(host="http://127.0.0.1:11434")
for part in client.chat(
    model="qwen3-coder:30b",
    messages=[{"role": "user", "content": "Explain progressive quantization in two sentences."}],
    stream=True,
    options={"num_predict": 96},
):
    print(part["message"]["content"], end="", flush=True)
print()
```

```bash
# Direct curl against Ollama /api/chat (NDJSON streaming):
curl -N http://127.0.0.1:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-coder:30b","messages":[{"role":"user","content":"Merhaba!"}],"options":{"num_predict":64}}'

# Direct curl against vLLM /tokenize:
curl -s http://127.0.0.1:8000/tokenize \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello HARP-Q!"}'
```

See also [examples/openai_client.py](../examples/openai_client.py) and [examples/ollama_client.py](../examples/ollama_client.py) for zero-dependency stdlib clients.
