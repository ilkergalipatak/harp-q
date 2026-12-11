# Python SDK & OpenAI HTTP/SSE Reference

HARP-Q provides both a zero-dependency Python SDK and an OpenAI-compatible HTTP/SSE server powered by Python's stdlib `ThreadingHTTPServer`.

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

## 2. OpenAI-Compatible HTTP / SSE Server (`harpq serve`)

Start the server:

```bash
harpq serve ./my-model.hq --vram 12G --host 127.0.0.1 --port 8080
```

### Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Readiness status, model ID, format, active VRAM & Host RSS. |
| `GET /v1/models` | OpenAI-compatible model list with HARP-Q memory metadata. |
| `GET /v1/harpq/telemetry` | Cold boot latency, live VRAM, Host Peak RSS, cumulative request/token counts, and last request metrics. |
| `POST /v1/chat/completions` | Chat completions (`messages`, `max_tokens`, `stream`, `stop`). Includes `usage` and `harpq_metrics`. |
| `POST /v1/completions` | Raw text completions (`prompt`, `max_tokens`, `stream`, `stop`). |

### Using the Official `openai` Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hello from HARP-Q!"}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```
