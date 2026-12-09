# G72: `100%` Lossless Open-Ended Speculative Streaming on `DeepSeek-R1-Distill-Llama-70B` (`70.6B` Dense) via Small Resident HARP-Q Draft Packs

- **Date:** 2026-12-09
- **Target Model:** `DeepSeek-R1-Distill-Llama-70B` (`70.6B` dense, `141.1 GB` BF16 / `42.52 GB` GGUF, `80` layers, `128,256` vocab) in `HQDN0001` (`35.30 GB` `p2`) and `HQDN0002` (`io_uring` exact-`8 KiB`/neuron sparse).
- **Draft Models (Packed into Standard `HQDN0001`, Resident in VRAM, Zero Extra Training):**
  1. `Llama-3.2-1B-Instruct` (`1.24B`, `16L`, `head_dim=64`, tied embeddings, packed in `6.44 s`, **`0.50 GB` `p2` weights**, **`2.22 GB` VRAM + `0.165 GB` Host RAM**, **`464.93 tok/s`** standalone, `128,000/128,000` base vocab match vs `70B`).
  2. `DeepSeek-R1-Distill-Llama-8B` (`8.03B`, `32L`, `head_dim=128`, packed in `30.01 s`, **`3.60 GB` `p2` weights**, **`5.28 GB` VRAM + `0.226 GB` Host RAM**, **`154.38 tok/s`** standalone, **`128,256/128,256` (`100%`) exact vocab match** vs `70B`).
- **Hardware & Exclusive-GPU Verification:** NVIDIA GeForce RTX 4090 (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`, `sm_89`), bare WSL2 `/usr/bin/python3` (`3.14.4`, `numpy=False`), exclusive idle gate verified at start (`memory_used_mib = 0`, `utilization_gpu_pct = 0`, `exclusive_idle = true`).
- **Evidence & Independent Mac Reconciliation:**
  - SHA-256 ledger: [`docs/evidence/g72_deepseek70b_open_speculative.sha256`](evidence/g72_deepseek70b_open_speculative.sha256)
    - `receipt_g72.json`: `4364047f7da685bc20c53abbf9c350c2769b3abcdda7a09943307b1a646b41e0`
  - Mac verifier: [`scripts/reconcile_g72.py`](../scripts/reconcile_g72.py) (`G72 RECONCILIATION PASSED`)
  - Architecture Decision Record: `D-062` in [`docs/DECISIONS.md`](DECISIONS.md)
  - Unit tests: `test_g72_speculative_draft_verify_bit_exact_kv_parity_and_sse` in [`tests/test_product_cli_and_server.py`](../tests/test_product_cli_and_server.py)

---

## 1. Motivation: Solving Open-Ended Single-User Dense `70.6B` Streaming

In G70–G71, HARP-Q broke the `35.30 GB/tok` dense SSD wall for RAG/code lookup (`1.90–3.93 tok/s`, `0.86–2.94 GB/tok`) and parallel multi-branch open-ended batching (`2.52 tok/s`, `2.21 GB/tok`), while single-user (`B=1`) open-ended generation with zero prompt overlap remained at `0.16–0.24 tok/s`.

G72 solves **single-user open-ended `70.6B` streaming** with **ZERO quality loss (`100.0%` bit-exact greedy parity)** by adding model-agnostic `VERIFY` and `DRAFT` primitives to our pure C++17/CUDA `--serve-stdio` engines (`harpq_run_dense_stream.cu`, `harpq_run_dense_neuron.cu`) and orchestrating exact KV-synchronized speculative decoding via `SpeculativeEngineSession` (`--draft-pack DIR --draft-k K` in `harpq run`, `harpq chat`, and `harpq serve`).

Because a small resident HARP-Q draft model generates `K = 8..12` open-ended candidate tokens in just **`15–70 ms`** (vs `4,100–6,300 ms` per streamed `70.6B` pass — `< 1.5%` overhead!), verifying `[cur_tok, d_0, ..., d_{K-1}]` in ONE batched `O_DIRECT` pass amortizes the `70.6B` weight stream by `avg_tokens_per_pass` across **arbitrary open-ended prompts with zero prompt copying**.

---

## 2. Main Results Across 4 Open-Ended Prompts (`24` Generated Tokens Each, Zero Prompt Copying)

Prompts tested (all strictly open-ended):
1. `science_open`: `"Explain why the sky is blue in two clear sentences.\nAnswer:"`
2. `python_code_open`: `"Write a clean Python function merge_sort(arr) that sorts a list in ascending order:\n```python\n"`
3. `math_r1_open`: Native DeepSeek-R1 template `<｜begin▁of▁sentence｜><｜User｜>Solve 3x + 7 = 28 step by step.<｜Assistant｜>`
4. `turkish_open`: `"Yapay zeka ve makine öğrenmesi arasındaki farkı kısaca açıkla:\n"` *(Honest note: on this raw non-chat prompt, base `DeepSeek-R1-70B` echoed the prompt line before answering, raising acceptance to `4.60 tok/pass` on `HQDN0001`; we report both the 4-prompt mean AND each individual non-echo prompt below!)*

### 2.1 Honest Combined-Memory & Mean Open-Ended Summary

> **Honest VRAM Accounting Note (WSL2 WDDM):** During the benchmark run, `cudaMemGetInfo` inside the target process reported only that process's WDDM allocation (e.g., `3.92 GB` on `res0` or `12.16 GB` on `res20`), NOT the separate draft process's VRAM (`2.22 GB` for `Llama-3.2-1B`, `5.28 GB` for `DeepSeek-R1-8B`). Both tables below report the **true combined GPU VRAM (`target + draft`)** AND **true combined Host RSS (`target + draft`)**, and `src/harpq/engine_session.py` was updated immediately to report `target_vram + draft_vram` directly.

| Configuration (`DeepSeek-R1-70B`, 4-bit `p2`) | True Combined VRAM (`target + draft`) | True Combined Host RSS | Mean `tok/pass` | **Mean Open `tok/s`** | **Mean Open SSD (`GB/tok`)** | Speedup vs G69 (`0.070`) | Bit-Exact Parity vs `B=1` |
|---|---:|---:|---:|---:|---:|---:|---|
| `HQDN0001 B=1` baseline (`res=0`) *(spotcheck)* | `3.92 GB` | `0.532 GB` | `1.00` | `0.161` | `34.41` | `2.3×` | `8/8` exact |
| `HQDN0001 B=1` baseline (`res=28`) | `15.04 GB` | `0.533 GB` | `1.00` | `0.248` | `22.50` | `3.6×` | reference |
| **G72 Ultra-Small-PC: `Llama-3.2-1B` → `70B res=0` (`k=8`)** | **`6.14 GB`** (`3.92+2.22`) | **`0.698 GB`** | **`3.27`** | **`0.532`** (`3.30×` vs `res0`) | **`11.22`** (`3.1×` less) | **`7.6×`** | **`96/96` (`100%`)** |
| **G72 Same-Family: `DeepSeek-R1-8B` → `70B res=0` (`k=12`)** | **`9.20 GB`** (`3.92+5.28`) | **`0.759 GB`** | **`4.66`** | **`0.757`** (`4.70×` vs `res0`) | **`8.23`** (`4.3×` less) | **`10.9×`** | **`96/96` (`100%`)** |
| **G72 Same-Family: `DeepSeek-R1-8B` → `70B res=20` (`k=12`)** | **`17.44 GB`** (`12.16+5.28`) | **`0.759 GB`** | **`4.66`** | **`1.026`** (`4.14×` vs `res28`) | **`6.12`** (`5.8×` less) | **`14.7×`** | **`96/96` (`100%`)** |
| **STACKED G72+G71: `DeepSeek-R1-8B` → `70B HQDN0002 40%` (`k=12`)** | **`19.59 GB`** (`14.32+5.28`) | **`0.765 GB`** | **`3.74`** | **`0.943`** | **`4.54`** (`7.8×` less!) | **`13.5×`** | sparse-approx (`4/8` spotcheck; fluent) |

### 2.2 Per-Prompt Breakdown (`24` Generated Tokens Each)

| Prompt (Zero Prompt Copying) | `B=1` `res=28` (`tok/s` / `GB/tok`) | `1B → 70B res=0` (`6.14 GB` VRAM) | `8B → 70B res=0` (`9.20 GB` VRAM) | `8B → 70B res=20` (`17.44 GB` VRAM) | **Stacked `8B → HQDN0002 40%`** (`19.59 GB` VRAM) |
|---|---:|---:|---:|---:|---:|
| **`science_open`** | `0.248` / `22.50` | **`0.468`** / `11.97` (`2.88/pass`, `24/24`) | `0.413` / `13.47` (`2.56/pass`, `24/24`) | **`0.563`** / `10.01` (`2.56/pass`, `24/24`) | **`0.580`** / **`6.26`** (`2.30/pass`) |
| **`python_code_open`** | `0.247` / `22.50` | `0.535` / `10.47` (`3.29/pass`, `24/24`) | **`0.935`** / **`5.98`** (`5.75/pass`, `24/24`) | **`1.266`** / **`4.45`** (`5.75/pass`, `24/24`) | **`1.462`** / **`2.50`** (`5.75/pass`) |
| **`math_r1_open`** (`DeepSeek-R1`) | `0.248` / `22.50` | `0.375` / `14.96` (`2.30/pass`, `24/24`) | **`0.931`** / **`5.98`** (`5.75/pass`, `24/24`) | **`1.260`** / **`4.45`** (`5.75/pass`, `24/24`) | **`1.149`** / **`3.13`** (`4.60/pass`) |
| **`turkish_open`** *(see echo note)* | `0.249` / `22.50` | `0.749` / `7.48` (`4.60/pass`, `24/24`) | `0.748` / `7.48` (`4.60/pass`, `24/24`) | `1.016` / `5.56` (`4.60/pass`, `24/24`) | `0.579` / `6.26` (`2.30/pass`, *no echo!*) |

### 2.3 Live Product Integration (`harpq serve --draft-pack` OpenAI SSE)

Running `python3 -m harpq.cli serve deepseek-r1-70b.hqdn --vram 13G --draft-pack deepseek-r1-8b.hqdn --draft-vram 8G --draft-k 12` and sending a real `POST /v1/chat/completions` (`stream: true`, `"Solve 3x + 7 = 28 step by step."`) produced:
- **`1.253 tok/s`**, **`5.75 tok/pass`** (`19/38` drafted tokens accepted across `4` target passes), **`4.45 GB/tok` SSD**, `23` SSE chunks, `saw_done = true`, exact DeepSeek-R1 math reasoning (`"\nFirst, I need to isolate the variable \\( x \\) in the equation \\( 3x + 7"`).

---

## 3. Honest Boundaries & Engineering Takeaways

1. **Bit-Exact Guarantee Holds 100% on `HQDN0001` (`288/288` Tokens Matched Across All 12 Runs), While Stacked `HQDN0002` Is Sparse-Approximate:**
   - Every single `HQDN0001` speculative run (`Llama-3.2-1B` and `DeepSeek-R1-8B` at both `res=0` and `res=20`) matched standalone `B=1` `DeepSeek-R1-70B` on **`24/24` tokens (`100.0%` bit-exact)** — proving zero KV-cache drift and zero quality degradation.
   - Under `HQDN0002` (`40%` sparse), a `B=K+1` verify pass pools neuron activity scores across the `K+1` tokens in the batch, which differs slightly from single-token `B=1` Top-K (`4/8` spotcheck parity on `science_open`), while remaining fluent (`"The sky is blue because light from the sun scatters more in the Earth's atmosphere..."`) and cutting open-ended SSD traffic down to **`2.50–6.26 GB/tok` (`4.54 GB/tok` mean — `7.8×` less than `35.3 GB`!)**.
2. **Same-Family Draft (`DeepSeek-R1-8B`) Doubles Acceptance on Reasoning & Code (`5.75` vs `2.30–3.29 tok/pass`) While `Llama-3.2-1B` Fits Inside `6.14 GB` Total VRAM:**
   - On `8 GB` GPUs, `Llama-3.2-1B` (`2.22 GB`) + `DeepSeek-R1-70B res=0` (`3.92 GB`) = **`6.14 GB` VRAM + `0.70 GB` Host RAM (`6.84 GB` combined)** delivers `0.38–0.75 tok/s` (`3.3×` faster than `B=1 res=0`) with `100%` exact `70.6B` outputs.
   - On `12–24 GB` GPUs, `DeepSeek-R1-8B` (`5.28 GB`, `128,256/128,256` vocab match) pushes open-ended coding and DeepSeek-R1 math reasoning to **`0.93–1.27 tok/s` (`4.45–5.98 GB/tok` SSD)** with `100%` exact `70.6B` outputs — and **`1.46 tok/s` / `2.50 GB/tok`** when stacked with `HQDN0002`.
