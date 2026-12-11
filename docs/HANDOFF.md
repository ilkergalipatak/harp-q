# HARP-Q handoff

**2026-12-11 / Step 4 Product Polish & Live `744B` `harpq serve` OpenAI HTTP/SSE Verification — COMPLETE:**
- **Zero-warning hardening & live `REQ`/`QUIT` serving integration:** Compiled `harpq_run_glm5`, `harpq_run_moe` (`emb_done_ev`), and `harpq_run_gptoss` (`emb_done_ev`) with `-Wall -Wextra` (`0` warnings) on RTX 4090 `sm_89`. Fixed `harpq_run_glm5 --serve-stdio` to accept both `NativeEngineSession`'s `REQ`/`QUIT` line protocol and legacy JSONL, auto-enabled `--batch-prefill` for `HQGLM001` in `src/harpq/model_runtime.py`, added `error`/`message` fallback in `src/harpq/engine_session.py`, and added GLM-5 turn-end stop tokens (`<|user|>`, `<|observation|>`) in `src/harpq/gguf_tokenizer.py`.
- **Live clean-host RTX 4090 GPU 0 verification (bare `/usr/bin/python3` `3.14.4`, `numpy=False`, GPU `0 MiB / 0%` pre & post):**
  - `harpq run` hardened `harpq_run_moe` (`Qwen3-Coder-30B-A3B`, `12G`): `"The capital of France is Paris."` (`11.92 GB` VRAM, `0.198 GB` Host RSS, `86.4 ms` TTFT, `stop`).
  - `harpq run` hardened `harpq_run_gptoss` (`gpt-oss:20b`, `12G`): coherent Paris output (`12.44 GB` VRAM, `0.241 GB` Host RSS, `61.1 ms` TTFT, `15.26 tok/s`).
  - **`harpq serve glm-5.3-744b.hqglm --vram 16G --mode paged_prog_p1_p2` (`744B`, `1,488 GB` BF16):** Cold boot `3.76 s` (HTTP ready `5.01 s`), live `nvidia-smi` = **`16,054 MiB` (`15.68 GiB`)**, **`Host Peak RSS = 0.271 GB`**, English SSE `"The capital of France is Paris."` (`7` chunks, `finish_reason: "stop"`, `0.496 tok/s`, `20.9 s` TTFT, `0` `\ufffd`), Turkish UTF-8 SSE `"Türkiye'nin başkenti Ankara'dır."` (`11` chunks, `finish_reason: "stop"`, `0.577 tok/s`, `24.8 s` TTFT, `0` `\ufffd`), clean `SIGTERM` return to `0 MiB / 0%`.
- **Mac validation:** `make test smoke golden-check` passed **`2,119/2,119` (`skipped=38`, `0` failures)** (`tests/test_glm5_small_pc.py` `5/5`, `tests/test_product_cli_and_server.py` `6/6`).

**2026-12-11 / G76 (Closing the `sm_89` Dense Prefill Gap: `cp.async` + `K=128` Chunked `mma.f16→fp32` + Warp-Split `GateUpSiLU` + In-Register FlashAttention-2) & 9/9 Sealed Ledgers — COMPLETE:** [G76 Result](G76_SM89_PIPELINED_MMA_PREFILL_RESULT.md) · [SHA-256 Ledger](evidence/g76_sm89_prefill_speedup.sha256) · ADR `D-066` ([DECISIONS.md](DECISIONS.md)).
- **`14,336 × 4,096 B=512` Roofline (exclusive `0 MiB / 0%` RTX 4090 GPU 0):** `gemm_f16` jumped to **`182.93 / 169.71 / 163.79 / 136.56 TFLOP/s`** (`p1..p4`, `+36%..2.16×` vs G64) and warp-split zero-spill `fused_gate_up_silu_f16` jumped to **`179.84 / 171.20 / 158.92 / 134.76 TFLOP/s`** (`+37%..2.38×`).
- **Pure C++ `harpq_run` Interleaved ABBA `Mistral-7B` `pp=512` vs `llama.cpp Q4_K_M FA1` (`12,470.6 tok/s`):** `p1 = 11,567.4` (**`92.8%`** of `llama.cpp`, `1.76×` vs G67), `q4tier = 10,458.7` (**`83.9%`**, `1.97×`), `p2 = 10,336.4` (**`82.9%`**, `1.89×`), `q4_equal_attn = 10,098.1` (**`81.0%`**, `1.99×`), `p3 = 9,787.8 tok/s` (**`78.5%`**, **`2.27×`** vs G67) — beating PyTorch SDPA+MMA by `+8.4%..+13.6%`, with `flash_attn` cut `12.8×` (`14.95 → 1.17 ms`), **`32/32` bit-exact greedy parity**, exact G42 `32×64` PPL (`9.2978 / 9.0331 / 8.9768`), zero decode regression across `d=16..2048` (`q4tier = 194.0 tok/s`, `+18.9%` vs `llama.cpp`), and `0` compiler warnings.
- **Reconciled on Mac:** `scripts/reconcile_g76.py` PASSED (`sha256=834f4aeb292000646fa64a1882c0575a811c954440ada6c30ff0653065c57fbe`).

**2026-12-11 / G75 (`GLM-5.3 744B` Batched MoE Prefill + Native `blk.78` MTP `HQMTP001` + `4× RTX 4090` Full Layer-Pipeline) & S6 Upgraded to 8/8 Sealed Ledgers — COMPLETE:** [G75 Result](G75_GLM53_744B_MTP_PIPE_RESULT.md) · [SHA-256 Ledger](evidence/g75_glm53_744b_mtp_pipe_speedup.sha256) · ADR `D-065` ([DECISIONS.md](DECISIONS.md)).
- **`G75-A` (Single-GPU `<16 GB` VRAM `15.75–15.77 GB` + `0.267 GB` RAM Batched MoE Prefill):** 40-token TTFT dropped **`88.71 → 31.72 s` (`2.80×`, `paged_p2`)**, **`66.85 → 26.47 s` (`2.53×`, `paged_prog`)**, **`43.62 → 18.60 s` (`2.35×`, `paged_p1`)**.
- **`G75-C` (`4× RTX 4090` Full Layer-Pipeline `DevStageCtx`, 4 GPU handoffs/tok, `0.518 GB` Host RAM = zero host mirror):** `paged_p2 = 0.728 tok/s` (`68.6%` L1, `3.67 GB/tok`, `19/19` bit-exact vs 1-GPU `<16 GB`), `paged_prog = 0.918 tok/s` (`69.5%` L1, `2.36 GB/tok`), `paged_p1 = 1.566–1.595 tok/s` (`84.2%` L1, `0.95 GB/tok`).
- **`G75-B` (Additive Native `blk.78.*` MTP Sidecar `HQMTP001`, packed in `27.0 s`):** Verified `eh` order (`72.2%` real top-1 greedy acceptance on `p2` code = `1.68 tok/pass`, `35/35` bit-exact parity), net lossless speedup on `4× RTX 4090` `paged_p1` prose (**`1.768 tok/s`, `+12.9%`**) and code (**`1.790 tok/s`, `+12.2%`, `p50 = 511.7 ms`, `3.82×` vs `<16 GB` `p2`**), `<16 GB` single-GPU fit (`15.66 GB` VRAM + `0.306 GB` RAM), and empirical proof of the SSD-Paged MoE Speculative Break-Even Law.
- **Reconciled on Mac:** `scripts/reconcile_g75.py` PASSED (`sha256=f7012066273d8effbd418a9873a12e98ad2f21094318be72d2544cc264055411`). Also ported `emb_done_ev` prefill DMA sync hardening to `harpq_run_moe.cu` and `harpq_run_gptoss.cu`.

**2026-12-11 / G74 (`GLM-5.3 744B` `HQGLM001`) & S6 (Academic arXiv Manuscript Package — ALL 7 SEALED GATES `G61–G74`) — COMPLETE:** [G74 GLM-5.3 744B Result](G74_GLM53_744B_SMALL_PC_MOE_RESULT.md) · [SHA-256 Ledger](evidence/g74_glm53_744b_small_pc_moe.sha256) · ADR `D-064` ([DECISIONS.md](DECISIONS.md)).
- **G74 Live Sealed `744B` Result on Exclusive `0 MiB / 0%` RTX 4090 GPU 0:**
  - Packed all 9 shards (`365.31 GB` `unsloth/GLM-5.3-GGUF UD-IQ4_XS`) into `385.94 GB` ext4 `HQGLM001` in `44.2 min` (`2,652.5 s`, GPU self-test `0/256` scale diffs, `0` byte diffs; `native_sse42` verification `1,166` trunk sections + `66` sampled packets, `0` errors; `trunk = 10.17 GB`, demand-read `token_embd = 1.90 GB`, `s0 = 192.60 GB`, `s1 = 181.27 GB`, compressed 576-dim absorbed-MLA KV = `184 MB` for 78L × 2048).
  - **`Host Peak RSS = 0.269–0.270 GB` across ALL 9/9 timed runs (`5,530×` smaller than `1.488 TB` BF16; ZERO Host-RAM mirror!)**, `p2` `3/3` & `p1` `3/3` 100% bit-exact parity across all VRAM budgets, and `4/4` live 1-bit SSE4.2 CRC32C tamper injections fell back cleanly (`zero_crash = true`).
  - **Strict `<16 GB` VRAM (`15.49–15.50 GB` VRAM + `0.270 GB` RAM = `15.76 GB` combined PC memory — `94.4×` smaller than BF16!):** `paged_p2 = 0.469 tok/s` (`10.52 GB/tok`), **`paged_prog_p1_p2 = 0.627 tok/s` (`+33.7%`, `7.64 GB/tok` = `-27.4%` SSD)**, `paged_p1 = 0.883 tok/s` (`1.88×`, `5.13 GB/tok`).
  - **`16 GB` (`16.24 GB` VRAM, `16.51 GB` combined):** `0.484 / 0.647 (+33.7%) / 0.917 tok/s`.
  - **`24 GB` (`23.24 GB` VRAM, `23.51 GB` combined):** `0.580 / 0.782 (+34.8%, 5.92 GB/tok) / 1.143 tok/s (3.82 GB/tok, 36.6% hit)`.
  - **BOS-prefixed 64-target Prose PPL:** **`paged_prog_p1_p2 = 108.14` < `paged_p2 = 121.79` < `paged_p1 = 186.31`** (strictly faster, less SSD, AND lower PPL than uniform `p2`!).
  - **Live Warm `--serve-stdio` JSONL (`15.49 GB` VRAM + `0.270 GB` RAM, `3.80 s` cold trunk boot):** English `"The capital of France is Paris."` (`0.506 tok/s`), Turkish UTF-8 `"Türkiye'nin başkenti Ankara'dır."` (`0.571 tok/s`).
  - **Mac Reconciliation:** `scripts/reconcile_g74.py` PASSED (`sha256=7bd8ef056f8cbfb9f168d2709cb53df146fdc87d167937528e9778b1426f7030`).
- **S6 Complete & Upgraded with Sealed `G74` (`paper/`):** [build_paper_assets.py](../scripts/build_paper_assets.py) verifies all **7/7** sealed SHA-256 ledgers (`G61–G74`), regenerates 4 vector `.pdf`/`.svg`/`.png` figures + **5** `\input`-ready LaTeX tables (including `tab_glm53_744b.tex` and live `744B` in `tab_portfolio.tex`), [harpq_arxiv.tex](../paper/harpq_arxiv.tex), [references.bib](../paper/references.bib), [Makefile](../paper/Makefile), [README.md](../paper/README.md), and [test_paper_assets.py](../tests/test_paper_assets.py).

**2026-12-09 / G73 (S8) — COMPLETE (Frontier `116.8B` MoE `OpenAI gpt-oss:120b` — `~234 GB` BF16 / `65.4 GB` GGUF, `4,608` Experts — Running Interactively in `4.16–19.64 GB` VRAM + `0.242 GB` Host RAM, Zero Host-RAM Mirror, on Exclusive `0 MiB` RTX 4090):** [G73 gpt-oss:120b Result](G73_GPTOSS120B_SMALL_PC_MOE_RESULT.md) · [SHA-256 Ledger](evidence/g73_gptoss120b_small_pc_moe.sha256) · ADR `D-063` ([DECISIONS.md](DECISIONS.md)).
- **New `HQGOE001` Format & Pure C++17/CUDA Engine (`harpq_run_gptoss.cu`):** Native GPU `MXFP4` (`GGML_TYPE_MXFP4`, `0.000e+00` err vs `llama.cpp`) + `BF16` → zero-padding `2880 × 2880` (`90 × 32`) `HQSP0002` `g=32` `RHT-32` progressive `s0/s1` packer (`scripts/pack_gptoss_moe_gguf_to_hqsp.py`), FP32 residual stream (prevents deep-layer overflow where `||h|| > 33,000`), exact YaRN RoPE (`attention_factor=1.34657`), alternating SWA `128` / full attention, per-head `attn_sinks` Split-K FlashGQA-8 (`head_dim=64`), clamped SwiGLU (`1.702, 7.0`), demand-read `8 KiB`/row `token_embd_f16.bin`, split-pool progressive `paged_prog_p1_p2`, and full `harpq pack / model-inspect / model-verify / run / chat / serve` + Harmony chat integration (plus fixed `_` preservation in `_GPT2_PRETOK_RE`).
- **`gpt-oss:20b` (`21B`) Official PyTorch FP32 Reference Verification:** Matched official PyTorch FP32 GGUF NLL within **`0.00263 nat`** (`3.7931` vs `3.7957`, `202.5 tok/s` `resident_p2`, `"The capital of France is"` → `' Paris'`).
- **`gpt-oss:120b` (`116.8B`, `67.54 GB` `HQGOE001`, bare Python `3.14.4` `numpy=False`):**
  - **`Host Peak RSS = 0.241–0.242 GB` across ALL 15/15 runs (`968×` smaller than `234 GB` BF16; ZERO Host-RAM mirror!)**, **`5/5` `p2` + `5/5` `p1` 100% bit-exact parity** across all VRAM budgets, and live 1-bit SSE4.2 CRC32C tamper fallback (`zero_crash=true`).
  - **Small-PC VRAM Sweep (`paged_p2` / `paged_prog_p1_p2` / `paged_p1`):**
    - **`4.16 GB` VRAM (`4.40 GB` combined — `53×` smaller than BF16!):** **`2.85 / 3.59 (+26%) / 5.06 tok/s`** (`1.649 / 1.229 / 0.776 GB/tok` SSD).
    - **`7.92 GB` VRAM (`8.16 GB` combined):** **`4.05 / 5.31 (+31%) / 8.07 tok/s`** (`1.041 / 0.753 / 0.420 GB/tok`).
    - **`11.82 GB` VRAM (`12.06 GB` combined):** **`5.28 / 6.90 (+31%) / 12.69 tok/s`** (`0.731 / 0.531 / 0.243 GB/tok`).
    - **`15.72 GB` VRAM (`15.97 GB` combined):** **`7.43 / 9.20 (+24%) / 21.43 tok/s`** (`0.486 / 0.347 / 0.110 GB/tok`).
    - **`19.62 GB` VRAM (`19.88 GB` combined):** **`7.53 / 10.81 (+44%) / 33.36 tok/s`** (`0.409 / 0.286 / 0.069 GB/tok`, `93.9%` hit).
  - **Progressive Accuracy Pareto (`128`-target held-out prose PPL):** **`paged_prog_p1_p2 = 51.48`** (`mean_nll = 3.9412`) matches/beats full `paged_p2 = 52.60` (`3.9628`) while beating pure `paged_p1 = 58.40` (`4.0673`), proving Top-2 `p2` + cold tail `p1` delivers `+24%..+44%` speed and `-25%..-30%` SSD reads at zero quality loss!
  - **Live Warm `--serve-stdio` & OpenAI SSE (`12.40 GB` VRAM + `0.242 GB` RAM):** English `5.33 tok/s`, Python `binary_search` `4.94 tok/s`, Turkish `6.27 tok/s`, live SSE `58` chunks in `16.41 s`.
- **Mac Verification:** `scripts/reconcile_g73.py` PASSED, `tests/test_gptoss_small_pc.py` (`4/4` OK), `make test smoke golden-check` `2,111/2,111` OK.
- **Next Milestone:** `S6` (academic paper / arXiv manuscript + reproducible figures/tables & artifact checklist).

**2026-12-09 / G72 — COMPLETE (`100%` Lossless Open-Ended Speculative Streaming on `DeepSeek-R1-Distill-Llama-70B` `70.6B` via Small Resident HARP-Q Draft Packs on Exclusive `0 MiB` RTX 4090):** [G72 Open Speculative 70B Result](G72_DEEPSEEK70B_OPEN_SPECULATIVE_RESULT.md) · [SHA-256 Ledger](evidence/g72_deepseek70b_open_speculative.sha256) · ADR `D-062` ([DECISIONS.md](DECISIONS.md)).
- **New Primitives & Product Integration:** Templated `head_dim ∈ {64, 128}` FlashGQA + tied-embedding packing (`Llama-3.2-1B` packed in `6.44 s`, `464.9 tok/s`, `2.22 GB` VRAM; `DeepSeek-R1-8B` packed in `30.01 s`, `154.4 tok/s`, `5.28 GB` VRAM, `128,256/128,256` exact vocab match); added `VERIFY`/`DRAFT` primitives to `harpq_run_dense_stream.cu` & `harpq_run_dense_neuron.cu`; implemented `SpeculativeEngineSession` (`--draft-pack`, `--draft-k`, `--draft-vram`) across `harpq run`, `harpq chat`, and `harpq serve` (with honest `target + draft` combined VRAM & Host RSS accounting).
- **Live Open-Ended `DeepSeek-R1-70B` Results (4 zero-copy open-ended prompts × 24 tokens — science, Python `merge_sort`, native DeepSeek-R1 math reasoning, Turkish):**
  - **`100.0%` Bit-Exact Greedy Parity (`288/288` tokens matched across all 12 `HQDN0001` speculative runs vs `B=1` baseline!)**
  - **Ultra-Small-PC (`Llama-3.2-1B` → `70B res=0`, honest `6.14 GB` VRAM + `0.70 GB` RAM = `6.84 GB` total):** mean **`0.532 tok/s`** (`3.30×` vs `res=0 B=1`, `7.6×` vs G69), **`11.22 GB/tok` SSD** (`3.27 tok/pass`, `96/96` exact).
  - **Same-Family Small-PC (`DeepSeek-R1-8B` → `70B res=0`, honest `9.20 GB` VRAM + `0.76 GB` RAM):** mean **`0.757 tok/s`** (`4.70×` vs `res=0`, up to **`0.935 tok/s` / `5.98 GB/tok`** on code & math, `5.75 tok/pass`, `96/96` exact).
  - **Same-Family (`DeepSeek-R1-8B` → `70B res=20`, honest `17.44 GB` VRAM + `0.76 GB` RAM):** mean **`1.026 tok/s`** (`4.14×` vs `res=28 B=1`, up to **`1.266 tok/s` / `4.45 GB/tok`** on code & math, `6.12 GB/tok` mean, `96/96` exact) — verified live over OpenAI SSE via `harpq serve --draft-pack` (`1.253 tok/s`, `4.45 GB/tok`, `23` chunks).
  - **Stacked `G72 + G71` (`DeepSeek-R1-8B` → `70B HQDN0002` `io_uring` `40%` sparse, honest `19.59 GB` VRAM + `0.77 GB` RAM):** mean **`0.943 tok/s`**, **`4.54 GB/tok` SSD (`7.8×` less than `35.3 GB`!, down to `2.50 GB/tok` & `1.462 tok/s` on Python code!)** — honest note: `HQDN0002` batch-pooled sparse verification is approximate (`4/8` vs `B=1` sparse, fluent output).
- **Mac Verification:** `scripts/reconcile_g72.py` PASSED, `tests/test_product_cli_and_server.py` (`6/6` OK including stateful KV bit-exact speculative parity), `ctest` `18/18` passed, `make test smoke golden-check` `2,107/2,107` OK.

**2026-12-09 / S7 — COMPLETE (Unified Single-Command Small-PC CLI `pack / model-inspect / model-verify / run / chat / serve` + Zero-Dependency OpenAI-Compatible HTTP/SSE Server on Exclusive `0 MiB` RTX 4090):** [Small-PC Quickstart](QUICKSTART_SMALL_PC.md) · [SHA-256 Ledger](evidence/s7_product_cli_and_server.sha256) · ADR `D-061` ([DECISIONS.md](DECISIONS.md)).
- **Zero runtime pip dependencies (`numpy=False` verified on bare WSL2 `/usr/bin/python3` `3.14.4`!):** Pure-Python stdlib GGUF v2/v3 inspector + GPT-2/Llama-3/Qwen3 BPE & Mistral SentencePiece tokenizer + UTF-8 streaming decoder (`src/harpq/gguf_tokenizer.py`), preflight VRAM/RAM/disk/context planner + hardware SSE4.2 `libharpq_sym_gemv.so` CRC32C pack verifier (`src/harpq/model_runtime.py`), persistent warm `--serve-stdio` JSONL streaming protocol added to all 3 standalone CUDA runtimes (`harpq_run_moe`, `harpq_run_dense_stream`, `harpq_run_dense_neuron`) + session manager (`src/harpq/engine_session.py`), and stdlib OpenAI-compatible HTTP/SSE server (`src/harpq/server.py`).
- **Live Clean-Host Verification on Exclusive `0 MiB / 0%` RTX 4090 GPU 0 (`receipt_s7_product_e2e.json`):**
  - All `5/5` real model packs (`107.9 GB` total across `Qwen3-30B`, `Mistral-7B`, `DeepSeek-R1-70B`) passed hardware `native_sse42` CRC32C verification in `0.47–1.84 s` each (`4.78 s` total).
  - **`harpq serve qwen3-coder-30b.hqsp --vram 12G` (`30.5B` MoE, `11.93 GB` VRAM + `0.197 GB` Host RAM = `12.12 GB` combined):** `/v1/chat/completions` served clean Python `is_prime(n)` (`59.29 tok/s` cold) and warm **`stream: true` SSE Turkish UTF-8** at **`85.97 tok/s`** (`74` chunks, `0` `\ufffd` glitches).
  - **`harpq run` on `Mistral-7B` (`--vram 4G`):** `HQDN0001` `4.58 tok/s` (`4.12 GB` VRAM), `HQDN0002` `io_uring` `2.02 tok/s` (`3.39 GB` VRAM, `45.0%` skipped).
  - **`harpq run` on `DeepSeek-R1-70B` (`70.6B` Dense, `141.1 GB` BF16):** `HQDN0001 --vram 4G` ran in **`3.84 GB` VRAM + `0.532 GB` Host RAM = `4.37 GB` combined** (`0.162 tok/s`, `" Paris. The capital of Germany"`); `HQDN0002 --vram 20G --spec-mode lookup` hit **`1.27 tok/s` / `2.68 GB/tok` SSD** (`17.99 GB` VRAM, verbatim `4096-byte` RAG output).
- **Mac Verification:** `tests/test_product_cli_and_server.py` (`5/5` OK covering GGUF BPE/SPM, Turkish UTF-8 streaming, tamper catch on all 3 formats, preflight planner, warm stub session, and live HTTP + SSE server), `ctest` `18/18` passed, `make test smoke golden-check` `2,106/2,106` OK.

**2026-12-09 / G70–G71 — COMPLETE (Breaking the Dense `35.3 GB/tok` SSD Wall on `DeepSeek-R1-Distill-Llama-70B` `70.6B` — Model-Agnostic Pipelining, Lossless Amortization, and `HQDN0002` Linux `io_uring` Exact-`8 KiB`/Neuron Sparse Streaming on Exclusive `0 MiB` RTX 4090):** [G70–G71 DeepSeek-70B Fast Streaming Result](G70_G71_DEEPSEEK70B_FAST_STREAMING_RESULT.md) · [SHA-256 Ledger](evidence/g70_g71_deepseek70b_fast_streaming.sha256) · ADR `D-060` ([DECISIONS.md](DECISIONS.md)).
- **G70-A (Concurrent `s0+s1` `O_DIRECT` + Exact GF(2) Parallel Castagnoli CRC32C in `native/tools/harpq_run_dense_stream.cu`, `Host RSS = 0.530 GB`):** Raised `DeepSeek-R1-70B` streaming throughput `2.46 → 5.56 GB/s` (`2.26×`), lifting `res0` (`3.58 GB` combined) from `0.0697 → 0.1577 tok/s` (TTFT `10.21 → 6.25 s`, `4/4` exact parity, 1-bit tamper PASS) and `res28` (`15.12 GB` combined) to `0.2429 tok/s` (`5/5` parity).
- **G70-B (100% Lossless Zero-VRAM Speculative Lookup, `--spec-mode lookup --spec-k 16`):** On `rag_qa` (`12.00 tok/pass`, `22/22` accepted, `11/11` exact greedy parity), cut SSD traffic **`12.0×` (`35.30 → 2.94 GB/tok`) at `1.90 tok/s` (`27.3×` vs G69!) inside `3.08 GB` VRAM + `0.531 GB` RAM = `3.61 GB` combined** (`res28`: **`2.94 tok/s`, `1.91 GB/tok`**). On `code_refactor` (`11/11` exact parity): `2.00 tok/pass`, `0.316–0.490 tok/s`, `17.65 / 11.47 GB/tok`.
- **G70-C (100% Lossless Open-Ended Parallel Multi-Branch `B=4/8/16`, Zero Prompt Overlap, `4/4` exact parity):** Cut effective SSD traffic to **`8.82 / 4.41 / 2.21 GB/tok`** (`4× / 8× / 16×` reduction) and lifted open-ended throughput to **`0.627 / 1.256 / 2.520 tok/s` (`36.1×` vs G69!)** inside **`4.05 / 4.67 / 5.92 GB` combined PC memory**.
- **G71 Granularity Proof & Physical `HQDN0002` Linux `io_uring` (`QD=128`) Exact-`8 KiB`/Neuron Sparse Streaming (`native/tools/harpq_run_dense_neuron.cu`, `scripts/pack_dense_neuron_hqdn2.py`, ZERO retraining, ZERO calibration data, `0.00%` disk bloat):**
  - Proved on held-out WikiText-2 TEST (`127t`) that coarse static `16/32/128`-neuron blocks fail on dense SwiGLU `70.6B` (`+71%..+2,147%` PPL even after GPU Spherical K-Means co-activation clustering), while `blk=1` per-neuron `gate_p2` Top-K with protected ends (`L0..L3 & L76..L79`) is nearly lossless (`-2.16%` at `50%`, `+0.26%` at `40%`).
  - Output-rotated `RHT-128` on `W_down.T` + core-side scales pack every neuron into **exact `8,192 B` (`2 × 4096 B`)**: held-out `HQDN0002` PPL `27.8825 (100%) → 28.6821 (40%, +2.87%, 54.0% neurons skipped)`; single-token open-ended SSD reads slashed **`-70.9%` (`10.27 GB/tok`, `gap<=1`, 1-bit per-neuron tamper PASS) / `-75.5%` (`8.64 GB/tok`, `gap=0`, `5/5` parity)**; `core0` runs in **`2.64 GB` VRAM + `0.531 GB` RAM = `3.17 GB` combined (`5/5` parity)**; and **stacked `G70 + G71` (`core80_act40_lookup_rag`) reaches `3.93 tok/s` (`56.4×` vs G69!) at `0.856 GB/tok` (`41.2×` less SSD!)** (`code_refactor`: `0.677 tok/s`, `5.13 GB/tok`). Honest WSL2 VHDX scattered `8 KiB` IOPS ceiling (`2.45 GB/s` vs `4.39 GB/s` seq) documented transparently.
- **Mac Verification:** `scripts/reconcile_g70_g71.py` PASSED, `ctest` `18/18` passed, `make test smoke golden-check` `2,101/2,101` OK (`5/5` in `tests/test_small_pc_streaming_helpers.py`).

**2026-12-09 / G68–G69 — COMPLETE (Giant Models `30.5B` MoE & `70.6B` Dense on Small-PC Budgets — ZERO Host-RAM Mirror, Pure C++17/CUDA on Exclusive `0 MiB` RTX 4090):** [G68–G69 Small-PC Giant Models Result](G68_G69_SMALL_PC_GIANT_MODELS_RESULT.md) · [SHA-256 Ledger](evidence/g68_g69_small_pc_giant_models.sha256) · ADR `D-059` ([DECISIONS.md](DECISIONS.md)).
- **G68 (`Qwen3-Coder-30B-A3B-Instruct`, `30.53B` MoE, `61.1 GB` BF16 / `18.56 GB` GGUF, `6,144` experts — `native/tools/harpq_run_moe.cu`, `HQMOE001`):**
  - **ZERO Host-RAM mirror (`Host Peak RSS = 0.195–0.196 GB` across all 11/11 runs — `87×` less Host RAM than upstream `Colibri v2.4.0`'s `16.98–17.11 GB`!)**, demand-reading 4096B `token_embd` sectors from disk (`0 MB` VRAM, `0 MB` RAM) + `O_DIRECT` SSE4.2 CRC32C progressive bit-planes.
  - **`resident_p2_16gb`** (`16.21 GB` VRAM + `0.195 GB` RAM = `16.40 GB` total, `2.74 s` boot): **`148.52 tok/s`** (`p99 7.27 ms`) — **`2.44×` faster than Colibri `16 GB` (`60.98 tok/s`, `~33.1 GB` total) and `+30.5%` faster than Colibri `auto` (`113.77 tok/s`, `~36.1 GB`)**.
  - **`prog_p1_hot_p2_12gb`** (`11.86 GB` VRAM + `0.196 GB` RAM = `12.05 GB` total, `73.7%` hot `p2`, `0` stalls): **`142.87 tok/s`** (`p99 7.94 ms`) — **`3.71×` faster than Colibri `12 GB` (`38.54 tok/s`, `~29.1 GB`)**.
  - **Tight `4–8 GB` VRAM (`4.63–8.15 GB` combined PC memory = `13.2×` smaller than `61.1 GB` BF16, `4.5×` less total memory than Colibri `4 GB`):** `paged_p2` hits `22.64 / 14.21 / 9.98 tok/s` (`73/73, 57/57, 41/41` exact parity vs resident, 1-bit CRC32C tamper PASS); `paged_p1` hits `52.30 (+77.2% vs Colibri 8 GB) / 41.16 / 23.26 tok/s`; `resident_p1_10gb` hits `154.10 tok/s` in `9.65 GB` total. Real English prose PPL (`203` targets): `resident_p2 = 3.4685` vs `resident_p1 = 7.8519` (`2.26×`).
- **G69 (Double-Buffered `O_DIRECT` Dense Layer Streaming `native/tools/harpq_run_dense_stream.cu`, `HQDN0001` — `Mistral-7B` & `DeepSeek-R1-Distill-Llama-70B` `70.6B`):**
  - **Part A (`Mistral-7B`, `14.5 GB` BF16):** `Host Peak RSS = 0.172 GB`; resident `p2 = 155.95 tok/s` (`5.01 GB` VRAM); streamed `p2_stream0_2gb` runs fluent 4-bit `p2` in **`1.85 GB` VRAM + `0.172 GB` RAM = `2.02 GB` combined** (`7.2×` smaller than BF16, `35/35` exact parity, 1-bit CRC32C tamper PASS).
  - **Part B (`DeepSeek-R1-Distill-Llama-70B`, `70.6B` Dense, `141.1 GB` BF16 / `42.52 GB` GGUF — `1.8×` larger than a 24 GB RTX 4090):** Discovered anti-correlated `RMSNorm` outlier channels on `L0` & `L33` (`W=+91.5, norm_w=-1.1e-5`); exact **zero-byte RMSNorm folding** collapsed scales `310×–4,844×` (`0` extra bytes, unit-tested in `tests/test_small_pc_streaming_helpers.py`), restoring fluent 70.6B English (`" Paris. The capital of Germany"`). With **`Host Peak RSS = 0.346 GB` (`408×` smaller than `141.1 GB` BF16)**: fluent 4-bit `p2` executes bit-identically (`6/6` parity) across `p2_res28_16gb` (`14.49 GB / 0.15 tok/s`), `p2_res12_8gb` (`7.90 GB / 0.09 tok/s`), and **`p2_stream0_3gb` (`2.95 GB` VRAM + `0.346 GB` RAM = `3.30 GB` combined — `42.8×` smaller than BF16, `12.9×` smaller than GGUF!, `0.07 tok/s`, 1-bit CRC32C tamper PASS)**. Base 2-bit `p1_res80_20gb` runs all `70.6B` resident on ONE RTX 4090 (`19.16 GB` VRAM) at **`29.48 tok/s`** (honest floor: dense 2-bit `p1` is executable-only, `p2` required for fluency; dense 70B streaming is SSD-bandwidth bound at `2.5–3.6 GB/s`, highlighting sparse MoE + HARP-Q as the interactive small-PC winner).
- **Mac Verification:** `scripts/reconcile_g68_g69.py` PASSED, `ctest` `18/18` passed (`22` Linux/CUDA skipped, `0` failed), `make test smoke golden-check` `2,099/2,099` OK (`38` skipped, including `3/3` new `tests/test_small_pc_streaming_helpers.py`).

**2026-12-09 / G64–G67 — COMPLETE (Surpassing Upstream `Colibri v2.4.0` `3f367b9` & `llama.cpp` Across All 4 Engineering Pillars on Exclusive `0 MiB` RTX 4090):** [G64–G67 Surpassing Colibri Result](G64_G67_SURPASSING_COLIBRI_RESULT.md) · [SHA-256 Ledger](evidence/g64_g67_colibri_surpass.sha256) · ADR `D-058` ([DECISIONS.md](DECISIONS.md)).
- **G64 (`sm_89` FP16 Tensor Core WMMA Prefill + Zero-Extra-VRAM Lossless `p3` Speculative Decoding, `Mistral-7B`):**
  - `14,336×4,096` `B=512` WMMA roofline: `p1 = 134.4`, `p2 = 99.2` (`GateUp = 112.9`), `p3 = 77.1`, `p4 = 63.1 TFLOP/s` (`18.7×–32.5×`). Mistral-7B `pp=512` jumped ~15× to **`4,691–7,612 tok/s`** (`q4tier = 5,930`, `p2 = 6,170` vs `llama.cpp FA1 12,482 tok/s`), with exact WMMA G42 PPL parity (`9.2979 / 9.0343 / 8.9754`).
  - Captured `B=K+1` batch-verify `p3` CUDA graphs (`7.249 GB` peak VRAM, zero extra draft weights): **`Lookup → p3`** delivered **`265.59 tok/s (2.22×, 128/128 exact)`** on `code_refactor` and **`509.44 tok/s (4.26×, 128/128 exact)`** on `rag_doc_qa` (vs standalone `p3 119.6 tok/s`); honest ceiling: `Self p2→p3` `1.10×–1.12×` at `100%` accept; `open_prose` step 78 exact `0.0`-margin FP16 tie (`14.765625 == 14.765625`).
- **G65 / G65-B / G65-C (`HQSP0002` `v2` Matched-Block `RHT-32 + g=32`, ADR `D-058`):**
  - Implemented across Python (`src/harpq/{hadamard_rotation,symmetric_progressive,symmetric_pack}.py`), C++17 (`native/src/symmetric_progressive.cpp`), and zero-SMEM `__shfl_xor_sync` `sm_89` CUDA (`native/src/symmetric_progressive_gemv.cu`), strictly backward-compatible with `HQSP0001` v1 (`g=128`).
  - Live `O_DIRECT` (`588/588`, `1.465 s`, `1.832 GB` VRAM, tamper-resilient) + CUDA on `Qwen3-1.7B`: **`down_v_p3` (`5.083 bpw`) beat `Colibri Q4_K_M` on BOTH PPL (`26.0431` vs `26.5705`, `-1.98%`) AND speed (`231.77` vs `196.73 tok/s`, `+17.8%`)**; full **`p3` beat `BF16` PPL (`25.3857` vs `25.5047`, `-0.47%`)**, matched BF16 800-Q (`59.88%` vs `60.13%`), and ran at `220.80 tok/s` (`+12.2%` vs Colibri). On `Qwen2.5-3B`, `g=32 sym MSE p2` boosted 800-Q `+5.38pp` (`58.00% → 63.38%`).
- **G66 (Hybrid Vertical × Horizontal Progressive LFRU MoE Engine vs Real `Colibri c/qwen36` Tight-VRAM Cliff):**
  - `src/harpq/progressive_moe_tier.py` (`4/4` unit tests) on live RTX 4090 `Granite-3.1-1B-A400M` (`1,536` experts, `767/768` touched, real `O_DIRECT` + SSE4.2 CRC32C): at **`700 MB` (`p2→p3`)**, `harpq_zerostall` hit **`172.46 tok/s` (`14.63×` vs static slab `11.79`), `p99 7.35 ms` (`28.96×` lower), `363.3 MB` I/O (`13.41×` less), `0` stalls, `PPL 11.3892`**; at **`820 MB`**, **`170.62 tok/s` (`5.00×`), `p99 8.81 ms` (`10.49×` lower), `PPL 11.0310` (`+1.06%` vs full `p3`)**; 1-bit tamper caught cleanly (`zero_crash = true`).
  - Real upstream `Colibri c/qwen36` (`3f367b9`, `CUDA=1 sm_89`, clean `rc=0`) on `qwen3-coder:30b` (`18.56 GB`, `6,144` experts) collapsed **`113.77 (auto) → 60.98 (16 GB, -1.87×) → 38.54 (12 GB, -2.95×) → 29.52 (8 GB, -3.85×) → 24.73 tok/s (4 GB, -4.60×)`**.
- **G67 (Pure C++17/CUDA Standalone Runtime `native/tools/harpq_run.cu` — ZERO Python / PyTorch / cuBLAS):**
  - `6.9 MB` binary, **`0.441 GB` Host Peak RSS**, **`1.40 s` cold `O_DIRECT` + `673` SSE4.2 CRC32C boot (`5.71 GB @ 4.08 GB/s`)**, **`32/32` exact greedy token parity** vs PyTorch (`p2/q4tier/p3`), with Split-K GQA-4 FlashDecoding (`128` SMs) + `p1` FP16 `use_u32`.
  - **Beat upstream `llama.cpp Q4_K_M FA1` (`162.90 → 151.64 tok/s`) across ALL 5/5 context depths (`d=16, 256, 512, 1024, 2048`):** **`p1: 272.83 → 220.53 (+45.4%..+67.5%)`**, **`p2: 203.96 → 173.46 (+14.4%..+25.2%)`**, **`q4tier (-7.95% bytes): 193.57 → 165.95 (+9.4%..+18.8%)`**, **equal-byte `q4_equal_attn (-0.32% bytes): 182.05 → 157.47 (+3.85%..+11.75%)`**, and live mid-generation switching **`dynamic_p2_to_p3: 169.79 tok/s (+4.23%)`**.

**2026-12-08 / G61–G63 — COMPLETE (Diverse Capability Tests, 4th/5th Live Architectures `Qwen2.5-3B` & `Qwen3-1.7B`, and Direct Upstream `JustVugg/colibri` `3f367b9` CUDA `sm_89` Head-to-Head):** [Diverse Models & Colibri Result](DIVERSE_MODELS_AND_COLIBRI_BENCHMARK_RESULT.md) · [SHA-256 Ledger](evidence/g61_g63_diverse_colibri.sha256).
- **G61 (`Mistral-7B`, exclusive `0 MiB` RTX 4090):**
  - **Zero-Shot Reasoning (800 real Qs: ARC-Easy 200, ARC-Challenge 200, BoolQ 200, HellaSwag 200):** From ONE `HQSP0001` pack, `HARP-Q q4_equal_attn` (`-0.32%` disk vs `Q4_K_M`) reached **`69.75%`** (`558/800`) matching/exceeding both `GGUF Q4_K_M` (`69.50%`, `556/800`, McNemar `p=0.856`) and `BF16` (`69.50%`, `p=0.845`); `HARP-Q p3` hit **`69.75%`** (`99.25%` per-question decision agreement with `BF16`, only `6/800` discordant pairs).
  - **Long-Context Passkey Retrieval (`512, 1024, 2048, 4096` tokens × 5 depths = 20 trials/tier):** **`20/20 = 100.0%`** exact 6-digit retrieval on EVERY tier (`BF16`, `Q4_K_M`, `HARP-Q p2`, `q4tier`, `q4_equal_attn`, `p3`).
  - **Context-Depth Decode Scaling (`d = 16, 256, 512, 1024, 2048`; `tg = 64`):** **`HARP-Q q4tier` beat `llama.cpp Q4_K_M FA1` on 5/5 depths (`+3.02%..+4.68%`: `156.15→145.53` vs `151.17→140.13 tok/s`)**, and `p2` beat it by `+8.21%..+9.90%` (`164.21→152.45 tok/s`, `7.10 GB` peak VRAM).
- **G62 (4th Live Architecture — `Qwen/Qwen2.5-3B` with native CUDA FP16 `bias != nullptr`, `16:2` GQA, `151,936` vocab, `RoPE 1M`):**
  - Verified native CUDA FP16 `Q/K/V` bias (`max_abs_bias=11.625`, `kernel_vs_add_max_err=7.81e-3`), `252` matrices packed in `5.7s`, `756/756` real `O_DIRECT` reads (`4.34 GB` peak VRAM), 1-bit tamper caught by SSE4.2 CRC32C (`ΔPPL=-0.00282`).
  - `HARP-Q p3` (`-61.7%` vs BF16): WikiTest `16×512` **`12.0773`** (`+0.61%` vs BF16 `12.0040`), 800-Q zero-shot **`65.38%`** (`523/800`, `+1.26pp` vs BF16 `64.12%`, `p=0.041`), Static-KV CUDA Graph decode **`233.1` (`p1`) / `213.5` (`p2`) / `209.7` (`q4_equal_attn`) / `185.0` (`p3`) / `198.5` (`dynamic p2→p3`) `tok/s`**.
- **G63 (5th Architecture `Qwen/Qwen3-1.7B` QK-Norm & Real Compiled Upstream `JustVugg/colibri` `3f367b9` `CUDA=1 sm_89` Head-to-Head):**
  - **Same-Model Triple Head-to-Head (`Qwen3-1.7B`, exclusive GPU 0):** `HARP-Q p3` beat `Colibri Q4_K_M` on identical WikiText-2 TEST (`26.0590` vs `26.5705`, `-1.93%`, vs BF16 `25.5047`), matched BF16 on 800-Q zero-shot (`60.00%` vs `60.13%`, `p=1.00`), and decoded **`261.95 tok/s`** (`p2 = 288.82`, `dynamic = 275.03`) vs `Colibri CUDA=1` (`196.73` e2e / `166.7–208.3` pure-step) and single-GPU `llama.cpp -sm none -mg 0` (`355.62 tok/s`).
  - **Honest Small-Model Finding:** Compact `<3B` models (`Qwen3-1.7B` `p2 = 37.36` PPL / `49.87%` zero-shot) degrade under symmetric uniform `g=128` `p2` (`4.125 bpw`) relative to `Q4_K_M` `g=32` asymmetric blocks; in-place promotion to `p3` (`6.125 bpw`) from the same `HQSP0001` pack recovers BF16 parity (and motivates `g=64`/asymmetric stage-0 in future `HQSP0002`).
  - **Colibri Home-Turf Suite (`qwen3:8b`, `qwen3-coder:30b` MoE, `qwen3.6:35b` MoE):** Colibri `CUDA=1` ran `qwen3:8b` (`102.04` pure / `77.73` e2e vs single-GPU `llama.cpp 140.84`), `qwen3-coder:30b` (`6,144/6,144` experts in VRAM, `116.28` pure / `83.88` e2e vs `llama.cpp 170.52`), and **`qwen3.6:35b` (`23.94 GB`, `10,240/10,240` experts in VRAM, `116.28` pure / `88.7–96.3` e2e `tok/s`, whereas Nov-2025 `llama-bench` could not load `qwen35moe`)** — proving HARP-Q (vertical bit-plane progressive precision + `O_DIRECT` CRC32C + live switching) and Colibri (horizontal VRAM↔RAM↔NVMe giant MoE tiering) are directly complementary.
- **Mac Verification:** `ctest` (`18/18` passed, `22` CUDA/Linux skipped, `0` failed), `make test smoke golden-check` (`2,091/2,091` OK, `38` skipped), and `scripts/reconcile_g61_g63.py` (`30` artifacts hashed, `< 1e-12`).

**2026-12-08 / G59–G60 — COMPLETE (OFFICIAL EXCLUSIVE-GPU ABBA WIN: HARP-Q Beats `llama.cpp Q4_K_M` CUDA `-fa 1` on Idle `0 MiB` RTX 4090!):** [Exclusive-GPU ABBA Result](MISTRAL_EXCLUSIVE_ABBA_RESULT.md).
- **Exclusive-GPU Verification:** User-approved temporary API unload of `qwen4:35b-a3b` (`[::1]:11434`, `keep_alive=0`, Ollama service kept healthy). All **9/9** host `nvidia-smi` checks before and after every round on GPU 3 (`GPU-afc17bac-b6f1-03b7-3698-6c140c065e22`) verified **`0 MiB` used, `0%` util, `0` other apps, `30–33 °C`**.
- **G59 Exclusive `sm_89` Microbenchmark (`14,336×4,096` + RHT-128):** `p1 = 23.84 us`, `p2 = 30.57 us (990.4 GB/s)`, `p3 = 31.21 us (1,440 GB/s L2)`, `p4 = 33.76 us (1,767 GB/s L2)` (`8.72×–12.10×` vs legacy).
- **G60 Interleaved `A1 → B1 → B2 → A2` ABBA (`Mistral-7B`, `d=16`, `tg=64 & 128`, `n=10`/cell):**
  - `llama.cpp Q4_K_M` (`-O3 -DNDEBUG`, `-ngl 99`, FP16 KV, `-fa 1`): **`150.67 ± 1.08 / 151.07 ± 0.65 tok/s`** (`-fa 0`: `147.13 / 147.06`).
  - **HARP-Q `q4tier` (`-7.95%` smaller than `Q4_K_M`)** beats `llama.cpp FA1` **even with FP16 `lm_head`** (`151.40 / 151.47 tok/s`, `+0.49% / +0.26%`), and with matching progressive `p3` (`6.125 bpw`) `lm_head` hits **`155.09 ± 0.05 / 155.15 ± 0.03 tok/s` (`+2.93% / +2.70%` faster than `llama.cpp FA1`, `+5.5%` faster than `FA0`, near-zero jitter)** while achieving **G42 PPL `9.0244` (better than `Q4_K_M 9.0286`!)**.
  - Same single resident `HQSP0001` pack also delivers `p1 = 197.0 tok/s (+30.4%)`, `p2 = 163.1 tok/s (+8.0%)`, `q4_equal_attn = 146.6 tok/s`, `p3 = 124.4 tok/s` (beating `Q4_K_M` `-0.60%` on 16,352-target WikiTest), and live mid-sentence graph switching `dynamic = 139.8 / 131.6 tok/s`.
- **Scope note:** Win is for batch-1 decode (`d=16, tg=64/128`); `llama.cpp` uses Tensor Core GEMM for `pp=512` prefill (`11,221 tok/s`). Future engineering: Tensor Core `MMA` prefill kernel for HARP-Q.

**2026-12-08 / G57–G58 — complete (Second Live RTX 4090 Architecture: Full 24-Layer Granite-3.1 MoE `1,536` Experts `HQSP0001` `O_DIRECT` + `sm_89` CUDA + Mistral `q4_equal_down_vk` Ablation):** [Granite MoE Live CUDA & G57 Result](GRANITE_MOE_LIVE_CUDA_RESULT.md).
- **G57:** Evaluated uniform `q4_equal_down_vk` (`32 down + 32 v + 32 k = 96 p3`, `4.138 GB` = `-1.13%` vs `Q4_K_M`) across all 3 sealed Mistral-7B panels (`G42 9.0063 / -0.25%`, `WikiTest 7.1084 / +0.91%`, `WikiVal 5.6780 / +1.51%`), confirming `q4_equal_attn` (`4.172 GB`, `-0.32%`: `8.9964 / 7.1041 / 5.6516`) as the strictly-smaller equal-byte winner.
- **G58:** Proved a **second live architecture** end-to-end on real RTX 4090 `sm_89` silicon from ONE aligned `HQSP0001` pack (`granite-moe.hqsp/`, built in `2.37s`; `p2 = 635.4 MB / -73.6%`, `p3 = 943.7 MB / -60.8%` vs BF16; `peak VRAM = 1.57 GB` for all 3 stages together):
  - All `4,608/4,608` real Linux `O_DIRECT` reads verified across `1,536` individual experts (`p1 → p2 → half-p3 → full-p3`, zero re-read): `pos>=1 PPL` dropped `163.37 → 11.8435` (`95.57%` top-8 router, G41 Δ `6.94e-4`) `→ 11.2026` (`69.0%` of `p2→p3` gain for only `+154 MB` half upgrade, `98.02%` router) `→ 10.9151` (**`+0.001%` vs BF16 `10.9150`!**, `98.61%` top-8 router, G41 Δ `1.69e-3`).
  - Single-expert (`1/1,536`) 1-bit tamper caught by `O_DIRECT` SSE4.2 CRC32C with graceful fallback (`pos>=1 PPL = 10.9099`, zero crash). Live 64-token autoregressive MoE generation verified exact `25.0%` (`8/32`) sparse expert execution and KV-preserving `p2 → p3` switching.
- **Only remaining milestone:** Official exclusive-GPU ABBA timing vs `llama.cpp Q4_K_M` once an RTX 4090 is exclusively idle (`<= 768 MiB`, `0%` util).

**2026-12-08 / G54–G56 — complete (FP16 Fused `QKV`/`Gate+Up+SiLU` `sm_89` Kernels, Sub-6 GB CUDA Graph Decode & Untouched WikiText-2 TEST `16,352` Targets):** [FP16 Fused & WikiTest Result](MISTRAL_FP16_FUSED_WIKITEST_RESULT.md).
- **G54:** Added native FP16 I/O + FP32-accumulate `LaunchRht128InputBatchF16`, `LaunchSymmetricProgressiveGemvPreRotatedF16`, `LaunchSymmetricProgressiveFusedGateUpSiluF16`, and `LaunchSymmetricProgressiveFusedQkvF16` (supporting mixed `(2,2,3)` prefixes and eliminating 128 launches/token + intermediate `d_gate/d_up` VRAM). Compiled cleanly (`-Wall -Wextra`) and passed `33/33` RTX 4090 CUDA parity tests.
- **G55:** Captured 5 FP16 Fused Static-KV CUDA Graphs (`p1, p2, q4tier, q4_equal_attn, p3`) in `0.32s` sharing ONE `HQSP0001` pack and ONE static FP16 KV cache: **peak VRAM dropped to `5.981 GB` (`-930 MB` vs G53; fits inside 8 GB GPUs)**, G42 32-doc parity `2.15e-3–2.29e-3` nat (`64/64` tokens matched FP32 on `p1/q4tier/p3`), and shared-GPU diagnostic decode (`exclusive_gpu_verified=false`) reached **`187.0` (`p1`), `156.5` (`p2`), `148.1` (`q4tier`), `141.3` (`q4_equal_attn`), `120.0` (`p3`, `672.8 GB/s` full-model), and `135.0` (`dynamic`) `tok/s`** (`2.57×–2.98×` faster than G50 eager).
- **G56:** On **untouched official WikiText-2 TEST (`test.parquet`, `32 × 512 = 16,352` long-context targets, Mac `<1e-12` reconciled)** from ONE `HQSP0001` file: **`p3` (`5.347 GB`) strictly beat `GGUF Q4_K_M` (`7.0024` vs `7.0445`, `-0.60%`, 95% CI `[-0.0092, -0.0028]`, `23/32` wins, `+0.57%` from `BF16 6.9628`)**; **`q4_equal_attn` (`4.172 GB`, `-0.32%` smaller than `Q4_K_M`) held `< +1%` parity (`7.1041`, `+0.85%`)** and beat weight-only `q4_df_mse` (`7.1956`, `+2.14%`; auto-selected `128/128` attention matrices but split 16 MLP slots across `5 gate + 6 up + 5 down`) by `-1.27%` PPL.
- **Only remaining milestone:** Official exclusive-GPU ABBA timing vs `llama.cpp Q4_K_M` once an RTX 4090 is exclusively idle (`<= 768 MiB`, `0%` util).

**2026-12-08 / G51–G53 — complete (Vectorized `sm_89` CUDA + Full 7B `HQSP0001` `O_DIRECT` Streaming + Static-KV CUDA Graph + 512-Token Long-Context Proof):** [HQSP `O_DIRECT`, CUDA Graph & Long-Context Result](MISTRAL_HQSP_CUDAGRAPH_LONGCTX_RESULT.md).
- **G51:** Upgraded `symmetric_progressive_gemv.cu` with 4-block coalesced `uint32_t` loads, exact fused integer nested mid-riser decode, and 8-lane `__shfl_sync` FP16 scale broadcast (`25/25` CUDA parity PASS; `14,336×4,096` shared-GPU latency cut `-24.1%` at `p2` to `30.48 us / 993.5 GB/s`, `-40.3%` at `p3` to `31.12 us`, `-53.1%` at `p4` to `33.85 us`; `8.69×–14.29×` vs legacy). Exported SSE4.2 `harpq_crc32c` (`7.88–8.21 GB/s`) + streaming `SymmetricPackWriter` + incremental `SymmetricPackReader.load_stage()` (`5/5` tests).
- **G52:** Serialized ALL 224 Mistral-7B linear matrices (`6.98B` weights, `p1+p2+p3`) into ONE aligned `HQSP0001` pack on ext4 (`21.01s`; `q4tier = 3.852 GB` = `-7.95%` vs `Q4_K_M`, full `p1+p2+p3 = 5.346 GB` = `-46.05%` vs dual `Q4_K_M + Q6_K`). Verified `672/672` real Linux `O_DIRECT` zero-re-read incremental boots into RTX 4090 VRAM (`p1 1.855 GB → p2 +1.746 GB → q4tier +0.252 GB in 0.31s → p3 +1.494 GB`; exact `952.46 → 9.2976 → 9.0386 → 8.9737` PPL), full-7B 1-bit tamper catch + resilient fallback (`8.9723`), and 64-token KV-preserving mid-generation tier switching.
- **G53:** Captured 4 static-KV CUDA Graphs (`p1/p2/q4tier/p3`) sharing ONE resident `HQSP0001` pack and ONE static KV cache (`0.75s` capture): **64/64 exact token match vs Eager on all 5 schedules** including live mid-sentence graph switching; shared-GPU diagnostic decode (`exclusive_gpu_verified=false`) reached **`177.5` (`p1`), `147.0` (`p2`), `140.1` (`q4tier`), `111.7` (`p3`), and `125.5` (`dynamic p2→q4t→p3`) `tok/s` (`1.81×–3.12×` vs eager)**. On **512-token long-context WikiText-2 (`16×512 = 8,176` targets, Mac `<1e-12` reconciled)** from the exact same single file: `p2 = 5.8172 (+4.00%)`, `q4tier = 5.7142 (+2.16%)`, equal-byte `q4_equal_attn` (`4.172 GB`, `-0.32%` vs `Q4_K_M`) `= 5.6516 (+1.04%; and beats Q4_K_M on 64-tok G42: 8.9964, -0.36%)`, and **`p3 = 5.5816` (beats `Q4_K_M 5.5935` by `-0.21%`, `11/16` wins, `+0.64%` from `BF16 5.5462`)**.
- **Only remaining milestone:** Official exclusive-GPU ABBA timing vs `llama.cpp Q4_K_M` once an RTX 4090 is exclusively idle (`<= 768 MiB`, `0%` util).

**2026-12-08 / G48–G50 — complete (CLI + `libharpq_sym_gemv.so` C ABI + Live Full-32-Layer Mistral-7B RTX 4090 Execution):** [Live CUDA Mistral Result](MISTRAL_LIVE_CUDA_RESULT.md).
- **G48:** Added `harpq sym-pack`, `sym-inspect`, `sym-verify` CLI commands (`src/harpq/cli.py`, `tests/test_symmetric_cli.py` `5/5 OK`).
- **G49–G50:** Built batch + pre-rotated `libharpq_sym_gemv.so` (`sm_89`, `nvcc 12.9.86 --cudart static`) sharing 1 RHT-128 launch across `q/k/v` and 1 across `gate/up` (`4,096 / 7,168` = `-42.9%` FWHT launches). Ran **ALL 32 layers (`224` matrices = `6.98B` weights) of Mistral-7B LIVE on RTX 4090 GPU 0** from one single `6.394 GB` resident VRAM pack (`6.45 GB` peak, `p1+p2+p3` together, zero FP32 weight materialization!):
  - 32-doc WikiText-2 live RTX 4090 PPL matched G42 CPU FP32 to `0.000207 / 0.000362` nat (`p2=9.2976`, `q4tier=9.0386`); `p3` (`6.125 bpw`) reached `8.9737` (`-0.61%` vs `Q4_K_M`, `+0.56%` vs `BF16`, `pos>=1` `8.0198`); `p1` (`2.125 bpw`) executed cleanly without crash/NaN (`952.46` PPL, uniform 2-bit floor).
  - Live 32-token KV-cache generation from the same resident pack produced **32/32 identical tokens** on `q4tier` (`57.6 tok/s`) and `p3` (`41.6 tok/s`, eager PyTorch shared-GPU diagnostic, `exclusive_gpu_verified=false`).
  - Only remaining milestone: official exclusive-GPU ABBA timing vs `llama.cpp Q4_K_M` once an RTX 4090 is exclusively idle (`<= 768 MiB`, `0%` util).

**2026-12-08 / G44–G47 — complete (HQSP0001 `O_DIRECT` pack, MarianMT Encoder-Decoder triad, CUDA `sm_89` benchmark):** [HQSP0001, Marian & CUDA Result](HQSP_MARIAN_CUDA_RESULT.md).
- **G44–G45 (`HQSP0001` aligned pack + real Linux ext4 `O_DIRECT` + faults, ADR `D-062`):** `src/harpq/symmetric_pack.py` (`4/4` unit tests) verified on all 7 real Mistral-7B Layer-0 BF16 matrices (`218.1M` weights): `28/28` real `O_DIRECT` `preadv` reads bit-exact, `O_DIRECT -> C++17` parity `5.29e-7..1.22e-6`, aligned ext4 disk footprint **-7.655% smaller than `GGUF Q4_K_M`** even with 4096B padding + headers + index (`128.27 MB` vs `138.90 MB`), and `5/5` fault-injection tests passed (missing/corrupt optional refinement falls back cleanly to verified prefix; corrupt base always raises).
- **G46 (Third architecture — MarianMT `opus-mt-en-de` Encoder-Decoder, ALL 96 linear layers, 128 WMT24++ en→de segments, Mac `< 1e-12` reconciled):** Completes the 3-family triad (Mistral-7B Dense + Granite-3.1 MoE + MarianMT Encoder-Decoder). At `4.125 bpw`, `sym_nest_rht_p2` reached highest 4-bit `chrF2` (`49.93`, `+0.25` vs `RTN4`, `+2.61` vs `legacy_p2`, `-2.01%` PPL vs `RTN4`); `sym_clip_rht_p2` achieved lowest 4-bit PPL (`5.7711`, `-3.46%` vs `RTN4`); progressive `p3` (`6.125 bpw`) hit `50.28` `chrF2` (`-0.16` vs FP32 `50.44`), `+0.50%` PPL, and `36.7%` exact FP32 translations.
- **G47 (`native/benchmarks/symmetric_gemv_benchmark.cu`, `nvcc 12.9.86 -arch=sm_89`):** Built and verified on real RTX 4090. Shared-GPU diagnostic (`exclusive_gpu_verified=false`, NOT an exclusive throughput claim) on `14,336 x 4,096` including online `Rht128InputKernel`: `p1=21.23 us (734.7 GB/s)`, `p2=40.17 us (753.6 GB/s)`, `p3=52.09 us (863.2 GB/s)`, `p4=72.23 us (825.7 GB/s)` (`4.5x–15.0x` faster than legacy `LaunchProgressiveGemv`). Next step when an RTX 4090 is exclusively idle (`<= 768 MiB`, `0%` util): official ABBA GPU timing vs `llama.cpp Q4_K_M`.

**2026-12-08 / G42–G43 — complete (ALL-224-linear Mistral-7B + Native C++17 & CUDA `sm_89` parity):** [All-224 Mistral & Native CUDA Result](MISTRAL_ALL224_SYMMETRIC_RESULT.md).
- **G42 (Mistral-7B ALL 224 linear matrices = `6.98B` params, 96.4% of model; 32 untouched WikiText-2 validation docs, 2,016 targets, Mac `< 1e-12` reconciled):**
  - Single unified data-free progressive `sym_nest_rht` format (`sym_nest_rht_q4tier`: `p2` `4.125 bpw` on 192 `Q4_K` matrices + `p3` `6.125 bpw` on 32 `Q6_K` `v_proj`/`down_proj` matrices = **`4.413 bpw`, `3,850.4 MB` = `-8.00%` / `-335 MB` smaller than `llama.cpp Q4_K_M`** `4.798 bpw`, `4,185.4 MB`) achieved statistical `Q4_K_M` parity (`all63 PPL 9.0386` vs `9.0286`, `+0.11%`, CI95 `[-0.0167, +0.0189]`, **`18/32` wins**; `pos>=1` `8.1175` vs `8.0334`, `+1.05%`, CI95 `[-0.0061, +0.0274]`, `16/32`).
  - Uniform `p2` (`4.125 bpw`, `-14.02%` bytes) was `+2.98%` vs `Q4_K_M`, proving progressive `p3` refinement on the 32 sensitive matrices recovers `-2.79%` PPL for only `+251.7 MB`. Clipping (`sym_clip_rht_p2`, `+4.88%`) hurt `down_proj`/`v_proj` outliers, confirming unclipped `sym_nest_rht` as the all-linear winner.
- **G43 (Native C++17 + CUDA `sm_89` online RHT-128 + fused `2+2+2+2` GEMV):**
  - `native/src/symmetric_progressive.cpp` + `native/src/symmetric_progressive_gemv.cu` wired into `native/CMakeLists.txt` & `native/cuda/CMakeLists.txt`.
  - Verified on Mac Clang (`native.symmetric_progressive` + `20/20` Python↔C++ parity), Linux `g++ 13.3` (`20/20` parity), and real RTX 4090 `sm_89` via `nvcc 12.9.86` (`harpq_symmetric_progressive_cuda_test`: `25/25` cases across `p0..p4`, `130x150` edge padding, `1024x4096` width, `< 1e-3` FP32 parity).
  - **No dedicated-GPU throughput claim:** Shared RTX 4090 GPUs were held by Windows Ollama (`~15 GiB`); G43 GPU test was `< 10 MiB` correctness-only. Next step when an RTX 4090 is idle (`<= 768 MiB`, `0%` util): ABBA GPU GEMV + end-to-end decode timing vs `llama.cpp Q4_K_M`.

**2026-12-08 / G41 — complete (Cross-architecture MoE: full 24-layer Granite-3.1-1B-A400M-Base, 1,536 experts):** [Granite MoE Result](GRANITE_SYMMETRIC_MOE_RESULT.md).
32 WikiText-2 validation docs (2,016 targets, Mac `< 1e-12` reconciled). At `p2` (`4.125 bpw`, identical bytes to `RTN4`, `-18.9 MB` vs legacy HARP-Q): `sym_clip_rht_p2` beat every 4-bit baseline (`all63 PPL 13.3048`: `-18.31%` vs `legacy_p2`, `-4.93%` vs `RTN4` CI `< 0`, `-7.24%` vs `RTN4+RHT` CI `< 0`; `pos>=1 PPL 11.6099`; highest top-8 router overlap `95.90%`). Progressive `p2 -> p3` (`sym_nest_rht_p3`, `6.125 bpw`) reached `pos>=1 PPL 10.9183` vs BF16 `10.9150` (`+0.03%`, `98.62%` router overlap).

**2026-12-08 / G40 — complete (CPU FP32 quality, full 32-layer Mistral-7B):** [Symmetric mid-riser 2+2+2+2 + RHT-128 full PPL](MISTRAL_SYMMETRIC_FULL_PPL_RESULT.md).
Final 14 untouched blind WikiText articles (`seal 9b6db5af...`, 0 collisions across G30/G32/G33/G37) + 16 calibration docs (bit-exact `0.0` parity with G36), all 64 real BF16 `gate_proj + up_proj` matrices through full bit-packing/unpacking.
- At `p2` (`4.125 bpw`, `1,937.8 MB` = **-8.33% / -176.2 MB smaller than native GGUF `Q4_K`** `4.500 bpw`, `2,113.9 MB`, while staying 100% progressive `2+2+2+2` and data-free): `sym_nest_rht_p2` and `sym_clip_rht_p2` beat `full_q4km` on blind14 (`PPL 10.1233 / 10.0942` vs `10.3464`, `-2.16% / -2.44%`, CI95 strictly `< 0`), sat within `+0.95% / +1.60%` on cal16 (`13.9612 / 14.0515` vs `13.8296`), and reached full `Q4_K` parity pooled across all 30 docs (`12.0165 / 12.0416` vs `Q4_K 12.0781`, `BF16 11.9751`; `-4.42% / -4.22%` vs `g03_fixed`).
- Negative boundary: `sym_clip_rht_mix` (`3.125 bpw`, dropping 16 full layers directly to 2.125 bpw `p1`) degraded PPL `+10.49%` pooled vs `Q4_K`.
- **No GPU latency claim:** All 4 RTX 4090 GPUs were held by an unrelated Windows `llama-server.exe` process; G35–G40 ran deterministic FP32 CPU on WSL2 (`16` threads, verified `< 4.1e-4` parity vs G34 GPU 0).
- **Next Linux/NVIDIA step (when GPU 0 is free):** Implement fused CUDA RHT-128 + symmetric mid-riser `2+2+2+2` GEMV kernel (`sm_89`), format v3/opt-in pack wiring, and ABBA GPU throughput + end-to-end timing vs `llama.cpp Q4_K_M`.

**2026-12-08 / G38–G39 — complete:** [12-matrix real Mistral-7B BF16 RHT-128 & symmetric mid-riser benchmark](MISTRAL_RHT128_SYMMETRIC_RESULT.md).
12 full uncropped `14,336 x 4,096` BF16 matrices (`704.6M` weights) on held-out teacher activations (`x_eval=[1024:]`). RHT-128 won `12/12` on `harpq_plain` (`-10.7%` `p1`, `-9.8%` `p2`) and `RTN4` (`-6.6%`), exposing HARP-Q's legacy asymmetric `{-2,-1,0,+1}` alphabet (`1.434x` worse than `RTN4+RHT` at `p2`). Opt-in symmetric mid-riser `{-3,-1,+1,+3}` + RHT-128 (`src/harpq/symmetric_progressive.py`, data-free, `4.125 bpw` at `p2`) won `12/12` across every prefix: `-35.2%` at `p1`, `-48.1%` at `p2` vs legacy cal (`-30.1%` vs `RTN4`, `-25.2%` vs `RTN4+RHT`), and `-97.0%` (`33.6x` lower MSE) at `p4` (`8.125 bpw`, 1 FP16 scale).

**2026-12-07–08 / G35–G37 — complete:** [G35 down_proj & gradient diagnostic](MISTRAL_DOWN_SWAP_RESULT.md) and [G36–G37 sensitivity allocation](MISTRAL_FISHER_ALLOCATION_RESULT.md).
- G35 closed local forward-pass token-level swapping (`down_proj` & residual features AUROC `0.49–0.50` vs unknown future-target `grad_dot` AUROC `0.7826`, `r=+0.6819`) and discovered `1,000x–6,800x` early-layer gradient dominance over late layers.
- G36 calibration screen (`opt_fisher` `-1.74%`, `opt_gnorm_down` `-1.55%` at `-98/-512 KiB`) promoted frozen masks (`rule SHA 7d4ce729...`) to G37's 32 blind documents (`seal 62f043d5...`, 2,016 targets). Primary preregistered all-target gate **NOT PASSED** (`-0.79% / -0.95%` PPL, CI95 `[-0.02261, +0.00632]` / `[-0.02485, +0.00526]` crossing 0, both halves negative); post-hoc `pos>=1` (1,984 contextual targets) showed strictly negative 95% CIs (`-1.47% / -1.56%`) because `pos==0` un-BOS'd cold start degraded even `full_q4km` by `+0.234` nats vs 2-bit. Remaining `+2.72%` gap to `Q4_K_M` motivated G38–G40.

**2026-12-04 / G34 — complete:** [Old-calibration isolated odd swaps](MISTRAL_ODD_SWAP_RESULT.md).
GPU 0, no G33 inputs. Across 73 legal within-layer pairs, 11,443 of 25,699
locally improving swap/target observations worsened NLL; no pair reduced
mean SSE. Keep the fixed baseline; no GPU job remains.

**2026-12-04 / G33 — complete:** [Full Mistral hybrid language result](MISTRAL_HYBRID_LANGUAGE_RESULT.md).
New, non-overlapping 16-document panel on GPU 0. Same per-position marginal bytes;
PPL 9.724 fixed vs 9.849 hybrid. Keep fixed: paired ΔNLL +0.01281 nat/target,
95% document bootstrap [+0.00499, +0.02080]. No rerun or tuning on this panel.
No GPU job remains. Diagnose SSE vs final NLL only on old calibration material.

**2026-12-04 / G32:** [Completed GPU 0 run and independently verified decision](MISTRAL_RESERVED_EXCHANGE_RUN.md). Do not restart or redraw. The reserved exchange selector failed both half-panel thresholds and worsened even layers. The hybrid control did better on local SSE; no language or runtime promotion is implied.

**2026-12-03 decision / start here:** [G30 fresh Mistral result](MISTRAL_PROTECTED_FRESH.md), [journal](PROJE_GUNLUGU.md). The missing validation file below was recovered and SHA-verified. No collisions; 1,024 new positions scored on GPU 0. Both half-panel SSE gates passed, but even layers worsened 1.42%. Close this selector; do not promote it to a language run or Marian/Granite. The following entries describe earlier checkpoints.
[G29 exact marginal budget](MISTRAL_PRICED_WIRE.md): 43.76 → 8.47 and 43.97 → 8.57 s/step, +5.32% total warm bytes, identical optional bytes and results. No active GPU job. Resume with G11 duplicate exclusion, not a new timing pilot: the pinned 657,209-byte validation file or permission for its exact recovery is needed.
[Same-bit transport on full Mistral](MISTRAL_DECODE_CODEC.md): G26 attributed 86.29% of a verified scalar-reader decode step to unpacking. G27 passed both ABBA latency pairs against the native C++ LUT reader (43.80 → 4.09 and 43.90 → 4.00 s/step) at +5.42% warm file bytes and +6.60% logical gate/up bank size. The same G21 outputs and 2,015,363,072 B GPU reservation were independently verified. No blind quality, external speed, or cross-architecture claim. The G11 exclusion file below remains the next quality prerequisite.
[Live read coalescing](MISTRAL_LIVE_EXTENTS.md) preserved all results, but the four-run ABBA on GPU 0 reduced decode forward time by only 0.41% / 0.46% (required: 5% in both). Keep it experimental. [Equal-output wire ceiling](MISTRAL_PROTECTED_WIRE_LIMIT.md): a 1% warm traffic advantage requires at least 22 of 217 upgrades outside the bundled cohort; all 1,024 old fit masks miss that threshold. Do not turn this fit-set census into a generalization or quality claim.
[Full Mistral generation](MISTRAL_PROTECTED_GENERATION.md) passed split/seek/native numerical agreement on a four-token continuation. [Bounded extent replay](MISTRAL_PAID_EXTENTS.md) verified contiguous reads, not online latency. The fresh quality gate still requires the original 657,209-byte WikiText validation artifact for duplicate checks only.
[Four width-one Mistral gate/up requests](MISTRAL_PROTECTED_JIT.md): independent GGUF numerical parity;
split saved 0.328% file bytes vs the same-output seekable bank but issued 890 vs 452–458 reads. No timing or new quality.
[WSL GPU 0 rehearsal](MISTRAL_PROTECTED_REHEARSAL.md): 1,024 fit masks, all local energies/errors and
32 BF16 fit-half captures reproduced. This was not an admitted G11 panel or a language-quality result.
[Protected-rate preflight](MISTRAL_PROTECTED_RATE_PREFLIGHT.md): 94 eligible train articles; prior teacher
matched 32/32 original BF16 MLP tensors on GPU 0. The new panel remains unadmitted pending the historical
WikiText-validation duplicate check. No new quality result; do not use old activations as a substitute.
[Granite S2](GRANITE_STRIPE_ROUTE_RESULTS.md): fixed routes on 1,024 positions and a separate physical GPU 0 audit;
at equal suffix bytes, whole experts beat this stripe rule in both panels. Do not promote it.
[Dense Mistral](MISTRAL_CAUSAL_RATE_RESULTS.md): a layer-causal buyer reduced pooled local SSE 6.62% but
worsened even layers 5.21%. Given the same per-token counts, even perfect group ranking there still loses 1.18%.
Next: authenticate independent development inputs for the [preregistered protected Mistral budget](MISTRAL_PROTECTED_RATE_PROTOCOL.md); not a rerun on these inputs,
fresh GPU timing, or a new model download. The reports below are earlier checkpoints.

**Current host: Windows / WSL2, RTX 4090 GPU 0 only. Native Ubuntu offline.**
Earlier: [three physical Mistral readers and quality crossover](MISTRAL_MIDDLE_RESULTS.md).
All three produced identical vocabulary scores and persistent KV on
one nine-forward teacher-forced request. HARP 21,023,739,904 file bytes,
whole groups 22,215,901,184, fixed seekable groups 21,049,212,928:
**5.366% vs whole, only 0.121% vs seekable**. The broader guest process
counter was 1.515% higher for HARP than seekable on this pair; no clock
or host SSD counter. None of four causal precision histories on 576
targets passes the native Q4_K_M +1% upper bound. Close the fixed-table
test; do not expand to Marian/Granite on this result. Next: unknown
budgets / equally informed seekable competitor and high-endpoint quality
on independent inputs. WSL leaves `physical.bkW0Fq` and `middle-history.LZnvQJ`;
ledgers, reproduction instructions and caveats in the report.

Prior: [Mistral middle-packet full-model quality and equal-disk control](MISTRAL_MIDDLE_LANGUAGE.md).
One width-one GPU demand witness bought exactly 224/448 optional extents.
Three independent full-model GPU processes, 576 targets each: previous
PPL 19.58173, split-tariff table 19.34754, dual-tariff table 19.30601,
external Q4_K_M 19.28420. Both tables ran on the progressive stage source;
neither passes the external +1% upper margin. Freeze the 217-group table.
At equal bank disk cap it bills 5.37% fewer whole-request bytes vs the
best affordable independent group versions (only 0.083% if SSD can hold
all duplicate versions). Physically validate the compressed layouts next;
no throughput or cross-architecture claim. WSL `middle-live.0ta7Ba`.

Prior: [Mistral gate/up transport census](MISTRAL_GATE_TRANSPORT.md) and
[precision/cache frontier](MISTRAL_GATE_FRONTIER.md). WSL reachable;
all 448 real groups round-trip. Per nine-forward request: 23,234,347,008 B
original, 22,216,065,024 B split, 22,222,958,592 B equivalently compressed
static (frozen placement). This is **4.38%** vs original but **0.031%**
vs static; no clock. Even omitting every low-window terminal misses the
5% gate against optimized static by 132,916 B; HARP's native stage cache
already attains its byte upper bound. Next: price a genuinely skippable
middle at fixed endpoints/budgets and test quality on development inputs
if viable. No new weights, publication panel or cross-family confirmation.

Prior: [four real projections together](MISTRAL_ANCHOR_JOINT.md) and
[equal original placement](MISTRAL_ANCHOR_MATCHED.md), WSL GPU 0.
Layers 4/14/16/26: 144 local input/output pairs and 36 full score/KV
steps match unsplit stock. Removing all target retention multiplied
reads by 2.85 and H2D by 1.8. Restoring the GPU/GPU/RAM/transient
placement reduced target reads by 19.36 MiB/request at identical H2D
and cache bytes, but only **0.0874% of all weight reads**. No latency
or BF16 quality claim. Next priority: gate/up (70.51% of reads), not
more down-matrix-only clocks. No publication panels or downloads opened.

Prior: [Mistral exact first-call result](MISTRAL_ANCHOR_PARENT_PRICE.md).
On WSL GPU 0 the new parent+child layout fits one exact layer-16 Q4_K
target **from cold**, 31,338,496 B/call, no retained target packets.
Four greedy histories, 40/40 real direct-read calls, 36/36 step logits
and KV digests bitwise identical to full framed reference. H2D unchanged;
memory.high in all four workers, so timing vetoed. No new assets.
The [unchanged-codec size test](MISTRAL_ANCHOR_LAYER_PRICE.md) also
passed on layers 4, 14, 26 (3/3, each 116 KiB under cap; both packed
and FP32 identities restored). These three have not run in the GPU model
together. Next: multi-target in-graph verification on the same GPU.
The new layout is private, not a format-v2 change.

Prior: [Mistral real GPU graph](MISTRAL_ANCHOR_GRAPH.md) and
[greedy generation](MISTRAL_ANCHOR_GENERATION.md). Completed both sets of
16 workers on GPU 0. At equal framed target RAM, four retained packets
restored the stock local projection on 32/32 decode calls. On four
existing prompts, cold → warm matched all nine generated IDs in 4/4;
permanent partial matched 3/4. Warm full-logit/KV equivalence failed;
target H2D was unchanged and there is no latency claim. [Re-encoding
the child alone](MISTRAL_ANCHOR_COLD_PRICE.md) verified both endpoint
hashes but still exceeded 30 MiB cold by 488 KiB. Do not launch that
encoding at 30 MiB or open Marian/Granite confirmation. [Evidence
ledger](evidence/mistral-anchor-graph.sha256), relative to `elastic-host.6Bw2ZE`.

Prior: [direct-read cold partial → warm exact Q4_K](MISTRAL_PACKET_ANCHOR.md)
and [the independent canonical-packet bound](MISTRAL_PACKET_QUALITY.md).
Four Mistral GPU histories, 96 disjoint target inputs; canonical packet
redistribution rejected. Exact-Q4 framing with 60/64 low planes improves
on canonical W4 but loses to equal-price rotation. A *separate* 848 KiB
RAM witness, seeded from the first call's already-bought packets, served
all 64 children on every later call. 40/40 actual O_DIRECT calls under
30 MiB each; 36/36 warm local projections matched GPU Q4_K within 2.98e-7.
Consumer was CPU. Next: GPU in-graph cold-to-warm drift, equal charged RAM,
and no raw KV on disk. No cross-model or timing confirmation yet.

Prior: [Mistral live progressive projection and rate–distortion bound](MISTRAL_LIVE_PROJECTION.md).
Two independent GPU runs, one real layer-16 matrix, W2/W4/W6/W8:
identical repeats, 9/9 same greedy IDs as the same-prefix oracle, 345 MiB
aligned reads, no persistent KV in the fresh verification. Memory.high
vetoes timing. Even the optimistic 300/450 MiB call selector misses the
Q4_K distortion anchor on this input. Next test packet-granular quality
headroom with a disjoint check; do not open cross-model confirmation.

Prior: [first host charge and standalone native Mistral weight expansion](MISTRAL_FIRST_CHARGE.md).
At the first eligible read, 294.9 MiB of the 298.1 MiB charge difference
between two processes was file-backed. A C++/CUDA driver-only consumer
verified all 58,720,256 values of that same Q4_K extent in two runs.
The real prefill/decode and progressive follow-up is above. No full
native model, memory saving or speed claim.

Prior: [renewed Mistral endpoints and two-period timing](MISTRAL_RENEWED_CLOCK.md).
Qualification **complete**: connected.status 0, 16/16 rows, 24 scopes;
aggregate `e26a2edeb30e33c7f05535d98dbd3e5a586a8fab1540837d7b19575bab5161cb`.
Timing stopped at the **first incumbent cell**: 1,714 high events,
model exit 0 / panel exit 1, zero admitted clocks. No timing rerun.
The separate row-4 elasticity experiment in `elastic-host.6Bw2ZE`
matched all scores/KV and H2D but kept 0/29 then 29/29; both adaptive
scopes had zero high events, but one had zero read savings vs no RAM
cache. Two mincore witnesses: no alternate selection across 58 decisions.
Fixed-start experiment stopped **before retaining any extent**: the first
charge was only 36 KiB below memory.high, no private pressure fixture
was allocated, no paired results. Do not rerun or promote.

Prior: [warm host ownership, scratch handoff, and renewed input qualification](MISTRAL_WARM_OWNERSHIP.md).
The new startup handoff retained 56.60 MiB less physical scratch after
inference and passed both warm resource pairs. Rows 48–49 now pass on
all three paths. Qualification leaf `renewed-qualification.tLDfNJ` stopped
before row 50 in a detached Windows GPU-idle probe; original status 1, no
scores. The attached `renewed-ssh.g5bp52` supervisor completed 50–63.

Prior: [confirmation resource gate and warm-only diagnosis](MISTRAL_COLD_CONFIRMATION.md).
The incumbent failed qualification on row 48. No serial/early cell or timing
was opened. A warm-only incumbent using the independent row-4 reference
localized memory.high to the first prefill. Preserve that original veto.

[Cold-prefill scheduling](MISTRAL_COLD_LOAN.md), leaf
`cold-out.r8dV25/first-loan.s12imq`. Real S/E chains 64/64 each.
12 fresh processes: early cut median prefill 21.85% vs incumbent and
won 8/8 requests (−5.25%), but decode p95 **+3.475 ms** failed the
non-worse gate. Vs serial all three passed. Do not open native,
switch default, or run Marian/Granite confirmation. Both receipts and
post-decision analysis replay. Registration: the fixed rows 48–63
from `inputs.json` (SHA-256 `6ead918c9b4a27aad639c333399c0f1c2997129c80e8a8031e6a7d7a637d7a14`)
require admission before any one-shot, two-period replication. No timing yet.

Prior: [full Mistral cold-prefill ownership](MISTRAL_PREFILL_OWNERSHIP.md).
Under `parent.kTHyEV`, preserve both observations. `cold-own.YTimKp`
rejected 64/64 chains at the cross-clock fence; `cold-out.r8dV25`
verified all 64 with actual checked post-expand GPU output. Same-run
potential 654.86 / 656.98 ms (5.86% / 5.80% of the matching requests);
no measured speedup or external promotion. Both reports replay exactly.
Next implement a **same-layer cold-only** serial/early scratch loan,
including real host/GPU admissions and unchanged decode; no clocks
before both physical and negative checks. No download or new text.

Prior: [default-allocator full Mistral](MISTRAL_DEFAULT_PARENT.md).
Private child of WV: `parent.kTHyEV`. No new shard, GPU or quality
sample. The real default graph copies 1,596 MiB of parents/forward,
but the calls cost only 2.76% / 2.65% of a request on rows 40/41;
do not introduce another buffer. Warm-started CUPTI without adding
a warmup: both S/E physical witnesses passed, 2,496/2,496 actual
overlaps for E vs zero serial, identical scores/KV, extents and H2D.
Fresh internal B/S/E 12.176 / 12.311 / 11.244 s (E won 8/8 vs
each). Independent executions on those same eight histories: **HARP
11.270 vs native Q4 11.819 s**, 8/8 faster and p95 −2.65%, but
median −4.64% **missed the preregistered >5% gate**. E read more
guest bytes and used 168 MiB more sampled board at the same caps.
The conditional prefill screen passed 32/32 ownership windows per
row; 664/653 ms cross-trace opportunities are not measured savings.
Next: one **same-run** E prefill ownership/cache-admission witness
before any new timing arms. Do not rerun this panel, open reserve
data, or promote the result to Marian/Granite. [Verified receipts](evidence/mistral-default-parent.sha256).

Prior: [same-layer rolling terminal ticket on full Mistral](MISTRAL_ROLLING_TICKET.md).
GPU 0 returned; no new model or shard. Two initial witnesses refused
unattributed guest IO. Real corruption/stale/short/scratch checks and
the amended S/E physical pair passed. Fresh internal B/S/E medians
14.753 / 14.657 / 13.617 s, 8/8 vs each; p95 −10.44% / −8.60%,
identical scores, KV and 23,234,347,008 guest B/request. E won 40/40
terminal-reading decode positions vs each control, not cache hits in
general. B is slower here than in the previous study: both allocator
knobs were fixed for every new process, so no absolute-best claim.
Private leaf under the preceding TP: `wave.osRfZh/lease.wmBcwb/trim.BEnGZJ/edge.gvTKf6`.
Fresh external Q4_K_M **won 8/8**: 11.777 vs HARP 13.510 s;
HARP p95 +36.54%. Keep this as a scheduling result, not a new
deployment default. The post-run CPU-only copy fixture found ~9×
wall time at the fixed glibc thresholds. The internal, external and
CPU reports replay exactly. Follow-up `allocator-graph/` isolates
the thresholds on the original B graph only: 12.113 s default vs
14.697 s fixed, +21.33%; slower for both histories in both orders.
Final GPU 0 sample 0 MiB / 0%. Keep default B; next physically
qualify parent staging and ticket E at the default allocator before
more timing or cross-family claims. Never reopen a completed cell.

Prior: [terminal residual physical path on full Mistral](MISTRAL_TERMINAL_CHAIN.md).
Rejected the first trace on one late down-copy end stamp. Independent
readback witness passed all 8,064 group chains, exact scores/KV, reads
and H2D. Terminal preadv/proof cost ~110/67 ms on ordinary misses;
step-1 clocks showed high observer sensitivity despite a passing pooled
median. Static 210 MiB RAM exchange adds 630 MiB/request: no timing trial.
Next: one legally admitted terminal ticket overlapping the next group's
parent preparation within the same layer; screen passed, no realized speed
claim yet. Keep E; no new weights, no Marian/Granite promotion. WSL leaf
`fenced.JHtHnD/terminal.VOjE91/proof.3QOxYK`.

Prior: [same-layer early down reads on full Mistral](MISTRAL_DOWN_LOAN.md).
WSL connectivity verified; 12 internal and 12 fresh external scopes
completed. E passed both HARP controls (vs incumbent: 13.418 → 12.171 s,
8/8 wins; p95 −11.32%) with the same direct-read bill, scores, KV and
sampled board peak. After the CUDA-event fence, 144/144 actual target
transfers per worker arm had exact ownership. Fresh external: HARP
12.240 vs llama.cpp Q4_K_M 11.792 s; 0/8, p95 +9.72%. Keep E internally;
no external speed/quality win or cross-family confirmation. HARP won
24/24 matched decode positions with terminal already on GPU, but 0/40
when reading terminal. Next: instrument terminal read/check, host copy
and H2D separately for ordinary demand vs cache fill/release. Private
WSL leaf `midproof.3av18f/downloan.QlAduh/fenced.JHtHnD`; no downloads.
The six current reports and preceding external audit replayed exactly;
final GPU 0 sample 0 MiB / 0%. Compact source/artifact digests are in
[the evidence ledger](evidence/mistral-down-loan.sha256).

Prior: [middle-proof clocks and common down-projection ownership](MISTRAL_MIDDLE_PROOF.md).
Real fault/physical checks passed. Early proof won 8/8 against both
controls but cut median nine-forward sum only 1.91% vs the read-ahead
incumbent (13.451 → 13.193 s) and 4.62% vs matched serial. Neither
passed >5%; keep the incumbent and do not open another native control.
Nine actual down-projection misses in layers 23–31 account for 370.125
MiB/decode. A separate incumbent witness certified 144/144 shared-buffer
upload windows. Next: qualify one same-layer common-buffer loan for
those decode misses, then compare to both controls. No new weights,
all five reports replayed, GPU 0 idle. WSL leaf
`ahead.u0KgR7/midproof.3av18f`.

Prior: [one-group lookahead on full Mistral](MISTRAL_GROUP_LOOKAHEAD.md).
After confirming WSL access, both physical witnesses, the real EOF/proof
failure checks, all 12 internal clocks and 12 external scopes passed
their recording and resource checks. Internal: median 16.544 → 13.403 s
vs incumbent (−18.98%, 8/8); p95 −29.68%; same direct-read addresses,
bytes and exact full HARP scores/KV. Fresh external: HARP 13.533 vs
native Q4_K_M 11.816 s, 0/8 HARP wins, p95 +24.78%. Keep the new HARP
control; no external speed or new quality claim, no cross-family gate.
Evidence and prior RAM audit replayed byte-for-byte; GPU 0 idle. Private
leaf `exchange.vXVH5v/ahead.u0KgR7`; no additional model downloads.
Next: qualify a current-group middle-proof worker after base verification
before any middle upload. The fixed physical trace permits at most
129.04 ms/decode of overlap within those existing intervals, not a
speed projection. Retain the new read-ahead control and fail-closed gates.

Prior: [equal-byte RAM exchange on full Mistral](MISTRAL_RAM_EXCHANGE.md).
The 22-donor → 99-coupled-group exchange used exactly 352.6875 MiB.
At identical request bytes and sampled GPU peak the candidate eliminated
616 direct reads/request, but won 0/8; median nine-forward sum 16.537 →
16.696 s, p95 −1.69%. All full score/KV checks passed. Keep the previous
common RAM placement. Private WSL leaf `panel.KiZSkA/exchange.vXVH5v`.
The initial CUPTI witness failed a strict boundary check. Separate guarded
retry (18 forwards/arm) confirmed identical prefill reads, exact 22/99
address changes at each decode, and the same 52,876,541,952 H2D B/arm.
Four in-memory packet/proof corruptions failed closed. Evidence replayed;
GPU 0 idle, no new weights. Next: serial vs one-group read lookahead,
fund the same staging slot in both arms, qualify before timing.

Prior: [eight timing-new Mistral requests vs contemporary native Q4](MISTRAL_FRESH_VERIFIER.md).
All 18 processes passed; 72 measured full-score and KV pairs matched between
HARP arms, and both native sentinel repeats matched byte-for-byte. The C++
verifier cut HARP median nine-forward time 21.703 → 16.719 s (8/8) at the
same bytes, but native Q4 was faster (11.532 s; 8/8). HARP 22.256 vs native
21.795 pilot PPL, paired 95% interval for the relative gap −2.18% to +6.37%.
No held-out quality or cross-model promotion. Private leaf
`groups.THS3uN/panel.KiZSkA`; no new downloads. Its `optimized.1wa45h/verified`
child passed the 72-forward physical CUPTI audit (+0.84% observer overhead).
Mean no-device read+check ms/decode: coupled 729.21, common 317.33, tail
99.98. Tail highest per MiB but read only on steps 1–3 and 7–8. Next:
screen an equal-byte verified RAM swap with actual donors, reuse and peak
ownership before an unprofiled A/B. All three audits replayed; GPU 0 idle.

Prior: [Mistral activity profile and parallel packet authentication](MISTRAL_STREAM_PROFILE.md).
WSL RTX 4090 GPU 0, same two-tier cache and 1,536 MiB host cap.
32 decode positions: gate/up checks averaged 961 ms vs 490 ms in direct
read; CPU/GPU overlap accounted for 169 ms. All 36 observed H2D totals
matched the packet ledger exactly. Without profiling, two C++ verifier
threads cut median 9-forward sum 21.265 → 16.492 s (4/4) and p95
2,557 → 2,118 ms; single-thread C++ failed the joint gate. Equal IO and
peak sampled board, 54 score/KV pairs matched per arm. Prior native Q4
is still faster (1.058–1.059 vs 1.675 s median decode). Both audits replay
identically; no new downloads; GPU 0 idle. Private leaf
`reclaim.B2OcGD/spans.TI4dLJ/groups.THS3uN/`. Next: timing-new development
histories and a contemporary native control; no quality reserve or
cross-family promotion.

Prior: [Mistral with symmetric reclaim headroom and a second RAM tier](MISTRAL_RECLAIM.md).
All 12 WSL GPU-0 processes qualified at 1,536 MiB host, no swap and
2,560 MiB sampled board threshold. The additional 381.94 MiB of verified
first-use RAM cache cut HARP's median 9-forward sum from 23.408 to
21.431 s (4/4), p95 by 8.76%, and guest reads from 24.623 to 21.639
GiB/request. All 54 score/KV pairs per arm matched. External Q4 also
qualified and was faster: 1.058/1.059 s median decode vs 2.125 s for
HARP with RAM. Do not claim held-out quality from the 36 pilot targets.
No new downloads. Private leaf `whole-stream.RD2Km8/reclaim.B2OcGD`;
combined audit replay byte-identical; GPU 0 idle at end. Next: profile
read, verification, H2D and GPU expansion/compute on the same inputs;
keep Marian/Granite promotion gates closed.

Prior: [full Mistral under a 2,560 MiB allocator limit](MISTRAL_WHOLE_STREAM.md).
All 224 block projections stream on demand; 227 common weight identities
and 54 complete score/KV signatures passed on WSL GPU 0, no downloads.
4 GiB host: HARP 3,597 ms median decode vs 61/63 ms for native Q4 (14
GPU layers). At 1,536 MiB host, packed vocabulary + 1,023.75 MiB charged
first-use cache cut request 31.577 → 23.562 s (4/4) and p95 by 19.67%
vs streamed HARP. Same high scores/KV, 32.621 → 24.623 GiB read per
request, sampled board peak 2,538 MiB. Native's two medians ~1,011 ms
are descriptive here: 4/8 actual host peaks exceeded the ceiling by
148–248 KiB; exact-cap audit rejected. No external speed/quality win.
WSL leaf `kv-crossover.pIeFZr/whole-stream.RD2Km8/` (including
`tight/`, `packed-vocab/`, `verdict/`). Next: symmetric reclaim headroom,
then target steady traffic; do not open the quality reserve or infer
Marian/Granite performance from this dense pilot.

Prior: [Mistral KV crossover, resident Q4 and transient packets](MISTRAL_KV_CROSSOVER.md).
All three studies completed on WSL GPU 0. Transient high matches all 54
constant-high score/KV pairs through 0 → 210 → 0 MiB; +1,050 MiB/request
vs lowering precision, 16.581 vs 20.705 s at equal bytes vs streamed
twin (4/4; p95 −4.83%). Not zero model VRAM: the common graph is ~13 GiB.
Fully resident native Q4 medians 6.26/6.30 ms, p95 27.24/27.32 ms;
prefer native when it fits. On 64 calibration histories the first high
token's inherited difference is +0.01813 nats (95% interval crosses zero);
over four high predictions +0.01009, with +0.02094 still left vs Q4.
No new external quality or publication gate. Original private leaf
`first-use.OqpVyS/kv-crossover.pIeFZr/`; no new model/data.
Next: stream the 160 common projections, validate all 32 layers at
2.5 GiB allocator cap, then match total resources against native offload.

Prior: [Mistral cache admission on first use](MISTRAL_FIRST_USE_ADMISSION.md).
Two guarded GPU-0 panels passed the same short-request time/p95 gate
against the exact-weight streamed twin. Repeat: −29.45% request, −19.79%
p95, 4/4. Four timing-new prompts: −19.50% / −13.64%, 3/4. HARP reads
14,574 MiB per request (−798 vs bulk HARP), twin 15,624. Actual 0 →
210 → 0 MiB packed cache, common graph still ~13 GiB resident. All 162
cross-arm score and KV pairs verified, including the constant-high control.
Constant-high also favored HARP, at equal bytes; do not attribute the
whole relative advantage to adaptation. Not an external serving win.
Actual mixed KV on 64 calibration histories / 576 targets: PPL 19.58172
vs native Q4 19.28420 (+1.543%, one-sided 95% upper +2.883%): failed +1%.
Better than static three-bit 19.91562 (upper −0.065%). Seventy-two
eight-history logit/KV digest pairs and all 576 losses exact vs twin.
Next: separate inherited low-history KV from current high weights on the
same input. Do not reopen spent confirmation or generalize across families.
WSL `paired.Ux1VDl/twin.ls01Rt/first-use.OqpVyS/`. No downloads.

Prior: [materialized exact-weight twin and live Mistral budget clocks](MISTRAL_STATIC_LANE_TWIN.md).
Fixed 210 MiB: HARP 1,446.15 vs twin 1,426.33 ms/token; both read 1,596
MiB and give identical scores; neither cleared the 5% gate. Live low →
high → low in one request: HARP median total **15.813 vs 21.184 s**
(−25.36%, 4/4), but p95 decode **3,118 vs 2,532 ms** (+23.18%): no
joint win. Peak at step 3: HARP paid 1,008 MiB/970 ms for bulk admission
vs 210 MiB/244 ms. Packed cache actually released on both arms. All 54
live score and KV digests match; the twin can change precision from its
one compact bank. Next: charge both arms for just-in-time first-use
admission, then fresh timing prompts; do not claim cross-family victory.
WSL `paired.Ux1VDl/twin.ls01Rt/{.,live}`; no new download.

Prior: [paired extent four-way Mistral clock](MISTRAL_PAIRED_EXTENT_CLOCK.md).
Same 210 MiB packed cache and 1,596 MiB gate/up payload: one authenticated
vectored read per group cut recurring calls from 896 to 448. Median
decode **1,429.71 ms**, vs separate HARP **1,628.39** (−12.20%),
native-Q4-format weights **1,576.45** (−9.31%) and SQ3 **1,262.06**
(+13.28%). The paired layout passed the preregistered gate against
separate and Q4 (4/4 prompt wins each), not SQ3 (0/4). HARP's cold
first token was still slower than Q4. Q4 p95 was affected by one unusually
slow history. All 54 paired HARP logits and all 256 GPU matrices verified.
The subsequently measured same-weight twin has 398 reads vs 448 at
identical cache and bytes; see the current comparison above.
Private WSL: `equal-clock.7XBjgU/paired.Ux1VDl/`. No downloads.

Prior: [matched 210 MiB full-Mistral serving clocks](MISTRAL_EQUAL_CACHE_CLOCK.md).
Single-pass GPU expansion for **all three arms** passed all 192 matrix
checks, then six fresh full-graph scopes. HARP median fell from 2,060.08
to **1,628.50 ms**, but Q4 now measures **1,580.49** and static-three
**1,259.83**. No latency gate: +3.04% / +29.26% respectively, zero
prompt wins, HARP p95 2,180.75 ms. No change in weights or bytes.
Next: pair parent/middle within one physical read, preserve per-stage
authentication, retest same budget and both controls before generalizing.
WSL evidence: `tail-resident.X0vHb7/equal-clock.7XBjgU/{.,single}`.

Original eager baseline: six independent processes, 64 checked gate/up matrices per method,
four matched A histories. HARP read 1,596 vs Q4 1,806 vs static-three
1,358 MiB per forward; HARP median 2,060.08 vs 1,670.39 vs 1,388.82
ms/token, respectively. No speed win. A fenced profile found a bigger
HARP–Q4 difference in expansion/layout than in the whole source path.
The Q4 clock is the native packed weight format on the matched graph,
not llama.cpp serving. No model or data download.

Prior: [210 MiB resident terminal: independent full-Mistral quality
confirmation](MISTRAL_LANE_TAIL_RESIDENCY.md). Keep packed terminal bits
for **even** layers on GPU; every layer still streams its parent+middle.
Actual cold fill 1,008 MiB, recurring gate/up payload in a layer-major
scoring pass 1,596 MiB, including zero further terminal bytes.
On 256 new train-source windows / 12,032 targets: HARP PPL **12.26491**,
native Q4 **12.22869**, static three-bit **12.45037**. HARP minus Q4
+0.296% (95% upper **+0.577%**, both halves within +1%); vs static
−1.490% (upper **−1.115%**). All 12 isolated GPU scopes and raw external
logits verified. Do not reopen this panel or infer BF16 quality.

The [matched zero-slot clock](MISTRAL_LANE_DECODE_CLOCK.md) is a
**different operating point**: learned middle 2,074.68 vs static 1,558.03
ms/token median (+33.16%; no prompt wins); 1,596 vs 1,568 MiB read.
Do not apply that zero-slot latency to the 210 MiB policy. The matched
210 MiB measurements now account for warm-fill I/O, KV, checksums,
work buffers and per-step guest reads. Private WSL studies:
`lane-screen.LByGKP/{middle-clock.xJ6yyN,tail-resident.X0vHb7}/`.

Prior: two held **projection** screens on WSL GPU 0; no new language
data, weights, or claimed speedup. [Global 256-channel allocation](MISTRAL_GLOBAL_CHANNEL_SCREEN.md)
improved gate/up SSE 1.485% / 1.454% vs the frozen learned two-per-group
map, with 32/32 layer wins for both. [Conditional low-bit decoding](MISTRAL_MIDDLE_PARITY.md)
instead kept that original map; it improved 1.624% / 1.664% vs midpoint
on jointly held stripes and positions. Both missed their predeclared 5%
threshold. Do not promote, combine the reported gains, or score either
on fresh language text. Both ran on the other Windows/WSL machine,
not the offline native Ubuntu. Next: benchmark the unchanged learned
HQLAN001 middle prefix itself vs fixed 3-bit in a matched GPU-0
ready-session clock: actual parent+middle reads, terminal inaccessible,
same token histories and memory caps. The earlier clock below measures a
different codec. Distinguish peak memory, bytes and latency from quality.

Prior: two **separate** full-Mistral experiments on WSL2, no download.
[Grouped residual reads](MISTRAL_GROUPED_CHILD_CLOCK.md) preserved all
3,584 child identities and every paired HARP logit. At the same 1,596 MiB
per step, direct reads fell from 2,352 to 896. Median ready decode fell
from 2,292.4 to 2,025.7 ms (−11.64%; all six prompt medians improved),
but static three-bit was still faster at 1,507.3 ms. This is a physical
layout optimization, not a quality improvement.

[Protected input channels](MISTRAL_PROTECTED_LANES.md) used a real
prefix with the terminal pack masked out. On calibration A (3,008
targets), PPL was 11.86265 learned, 11.96172 same-rate fixed channels,
11.94913 static three-bit, 11.80235 external Q4. Learned beat both
controls, but the one-sided 95% upper relative to Q4 was +1.084%,
outside the preregistered +1% margin. No independent confirmation,
no timing for this codec, no model-family promotion. Next: test freeing
the two-per-32 quota at a fixed 256 protected columns per layer against
the frozen learned incumbent on the held activation proxy before spending
more language data. Keep every selector byte in the same budget.
Private experiment directories: prior clock's `reorder.8sqAq8/` and
prior parent histogram's `lane-screen.LByGKP/`.

Prior: [Mistral matched decode clock](MISTRAL_THREE_BIT_DECODE_CLOCK.md).
With the same 227 common tensors resident, 16 GiB PyTorch cap and 4 GiB
no-swap host cap, batch-one HARP-1904 was slower than the fixed three-bit
gate/up stream: warm TTFT 2,277 vs 1,498 ms; median/p95 decode 2,256/2,337
vs 1,503/1,553 ms. Same 32 measured decode histories/positions in four
paired requests, zero gate/up cache, exact guest byte bills. Both arms
also produced 18 self-fed tokens and passed a separate no-KV full-logit
check. This is a small eager-prototype result, not a cold-start or
optimized native throughput claim. Reader-only profiling found 2,352 vs
448 direct calls and 676 vs 368 ms inside preadv. Next: test a physical
child ordering that preserves all packet identities and skips every unpaid
child; require unchanged logits, compare both original HARP and fixed
three-bit, and price the layout. No new weights or model-family promotion.
[Clock identities](evidence/mistral-three-bit-decode-clock.sha256).

Prior: [Mistral static three-bit control](MISTRAL_STATIC_THREE_BIT_CONTROL.md).
On the 64 reused calibration histories, fixed 3-bit gate/up outperformed
HARP-1904 (PPL 11.94913 vs 12.16844) using 28 MiB fewer gate/up payload
bytes per pass. Real WSL guest O_DIRECT reads also favored static by
28 MiB at each matched 0/256/512 MiB RAM cache. Native external Q4
was 11.80235. Static is a control, not
a HARP success or a +1% Q4 pass. No new text, download or timing.
The [parent histogram](MISTRAL_PARENT_HISTOGRAM.md) reduced held unpaid
weight SSE by ~2.4%, below 5%; [balanced symbol recoding](MISTRAL_NATIVE_DIGIT_PARTITION.md)
added <0.04% vs its matched control. [128×128 tile bound](MISTRAL_PAIRED_TILE_BOUND.md):
even perfect independent 4 KiB purchases with free metadata leave 2.080×
static's pooled weight SSE under the old cap. Do not pursue smaller tiles
alone, reopen either spent language panel, or promote this dense result
to Marian/Granite. Next distinct question: at the same charged RAM/VRAM,
compare on-demand streamed static weights with the progressive path,
separating quality, bytes and token latency; check whether a useful system
advantage survives this stronger baseline before investing in a new codec.
Private receipts: `recover-q4.Aro0hB/parent-hist.Bh0Iql/` on WSL.
[Hashes only](evidence/mistral-parent-digit-studies.sha256).

Prior: [Mistral nested read-budget ladder](MISTRAL_RECOVERABLE_BUDGET_LADDER.md).
On calibration A, 3,024/3,584 was the first tested non-full point inside
the +1% screen. On **256 new histories**: PPL 12.13753 vs native
12.04804; +0.743%, halves +0.862%/+0.624%, one-sided upper **+1.173%**.
Close this placement without claiming noninferiority. In a separate real
guest O_DIRECT replay, gate/up reads were 7.97%/9.32% lower than static
GGUF at equal 256/512 MiB page caches, but the candidate uses 280 MiB
more payload per pass than the original budget. No measured model speedup.
At the old cap an [oracle choosing between two equal-price phases](MISTRAL_EQUAL_PRICE_PHASE_ORACLE.md)
also misses on A, even seeing future labels. Do not fit that classifier,
rerun either spent 256-window panel or advance to other families on this
evidence. Next: improve the unpaid parent decoder, not the choice between
these two placements. A bounded test can predict low-digit centers from
observable 32-weight high-digit histograms; price every table byte, fit
on separate stripes, and require held weight-error gains before spending
another language panel. The purchased endpoint must remain exact.
No downloads. Private WSL directory: previous study's `budget-ladder.IbkGXd/`.

Prior: [independent Mistral fixed-stride confirmation](MISTRAL_FIXED_STRIDE_CONFIRMATION.md).
Four fresh, actual 1,904-child reads; 256 nonoverlapping histories, 12,032
targets. HARP PPL 13.66046 vs matched native llama.cpp Q4_K_M 13.00608
(+5.031%, upper +5.866%, halves +4.674%/+5.390%): **failed +1%**.
Full [paired](MISTRAL_RECOVERABLE_PAIRS.md) and [separate gate/up](MISTRAL_SEPARATE_ROLE_READS.md)
endpoints exactly reproduce same-backend Q4; neither fitted placement nor
the separate-role primary passed the smaller development screen. Follow-up
[lossless transport](MISTRAL_RECOVERABLE_TRANSPORT_PRICE.md) misses the cold
cap by 381,668,388 B and the 5% equal-cache advantage at both budgets.
Do not retune on the 256 histories, spend another timing panel on these
candidates, or promote them to Marian/Granite. Next decision: on fit-only
data quantify the actual read budget needed to preserve dense Q4 quality;
compare the resulting curve to static Q4 at the same charged residency.
Do not call an above-budget point a pass at the original budget.
Evidence stays on WSL in `mistral-refinement-regret-v1/recover-q4.Aro0hB`.

Prior: [Mistral language value per paid layer](MISTRAL_LAYER_PURCHASE_RANK.md).
On 64 new WSL GPU-0 histories, 32 single-layer purchases were evaluated
against both endpoints. Frozen top/bottom groups separated on held text,
but rank correlation 0.407 missed 0.50. No combined eight-layer policy or
serving change. On the held half full/base PPL 13.74265/15.04362 vs
13.35034 external Q4. The separate ggml decode reproduced 192 window
means to 1.34e-15. Next: test a recoverable Q4 endpoint on both gate/up
roles. The byte preflight verified that 1,904/3,584 paired children fit
the old payload read budget; it requires 420 MiB extra disk payload.
Receipts remain in the WSL study; no new model family or download.

Prior: [equal-budget two-role placement and real packed layer reads](MISTRAL_ZERO_SUM_PAIRS.md).
Windows/WSL GPU 0, no downloads. Held SwiGLU error −18.67% vs one-high,
but full A PPL 11.83886 vs 11.84262 one-high and 11.68322 external Q4.
External paired upper +2.309% misses +1%. With no child file mounted,
the 32-layer model finished at 13.10086 PPL, reading 448 MiB less gate/up
payload per **panel pass**, not per token. Both control archive hashes
replayed. No C/E, serving promotion, latency or new architecture. Next:
check whether per-layer language loss predicts the value of paying residual
bytes on separate fit/holdout data before trying a causal purchase rule.

Prior: [complementary gate/up stripes](MISTRAL_COMPLEMENTARY_STRIPES.md).
GPU 0: all 3,584 packed pairs round-tripped; 1,673,914,919 B including
index and manifest. Held product SSE −11.27% vs best uniform. On A, PPL
11.84262 vs 11.92903 best matched static and 11.68322 native Q4: external
paired upper +2.368% misses +1%. No C/E or latency test. Keep serving
unchanged. Next: check whether funding both projections in some pairs
with both-low donors at identical total bytes improves the trade-off.

Prior: [Mistral activation weighting and equal-byte gate/up swap](MISTRAL_Q2_UP_IMPORTANCE.md).
Five full-model GPU 0 quality arms on A, unchanged Q4 replay bit for bit.
Flat-up 11.93445 PPL, activation-weighted up 11.95349, equal-size flat-gate
12.04839, Q4 11.68322. None clears the external +1% margin. Selecting the
role from 16 observed prompt predictions did not help. No serving change,
C/E or model-family promotion. Next: fit complementary precision within
matched gate/up row groups on separate data and price the actual packets.

Prior: [Mistral up quality and byte ceiling](MISTRAL_UP_BUDGET_GATE.md).
Two new full-model GPU 0 controls: changing only 32 up matrices from Q4_K
to Q2_K saves 420 MiB but increases calibration PPL 4.13% (upper 5.81%).
On development A, full Q4 up in the HARP graph improves stock PPL 2.65%
but misses the external +1% margin (upper 1.067%). Its compact-byte
floor also exceeds the measured stock guest reads. No serving or model
family change. Next quality test: independently calibrated up encoding at
the same price; the exact-placement systems track remains separate.

Prior: [exact W2 up placement](MISTRAL_EXACT_UP_HOST.md) keeps all
groups. On the two archived RTX 4090 panels the 16-group host split
leaves 38.67/38.81 GPU weight ranges per token (stock 32). The portable
host dot passed 1,024 fragment comparisons against FP64. Fresh GPU 0
copy-only measurements give just 2.659 ms/32 layers of size-only
headroom; no end-to-end or quality win. Next: complete real-stripe
host/CUDA parity and paired component clocks before any serving change.
No private source transfer; the earlier physical omission replay is
still pending clearance. Keep stock Mistral and the existing model bank.

Prior: [causal cold up groups](MISTRAL_COLD_UP.md) failed the +1% PPL
quality gate: on 1,536 calibration predictions, skipping 8/112 groups
raised PPL 2.98%, skipping 16 raised it 6.23%. Two fresh full-model WSL
GPU 0 runs produced identical predictions for all six arms and identical
layer witnesses. Keep the stock base. At 16 groups, 72 MiB/token of
parent H2D is a layout calculation, not a measured speedup. The physical
replay has not run: local source transfer requires explicit clearance.
Do not use native Ubuntu or count already-resident RAM as an SSD saving.
The separate exact-host preflight is recorded above.

Prior: [power-of-two input balancing](MISTRAL_UP_BALANCE.md) passed all
768 identity-prefix checks and preserved frame prices, but W4 output SSE
increased 7.8% / 30.5% on disjoint stripe panels. No full bank, A/C/E or
new family. Its requested cold-group quality screen is recorded above.

Prior: [unpaid-up distillation](MISTRAL_UNPAID_DISTILL.md) fit all 3,584
real parent frames with no new aligned pages. Held teacher KL improved
4.35% vs zero, but only 0.52% vs the equal-size local control (paired
upper crosses zero). Exploratory visible-target PPL: stock 14.67495,
local 14.62129, distilled 14.63160 on 752 predictions. No robust language
gain, no A/C/E, promotion or new model. The subsequent input balancing
trial is now recorded above.

Prior: [whole GGUF control and two reciprocal role experiments](MISTRAL_GGUF_BACKEND_CONTROL.md).
Same weights on both math backends: 98.54% top-1 agreement, −0.168% PPL;
same-backend Q4_K_M 11.66360 vs incumbent 12.02804 on A. Both eight-arm
factorials replayed both endpoints exactly. FFN accounted for 89.3% of
the paired NLL gap; replacing up alone with full Q4 yields 11.70898
but does **not** fit the current purchase price. Keep the incumbent.
The resulting unpaid-up correction trial is now recorded above.

Prior: **retain the stock Mistral path and codec**. [Completion-driven
verification](MISTRAL_V4_COMPLETION_REPLAY.md) reduced isolated read+proof
mean by 17.7–23.5% vs stock, but full GPU model mean by only 3.4–7.0%;
one p95 worsened 2.3%. Live proof experiment retained at 52c9a02, not in
the active worker. [Exact Q4_K up endpoints](MISTRAL_Q4_ENDPOINT_PRICE.md)
fit the price only with progressive scale/min bits. All 1.879B paid up
weights were verified, but A PPL was 12.08828 vs 12.02804 stock and
11.68322 Q4_K_M. No C/E or family promotion. Research receipts:
`completion-replay-v1/{replay,live}.json` and `q4-affine-quality.json`.

The requested complete same-backend comparator and reciprocal role swaps
are now recorded above.

Prior: [optimized 4 GiB live profile](MISTRAL_V4_SERVICE_PROFILE.md) and
[equal-capacity adaptive RAM replay](MISTRAL_V4_CAUSAL_CACHE.md). Keep the
incumbent. Fresh unprofiled mean/p95: 359/419 and 335/369 ms on C rows
16 and 48. All logits and paid reads reproduced. No named foreground cost
alone cleared 20%; guest reads and native verification both matter. Hindsight
could cut ~20% of guest bytes, but the past-only frequency rule saved 0.23%
on A, so no causal C run or deployment. No Q4 superiority, new text or model.

The previously requested completion-to-validation experiment is now closed.

Prior: **retain stock V4; no alternative up codec or layer mask qualified.**
[Full versus tile error feedback](MISTRAL_V4_VECTOR_FEEDBACK.md) isolated
overfitting of full-input propagation. [Tile-conditional assignment without
feedback](MISTRAL_V4_SCHUR_ASSIGNMENT.md) passed disjoint-weight validation
(1.61B weights; W2 output SSE −7.4%, paid W4 −9.7% to −10.2%) but **not**
full Mistral language: 12.0818 PPL vs 12.0280 stock and 11.6832 Q4 on A.
[Selection by actual causal NLL](MISTRAL_V4_LANGUAGE_MAP.md) retained zero
layers after 32 simultaneous comparisons; no held-combination, C, E or
new serving clocks. Four SHA ledgers and raw archives are recorded in those
reports. 1,726 Python tests ran on each machine (36 explicit Mac skips,
26 WSL); Mac CPU-only CTest zero failures. No new model or text.

The optimized-path profile requested after those experiments is now complete.
Do not run more Schur/damping sweeps on A.

Prior: **keep the original W2 and the uniform 20-up-leaf schedule**.
[Eight unpaid input directions](MISTRAL_V4_UNPAID_SUBSPACE.md) reduced held-out
local error in all 32 layers but failed one half's required margin.
[Exact-weight intervention by depth](MISTRAL_V4_UNPAID_DEPTH.md) found that
later quarters had larger point gains; none captured half the total.
The [actual paid W4 transfer](MISTRAL_V4_UP_TRANSFER.md) increased both
PPL (12.0280 → 12.0741) and modeled guest reads (209.87 → 213.39 MB/token)
on A at unchanged total purchases. No new serving clocks, data, model or C/E.
The [cross-vector follow-up](MISTRAL_V4_VECTOR_FEEDBACK.md) has now been run.

Prior quality decision on the existing Mistral: **do not ship the scale fit**.
[Temperature alone](MISTRAL_V4_TEMPERATURE.md) could not close the matched Q4 gap;
[activation-weighted V4](MISTRAL_V4_GRAM_UP.md) raised A PPL to 12.0606.
[Paid vs unpaid diagnostics](MISTRAL_V4_ROLE_STRATA.md) found that exact BF16
only on unpaid up groups yields 11.6548, but those weights are not funded.
The [W2-only scale preflight](MISTRAL_V4_UNPAID_SCALE.md) reduced held-out local
error 5.85%. The [full equal-size conversion](MISTRAL_V4_UNPAID_FULL.md)
gave 12.0580 vs 12.0280 original and 11.6832 Q4 on A. Keeping original paid
endpoints exactly (diagnostic) gave only 12.0179. No C, E, latency credit or
family promotion. Raw ledgers are under `docs/evidence/mistral-v4-*.sha256`;
WSL evidence stays in `mistral-refinement-regret-v1`.

Prior: [mandatory-parent DMA and integrity](MISTRAL_V4_PARENT_OVERLAP.md)
and [two longer Mistral histories, matched Q4 and quality-gap decomposition](MISTRAL_V4_LONG_HISTORY.md).
Short two-order gate: use parent overlap at 2 and 4 GiB; native four-worker
verification only qualifies at 4 GiB. In the 4 GiB replication (two new timing
histories, 96 unique scored tokens), the combined path cut mean/p95 vs the
blocking queue by 57–59% / 54–59%, **without changing a single live logit
or read**. Versus Q4_K_M it was still 4.65–5.10× slower, with 2,078 vs
1,786 MiB sampled GPU memory, lower peak host RAM and PPL 6.1522 vs 5.8397.
Not an external win. Full development C PPL remains 13.0696 vs 12.3863.
Next: distinguish probability calibration from ranking error using A-only fit/
validation and equivalent Q4 calibration before touching new text, changing
the codec, or moving families. No new weights or panel E. WSL work directory
`mistral-refinement-regret-v1`: `dma-final.json`, `history-final.json`,
`history-quality-partition.json`, both ledgers, and the tests log.

Prior: [profile, demand-only io_uring and smaller Q4 control](MISTRAL_V4_HOT_PATH.md).
Same V4 graph, logits and bill: queue vs serial mean/p95 improved
14.6–15.1% / 15.9–16.1% at 2 GiB and 46.4–46.6% / 44.3–45.4% at 4 GiB.
Q4 with *less* sampled whole-card memory still wins at both caps.
[Bonus precision from already-cached packets](MISTRAL_CACHE_BONUS.md)
saved 0.38% A PPL, below its 1% gate: no C or serving promotion. Next:
test same-budget mandatory-parent transfer overlap on the queued path.
Remain on WSL GPU 0, no new weights, family move or panel E.

Prior: [full-model V4 packet reuse and matched Q4 clocks](MISTRAL_V4_RESIDUAL_CACHE.md).
The cold-start, demand-filled RAM cache fits **without evicting parents** at
both 2 and 4 GiB, avoids 205.24 MB/token in the measured prefix, and
preserves logits exactly. Reversed-order six-position means improve
17.3% / 29.6%. Trading eight occupied gate seats instead *adds* 51.70
MB/token on all C windows. Conventional Q4_K_M remains ~3.3× / ~27×
faster at these host caps (GPU placement differs); C quality gate still
fails. Active next: attribute the live 4 GiB path before changing its I/O
or placement. Remain on this host and model, no panel E or downloads.

Prior: [W4 host gate, live integration and V4 storage replay](MISTRAL_V4_HOST_GATE.md),
WSL `mistral-refinement-regret-v1`. The real packed gate passed CPU/CUDA
parity. Same-history W6/30 full decode: 4 GiB mean/p95 **−13.4%/−13.8%**,
2 GiB **−3.4%/−2.8%**; all 12 emitted IDs and all routes unchanged.
No reduction in guest bytes; joint performance gate failed. Separate
V4 (20;60,12,0) sweep: 2,560 optional reads/422 MB; best of ten timed
8-lane runs **83.68 ms** with known addresses and zero compute. Do not
pair W6/30 clocks with V4 PPL. Next: measure cross-token V4 residual
reuse **after charging displaced parent reads**, then replay cache misses
on ext4. No downloads, panel E, family move or promotion.

Prior: [dense V4 feasibility and reproduction](MISTRAL_V4_LINK_FLOOR.md),
WSL `mistral-refinement-regret-v1`; no downloads, no E, no serving promotion.
[Upstream crossover and rank-eight study](MISTRAL_PAIRED_CORRECTION.md):
all 32 local FFN errors improved on A but PPL rose 12.0280 → 13.4973.
[Four language-fitted gains](MISTRAL_CAUSAL_GAIN.md) retained identity
on independent fit; [up-only signed rotation](MISTRAL_ROTATED_UP.md)
gave 12.1282 vs matched Q4 11.6832. Do not continue local SSE sweeps.
At the old 1,728 MiB process allocator the link alone would take at least
53.45 ms at the incumbent quota, even if entirely usable for weights.
Next: test the actual packed W4 gate on CPU RAM (both host caps); require
parity and sufficient measured savings before a full-model rerun.

Prior: [Mistral equal-budget transfer and reproduction](MISTRAL_DOWN_BUDGET_TRANSFER.md),
guest `mistral-refinement-regret-v1`. No downloads, E unscored. On A,
[fixed-input geometry](MISTRAL_DOWN_ERROR_GEOMETRY.md) improved on 31/32
layers; layer 1 SSE fell 67%, yet the [causal swap](MISTRAL_DOWN_SENSITIVITY.md)
increased final loss on both backgrounds. A [map fitted on distinct
histories](MISTRAL_BLOCK_CODEC_FIT.md) gained just 0.069% PPL. At constant
422,051,840 logical optional bytes, transferring 32 W6 leaves to layer 1
did not help: V4 12.02804 → 12.03212 vs Q4_K_M 11.68322; original BF16
down at layer 1 alone gave 12.17633. Keep V4. Next: isolate upstream
quantization vs the original layer-1 down weights on identical histories;
do not sweep the same A quotas. No serving, publication or family promotion.

Prior: [privileged purchase diagnostic](MISTRAL_REFINEMENT_REGRET.md) and
[two-state W2 codec](MISTRAL_W2_TRELLIS.md), guest directory
`mistral-refinement-regret-v1`. Same 422,051,840 applied optional bytes,
no new model/data. On train calibration A, privileged up/down bought only
−0.271% PPL vs cheap (upper +0.255%). New W2 reduced sampled weight SSE
~6.1% in both roles across 32/32 layers. Full causal cheap-router PPL:
V4 12.028, two-state 12.096, Q4_K_M 11.683. Crossed: only-up 11.920
(upper +0.068% vs V4), only-down 12.225. Keep V4. E exists, unscored;
no new speed, family or publication claims. Next: matched-input down
projection error and active/inactive cross-term against BF16, before
fitting any new base. [Evidence](evidence/mistral-regret-trellis.sha256).

Prior: [split up/down purchases](MISTRAL_SPLIT_PURCHASE.md) and
[32-channel physical purchases](MISTRAL_SUBBAND32.md), guest root
`mistral-split-purchase-v1` (prior `mistral-conditional-up-v1`).
Two new disjoint 64-window train panels, no downloads. C: coarse split
13.070 vs stock 13.113; D: small 13.245 vs coarse 13.271 vs stock 13.320
vs Q4_K_M 12.485. Neither internal gate or external margin passed.
At fixed 422,051,840 optional guest bytes the operator issued 2,560 coarse
or 9,632 fine reads. Missing and foreign files fell back independently.
No clock or publication/family promotion. [Hashes](evidence/mistral-split-and-subband.sha256).
Next: on calibration only, compare actual refinement-error-informed
selection against deployable rankings at fixed price. Such a privileged
diagnostic is not deployable or a mathematical upper bound. Use it to
decide between a better predictor and a structurally better W2 parent.

Prior: [two fresh Mistral calibration panels and a coverage ablation](MISTRAL_CONDITIONAL_UP.md),
WSL `mistral-conditional-up-v1`. The conditional up table reduced held
weight SSE 13% overall (all 32 layers improved) but is not justified by language. Plain
V4/30 improved mean PPL over scalar on both 64-window panels; its
independent paired upper on panel B was +0.57%, not a confirmed internal
win. External B: V4 13.313 vs Q4_K_M 12.398. Full coverage 12.442 but
4.87× the logical optional bytes, upper relative PPL +1.40% (goal ≤+1%).
No new weights, reserve, speed or family claims. Next: separate up vs
down coverage and retest at 92 paid leaves. [Hashes](evidence/mistral-conditional-up.sha256).

Prior: [W2 midpoint refit](MISTRAL_MIDPOINT_BASE.md) and
[four-weight vector prefixes](MISTRAL_VECTOR_PREFIX.md), guest roots
`mistral-midpoint-base-v1` and `mistral-v4-prefix-v1`.
Uniform scalar and role-restricted scalar updates failed confirmation.
Vector calibration PPL 14.605 → 14.462, but latter-half NLL rose and only
4/8 windows won. No development/reserve scores or default change. One-token
operator replay read 422,051,840 optional bytes across 32 layers; missing
and wrong-layer extensions both fell back to base. This is not a new
self-fed or speed result. Next: isolate the W4 up residual and use a larger
disjoint calibration split. [Evidence](evidence/mistral-midpoint-v4.sha256).

Prior: [full W6/30 self-fed worker](MISTRAL_WIDE_LIVE.md) and
[calibration vs language result](MISTRAL_BLOCK_PATCH.md), WSL
`mistral-wide-live-v1` (substudies `proof-study` and `patch-study`).
24/24 generated IDs, 1,728/1,728 distinct layer-position ranks; both host
budgets reproduced all logits. Strict warm decode 1.99–2.01 s at 4 GiB,
2.96 s at 2 GiB; an optional fresh-SHA proof path improved wide mean
19–20%, tight 5.5–6.8%, short of its all-cell threshold. The equal-byte
rank-16 correction passed its local screen but not end-to-end language:
hybrid PPL 12.938/14.003 vs incumbent 12.924/14.026. Keep incumbent,
do not open reserve or promote another family. Next: improve the affordable
W2 base on calibration next-token loss instead of optimizing local MSE alone.
No new weights or data. [Digest ledger](evidence/mistral-wide-live.sha256).

Prior: [equal-byte precision ladder](MISTRAL_EQUAL_LEAVES.md) and
[live bottleneck/overlap](MISTRAL_FUNDED_COST.md), WSL
`mistral-funded-cost-v1`. Eager down acquisition while verifying real
children cut mean/p95 ~14% tight but only 7–8% wide; not a default.
W6/30 with two deep bands beat W6/23 on both panels at the same measured
422,051,840 optional bytes. PPL 12.924/14.026 vs external 11.973/13.313;
outside the +1% quality gate. Next: integrate compact variable-depth
30/30/30/2 paid extents into full live CUDA, then retest both host caps.
Do not combine 23-band clocks with the 30-band quality result.

Prior: [live self-fed W6/23](MISTRAL_LIVE_FUNDED.md), WSL
`mistral-live-funded-v1`. Two prompts at both 2/4 GiB, four new tokens
each, 1,216/1,216 oracle routing matches. Wide/tight warm reads including
embedding: 422,060,032 / 2,174,558,208 B; same 2,495,462,400 B weight/row
H2D. Approx. 2.12 / 3.06–3.16 seconds per post-prefill token. Next: profile
the clock without weakening integrity and address the external quality loss.

Previous checkpoint: [attention-funded W6/23](MISTRAL_ATTENTION_FUNDING.md)
and [seven-group calibration](MISTRAL_SEVEN_GAINS.md), WSL
`mistral-seven-gains-v1`. Scalar gains help plain seven but do not
reliably beat eight. W6 attention + 23 real FFN groups does beat the
incumbent on both panels: 13.052 / 14.135 vs 13.610 / 14.769, still
above Q4 11.973 / 13.313. Wide warm sweep read 422,051,840 B, entirely
optional children; tight 2,174,550,016 B. W8 attention files were not
mounted in the restricted repeat. The new live experiment above supersedes
storage-only timing for this candidate; no escalation to new model families.

The [learned Mistral channel groups](MISTRAL_LEARNED_BANDS.md) are
complete in `mistral-learned-bands-v1`. Physical eight-band routing cut
development/replication PPL from 16.100/16.941 to 13.610/14.769;
matched llama.cpp Q4_K_M: 11.973/13.313. At 4/2 GiB, real warm guest
reads were 429,785,088 / 2,229,600,256 bytes per token. Missing and
wrong-layer children fell back correctly. Both up and down affect the
remaining loss; neither consistently dominates. **Next:** test a
byte-funded seven-group unselected-channel calibration against seven
without gains and the incumbent eight. No external quality or serving
win, new model, or publication reserve. Keep the sealed channel maps
for cross-platform replay; do not silently regenerate BLAS ties.

The [Mistral channel-band experiment](MISTRAL_CHANNEL_BANDS.md) completed
in `mistral-channel-bands-v1`. With eight real on-demand channel groups
per layer the wide budget actually read 413,138,944 B/token; contiguous
up/down frames reduced mean guest-read time 69.22 → 56.48 ms on eight
distinct routes (18.4%, no compute in the clock). Tight: 310.90 → 299.70
ms (3.6%). Identical GPU operator outputs in both layouts. Quality is
not sufficient: adaptive/fixed eight 16.100 / 1044.445 PPL vs dense
W8-down 12.000 and external Q4_K_M 11.973. Individual-channel routing
at the same logical count touches on average 111.992/112 physical
groups. Next: learn a physical grouping on disjoint calibration and
charge its true-scale bytes, not another top-k sweep. No new model
or publication reserve; do not claim a whole-token speedup.

The [matched-byte Mistral W4 study](MISTRAL_W4_ACTIVATION.md) is complete
in WSL `mistral-w4-activation-v1`. Diagonal fitting scores 12.6974 PPL;
primary block feedback scores 12.7821 vs Q4_K_M 11.9734 (64 dev windows).
The separate W8-down mixed path reaches 12.0001 (Q4 upper +0.931%)
but costs +960 MiB; funding it with two W2 donors drops to PPL 16.8733.
The physical W4 control matches all 48 reference argmaxes. For W8-down
at 4 GiB, even ideal fixed GPU-weight residency implies 139.52 ms of PCIe
service; a real guest-direct sweep of 144 nonresident files took 309.82 ms
mean vs historical Q4 whole-token 58.16 ms. At 2 GiB the isolated read
was 550.95 ms vs 911.07 ms externally; this is not a decode speedup.
Mac independently reproduced all quality and storage results. No new
shard or publication data. Next: **change the mandatory working set**,
screen the byte bill before scoring another down-channel refinement;
do not open a new model family on the strength of this unfunded win.

The [BF16-trained progressive FFN experiment](MISTRAL_W2_FIRST.md)
ran all seven endpoints on 64 Mistral development windows. G2 improves
stock W2 from PPL 17133.71 to 3969.62, still unusable. New T4 is 12.98
vs 12.93 stock W4 and 11.97 Q4_K_M. T8 mean +0.47%, upper +1.13%:
misses the frozen +1% margin. A strong mechanistic result: 256 exact
weights per down projection (128 KiB for the entire model) rescue S4
from 16965.94 to 15.35, but only improve T4 to 12.79. Six direct native
controls reproduce the corresponding batch model; G2 reads zero warm
projection file bytes at 4 GiB, T4 still reads 1.300 GB/step there and
3.084 GB/step at 2 GiB. No external win. Do not open reserve data or
declare a cross-family improvement. Raw WSL: `mistral-w2-first-v1`.
Keep all-role and down-only overlays separate.
Four additional down-only native sessions match 192/192 patched dense
argmaxes. Per session the optional pages cost 128 KiB of direct reads
and 48 KiB of GPU payload on first use, zero thereafter. A separate
12-case FP64 operator oracle also passed. Next: matched framed-byte
activation-aware W4 vs weight-only fitting on disjoint calibration,
not a larger top-k sweep or a new shard. Final host + Mac replay agrees.

The [W2-first residency vs quality test](MISTRAL_FFN_FLOOR_QUALITY.md)
finished. Actual native warm W2 projection reads: zero at 4 GiB on both
histories; all 192 control decode targets matched the batch-reference
greedy IDs. A separate real-input replay verified 2,048 selected optional
frames, 360.710 MB, across 96 FFN projections. On the 64-window dev
panel the best practical quarter routing scored PPL 249.40 vs Q4 11.97;
local-error oracles at 25%/75% scored 188.78/15.21 (not serving modes).
Do not retune this quarter selector or open reserve data. Next: train a
W2-first base from original weights, charge metadata and qualify W2 and
full W4 before routing. WSL `mistral-ffn-floor-v1`, both archives
replayed on Mac. No external, cross-family, or throughput win.

The [full Mistral RAM-parent experiment](MISTRAL_RAM_PARENT_SPLIT.md)
ran eight fresh GPU cells with the same on-demand up/down reads and GPU
KV. At 4 GiB moving eligible RAM hits to CPU cut mean decode 14.2–15.4%
and p95 17.6–18.3% against our GPU path. At 2 GiB the mean changed
by less than 0.3% and one p95 regressed. No different greedy IDs or
selected packet sets; a few within-set order changes. Q4_K_M still wins
the latency comparison. Keep the variant opt-in. WSL evidence:
`mistral-ram-parent-v1`. Eight separate O_DIRECT storage-only scopes:
wide 108 mandatory FFN files, 1.660 GB, 223.46 ms at eight readers vs
57–58 ms for the external full token. Tight 3.440 GB, 462.33 ms vs
911–918 ms externally. Reduce the mandatory working set before another
dense speed claim. The model-free allocator screen finds 427.6 MB
of mandatory wide file bytes even at all-W4; W2 across **all three**
FFN parents (unchanged attention) fits the wide weight pools, but
has not passed a language-quality gate. Next: development-only FFN
quality and paid residuals, not a new model download or reserve text.

The [same-history external Mistral study](MISTRAL_EXTERNAL_HISTORY_CLOCK.md)
prices precisely the learned healthy early-rank path against b6000 Q4_K_M.
Two common histories × two host caps: exact HARP logits/routes vs its
previous numerical donor but no external joint quality/clock win.
At 4 GiB, merely transmitting the existing 4.047 GB H2D/token takes
at least 126.48 ms at the theoretical Gen4 x16 raw rate, versus
57–58 ms measured for the primary control. The 10-layer comparator
used less sampled board memory than HARP and remained faster in all
four cells. Separate row-0 Q4 replays found 2.437 GB vs 112 kB of
mean guest reads/token (2/4 GiB); scores matched. 14 fresh scopes,
70 raw file hashes, Mac replay identical. WSL `mistral-external-history-v1`.
Do not escalate terminal
suffix omission or open the publication reserve to address this gap.

The [Mistral request-to-first-token study](MISTRAL_FIRST_TOKEN_ADMISSION.md)
eliminated the 470,155,264-byte duplicate admission scan with identical
512,000 scores and tested real missing/invalid residuals. TTFT fell
1.88–5.65%; only 1/4 pairs passed the 5% target. Whole admission remains
the historical default. Three 16-token prompts actually read 99.73–99.87%
of optional down bodies; all 96 subsequent single-ID decode steps in the
two development sessions read 50% each. This is a cold-sidecar result,
not cold NVMe or a serving-throughput result.

The [live Mistral decode integrity test](MISTRAL_LIVE_DECODE_INTEGRITY.md)
passed on two development prompts, ten fresh requests, WSL GPU 0 only.
After a two-step down-sidecar gap, restoring layer 31 alone restored all
scores; restoring layer 0 left all 32,000 scores different on the same
inputs. Replaying just those two KV positions under healthy weights
restored all scores on both histories. It cost 7.474 GB file / 8.094 GB
H2D extra per request: keep it diagnostic. Damage produced no token
from the affected step. Raw reports replayed on Mac; no policy default
changed. WSL `live-decode-window-v1/{early-v1,row32-v1}`.

The [Granite weight-scope and context study](GRANITE_Q6_WEIGHT_SCOPE.md)
found that the same HARP policy beats an experts-only Q6 control on both
no-history panels, but loses on both with eight genuine preceding IDs.
The warm paired upper PPL ratios are 1.014165 and 1.010063; no 1%
equivalence, no matched-quality timing promotion and no independent data
release. Standard Q6 is still a separate baseline. No new weights downloaded.
Completing the same-engine factorial found the expert penalty fell by
0.04411 / 0.03294 nat per target with eight prior IDs; both paired upper
changes were below zero. Shared effects did not show this pattern.
The [Granite replay traffic screen](GRANITE_LIVE_SUFFIX_GAP.md)
verified both native self-fed memory envelopes: even free W6 parents
leave a 24× full-replay suffix floor vs the local one-block gap saving.
The physical two-prompt WSL test is now complete (`granite-live-gap-v1`).
Both prompts generated the same IDs in all three arms. After restoring
block 23 all future scores rejoined bit for bit, saving 1,835,008 file
bytes per request. After restoring block 0 the scores stayed different
through position 31, and changed routes raised full-request file reads
by 2,588,672 bytes on both. Mac independently replayed all native receipts.
Replication on the other 14 development prompts is **complete** (same wide
cap, 31 workers including pilot and matched controls). Early: 8/14
continuations branched, 0/182 restored score rows exact on matched
inputs; free file reads fell in 8 and rose in 6. Late: no branches,
182/182 restored rows exact; −1.75 MiB file / −1.50 MiB H2D per request,
but scores changed in the 28 intervention rows. Raw records independently
audited on Mac. WSL `granite-live-gap-v1/panel-summary.json`. The
[terminal I/O profile](GRANITE_TERMINAL_WAIT.md) now closes that branch:
the optimistic charge at gap positions was 0.297% median, 0.370% max
over 14 prompts. No omission timing promotion. WSL `granite-gap-wait-v1`.
Marian's selector gate remains closed; do not tune on
either WMT panel.

The [classic Marian live integrity study](MARIAN_LIVE_SUFFIX_GAP.md)
used **only** the original 12 authored ME1 source sentences. Genuine
streamed encoder, GPU self/cross KV, real band reads and uploads. On
identical generated IDs, early/late fc2 deferral restored 0/54 versus
54/54 full score rows. Cross K/V never changed. Replaying just the two
early steps on live self-cache prefixes restored every score and cache;
24 extra decoder forwards, equal cumulative optional bytes vs healthy
on each source. Both raw studies replayed independently on Mac. WSL
`marian-live-gap-v1` and `marian-live-repair-v1`; no timing promotion.

The [two-budget self-fed Mistral crossover](MISTRAL_RANK_BUDGET.md)
passed: two development prompts × two real no-swap host caps. Q and E
produced identical logits/ranks/greedy histories and warm byte bills;
early scheduling cut mean 14.35–16.78%, p95 14.55–20.66%. At the same
GPU cap, 2→4 GiB RAM cut selected-path guest-file bytes/token 47.62%;
weight H2D did not fall. Do not extrapolate this internal speed benefit
to llama.cpp, full-upper, cold launch or language quality. The original
supervisor hashes 470,155,264 sidecar bytes before the timed worker;
the opt-in admission study above measures the difference. Closed
67-document reserve stays closed. No active GPU worker. Study
`rank-budget-v1`; raw replays matched on Mac.
The [Marian same-input selector screen](MARIAN_LOCAL_PARENT.md) failed:
at most 0.669% exact local error reduction on this activation tape, and
the gain-weighted policy **increased** error. No WMT or timing escalation.

The [early down-rank handoff](MISTRAL_RANK_OVERLAP.md) passed its fixed
short-history speed gate: same requests and score bits, mean −13.43% to
−15.99% and p95 −19.90% to −21.17% vs the original queue across three
orders. Full-down-upper mean was still 0.12–1.74% faster relative to its
own time. Both arms use a 2 GiB host cap; do not infer an external or
two-budget win. The [projection clock](MISTRAL_PROJECTION_CLOCK.md)
located the original gap in down calls; the [32-layer screen](MISTRAL_LAYER_COST_SCREEN.md)
found no individual stock down layer faster at lower bytes in either order.
Opt-in `--early-down-rank` does not select future weights or increase the
GPU cap. Three integrated WSL runs matched 4,864,000 logits, actual bands
and bytes against their own controls, including two different 48-step
decode suffixes. All three studies replayed on Mac. Keep publication
documents closed. Its predicted second-budget bytes are now tested above.
The [incremental Mistral transfer check](MISTRAL_FALLBACK_STREAM_TRANSFER.md)
is complete: four full-model sessions, two preselected windows, 96 paired
decode targets. The streamed effect reproduced the dense oracle (gap
−0.000215 nat/target) including the **worse** learned PPL on these two:
+0.154% vs ordinary. No extra bytes in width-one decode, no speed claim.
The [Marian-only W4 reconstruction](MARIAN_LOCAL_PARENT.md) reduced
held-out weight error 13.34% (48/48) and teacher PPL 0.480% vs ordinary
dynamic. Corrected dynamic vs corrected fixed was inconclusive (upper
+0.000523 nat/target). Joint gate failed: do not promote this candidate,
open the replication panel or start a free-generation trial on its behalf.
Raw results replayed on Mac. No new downloads; the 67-document reserve
remains closed. Keep the stronger corrected fixed comparator in future work.
The [gate-only W4 fit](MISTRAL_GATE_SCALE.md) passed its fixed-byte development
comparison (suffix relative PPL −0.669%, upper −0.223% versus MC1).
Versus same-panel Q4_K_M the suffix was +0.813% (upper +1.652%).
Do not substitute this for an independent or incremental external result,
or silently reuse the fit at W6/W8. WSL: `deployment32-v1/gate-scale-v1`.
The same gates passed 40 O_DIRECT→pinned→fused GPU requests (including
two real W2 fallbacks). The [full-model incremental development check](MISTRAL_GATE_HISTORY.md)
is complete: two matched histories, 96 decode targets, fit −1.708%
relative PPL versus original but +2.663% versus Q4_K_M. All four physical
histories qualified numerically at identical per-step file/H2D bytes.
Do not rerun or count these as external confirmation. The
[64-document transfer screen and physical spot checks](MISTRAL_DOCUMENT_RESERVE.md#wsl-run-and-recovery)
ran on WSL GPU 0. The numerical screen is closed and independently replayed:
fit vs original +0.095% PPL (upper +0.550%, fail); vs Q4_K_M −0.389%
(upper +0.285%, +1% margin passes). Joint gate failed. Do not rerun,
retune on these documents or promote this W4 fit. All four physical W4
sessions on the two fixed documents are also complete: 0/8,192 page-set
differences, 256/256 top-token agreements, same file/H2D bill in both arms.
The [fixed-W4 tail bound and group guard](MISTRAL_GATE_REACH.md) use
weights only. The [separate conditional tail table](MISTRAL_GATE_TAIL_TABLE.md)
beat original W6/W8 weight SSE on all 16 held-out gates. Two complete
HQGT gate packs (layers 1 and 31) passed independent WSL disk readback.
The table-aware CUDA operator passed all four depths on RTX 4090 GPU 0:
917,504 output scalars vs FP64; all eight fallback output hashes match.
The complete 32-gate pack is sealed under `table-development-v1/pack`.
All three W6 model arms and the independent audit finished on PROMPT_DEV.
HQGT vs original W6: suffix +0.170% relative PPL, upper +0.337%; vs
same-anchor ordinary W6: +0.110%, upper +0.409%. Joint gate failed.
Use `table-development-v1/verified.json`; Mac reproduced both bounds.
The [seven crossed W6 runs and fixed-request BF16 control](MISTRAL_GATE_ROUTE_CROSS.md)
are complete on WSL GPU 0. Actual suffix band turnover was 2.45% / 3.30%
against the two controls; neither arithmetic nor selection was established
as the dominant source of loss. Fixing original requests and restoring all
32 BF16 gates **raised** suffix PPL by 0.213% (95% interval +0.030% to
+0.397%). Mac independently replayed the WSL intervals. Do not rerun these
scores, keep tuning the gate table here or advance HQGT externally.
The [equal-byte up/down leaf trade](MISTRAL_MLP_LEAF_TRADE.md) is complete
outside PROMPT_DEV. No winning global quota on 32 train windows. All six
WSL direct-read and pinned H2D spot checks realized the same optional
9,285,632 / 9,277,440 bytes per layer and position. Independent Mac replay
passed. Do not run another quota sweep on this fit. The [signed down-leaf
gain screen](MISTRAL_DOWN_LEAF_GAIN.md) is also complete on disjoint qswap
training inputs. At identical quotas suffix local SSE fell 0.235%, but
relative PPL rose 0.054% (one-sided upper +0.131%); joint gate failed.
Layer 31 supplied 90.88% of SSE improvement; two crossed model forwards
did not establish a dominant suffix language contribution. Old control
replay exact; do not rerun, or promote the selector or either hybrid.
The [fixed-request down intervention](MISTRAL_DOWN_FIXED_HEADROOM.md) is
complete: all 2,048 donor losses reproduced exactly. On suffix targets,
restoring omitted columns alone lowered PPL 0.799% [0.529%, 1.084%];
selected-only was unresolved; all MC1 upper levels lowered it 0.697%
but would cost 224 MiB extra optional bodies/position before reuse.
Do not rerun these or treat them as serving results. The [fixed-quota
quad layout](MISTRAL_DOWN_QUAD_LAYOUT.md) regrouped four-channel units
without changing their codes. Fit replay and real tail round-trip passed;
on a distinct fit the suffix PPL change was −0.154% [−0.510%, +0.217%]
versus identity. Primary unresolved: stop this layout, no clocks.
The [missing-tail fallback](MISTRAL_DOWN_FALLBACK.md) passed both
registered development gates: held-out parent weight SSE −15.81% (W4)
and −4.21% (W6); same-quota qlang suffix PPL −0.306% [−0.570%, −0.023%].
The actual two-layer compact GPU path passed 96 selected + four missing
requests, all 409,600 FP64 comparisons, unchanged per-request weight
reads/transfers, one extra 4 KiB upload. Mac reproduced the physical
report exactly. WSL `down-fallback-v1/compact-v1/qualified.json`.
The [whole-model streaming check](MISTRAL_FALLBACK_HISTORY.md#observed-on-windowswsl2-rtx-4090-gpu-0)
passed on WSL GPU 0: 32 layers, 16+48+4 positions, both real selected-read
arms and the same-cap full-down-upper control. Both independent references
matched 68/68 top tokens on fixed routes. Versus full, selective warm
file/H2D bytes fell 6.00%/5.48%, but mean decode was 3.12 s learned
versus 2.07 s full (descriptive only), and prompt file bytes rose 51.52%.
Mac independently reproduced three reports byte-identically. Use
`down-fallback-v1/full-history-v1/{matched,reference-replay,full-comparison}.json`.
The [coalesced learned prompt](MISTRAL_FALLBACK_HISTORY.md#joint-prompt-gpu-result)
then passed on WSL GPU 0. Against serial selection: all 512,000 logits
bitwise exact, file −34.05%, H2D −34.44%, 10.95 vs 22.70 s in one run
(full upper: 10.64 s). Prompt-only, not a decode optimization. Use
`full-history-v1/prompt-union-v1/verified.json`; Mac replay is exact.
The [nine-run width-one crossover](MISTRAL_DECODE_QUEUE.md) then passed:
queued mean −17.21% to −21.68%, p95 −12.86% to −15.41% vs serial;
mean still +17.52% to +22.75% vs full upper. All 6,912,000 logits equal
the respective donor bits at the same byte bills. Mac replay is exact.
Use `full-history-v1/decode-queue-v1/verified.json`. Keep the 67-document
reserve unmounted. No new downloads.
The [frozen missing-tail transfer](MISTRAL_FALLBACK_TRANSFER.md) passed
both development criteria on 64 disjoint-from-fit windows: suffix PPL
−0.438% vs ordinary (upper −0.301%); +0.212% vs same-ID Q4_K_M
(upper +0.940%, within +1%, not superior). All 4,096 targets per arm
reconciled. WSL `down-fallback-v1/dev-transfer-v1/verified.json`, Mac
replay byte-identical. Do not treat this numerical oracle as real KV
serving or an independent test. Do not retune on these windows.
The [zero-fit Marian transfer](MARIAN_FROZEN_FALLBACK.md) of the *same*
Mistral W4 table failed: on 6,291,456 trained fc2 weights the mean-of-band-
scenarios pooled SSE was −4.726%, only 32/48 improved, layers 1 and 2
worsened. Do not advance that table to a translation test. Mac replay
is exact; WSL `six-fc2/frozen-mistral-parent-v1/out/verified.json`.
For a new Marian candidate calibrate locally and hold out complete scale
groups. Do not plug Mistral's cells into the Granite group-32 runtime.
The [complete matched-history Mistral panel](MISTRAL_MC1_DECODE_HISTORY.md)
**failed the +1% external quality margin on both sources**. WikiText:
mean +1.545% relative PPL / upper +3.070%; Shakespeare: +0.302% /
+1.974%. All 3,072 decode steps retained CUDA KV and reconciled the
registered read bills. WSL and Mac both reproduced the gate, including an
independent arithmetic check. Do not restart the three completed jobs
or use these disclosed test rows for tuning. Investigate the dense
quality gap on development data at fixed bytes, then qualify any new
candidate before a genuinely unseen evaluation. No new data authorized here.
In the [MBL1 prompt read](MISTRAL_MBL1_PREFILL.md), sharing two existing
matrices' leaves passed 288 independent row-identity checks on WSL.
At width 12 the dynamic union was 895 of 896 possible bands over four
groups. It saved just 0.11% against one full sidecar per group, not
half the bytes. Price prefill separately from width-one decode.
Use `down-band-screen-v1/prefill-union-v1/work/verified.json`; no GPU
clock or new model quality result.
The primary Mistral record is `history64-panel-v2/verified.json` under
`deployment32-v1`; `history-shape-v2/final.json` attributes execution
shape, and `raw-odds-v1/full.json` checks likelihood arithmetic. The
Mac raw replay is in `build/mc1-history-panel-replay-v2`.
The [exact-range storage queue](MISTRAL_MBL1_QUEUE.md) passed the
96-request/4-missing WSL qualification. Mac replayed the receipt
byte-identically: same 705,822,720 file bytes, same 5,450 body reads,
5,450 → 110 positive kernel submissions. No elapsed time or GPU speed
claim. Preserve `down-band-screen-v1/band-queue-v1/work`; it is not
an input to, or reason to relaunch, the separate long GPU quality panel.
The [MC1 down-band screen](MISTRAL_MC1_DOWN_BANDS.md) passed on 768
saved operator inputs; this is not a language-quality result. A 112/224
dynamic final-stage selection had 50.4%/54.1% of equal-quota static SSE
(WikiText/Shakespeare). WSL/ext4 actually read 7,352,320 bytes per
matrix on 96 isolated requests, with all selected bytes and eight full
output replays verified. Whole-token savings (file −6.87%/−14.06%;
H2D −6.17% both) remain modeled. The separate 112-band development
quality test completed: +0.554% mean PPL, +0.744% upper **versus full
MC1**, within the registered margin. The subsequent two-matrix GPU check
passed all 409,600 scalar comparisons, including four missing-leaf cases.
Both results replayed on Mac. Use `down-band-screen-v1/dev-after-history-v1`
and `down-band-screen-v1/compact-device-v1/gpu`. Neither is an external
quality result, a full-model physical band run or a latency clock.
The [Granite flat control](GRANITE_FLAT_CONTROL.md) qualified all 768
selected projection outputs against two no-retention controls on GPU 0.
Original framed file / single W8 / dual flat W6-W8: 291 / 306 / 252 MiB
per position; banks 1,416 / 1,224 / 2,160 MiB. Same expert arithmetic.
Use `progressive-1/flat-control-v1`; no external-engine or timing win.
Its experimental `compact-v1` paired image preserved all four prefixes
and every GPU matrix witness: 252 MiB file/H2D per cold position and
1,224 MiB of expert files. See the study for the real integrity probes,
index charge. Its native serial whole-model gate passed in both 64-position
cohorts under both host/engine caps: 640 score rows and 15,360 ordered layer
routes exact per worker. Compact file reads per decode fell 13.42–13.43%;
unchanged expert H2D, successful read count and engine peak. The 224 MiB
host reached its hard cap. See the [native receipts](evidence/granite-compact-native.sha256).
Compact selected read-ahead qualified on both cohorts/caps too: 55,988 /
49,142 and 55,957 / 49,261 correctly issued and consumed reads over 384
scored decode positions per arm; all scores, routes and traffic exact.
Mac independently reproduced the [qualification](evidence/granite-compact-ahead.sha256).
All eight fresh clocks finished in `compact-v1/ahead-v1`; both gates
failed. Mean framed→compact 190.69→209.24 / 174.32→189.41 ms; p95 also
worse. Zero prompt wins per cap. Mac replayed the WSL clock and an
independent calculation corroborated it. Do not promote compact for speed.
The [6+2 control](GRANITE_SIX_PLUS_TWO.md) bank in `flat-control-v1/split62-control-v1`
matched all 1,536 trained flat W6/W8 images and 1,224 MiB expert payload.
The two-level bank has identical modeled traffic to four stages on the observed
W6/W8 routes. The [bottom-two disk W4 study](GRANITE_DISK_W4.md) passed
the fixed-route screen and modeled 7.46–7.49% file savings on its own
live GPU routes. All four incremental vs dynamic quality margins passed;
both B placements failed the absolute BF16 gate. No held-out or clock.
Six sealed GPU arms, independent Mac replay, 1,368 green WSL tests.
The [delayed Mistral MC1 clock](MISTRAL_MC1_TWO_READY.md) finished: aggregate
time −13.31% / −12.47%, first-client completion +38.80% / +36.77%.
Keep the failure. Unpadded mixed-position MC1 passed eight physical
qualifications and eight independent clocks' equivalence checks (every
score bit, ordered page, KV length and forecast byte). Makespan −13.92% /
−11.33%, first-client completion +13.05% / +17.30%: the joint gate
still failed. Mac replayed all three reports. The [same-pack fixed
selector control](MISTRAL_MC1_STATIC_CONTROL.md) is now complete: 20
WSL GPU-0 scopes, 65,536 target positions across the two
sealed panels, exact fresh dynamic and fixed duplicate controls. Dynamic
vs fixed relative PPL −0.9260% WikiText / −1.4683% Shakespeare; the +1%
Q4 margin passed on both for dynamic, only on WikiText for fixed.
Mac exactly replayed controls and all NLLs/decisions; one percentage
conversion differed by 2.22e−16 percentage points. In its child
`static-mc1-v1/external-v1/physical-v1`, all 14 prompt-only admission
scopes passed and Mac exactly replayed the report. Both caps measured
885 MiB less prefill file/H2D for fixed-retain, no decode payload saving,
526 vs 1,138–1,353 actual optional reads per decode step. Use the
[physical evidence ledger](evidence/mistral-mc1-selector-physical.sha256).
All 16 fresh counterbalanced clocks also passed score/page/traffic
replay. Fixed vs dynamic: TTFT −17.91% / −16.59%, mean subsequent
interval −7.99% / −0.41%, READY-to-completion −14.34% / −11.94%.
Both reports identical on Mac. The registered fixed-prompt/adaptive-
continuation hybrid subsequently failed both development quality gates:
whole-window PPL +0.912% vs dynamic (upper +1.403%), −0.034% vs fixed
(upper +0.159%). No external hybrid scoring/timing. A fourth GPU-0
forward (dynamic prompt / fixed continuation) completed the development
factorial; all paired continuation intervals include zero, not evidence
of equivalence. Mac replayed both reports bit for bit. See the
[phase receipts](evidence/mistral-mc1-phase.sha256); WSL child directories
`static-mc1-v1/phase16-v1` and `cross-v1` inside it.
In `static-mc1-v1/external-v1/physical-v1/quarters-v1`, all 48 GPU-0
qualifications completed. Fixed and dynamic produced all four of their
own reference IDs on all eight prompts and had identical outputs across
2/4 GiB host caps. Fixed passed 8/8 ordered-reference gates, dynamic
3/8. Four prompts had order-only differences. On Shakespeare row 64,
19 orders differed, including two different page sets. Only WikiText
64/320 and Shakespeare 448 at both caps were admitted to fresh clocks;
no retries, relaxed gate or prompt substitution.
All 24 clocks in `clock-v1` verified on WSL and Mac. On the eligible
subset fixed improved first-token and whole-request latency in all
three prompts at both caps. Subsequent-token direction changed with
budget: at 4 GiB dynamic was faster on two of three.
`cutoff-probe-v1`: identical gates gave identical GPU ranks/energies;
natural activation changes exchanged 172/81 then 398/75 at position 8.
Do not promote the four-span partial-slot design: only 4/16 modeled cells
passed. The [single-band intervention](MISTRAL_MC1_LAYER20_INTERVENTION.md)
in `layer20-intervention-v1` restored all 607 unforced ranks on the
rejected request. It is a diagnosis; it uses the known answer.
The [actual physical vs Q4 prompt pilot](MISTRAL_MC1_PHYSICAL_PROMPT_Q4.md)
in `physical-q4-prompt-v1` included all eight original requests and
excluded that intervention. Natural dynamic relative PPL: −1.15% on
WikiText, +12.37% on Shakespeare (four short prompts each). Two independent
Q4 processes agreed bitwise. No matched-memory or speed inference.
Both pilot studies finished on WSL GPU 0. The [32 rows/source
replication](MISTRAL_MC1_DEPLOYMENT32.md) in `deployment32-v1`
reproduced the sentinel's 512,000 FP32 score bit patterns, 512 ordered layer choices
and actual prefill receipts before admitting any of the new prompts.
All 64 streamed prompts and both orders of Q4 are sealed on Windows/WSL.
WikiText/Shakespeare relative PPL −4.075%/−2.448%; upper bounds
−1.365%/+1.562%. Do not claim the joint short-prompt margin or a speed
win. All 16 same-text reference workers in `long-reference-v1`
completed. For the original adverse four Shakespeare prompts the dense
first-16 comparison gave +12.366%, vs +12.368% streamed; for all 512
dense Shakespeare windows the first-16 estimate was −2.147%. Position
and sample choice matter; streaming numerics do not explain the reversal
in this panel. Mac reproduced the position report. The [physical
teacher-forced decode](MISTRAL_MC1_DECODE_HISTORY.md) then qualified
on WikiText/Shakespeare row 7: 48 true incremental steps in each, KV
on GPU, relative decode PPL −2.19%/−2.13% vs matched-history Q4.
Same 3,475,251,200 file / 3,803,717,632 H2D bytes per decode. The
WSL and Mac sentinel decisions matched. The frozen remaining 62
requests were launched in `deployment32-v1/history64-panel-v2`;
foreground WSL supervisor PID 66954 on this boot. The detached v1
attempt stopped at GPU admission with no score. Inspect the live process,
scope-end records and final verified report; do not relaunch on timeout.
[Quarter-study ledger](evidence/mistral-mc1-quarter.sha256).
The [Marian new-segment study](MARIAN_UNSEEN_STATIC.md) on 256 further
sources (59 shared documents, 12,851 targets) passed numerical and I/O
admission. Dynamic vs folded reproduced the target NLL gain but **not**
chrF2 superiority; joint quality gate failed. WSL `wmt-study/unseen-static-v1`;
portable quality report exactly replayed on Mac. No model/asset download.
All eight 320 MiB warm clocks finished and replayed exactly too: G/H TTFT
−16.13% folded, −14.17% dynamic; dynamic-G was 57.11% slower than
folded-G per completed sentence. Use the study's evidence ledger and
`portable-final/replay.tgz`. Do not refit on either WMT test panel.
The [down-only MC1 Mistral candidate](MISTRAL_DOWN_CELLS.md) passed both
development arms and both external 512-window panels, at unchanged aligned
packet budgets; external Q4 upper limits +0.030% / −0.353%. Mac reproduced
`qlayer.cxf0UF/down-cell-dev-v1/external-v1/verified.json` byte for byte.
Its fused CUDA down projection passed 16 trained-matrix cases at **each**
of 2/4 GiB, with identical output bits and guest file/H2D bills between
caps. Use `fused-v1/verified.json`; portable pins are in the study.
Full 32-block `full-free4-v1`: four generated IDs per source matched at
both caps, and no selected page changed. WikiText position 0/layer 20
exchanged ranks 32/33; strict ordered gate **failed**. Do not clock or
expand the physical panel. The follow-ups reproduced the parent outputs:
the WikiText rank change occurs inside the dense oracle at width 19;
against first-issued dense decisions both physical sources matched all
1,216 ordered decisions. See `rank-v1` and `issued-v1`, then register
any prospective independent replication separately. The
[registered row-256 replication](MISTRAL_MC1_REPLICATION.md) reproduced
the distinction: physical matched the first-issued oracle 1,216/1,216,
but the final-history oracle reordered WikiText bands at (13,24).
Joint gate failed; no clocks. Same-packet placement can save at most
0.0138% of observed warm H2D. The separate down-only wire screen also
stopped: all 22,848 blocks were lossless, but only 2.383% total modeled
savings against the 5% threshold. The distinct [all-projection base-only
wire](MISTRAL_BASE_TRANSPORT.md) passed the byte gate: 6.686% modeled net
H2D saving after charging indices. Seven genuine matrices decoded exactly
on GPU 0 at both caps. However, raw H2D took ~2.29 ms vs ~576 ms for copy
and reference inflate (sum over seven operators); all eight rounds lost.
Do not integrate this decoder or treat this as a full-token clock. Next
WSL candidate [MB1](MISTRAL_MASK_BASE.md) was then tested: 5.173%
modeled warm-step H2D savings; fused GPU outputs exact on 29 conditions
per cap. Seven real H2D+GEMV operators averaged 6.071 → 6.045 ms
and 6.057 → 6.016 ms at 2/4 GiB. Only 3/4 pairs won at each cap:
stop MB1; no token-latency claim. [Unmodified MC1 two-ready](MISTRAL_MC1_TWO_READY.md)
passed physical equivalence: both requests' scores and ordered pages
bit-exact, 8 → 4 mandatory traversals. File −43.82% / −34.96%, H2D
−44.89% at both caps. No MC1 clock. This is distinct from the
[older non-MC1 throughput result](MISTRAL_TWO_READY.md).
The actual [late MC1 exchange](MISTRAL_MC1_TWO_READY.md#follow-up-a-genuinely-late-second-request)
passed all four workers: withheld prompt #2 until token #2, eight → six
traversals, unchanged scores/pages, H2D −22.44% and file −21.91% /
−17.48%. Both hosts reproduced the qualification. The independent eight
clocks above used that identical release protocol and failed the first-client gate.
On the [classic Marian encoder](MARIAN_STREAMED_ENCODER.md), 12 sources /
72 layer outputs were bit-exact with one physical FP32 block slot. Encoder
peak allocated fell 60.13 MiB, at 75,669,504 file B per source.
The integrated decoder then passed all 102 greedy score rows, 612 bands,
and the full-run 48 MiB gate (saving **60.66 MiB**); tied vocabulary and
active GPU KV preserved. The [full 256-source WMT gate](MARIAN_STREAMED_ENCODER.md#whole-model-wmt-result-less-gpu-memory-in-exchange-for-source-reads)
also passed: 17,464 complete FP32 score rows and 104,784 ordered bands
matched. Peak allocated 358.92 → 286.77 MiB, at 72.16 MiB of extra
encoder file reads per source; none in target decode. WSL + Mac also
confirmed IDs and receipts against the older qualified decoder. The
separate four-period clock passed replay: TTFT 10.77 → 63.44 ms,
continuation 5.816 → 5.911 ms, total ms/source +14.71%. This buys
space, not speed. Under the explicit 336 MiB torch cap, resident failed
on its first source, stream completed all 256 exactly; both completed at
448 MiB. CPU replay on both hosts matched. At 336 MiB the three cold
host-tier runs all passed the same full-score gate: zero / three LRU /
three selective demand-populated slots needed 1,536 / 1,536 / 771 real
encoder file reads, with 0 / 0 / 765 private RAM hits. H2D did not
change; the two three-slot arenas each cost 37,838,847 pinned bytes.
See the [physical host-tier records](evidence/marian-encoder-host.sha256).
The registered six-process host clock also finished: mean TTFT (ms)
zero / LRU / selective = 63.77 / 66.07 / 57.52. Fewer file reads and
shorter waits, but **no joint ≥10% TTFT win**: forward selective/zero
was 0.9099. No consistent continuation improvement. Mac reproduced the
entire result. Keep the byte saving; do not retune on the same panel.
The subsequent [one demand-retained device block](MARIAN_ONE_GPU_BLOCK.md)
passed all 256 full-score translations at 336 MiB. Host slots 0/2/4
unchanged, extra block 1 costs a 12,609,536 B private device payload.
Encoder reads / H2D uploads fell from 771 / 1,536 to 516 / 1,281;
GPU reservation rose 314 → 328 MiB. At 320 MiB, both fresh workers also
finished all 256; identical score/traffic witnesses. The retained-block
worker reserved 320 MiB, not 328, with unchanged 299.31 MiB allocated.
Both reports replayed identically on Mac. The subsequent eight matched
clock workers passed the joint TTFT gate: mean H→G 57.81→49.22 and
57.49→49.10 ms at 320/336 MiB. Mean sentence time −3.15% / −1.89%;
no consistent ITL gain across caps. No external engine in this test.
At 64 positions use the [expanded Granite ledger](GRANITE_FULL64_AHEAD.md).
The first four GPU workers (`context32-v1/full64-ahead-v1`) all failed:
631/640 score rows and 15,329/15,360 ordered routes despite all greedy
outputs matching. Never time this binary. `boundary-v2` and `gate-cause.json`
isolate a one-word expert gate at layer 5. Repair `77d45fc`, original
roster rerun `full64-gate8-repair-v1` passed all four arms (640/640 full
score rows, 15,360/15,360 ordered routes, actual I/O replay in each);
Mac independently reproduced its report. Six unseen-at-64 prompts + four
controls registered in `563be30`, WSL `full64-gate8-confirm-v1`, then
passed all four arms. Across both cohorts 18 unique 64-position requests
(1,152 full scores, 27,648 ordered layer routes) exact per cap/mode.
[Marian first-band](MARIAN_SENTENCE_BAND.md)
failed its development screen; do not open WMT or a GPU trial for that rule.
The first test wrapper took a lock also required by 14 tests and was
rejected without starting clocks. With each test retaining its own GPU
guard, WSL 1,245/1,245 passed; Mac has 30 explicit Python skips and 15/35
native tests executed at admission. Eight registered GPU-0 clocks finished
in one boot after independently replaying both qualifications: mean ongoing
step −24.94% / −21.51%, p95 −26.60% / −24.59%, exact scores, routes and
guest traffic, unchanged tracked device peaks. Mac reproduced the primary
and all three position bins from the sealed files. Archive
`full64-gate8-repair-v1/clock-portable-v1`; use the [clock pins](evidence/granite-full64-clock.sha256).
[Prompt-conditioned slot placement](GRANITE_PROMPT_SLOTS.md) failed all four
trace gates; keep the serving map. Across the two sealed 64-position
rosters, [bounded host-admission replay](GRANITE_HOST_ADMISSION.md)
confirmed that the physically tested fixed map required 10.87–16.15%
fewer expert file bytes than a simulated LRU of identical size. Even an
LRU protecting experts already selected this token failed the 5% gate
against fixed in all four cells. No new MoE latency comparison.
The [global MoE residency screen](GRANITE_GLOBAL_RESIDENCY.md) closed
static layout tuning under these exact constraints: trained joint layouts
save 0.69–0.88% file; even a common fixed map with future routes can save
only 1.55–3.82%. Only a per-request oracle on some cells exceeds 5%.
Uniform prefix-for-tail exchange costs 3.89–4.90% more bytes.
The [new Mistral systems pair](MISTRAL_FREE16_REPLICATION.md)
finished all six separate GPU-0 processes in `qconfirm.935ocF/free16-systems-v1`.
Both requests emitted all 16 reference tokens at both caps; Shakespeare
at zero-based position 29/layer 28 exchanged band ranks 41–42 (338, 390).
Identical page sets/physical sorted extents, but ordered gate **failed**.
Use `ordered/verified.json`, not the set-only preliminary boolean; Mac
replay exact. No paired speed test for this cohort. The GPU-0 same-input
witness is complete: both rankers give identical energies on either captured
gate. A small upstream activation difference flips the order, not the set.
The [prefix-only Mistral quality choice](MISTRAL_WINDOW_POLICY_FLOOR.md)
passed development, then failed both external sources against always
dynamic: stop this selector and leave the remaining chunks unopened.
The [Granite cold request ledger](GRANITE_REQUEST_COVERAGE.md) reconciles
both admissions and budgets: 89.12% mean unique expert bytes at 64 positions,
12.09× / 10.26× cumulative-to-unique reads, not simultaneous residence.
Source `71e4bf4`, WSL `full64-gate8-repair-v1/clock-portable-v1/cold-union-v1`.
The [equal-byte Mistral up residual](MISTRAL_RESIDUAL_CELLS.md) failed the
joint development gate: PPL −0.278% dynamic / +0.128% fixed; W6/W8 weight
MSE −49.07% / −89.39%. Four further crossed GPU runs isolate a
representation gain on either token-dependent schedule, not a route gain.
Keep the serving representation; don't open external data for this variant.
Root `qlayer.cxf0UF/magnitude-cell-dev-v1`, including `cross-v1`; portable
[SHA-256 pins](evidence/mistral-residual-cells.sha256). WSL 1,272/1,272
tests; Mac 31 Python and 20 native platform skips. The independent
down-only control is now reported above; the up-only external gate stays shut.
No open GPU clock or download. Do not
redirect to native Ubuntu or restart completed periods in place.

The [two-ready Mistral service](MISTRAL_TWO_READY.md) passed four corrected
qualifications and eight separate clocks. Exact single-request score/rank
bits; aggregate 1.650× / 1.559× serial throughput at 2/4 GiB. Ongoing
inter-token latency **increased**; two already-ready prompts only. Use
`qconfirm.935ocF/two-ready-v2/clock-v1/clock-final.json`, not v1 (failed
batch-shaped normalization) or the earlier mislabeled seconds summaries.
The [full two-request Granite decoder](GRANITE_TWO_READY.md) now qualifies
at both 224/288 and 384/320 MiB host/tracked-GPU caps. First two frozen
cert-clock prompts, 16 emitted IDs each, all scores and ordered routes exact;
12.99% / 11.39% fewer expert file bytes than cache-retaining serial service.
WSL `native-granite-v1/context32-v1/live-ready.Pnsf8n`, worker `40e34dc`.
This is distinct from the cold operator boundary's 25.37% file reduction.
The independent `context32-v1/live-clock.xrrtTF` clocks passed all eight
audits. Aggregate throughput +14.0% / +15.8%; mean ongoing ITL and mean
request completion worsened. No external superiority claim. The
[seven remaining pairs](GRANITE_SEVEN_PAIRS.md) then passed on GPU 0:
serial → joint throughput +21.86% / +15.32%, less file and H2D in every
pair, but higher per-lane ITL. Fourteen qualifications, 56 clocks. WSL
restarted: 45 valid clocks retained, three unusable attempts preserved,
11 clocks in a second epoch. A forward-order-only pre-restart check won
7/7 on both caps. Use `context32-v1/live-seven-recovery-v1`; do not
restart or overwrite `live-seven.zv6SBc`. The cross-request
[Marian screen](MARIAN_TWO_READY.md) passed 0/4 traffic gates on 256
existing WMT24++ segments; no Marian two-request GPU speed claim.
The [matched-schedule Granite control](GRANITE_LOCKSTEP_CONTROL.md)
also passed at both caps on pilot pair 0: +15.52% / +12.78% throughput
over separate acquisitions with identical scheduling and cache, with
lower ITL in this contrast. WSL `context32-v1/lockstep-control.ujElRe`;
both reports independently reproduced on Mac. No outstanding GPU clock.
[Same-input refinement](GRANITE_REFINEMENT_HEADROOM.md) and [layer quotas](GRANITE_LAYER_QUOTA.md)
are closed: even offline choices capture <1% reduction in total local
error at fixed quota. The [final-block BF16 control](GRANITE_LAST_LAYER_LANGUAGE.md)
met the absolute PPL gate, not the improvement gate on A. The
[explicit two-table W6 decoder](GRANITE_W6_CENTROIDS.md) matched all
1.208B packed weights against its publisher oracle and met the BF16 PPL
margin on A/B; vs old dynamic its upper changes were −0.332% / +0.127%,
so no joint promotion. Keep old serving interpretation. Do not open new
held-out data on these failed comparative gates. No pending GPU worker.
The [crossed Granite tapes](GRANITE_CENTROID_ROUTING.md) recovered both
natural paths bit-exactly. B mean change −0.00257 nats/target, of which
−0.00233 follows the route tape; both intervals include zero. Keep the
comparator and normal serving path unchanged.
The [actual-slot Marian floor](MARIAN_CACHE_HEADROOM.md) makes the previous
joint 10% traffic target infeasible: at one GPU slot every H2D copy is
forced and pairing increases it. No replacement-only GPU trial.
[Event-triggered arrival](GRANITE_STAGGERED.md): four qualifications +
eight clocks passed. Pilot throughput vs serial +7.41% / +1.54% overall,
but wide reversed order −2.00%; pooled mean and p95 ITL worsened at both
caps. Seven other pairs are traffic forecasts only for this schedule.
All reports reproduced on Mac. WSL `context32-v1/staggered.SwSajB`.
The [single-request certified profile](GRANITE_CERT_PHASES.md) found
pread at 28.40% / 26.99% of wall time. [Staging one already selected
expert](GRANITE_READ_AHEAD.md) passed the first eight prompt pilot at both
caps: mean continuation time −25.78% / −21.84%, p95 −27.48% / −26.25%.
Audited identical scores, routes, guest file reads and H2D; no additional
tracked device allocation. The independent eight-prompt repeat also passed
(mean −24.96% / −21.10%, p95 −25.61% / −24.12%). WSL
`context32-v1/selected-read-ahead-v1` and `selected-read-ahead-repeat-v1`;
Mac replay exact. The [counterbalanced crossover](GRANITE_BALANCED_CAPS.md)
then passed every adjacent pair: tight/ahead mean 14.12–16.54% and p95
18.43–21.65% lower than wide/serial, despite more file traffic.
WSL `context32-v1/balanced-caps-v1`. The [initial long product screen](GRANITE_CONTEXT64_ADMISSION.md)
failed; its [reduction repair](GRANITE_CONTEXT64_REPAIR.md) passed both
seeds and short controls. The [causal chain](GRANITE_CAUSAL64.md) then
exposed one RoPE coefficient at position 49 (zero-based). Reciprocal
multiplication repaired it: 3,686,400 words exact with appended-only KV.
The [trained 64-position pilot](GRANITE_FULL64.md) now passes on both caps:
two 16-ID prompts × 48 greedy continuation IDs, 128 exact full score rows,
3,072 exact ordered routes and independently replayed expert file/H2D trace
per budget. WSL `context32-v1/full64-pilot-v1`. This is not a full-model
speed or language-quality measurement. Qualify additional prompts before
counterbalanced serial/read-ahead clocks at this length.
At that earlier two-request checkpoint: WSL 1,231/1,231 tests; Mac 30 Python and
20 native platform skips. The [Marian same-layer screen](READ_AHEAD_TRANSFER.md)
has only 1.99% / 1.98% ideal matched headroom on existing profile orders;
do not implement that particular overlap on this evidence.
No new model download or active KV on disk.

The [physical Mistral fixed-band control](MISTRAL_FIXED_BANDS.md) is complete:
8 forced reloads and 16 resident runs, all bit-exact across policies of
residence and RAM caps. Per known history the resident fixed policy read
4.974 GB vs 8.872 GB for dynamic, but dynamic PPL was lower by 0.392%
on WikiText and 1.510% on Shakespeare (4 windows/source). No live latency
or Q4 win. WSL `qconfirm.935ocF/fixed-bands-v1`; worker `7f66268`,
auditor `1c4217c`, secondary trace analysis `b81babd`. In earlier live
decode mandatory bytes dominate: removing all optional reads could save
at most 1.78% / 3.65% of file bytes at 2 / 4 GiB there. Its subsequent
two-request mandatory-sharing experiment is reported above.

The [Mistral external quality cohort](MISTRAL_PHYSICAL_COHORT.md) is
closed at the preregistered 16-scope slice. **Do not launch the 2.27 TB
expansion or redraw the rows:** for Shakespeare the best feasible upper
bound at the required fidelity is +1.167%, beyond +1%. On four actual
windows/source, physical vs Q4 PPL was +4.741% WikiText, −0.381%
Shakespeare; vs archived equal-page fixed bands −0.391%, −1.511%.
The two caps match exactly on all scores/ranks; raw Q4 rows were checked.
WSL `qconfirm.935ocF/quality-slice-v1`, worker `9f9721f`, last auditor
`a83a6dc`. No pending GPU process. Mac independent replay has small
rounding differences, not different decisions. Its subsequent physical
fixed-band follow-up is reported above, separate from the closed external test.

The [Marian selected-band clock](MARIAN_UNPACK.md) completed all 12
scopes: 12.41% / 11.08% lower mean vs eager at identical outputs/traffic,
still 1.72× / 1.70× the static latency. WSL `classic-marian.wPmFHU/wmt-study/unpack-v1`,
worker `7bc0fe2`; primary and source-tier Mac replays matched WSL exactly.
The [Mistral online-shape layer replay](MISTRAL_LAYER_REPLAY.md) completed
all six scopes: exact online logits/ranked pages on both source rows at both
RAM caps. WikiText's dense discrepancy remains. WSL `qconfirm.935ocF/layer-replay-v1`,
worker `db3c9e4`; Mac replay identical. WSL regressions: 1,144 / 1,146.
The gated [eight-history replication](MISTRAL_LAYER_REPLAY.md#replication-eight-additional-histories-eight-exact-online-matches)
also finished: 8/8 exact against physical online, 70.976 GB requested
file payload vs 698.914 GB previously. Mac replay matched WSL; all
1,151 WSL tests passed. No GPU worker left pending. Use
`qconfirm.935ocF/layer-eight-v2` with admission fix `e4d482f`; preserve
the failed `layer-eight-v1` attempt (wrong thread count, no admitted row).
The subsequent quality-cohort decision is recorded above. Do not substitute
WSL Torch allocations for a whole-client VRAM measurement.

The earlier [Marian file-miss follow-up](MARIAN_FETCH_SPLIT.md)
closed on four fresh traversals. Use `wmt-study/fetch-split-v1/audited-v2.json`:
the same 2,429 continuation misses in all arms, ~56% of fetch in preadv,
but only ~6% of the full decoder. Worker `8147996`, offline auditor
`04bb847`; do not repeat GPU timings or use the old control miss counts.

All three queued studies finished; no worker is waiting and no new model
shards were needed. Each Mac replay of the physical study reports
matched WSL byte for byte. Use the original raw receipts for replay;
do not restart these clocks to look for a better outcome.

| Study (relative to its WSL model workspace) | Result / decision |
| --- | --- |
| [Granite `context32-v1/cert-clock-v1`](GRANITE_CERT_CLOCK.md) | 8 qualification + 16 timed scopes; identical trained outputs and file/H2D bytes. Mean/p95 decode fell 45.94%/43.04% and 45.76%/44.11% vs the incumbent paired reader at the two host/GPU budgets. **Internal**, not external speed. Worker `70a57cd`, timing audit `a5c2b15`. |
| [Marian `wmt-study/phase-cost-v1`](MARIAN_PHASES.md) | Four scopes, 959 matched continuation calls each. Obtaining codes was 34.98%/34.52% of fc2 in the two orders. Read+authentication was the largest nested component; split it before optimizing. No speedup or change to the static comparison. Worker/auditor `e5c7f9d`. |
| [Mistral `qconfirm.935ocF/causal-block64-v1`](MISTRAL_BLOCK64.md) | Six scopes, both original texts passed same-shape dense and causal controls at the registered settings. WikiText failed online equivalence (11 changed sets); Shakespeare passed. Use block scoring for known histories only. Worker/auditor `7cdb207`. |

WSL regressions after each study: **1,131 / 1,134 / 1,136 tests passed**.
For native ggml tests use the real `anchor-allocate.LRK8uR/llama-build/bin`
in the library search path. The first post-Granite suite failed to locate
the library; the failed log is preserved separately. No GPU clock was
replaced. The [Mistral offset diagnostic](MISTRAL_PHYSICAL_SENTINELS.md)
does not warrant the 33 TB cohort. For outside-engine timing the
previous whole-client VRAM requirement remains: a WSL allocator peak
is not an admission. No external speed or universal Q1 claim.

### Earlier checkpoints (superseded by the completed wave above)

**WSL2 Granite — bottleneck measured, candidate qualified, new panel frozen.**
The [two-envelope phase profile](GRANITE_PHASES.md) identified packet
validation (65.54% / 61.94% of host step time). [Frame certification](GRANITE_FRAME_CERT.md)
passed all four original-panel GPU 0 scopes with unchanged scores, ordered
routes and exact file/H2D traffic. No model download or weaker parent/CRC
policy. Both Mac replays matched WSL. Worker `6cd4fde`, audit `89b6c57`.
Next: qualify both validation modes on the [new 16-prompt panel](GRANITE_CERT_CLOCK.md)
then run the separate ABBA clock. Do not take timing from the old admission
runs. WSL `context32-v1/{phases-v1,frame-cert-v1,cert-clock-v1}`; the
last contains the pinned panel but no new-panel model scores or timings yet.
WSL: 1,124 tests passed. Native Ubuntu is not required for this next
within-Granite experiment; the external Mistral total-VRAM gate remains distinct.

**WSL2 GPU 0 — [prompt-only Mistral generation passed](MISTRAL_AUTONOMOUS_GENERATION_PLAN.md#result-both-prompts-kept-the-same-16-token-continuation-at-both-ram-limits).**
All six scopes completed: both references and four streamed arms reached
16 emissions, with zero changed IDs, sets or rankings. Bit-identical
scores/rankings between 2 and 4 GiB host RAM; 51.2% fewer decode file
bytes at 4 GiB, same H2D. Mac replay matched. Registered `76ab770`,
worker `e1f8988`, auditor `40acabf`, archive `qconfirm.935ocF/free16-v1`.
No new shard, external speed claim or whole-client VRAM admission.
Do not rerun these prompts for a wider claim.

**WSL autonomous sentinels complete; all 16 model scopes closed.**
[Eight new physical 64-position histories](MISTRAL_PHYSICAL_SENTINELS.md#result-all-eight-streamed-histories-passed-the-q4-comparison-depends-on-the-text)
all passed both numerical and archived-loss checks. Zero changed sets, 15
within-set rank changes, zero changed greedy IDs. Physical vs Q4_K_M on the
four-window source subsets: WikiText −0.7609% PPL, Shakespeare +2.5058%.
Mac replay SHA matches the WSL report. Do not treat this as restoring old
row-zero parity or as a full-panel physical quality or latency claim.
The separately registered generation check above is now complete.

**Prior WSL page clamp.**
[Four causal interventions](MISTRAL_PAGE_CLAMP.md#result-prefill-choices-explain-most-of-this-wikitext-rows-error):
WikiText prefill-only matched the all-clamp logits bit-for-bit and reduced
the worst row error by 99.45%; decode-only still failed. Shakespeare logits
did not change. The original autonomous failure stands. Mac replay matched
WSL, 1,112 Linux Python tests passed. The subsequent sentinel archives
are in `qconfirm.935ocF/physical-sentinels-v1`, worker `7f21177`, auditor `81c66b5`.

**Latest WSL Mistral selector diagnosis:** [first prefill/decode boundary checks](MISTRAL_TEACHER64.md#how-to-diagnose-a-changed-page-without-changing-the-selector).
Six GPU 0 model reruns reproduced their uninstrumented score/selection archive
hashes. On eight captured gates, all three GPU scoring paths gave identical
energies and ranks (24/24); small pre-selector activation differences exchanged
bands at strict, non-tied cutoffs. This is local evidence, not a parity pass
or a speed result. Source `e510459`, auditor `b41eea3`, 1,105 WSL tests
passed; Mac reconstructed the portable report. Next: freeze dense page IDs
only in an isolated causal control to measure how much logit error survives.

**Latest WSL Mistral:** [64-position physical teacher histories](MISTRAL_TEACHER64.md#result-identical-across-ram-budgets-not-always-equivalent-to-dense-inference).
Both host budgets produced the same scores and ranked pages, and both rows
matched the original NLL threshold. The strict dense64 gate **failed** on
WikiText (11 different sets), passed on Shakespeare. A two-worker dense16
intervention traced the seven WikiText prefill differences to a reference-
length-sensitive comparison; it did not explain four continuation differences.
WSL `qconfirm.935ocF/teacher64-{v1,prefix-v1}`, eight completed scopes,
Mac reports byte-identical, 1,101 WSL tests passed. Next: capture boundary
scores/selector inputs at first divergence; don't retune on these rows.

**WSL while native Ubuntu is offline:** [hybrid Mistral quality replication](MISTRAL_HYBRID_QUALITY.md#result-offload-placement-did-not-change-the-quality-conclusion),
GPU 0, `qconfirm.935ocF/hybrid-quality-v1`. All 32 independently regenerated
14-layer Q4 score files exactly matched the 33-layer reference; HARP's
two-panel quality decision stands. No matched VRAM/speed claim.

**Native Mistral next action:** [four-client matched admission commands](MISTRAL_NATIVE_PAYLOAD.md#native-matched-admission-four-clients-on-one-registered-server),
source `5202881`. Run only after the native Ubuntu host is reachable and its
private 2,560 MiB MPS server and verified inputs are ready. WSL registration
and both native launchers refused before starting model jobs; replay of the
existing two-budget cold identity study was unchanged and cap relabeling failed.
Archive `qconfirm.935ocF/native-pair-preflight-v1`, 1,089 Linux tests passed.
No native admission, external clock, or new weights. Do not repeat the WSL clock.

**Latest — [Granite native pairing](GRANITE_EXPERT_PAIR.md#native-result-the-full-decoder-reproduced-the-reference-within-both-caps):**
four GPU 0 scopes passed; in each envelope 256/256 generated IDs, all
512 full score rows and 12,288 ordered layer routers matched. Decode
reads were 85,134 → 42,567 (tight) and 74,810 → 37,405 (wide); file/H2D
bytes unchanged. No extra download, no OOM. WSL `context32-v1/paired-native-v1`,
source `80d772c`, audit `b3ddbe8`. [Independent deployment clock](GRANITE_PAIR_CLOCK.md)
registered in `34ea0be`; do not quote admission runtimes.
The [16-scope clock](GRANITE_PAIR_CLOCK.md#result-consistent-gains-short-of-the-registered-10-threshold)
finished; Mac replay was byte-identical. In tight / wide, mean latency fell
7.03% / 6.84% and p95 6.87% / 6.36%, 16/16 prompt wins each. Real positive
direction but **both preregistered 10% gates failed**. Do not rerun it.
WSL `context32-v1/paired-clock-v1`; ledger and result hashes in that report.

The [matched Mistral client identity run](MISTRAL_NATIVE_PAYLOAD.md#result-actual-candidate-and-actual-q4-client-identified-on-wsl)
also finished: four actual model clients, one prompt, 2/4 GiB no swap,
four own-history tokens each. The current HARP eight-page worker and Q4_K_M
passed, full HARP archives unchanged. No total-client GPU cap on WSL; no
external clock. Source `013a215`, archive `qconfirm.935ocF/micro-client-wiki-v1`,
identical Mac replay, Linux 1,081 Python tests passed. Next Mistral gate:
native private client cap plus equivalent cold-file qualification for both
engines; do not substitute the old static HARP package.

The matched [cold guest-file admission](MISTRAL_NATIVE_PAYLOAD.md#result-both-actual-engines-started-with-zero-guest-resident-weight-pages)
passed at 2 and 4 GiB for both model clients. 877 files/941 HARP views,
1,443,625 pages; one Q4 GGUF, 1,066,514 pages. Zero resident pages for
both at both launches and unchanged per-engine outputs. Preserved failed
prelaunch scope and private seal in `qconfirm.935ocF/micro-cold-client-v1`;
four successful scopes in `micro-cold-client-v2`, source `4db5763`.
Mac replay matched, Linux 1,084 tests passed. Native SSH was unreachable.
Do not repeat on WSL for a speed claim: on native Linux qualify the same
two actual client processes, cold pages and the preconfigured GPU cap.

**Marian vs [folded static](MARIAN_POLICY_CLOCK.md#result-the-quality-gain-has-a-measurable-latency-cost):**
eight complete GPU 0 processes, 256 sources / 170 documents. Wide dynamic
was 1.953× slower per free sentence and 1.904× per matched teacher
continuation than folded static. Same-panel +0.341 chrF2, **not** a joint
win. WSL `classic-marian.wPmFHU/wmt-study/policy-clock-v1`; Mac raw replay
matched exactly. Sources `554940c` (clock) and `18bfd4f` (final audit/fixture),
1,071 Linux tests passed. Do not tune further on these documents.

**Mistral (2026-11-30): [layerwise prefill](MISTRAL_LAYER_PREFILL.md#qualification-result).**
WSL `qconfirm.935ocF/micro-layer-v1`; [four GPU 0 workers](evidence/mistral-layer-prefill.sha256)
passed both independent dense and serial controls. All four prefill file/H2D
bills exactly matched the prediction (5.902 / 5.788 GB, versus serial
57.103 or 30.431 / 61.916 GB). Same continuation bills. First-token
observations 13.39–14.29 s. Independent serial/layerwise clock preregistered
and now [completed](MISTRAL_LAYER_PREFILL.md#clock-result-the-first-token-gain-survived-order-reversal-not-a-decode-win):
16 new scopes, 8/8 TTFT reductions of 50.55–66.20%, no consistent decode
gain. WSL `qconfirm.935ocF/micro-layer-clock-v1`. The [portable payload](MISTRAL_NATIVE_PAYLOAD.md)
was hash-verified on WSL after timing (878 files both arms; nothing copied
to native Linux). Next external gate requires live native process admission
for this candidate, not the older table. No external latency or total GPU cap.

**Previous (2026-11-30): [prompt-only eight-page Mistral](MISTRAL_MICRO_WIRE.md#result-prompt-only-correctness-passed-serial-prefill-is-expensive).**
Both four-token continuations, all 38 score rows and 1,216 layer/page sets
passed the independent dense control at each host budget. No continuation
was supplied. Physical first token: 38.51–39.19 s at 2 GiB, 27.51–32.78 s
at 4 GiB; no external clock, calibrated cold startup, or client GPU cap.
Serial 16-ID prefill charged 57.10/30.43 GB file respectively. Next:
fetch mandatory projection weights once per prompt/layer with the current
optional staging, then test causal correctness, actual bytes and TTFT.
The 5.90 GB file estimate for that schedule is **not** a measurement.
Raw WSL archive `qconfirm.935ocF/micro-wire-v1`. Do not overwrite the
first failed audit's empty `result.json`; use `replayed.json`.

**Previous (2026-11-30): [Mistral physical host admission](MISTRAL_MICRO_HOST_ADMISSION.md#result-both-host-budgets-admitted-narrow-ram-costs-205-the-reads).**
The quality-qualified eight-page candidate completed 2/4/4/2 GiB no-swap scopes;
the Mac replay matched [the 12 receipts and report](evidence/mistral-micro-host-admission.sha256).
Same GPU slots, logits and selected pages, but shrinking host RAM increased
warm file reads from 1,697,128,448 to 3,475,251,200 B/position, H2D unchanged.
One narrow process hit memory.max exactly. Not a whole-client GPU cap, external
clock or autonomous generation result. Archive `qconfirm.935ocF/micro-host-v1`.

**Previous (2026-11-30): [completed Marian clock](MARIAN_CACHE_CLOCK.md#result-the-continuation-became-faster-not-the-first-token).**
Source `b3a292c`, WSL `classic-marian.wPmFHU/wmt-study/clock-v1`; all
18 GPU 0 periods passed physical parity, all four paired latency gates
passed, and Mac reproduced [the report bytes](evidence/marian-cache-clock.sha256).
Free sentence mean: 551.41 ms zero → 514.83 narrow / 469.76 wide; subsequent
calls: 8.031 → 7.486 / 6.816 ms. First-ID mean did not improve.
Teacher sentence mean: 595.98 → 563.44 / 511.45 ms. Do not claim an
external or static latency win. [Six fixed-band qualification workers](MARIAN_STATIC_PHYSICAL.md)
then passed: cached static read 60 MiB / copied 48 MiB per WMT panel;
folded static read 240 KiB of optional data plus six matrix uploads
(24 MiB) at startup, zero optional file/H2D in decode. Every free ID,
stop flag and teacher top-1 matched dense static. Mac replay matched the
[WSL result](evidence/marian-static-physical.sha256), `wmt-study/static-physical-v1`,
source `ec42868`. No time comparison to these static workers yet.
[Second-source Mistral protocol](MISTRAL_SECOND_SOURCE.md) uses existing
Tiny Shakespeare and the unchanged WikiText candidate. The 512 guarded
windows and eight chunks were [pinned before scoring](evidence/mistral-second-source-panel.sha256).
GPU 0 completed `qconfirm.935ocF/second-source-score-v1`, source `a643795`;
all sixteen manifests and external raw logits audited. Relative PPL vs
Q4_K_M +0.0528%, upper +0.5018% / +0.5293%; the same candidate now
passes the 1% noninferiority criterion on both sources. The Mac [replay](evidence/mistral-second-source-quality.sha256)
matched every decision and log interval, with one 2-ULP derived percentage
difference. All 1,048 Linux tests passed after scoring. No GPU worker
remains in these studies; no extra model/data downloads, policy tuning
or production-default change. Next: admission and real external latency
at both client budgets, **not** another held-out text to optimize on.

**Previous (2026-11-30): [32-position Granite clock](GRANITE_CONTEXT32.md#independent-clock-on-the-corrected-reader) and [Marian cache](MARIAN_BAND_CACHE.md).**
GPU 0, 24 disjoint scopes, stage vs contiguous extent: at 224/288 MiB,
mean 610.87 → 488.61 ms/continuation forward, p95 640.00 → 509.86;
at 384/320 MiB, mean 535.50 → 439.63, p95 581.07 → 479.14. 16/16
paired prompt wins at each cap with identical expert bytes and logits.
[Worker and result seals](evidence/granite-context32-clock.sha256); the
Mac replay of all raw GPU records reproduced the WSL report byte-for-byte.
This clock replays matched histories, not an external engine.
[Offline prefix-residency bound](GRANITE_RESIDENCE_FLOOR.md):
even a clairvoyant replacement can save at most 3.72% more H2D in the tight
slot geometry; the proposed two-budget 5% screen failed.

The [Marian sentence-local cache](MARIAN_BAND_CACHE.md) completed all four
GPU 0 workers, source 600c3fd, archive `wmt-study/cache-v1`. At narrow /
wide, free residual file bytes fell 37.97% / 59.93% and H2D 22.69% / 37.97%
vs uncached dynamic, unchanged 256 translations. Teacher reductions: file
34.42% / 57.05%, H2D 20.88% / 34.42%; every target loss bit unchanged.
All source/range/copy checks passed; [Mac and WSL seals](evidence/marian-cache.sha256).
Static remains cheaper analytically; no timing or independent quality claim.
[Granite autonomous continuations](GRANITE_SELF_FEED.md), source d7e5cda:
four fresh extent workers received 16-ID prompts and **no continuation**.
At each cap all 256 generated IDs, 512 full score rows and 12,288 ordered
routers matched the quantized oracle, with unchanged expert bytes. Mac
and WSL replayed [the same final result](evidence/granite-self-feed.sha256).
No worker remains running. Next paper question with existing assets:
does Marian's lower physical traffic translate into lower per-token and
per-sentence latency? Freeze matched-history and free-translation clocks
before timing; do not call cached static a measured baseline yet. Neither
study is a new independent language-quality set or an external-runtime win.

**Previous (2026-11-30): [compact Granite attention](GRANITE_BMM_ADMISSION.md).**
No new data. On GPU 0 the isolated cuBLAS path was exact but OOM at both
host caps; the compact path matched all 362,464 BF16 outputs twice per cap.
All eight distinct nonoverlapping stage-file/extent waves pass: all 512 rows and 12,288
ordered routers across 16 prompts (first wave formerly 158/256, now 256/256).
Same tight peak device and host memory as the failed wave. Decode read calls
fell 259,674 → 85,134 (tight), 218,772 → 74,810 (wide), with identical bytes
across layouts. Both-budget raw replay matched on Mac. [Seals](evidence/granite-bmm.sha256).
Source 73c5b7a, clock gate 630f29a. The **original** failed archive remains
unchanged; new worker outputs live in `context32-v1/compact-v1`. The evidence
queue started the independent long clock: tight ABBA, then wide ABBA, then
the 24-scope pair report. Inspect existing sealed receipts before restarting
any wave; an unfinished p-folder is not a completed period. No long latency
claim until the paired report is sealed and replayed. No change to Marian or
Mistral conclusions.

**Previous (2026-11-30): [corrected Granite clock](GRANITE_COALESCED.md#independent-clock-repeat-on-the-corrected-release)
and [longer native qualification](GRANITE_CONTEXT32.md).** Fresh 24-scope
short repeat: 610.84 → 487.51 and 540.91 → 436.47 ms/token at the two caps,
16/16 wins each. Independent 32-position reference sealed. First native
wave failed exactness (158/256 whole score rows, 253/256 top-1);
packet accounting passed, no OOM. The two earliest measured failures first
diverge in attention context; the 24-key value multiply has a repeatable
counterexample to ordinary scalar summation orders. No long clock or
threshold relaxation. Next: isolated reference BMM with charged workspace,
then full requalification. [Short pins](evidence/granite-layout-release.sha256);
[long pins](evidence/granite-context32.sha256).
[Marian sensitivity](MARIAN_WMT24.md#secondary-influence-analysis-same-wmt-panel-not-a-replication):
static advantage direction survives 170/170 document deletions, joint bounds
162/170; not independent replications. No new datasets or shards.

**Previous (2026-11-30): [Granite direct extent clocks](GRANITE_COALESCED.md)
and [external Q8_0 quality control](GRANITE_Q8_CONTROL.md).** Same 16 short
requests, one 4090, unchanged cache/precision, guest bytes, quantized logits
and routes. Combining only the missing stages cut mean/p95 from 611.16/640.26
to 486.77/506.21 ms/token at 224/288 MiB; 553.45/591.89 to 438.32/466.56
at 384/320 MiB. A later missing-backing-file fix passed both-budget GPU
requalification but is not the timed build. Q8_0 matched the ±1% reciprocal
quality gate on 3/4 cells; warm A upper HARP/Q8 = 1.010968. No externally
matched speed claim. [Clock pins](evidence/granite-layout.sha256),
[quality pins](evidence/granite-q8.sha256); both reports replayed on Mac.
Next: repeat the clock on the corrected release, then freeze a longer
independent workload. Do not reopen conventional recipe search or held-out
quality on these development results.

**Previous (2026-11-30): [Granite second physical budget](GRANITE_SECOND_BUDGET.md).**
At 224 MiB host, zero swap, 288 MiB engine, the 1-GPU/2-RAM frequency
map reduced mean/p95 713.55/722.06 → 607.53/632.66 ms/token, with 16/16
paired wins and exact reference scores/routes. Expert file/H2D savings
13.95%/5.91%; the larger map was correctly rejected. At 384/320 MiB the
frequency path was faster in absolute time (541.17 ms/token). These are
same-engine results, not a win against llama.cpp. Archive
`progressive-1/native-granite-v1/tight16-v1`; [pins](evidence/granite-tight16.sha256).
Next: [physically qualify coalesced expert reads](GRANITE_COALESCED.md).

**Previous (2026-11-30): [Granite, 16 frozen short requests](GRANITE_WORKLOAD16.md).**
On GPU 0 at 384 MiB host / 320 MiB engine, with identical quantized logits
and routing, demand-filled frequency retention cut expert file/H2D bytes
22.44%/10.12% vs no retention. Mean decode 717.33 → 541.17 ms/token;
p95 731.94 → 579.96. All 16 paired means improved. The old binary missed
exactness on six new requests; fixed the RMS reduction before timing,
without changing precision or prompts. [Pins](evidence/granite-workload16.sha256);
archive `progressive-1/native-granite-v1/workload16-v1`. Next: physical
[224 MiB host / 288 MiB engine admission](GRANITE_SECOND_BUDGET.md);
do not claim external quality-matched speed or two-budget Pareto success.

**Previous (2026-11-30): [Granite native demand-filled prefix cache](GRANITE_NATIVE_CACHE.md).**
GPU 0, 384 MiB host/no swap, 320 MiB engine guard. Same precision and
exact scores/routes. Frequency vs zero: 4,074 → 3,166.97 MiB expert file
reads and 3,528 → 3,153.84 MiB H2D for both seven-ID requests. Decode
means 718.93 → 540.84 and 718.41 → 550.89 ms; p95 dropped on both.
Seeded placement lost the equal-slot traffic comparison. Only two histories;
next: a prospectively frozen distinct workload. Archive
`progressive-1/native-granite-v1/small-cache-v1`; [pins](evidence/granite-native-cache.sha256).

**Previous (2026-11-30): [Granite KV-reset-only experiment](GRANITE_RESET.md).**
GPU 0: paying for the two W8 refinements only at a true empty KV reduces
zero-cache expert reads from 291 to 270 MiB per continuation. Two fresh
384/320 MiB native workers matched every dense quantized score and ordered
route on two seven-ID requests. Four development cells, same 8,192 targets:
reset vs always-refine upper PPL ratios 1.01114/1.00880 (A cold/warm),
1.00545/1.00225 (B cold/warm). All-four gate failed. Default unchanged;
no held-out or latency claim. Next: test exact small prefix retention in the
tight native engine, without changing routing or precision. Evidence:
`progressive-1/reset-v1`; [pins](evidence/granite-reset.sha256).

**Previous (2026-11-30): [Granite genuine-context control](GRANITE_PAST8.md) and [Q6_K comparison](GRANITE_Q6_CONTROL.md).**
GPU 0, 128 fixed WikiText train windows. Dynamic HARP's 6.04% / 5.24%
cold PPL advantage over equal-byte static disappears when eight actual
preceding IDs are provided for the same 8,192 targets: warm ratios
0.99985 / 1.00159, upper bounds 1.00499 / 1.00385. Q6_K is not quality
equivalent on both panels (warm B upper 1.0100495). All no-prefix controls
reproduced; 835,584 layer/position policy choices checked. No speed or
held-out claim. Next: test residuals only at a true KV reset, then W6 on
continuation; gate quality and native file reads separately. Archive
`progressive-1/past8-v1`, `progressive-1/external-granite-v1/q6-quality-v1`.

**Previous (2026-11-30): [Granite full native decoder admission](GRANITE_NATIVE.md#token-only-full-decoder-the-registered-admission-gate-passed).**
RTX 4090 GPU 0; two new 384 MiB/no-swap scopes, 320 MiB engine guard.
Token IDs only; all 24 decoder layers and tied head. All 14 complete
vocabulary rows (688,128 values), 336 ordered routes and 5,376 routed
projection reads verified in each. 122.07/115.00 MiB host peaks, 246.73 MiB
tracked device peak; zero expert retention, 291 MiB expert file bytes per
position, shared bank extra at startup. Audit SHA identical on Mac and WSL.
No free generation, BF16-equivalence or speed claim. Next: development-only
Q6_K quality equivalence before a matched-budget latency comparison. No
new assets. Archive: `progressive-1/native-granite-v1/full-v1`.

**Previous (2026-11-30): [Granite native expert operator](GRANITE_NATIVE.md).**
GPU 0: two exact 336-boundary passes in separate 384 MiB/no-swap host
and 320 MiB engine scopes. Host peaks 137.14/128.05 MiB, device engine
4.61 MiB. Every gate, projection, activation and mixture bit matched.
5,376 routed projections/4,271,898,624 file bytes per run, exactly the
kernel loop read counter. All four independent prefix projections per
shape plus missing/corrupt controls passed. No full-model admission or
latency result: inputs are real normalized MoE activations, and the run
retains no experts. Next: input IDs → all 24 shared/attention/MoE layers
→ 49,152 scores, keeping KV on GPU and verifying all 14 score hashes.
WSL archive `progressive-1/native-granite-v1`. Mac and WSL reproduced
three audits; Linux 984 tests pass, Mac 957 pass + 27 explicit skips,
native 13 pass + 20 platform skips. No new weights, data or runtime defaults.

**Previous (2026-11-30): [Granite Q4 quality and verified memory pressure](GRANITE_Q4_PRESSURE.md).**
No downloads. Full Q4_K_M, 782.11 MiB tensor payload, RAM/GPU limits
384/320 MiB. Q4 admitted both tight periods and reproduced its scores;
mean ~316 ms/token with 375–377 MiB kernel reads vs ~10.5 ms and zero
warm reads in roomy scopes. HARP-Q development PPL was 16.3%/13.9% lower
than Q4 but neither tight HARP-Q run admitted (confirmed host OOM).
With host RAM restored, 320 MiB CUDA allocation also failed. No matched
HARP speed under pressure and no new independent quality claim.
Archive: `progressive-1/external-granite-v1/q4-pressure-v1`.
Three independent Mac/WSL audits agree; Linux 981 Python tests passed;
Mac 954 passed + 27 platform skips, native 13 passed + 20 skips.
Next: quality-matched external control, lightweight admission path and
smaller live GPU weights; unchanged old placement needs >353 MiB before KV.

**Previous (2026-11-30): [Granite BF16 partial offload and storage diagnosis](GRANITE_GGUF.md).**
All 1.335B source weight values, 14 fixed positions and both development
PPL panels qualified the external engine. With both engines running under
640 MiB engine allocation and 6 GiB host limits, four-block BF16 llama.cpp
took 20.62–21.16 ms/token vs 484.92–487.38 for HARP-Q. This is a negative
speed result, not a memory-admission-only comparison. An exact no-compute
replay of the same stage reads (280 token receipts) took 79–82 ms even
with eight readers. Mac/WSL agree on both clock audits. 976 Linux tests
passed; Mac 949 passed + 27 explicit skips, native 13 passed + 20 platform
skips. Next: a conventional quantized offload comparator and provable
pressure on the host working set; do not promote the Granite quality policy.
Raw WSL evidence under `progressive-1/external-granite-v1/bf16-offload-v1`.

**Previous (2026-11-30): [Granite physical retention and cap](GRANITE_RTN_CACHE.md).**
Five physical placements validated: every routed matrix, applied depth, file
byte, H2D byte and logit matched. Six-period zero/small/large crossover:
small mean −32.86%/−31.97%, large −41.81%/−43.33%; p95 passed for both.
Both placements replayed exactly at a 640 MiB PyTorch CUDA allocator limit.
Original resident BF16 failed to load there, but ran at ~35 ms vs ~480–494 ms
for large HARP-Q when memory was unrestricted. No claim of external speed
superiority or new held-out quality result. `progressive-1/rtn-cache-v1`;
three reports byte-identical on Mac/WSL. Linux 971 tests pass; Mac 944 pass
plus 27 explicit skips, native 13 pass plus 20 platform skips. The existing
llama.cpp runtime matched all 8,385 tokenizer IDs; no weights converted yet.
Next: a separate 49,152-output model parity gate, then real partial-offload
latency under comparable memory (not just an all-GPU OOM).

**Previous (2026-11-30): [Granite group32: exact demand, quality and clock](GRANITE_RTN_MIXED.md).**
GPU 0: verified 1,536 expert matrices in the new manifest, actual O_DIRECT
selected-only execution vs two dense oracles. No new data or shards. Reading
W8 only for the top two of eight beat equal-byte static by 6.04% / 5.24%
PPL on development A/B. BF16 upper +0.737% / +1.139%: no independent data
release for this policy. Warm zero-retention decode vs same-format all-W8
passed the 10% gate: mean −17.65%/−17.64%, p95 −18.49%/−18.02%.
WSL archives under `progressive-1/{rtn-mixed-v1,rtn-wire-v1,rtn-clock-v1}`.
967 Linux tests passed; Mac 940 passed / 27 explicit platform skips; native
13 passed / 20 explicit platform skips. Next: validate real lazy W6 payload
retention with W8 suffix-only reads at 58.5/117 and 117/234 MiB GPU/RAM.
The paired trace forecast passed (file ~200/~142 MiB vs 291); it is not
a measured cache speedup. No change to runtime defaults.

**Previous (2026-11-30): [Granite whole-expert selection](GRANITE_SELECTED_RESIDUAL.md),
[matched physical clock](GRANITE_SELECTED_CLOCK.md), [RTN8-exact reference](GRANITE_RTN_ANCHOR.md).**
At 273 MiB file / 238.5 MiB expert H2D per token, routing two W8 upgrades
to the strongest active experts reduced training PPL 1.60% vs calibrated
static (upper −0.96%), but the upper BF16 gap was +4.12%. At zero cache
the matched clock vs all W8 reduced the means by 9.82%/9.74% and p95 by
18.77%/20.07%; the registered 10% gate failed. Separately the new g32
four-stage reference matched RTN8 in all 1.208B expert weights and on 8,192
training targets, upper PPL gaps +0.409%/+0.757%. Not a disk path for the
new code. Next: measure its W4/W6 and joint selective W8 vs matched static,
then physical qualification; no fresh test data or downloads this round.
WSL 962 tests passed; Mac 935 passed + 27 explicit skips, native 13 + 20
explicit platform skips. Model weights and raw results remain outside Git.

**Previous (2026-11-30): [Marian free translation](MARIAN_WMT24.md) and
[deterministic whole-Granite interventions](GRANITE_PROGRESSIVE.md).**
GPU 0 only; no new weights, data or Mixtral shards. Marian: 256/256
sequences and 104,784 band choices reproduced by direct reads. Dynamic
beats same-per-step static (+0.341 chrF2, lower +0.024; teacher NLL
upper −0.000859), not the joint FP32 margin. Linux and Mac report equal.
Granite: historical multi-token BF16 scores were not bit-replayable due
to expert mixture CUDA index_add. Deterministic native controls now
match exactly. On training, W6 PPL 21.631 vs BF16 20.772; oracle routing
21.646, BF16 input only 21.574, BF16 output only 21.620. Do not promote
a router or precision change. Next: same-cost whole-expert residual
allocation (both projections) on training; no more held-out scores until
a development gate passes. WSL 954 tests passed; Mac 927 passed + 27
explicit platform skips; native Mac 13 passed + 20 explicit platform skips.
No hardware timing claim from this round. See [research plan](RESEARCH_PLAN.md).

**Previous (2026-11-30): [Granite progressive experts, physical and language controls](GRANITE_PROGRESSIVE.md).**
At 168/252 MiB per token, physical W4/W6 repeated the respective dense
oracles exactly. On 8,192 identical teacher-forced targets, PPL was
20.50 BF16, 24.77 W4, 21.58 W6: both failed the 1% margin. Two separate
training panels screened alternative interval coding and group32.
Neither cleared its complete predeclared gate; no new held-out test
set opened, no wire/default change. Next: finish free-generation and
stream parity on the existing Marian WMT panel; for Granite distinguish
router-set, gate and expert-value errors before further tuning.

**Previous (2026-11-30): [Marian physical demand](MARIAN_BAND_PILOT.md),
[WMT24++ teacher scores](MARIAN_WMT24.md), [full Granite MoE](GRANITE_DEMAND.md).**
Marian: 240 vs 1,920 KiB optional reads/token; 2,424 projection checks.
In 256 WMT segments dynamic beat static in NLL but missed the separate
1% FP32 PPL margin. Next: free-generation chrF2 and streamed WMT parity.
Granite's selected-only BF16 path matched all logits, all 336 router
calls and all 5,376 expert reads in a 24-layer GPU run. Next: expert
W4/W6 parity, then whole-model quality and memory/latency baselines.
No additional downloads are needed.

**Previous (2026-11-30): [Mistral independent quality](MISTRAL_512_CONFIRM.md),
[second memory budget](MISTRAL_SMALL_BANDS.md), [classic Marian handoff](MARIAN_CLASSIC.md).**
On GPU 0 the frozen demand policy passed the 1% external quality margin on
512 fresh windows (upper +0.271%). At the tighter budget total model file
bytes fell 19.38% vs scan, but only one of two texts met the latency criterion.
The pinned Marian EN→DE assets are now on WSL; a network-isolated FP32
CPU decode passed. Next is the selected-band Marian decoder FFN comparison,
not another download. No validated Marian speed or quality claim yet.

**Previous: [Mistral 32-KiB demand bands](MISTRAL_LAYER_BANDS.md).** Both coarse
five-/59-range policies failed on fresh development data. Eight-page bands,
still 472 pages per layer, passed the separate internal quality screen.
GPU 0: 192 timed full-model forwards, 24/24 greedy choices and 768/768
selected sets match the independent eight-page dense oracle. At the same
59 MiB/token optional up read, warm means 377→215 and 342→216 ms vs exact
single-page QD64. Vs 448 MiB look-ahead scan, 203.8 vs 201.9 and 203.5 vs
198.6 ms: 86.8% fewer optional file bytes, not a latency victory over scan.
External Q4_K_M development PPL 18.0490 vs 18.1371; upper +1.320% fails
the external 1% gate. No default/model-family promotion. Next: freeze a
larger independent external-quality confirmation before more tuning.
WSL Python 917/917, Mac 891 passed + 26 explicit skips; Mac CPU native
13 passed + 20 explicit platform skips. No downloads or new model packs.

**Previous: [full-model demand vs scan](MISTRAL_SCAN_COST.md) and [equal-byte quality screen](MISTRAL_20PAGE_SCREEN.md).**
384 full-model latency forwards, GPU 0. Exact QD64 read 59 MiB residual
instead of 448 MiB/token; all logits and rankings matched the previous
host-down witness. 5.55–5.88× faster *than the equal-byte serial reader*
in the matched mean clock, but slower than a one-layer-ahead full scan
(324/390 vs 199/204 ms for WikiText/Shakespeare in that separate pair).
Look-ahead did not pass its own two-panel 10% p95 gate. No default change.
At the same logical optional budget, 20 dynamic pages + 8 W8 down layers
lost to 472 + 4 at training NLL (14/32 window wins); no new test IDs spent.
Next: hold the four down layers and the 59 MiB up budget fixed, price and
screen layer-specific contiguous up refinement on calibration data before
fresh quality tests or another model. External ~31 ms comparator and
independent WikiText gate remain open. No downloads. WSL 912/912 Python;
Mac 886 passed + 26 explicit skips, native 13 passed + 20 explicit skips.

**Previous: [compact RAM down dots in the full Mistral clock](MISTRAL_HOST_DOWN.md).**
Large row/scan, equal existing host/GPU slots: warm full-model mean
361→283 ms (WikiText), 359→278 ms (Shakespeare); p95 fell 21–23%.
The host arm saves ~1.50 GB weight H2D/token, not SSD reads. Cold first
position costs ~0.3–0.4 s more. 24/24 greedy predictions and 768/768
selected page sets unchanged; 18 layer/position rankings differ within
sets, worst logit error 2.15e−5. Micro, both orders and full-model receipts
replay on WSL/Mac. This is an internal large-budget win, still far behind
the external ~31 ms control; independent WikiText quality not closed.
Next: isolate sequential residual read, authentication/gather and upload
costs before choosing an equal-RAM cache/region ablation. No new weights
or model family. WSL 904/904; Mac 879 passed + 25 platform skips.

**Previous: [Mistral input-row/base placement and cold external control](MISTRAL_ROW_RESIDENCY.md).**
288 full GPU 0 forwards matched the prior packed logits bit-for-bit and all page
rankings. Replacing the 500 MiB GPU input table with one verified 8 KiB
O_DIRECT row made room for 496 MiB more prefixes at identical placement/cgroup
limits. At 2 GiB host cache and the larger GPU limit, warm mandatory file
reads fell from 544,210,944 B to zero. The large sparse path improved mean
and p95 >10% vs the full-table sparse path on both texts, but the small one
did not. All lost to same-output contiguous access. New guest-cold Q4_K_M
control ~31–59 ms. Even ready-pinned mandatory H2D costs 79.7/139.8 ms
(large/small), absent IO and compute. Next: microbenchmark compact HQRA
W6/W8 down dots in RAM vs moving the weights; 32 large-budget down
projections alone cost 1,497,366,528 H2D B/step. Preserve GPU activations/KV
and exact quality gates; do not generalize an isolated win to small-budget
or full-model decode. No new families. WSL 901/901 Python; Mac 876+25 skips.

**Previous: [full Mistral packed-page clock](MISTRAL_PACKED_PAGE_CLOCK.md).**
WSL GPU 0, 336 measured forwards, two fixed 12-ID texts and two process
orders. W4+selected W6 CUDA GEMV never expands a dense weight. All 1,536
policy/panel/layer decisions matched the independent dense page sets;
no greedy discrepancy, max logit error 5.73e-5. Demand-cache met the 10%
warm mean/p95 reduction vs zero at both budgets. At 2,048/768 MiB it
cost 3.10/3.20 s versus 1.34/1.33 s with identical decisions using
contiguous residual reads; static took 0.97/0.98 s. Divergent result:
389 MiB less file traffic than scan, but still ~11k small reads/token.
Supplemental warm-mmap Q4_K_M cost 32–63 ms under different host residency;
do not present this as an equal-RAM comparison. Both audits match WSL/Mac.
Next: price a base-residency policy under equal measured total host/GPU
budgets; no more weights or new families until the independent quality
and matched performance gates pass. WSL Python 896/896, Mac 871+25 skips.

**Previous: [full Mistral equal-byte down/up trade and physical decode](MISTRAL_EQUAL_RESIDUAL_SWAP.md).**
Train-only probes chose down layers 1,24,29,30. At 115.5 MiB optional,
perplexity on fresh WikiText/Shakespeare was 17.585/21.743 vs old dynamic
18.163/22.956 and Q4_K_M 17.457/21.978. Shakespeare passed; WikiText did
not resolve the external 1% margin or superiority over the new static arm.
Keep this policy frozen; do not promote model families. Pilot power points
to ~1,292 fresh Wiki windows for external confirmation vs at most 1,243 left.
In separate batch-one full-model runs, all 384 layer choices and both sets
of six vocabulary vectors matched the corresponding dense witnesses exactly.
Physical file bytes per step identical: 4,973,920,256; up O_DIRECT payload
115.5 vs 59 MiB, bought down +56.5 MiB. Shared/state and metadata billed
separately, no total VRAM or latency claim. Next: bounded compact caches and
a packed selected-row kernel vs equal-budget sequential/static controls;
independent text for statistical confirmation. No new download.

**Previous: [all-layer Mistral language test](MISTRAL_FULL_LEAF_NLL.md) and
[equal-RAM physical region reads](MISTRAL_REGION_CACHE.md).** On GPU 0
the 924/3,584-page selector retained 88.33% / 87.30% of full up-refinement's
NLL improvement over a W4 up, but missed the external Q4_K_M gate on both
new sources. Dynamic beat equal-byte static convincingly only on WikiText.
Do not promote model families. The full-model quality witness read entire
projection prefixes; it is not an end-to-end sparse-I/O benchmark.
Separately, 9,216 physical block endpoints matched the dense FFN oracle;
at 10 MiB retained RAM, sequential suffix/prefix reads cost 5.84 / 5.76 ms
vs 6.39 / 6.35 ms for demand reads in the warm window. Retain the sequential
equal-RAM control; no new model, production default, or performance claim.
Post-hoc factorial: with full W6 up and W8 attention, increasing only down
to W8 fell inside the Q4_K_M 1% quality margin on both reused panels; only
increasing gate did not. Down read **452 MiB more** per forward. Next:
on fresh IDs, buy four train-chosen down W8 layers by lowering up refinement
from 924 to 472 pages/layer, exactly the same 115.5 MiB logical budget.
Both primary and diagnostic receipts replay identically on Mac and WSL.
WSL Python 883/883, Mac 859 pass + 24 skips, native 13 pass + 20 skips.

**Previous: [four-row detached residuals](MISTRAL_DETACHED_PAGES.md) and
[priced residual predictor](MISTRAL_RESIDUAL_PREDICTOR.md).** The rank-32
predictor failed on two new corpora. On two further fresh panels the simple
gate with four rows/4 KiB passed layer-2 quality: 56.74%/57.42% hidden energy
recovered vs 39.01%/38.22% static. At 16 positions, actual O_DIRECT → pinned
RAM → GPU 0 selected only 3,784,704 refinement bytes per token, dense FFN
max abs error 4.66e-8. In 288 host trials 16 workers reduced 87–89 ms to
27–28 ms, but a contiguous read of the whole 14 MiB up residual cost only
5.6–5.7 ms. Not a speed or language-quality win. Next: price a bounded,
demand-filled RAM cache of contiguous SSD regions with narrow page H2D on
real consecutive inputs. Retain equal-budget sequential controls. No new
download, job, change of default, or cross-family promotion. Final WSL
875/875 tests; Mac 851 pass + 24 platform skips, native 13 pass + 20 skips.

**Previous: [Mistral learned channel layout and page-priced refinement](MISTRAL_CHANNEL_GROUPS.md).**
Six isolated offline GPU 0 clients, existing HQRA and original Mistral shards.
Fit: 2,048 positions; held out: 4,096 each WikiText and Shakespeare. At
28/112 packets, learned causal recovered 41.04%/40.81% hidden energy,
vs 37.52%/37.36% static; even the grouped oracle was below 44%. Both
mechanism gates failed. Repacking preserved all row bytes and evaluated
boundary outputs. Exploratory two-row page estimate recovered 45.69%/46.37%
vs an oracle of 64.84%/65.24%, at 924 logical packets instead of 28.
No sparse SSD timing or end-to-end NLL claim. Next: price and freeze an
input-conditioned refinement-error predictor, then use genuinely new windows.
No new download, GPU job or model-family promotion. Full WSL Python 864/864;
Mac 840 passed, 24 platform skips; native 13 passed, 20 platform skips.

**Previous: [warm device timeline](MISTRAL_WARM_SPAN.md) and [gate-driven stripes](MISTRAL_GATE_STRIPES.md).**
20 fresh full clients on GPU 0. During the 112.66 ms sampled forward, the
device did no visible work in 68.11 ms of host dots; observer +5.71% wire.
Even free whole-base recipients under the fixed FFN GPU payload leave 91.31
ms/token vs a 53.01 ms primary target in the new 4 GiB controls. On 14 real
block inputs, HQRA's gate-triggered 28/112 refinements recovered 32.84/34.57%
of the hidden error, vs a hindsight ceiling of 37.52/38.95%. No speed or NLL
claim. Next: fit a channel ordering offline on disjoint calibration, undo it
before down, test fresh histories against static equal-byte placement. Keep
Mistral, cross-family gate and budget definitions unchanged; no new download.

**Previous: [same-activation FFN and demand admission](MISTRAL_K_FFN_GRAPH.md).**
Both existing Mistral shards rehashed; no download. Two physical GPU 0 captures
matched full model scores exactly. In 32 isolated host clients native ready /
demand-retained / reread were 4.08 / 4.17 / 72.66 ms per warm block vs 2.49
ms split. Retention cut seven full sets of frame reads to one; max output error
8.29e-8. No full-client integration. Even deleting all 71.32 ms of measured host
dots alone leaves 54.49 ms/token vs the primary 51.28 ms target, all else fixed.
Next: a paired, overhead-controlled warm CPU/GPU timeline on the full client
before selecting any cross-operator change. 850 WSL tests; no active GPU job.

**Previous: [4 GiB control with nearest decoder payload](MISTRAL_K_LAYER_BUDGET.md).**
28 fresh requests on physical RTX 4090 GPU 0 across three separate studies.
[Cold prompt and upload](MISTRAL_K_PROMPT_CLOCK.md): expand/linear took
120/47 ms (2.29% of TTFT); direct verified-body upload lost 3.45% TTFT.
Do not promote either. In the final 12 clients HARP vs llama.cpp 14/10
GPU layers took 125.81/56.98/64.78 ms/token. Matching decoder weight
bytes more closely closed only 11.33% of the warm gap. All raw audits
reproduced on Mac. 844 WSL tests; no active GPU job or download. Native
Ubuntu unreachable. Next: same-weight, same-activation native FFN graph
with on-demand packet admission; do not change accuracy or assume a
hard total VRAM cap. No cross-family or publication decision.

**Previous: [Mistral offline enrollment and fresh cold requests](MISTRAL_K_ATTEST.md).**
Both existing source shards rehashed on WSL; no download. GPU 0: 16/16
internal clients; TTFT improved 17.97%/19.13% at 2/4 GiB. Warm p95
regressed 8.24% at 2 GiB, so only 4 GiB advanced. In eight fresh 4 GiB
clients HARP lost to llama.cpp: 7.187 vs 4.957 s TTFT, 118.32 vs 55.43
ms/token warm. Zero warm HARP guest process reads; the 80 host FFN dots
alone took 64.41 ms/token. No publication, default or family change. All
three reports reproduce on Mac; 838 WSL tests. No active GPU job. Next:
separate native expansion and matmul in the cold 16-token prefill from
other work before investing in a fused kernel.

**Previous: [cold staging versus verification on Mistral](MISTRAL_K_COPY_TRACE.md).**
On physical RTX 4090 GPU 0, 16/16 fresh traced/plain requests completed.
At 2/4 GiB, second host preparation took 0.421/0.649 s, only 5.52%/8.18%
of TTFT; blocking GPU upload took 0.294/0.296 s. No copy-only backend.
Initial authenticated body preparation took 2.532/2.558 s. The previously
selected 16 tail frames accounted for 1.38%/1.75% of measured TTFT, not
a measured shorter-prefix speedup. Exact scores, traffic, GPU KV and memory
matched. Both audits reproduced on Mac; 828 WSL tests. No active job or
download; Ubuntu SSH timed out. Next: isolate first-frame chunk attestation
with fully verified enrollment, explicit trust binding, setup cost and CRC;
do not change admission defaults or promote model families.

**Previous: [Mistral cold single-frame slice experiment](MISTRAL_K_SLAB.md).**
On RTX 4090 GPU 0, all 24 cold clients completed with exact scores and
unchanged projection bytes. At 2/4 GiB, overlapping read/hash beat the
same paced slices by 10.56%/10.51% but lost to whole-frame parallel SHA
by 1.05%/1.17% TTFT (only 1/4 wins per budget). No change to defaults,
external comparison or family promotion. Two existing Mistral shard
digests reverified; no download. Mac and WSL raw-data audits identical;
823 WSL tests passed. Next: profile second host copy versus blocking H2D
on the unchanged cold prefill before investing in a new transfer path.

**Previous: [2 GiB cold-to-48 replication with parallel authentication](MISTRAL_K_AUTH_CURVE.md).**
On RTX 4090 GPU 0, 16/16 fresh clients completed 48 selections on the
other two development texts, both histories and reversed orders. HARP /
unchanged llama.cpp: first 7.649 / 5.030 s; last 43.397 / 47.951 s;
eight paired wins, first and sustained crossing at tokens 17–21. Warm
760.60 / 913.21 ms (−16.71%). Every observed host peak within 2 GiB,
no swap. Full HARP causal replay passed and control verified 192/192.
Two new greedy texts rejected the history-draft screen (1 and 3 saved
out of 47 possible warm passes). No equal-total-VRAM or original W4
claim; no family promotion. WSL 815 tests, no new weights or live jobs.
Next: cold TTFT, bounded chunk overlap inside only the current demanded
frame; keep exact body/frame authentication and fail-closed admission.

**Previous: [Mistral on-demand quarter-row FFN split](MISTRAL_K_STRIPE.md).**
12 cold clients on WSL GPU 0, 4 GiB host/no swap, no new shards.
Warm CPU control / serial split / overlapped split: 125.00 / 198.46 /
172.14 ms. Overlap helped all four serial comparisons but lost all four
primary comparisons. The split costs 706,019,328 extra H2D weight bytes
per warm token, with zero guest reads. Same selections, within tolerance
over full logits, identical serial/overlap scores. No cache/default changes
or family promotion. Both audits match, WSL 808 tests passed, no live jobs.
Next: replicate the 2 GiB cold-to-48 crossing with the qualified parallel
verifier, the other two texts, and unchanged external control. Do not use
the old 30–32 token crossing as a measurement of the new verifier.

**Previous: [Mistral first-read authentication with native expansion fixed](MISTRAL_K_NATIVE_AUTH.md).**
On GPU 0, parallel SHA reduced TTFT by 17.62% / 17.67% vs serial at 2/4 GiB
(eight paired wins), without changing full scores, bytes or active GPU KV.
Fresh unchanged llama.cpp comparison: 2 GiB warm 776.30 vs 911.91 ms,
first 7.816 vs 5.278 s; one control exceeded measured RAM peak by 244 KiB.
4 GiB warm 130.71 vs 55.74 ms; RAM FFN dot time alone averaged 68.04 ms.
No external all-metrics win or equal-total-VRAM proof; native Ubuntu still
unreachable. WSL 804 tests; both audits identical on Mac. No live jobs or
new weights. Next: fixed one-quarter rows of real RAM FFNs to GPU on demand
with the remaining rows on CPU; isolate serial split vs overlap and all-CPU
on the same bytes. No family promotion or new long-request crossover claim.

**Previous: [actual cold-to-48 Mistral requests](MISTRAL_K_CURVE_48.md).**
WSL GPU 0, 2 GiB hard host / zero swap, same two texts, both free and common
histories, counterbalanced. All 16 fresh requests produced 48 selections.
HARP was slower at the first token (9.432 vs 5.021 s) and faster at the
last (45.138 vs 47.878 s in aggregate, 8/8 pairs). First and sustained
crossings coincided at token 30–32. Warm 759.68 vs 911.85 ms (−16.69%).
Full HARP no-KV score replay passed; control replay matched 192/192
choices. Not an original-quantizer, equal-total-VRAM, 4 GiB or publication
win. WSL 800/800; both audits reproduced on Mac. No new downloads or
live jobs. Next: hold native per-projection expansion fixed, test concurrent
first-read authentication alone vs serial, without cold lookahead. The 4 GiB
warm CPU bottleneck remains separate. Do not advance model families yet.

**Previous: [2 GiB replication on two other texts](MISTRAL_K_REPLICATION_2G.md).**
GPU 0, hard host/swap, unchanged HARP and llama.cpp: HARP won warm time in
8/8 pairs, 764.77 vs 891.55 ms/token (14.22%); TTFT 9.46 vs 5.01 s,
last of eight tokens 14.81 vs 11.25 s. No end-to-end or equal-VRAM claim.
[4 GiB FFN islands](MISTRAL_K_ISLAND.md) cut activation crossings 80→28
with matching choices but missed 10% warm speed; the 16-worker CPU-only
component also missed its gate. No promoted changes, new shards or live
jobs. WSL 792 tests passed. Next: actually measure arrival curves up to 48
tokens at 2 GiB (free and common histories, preserve early EOS); do not
infer a long-request win from eight tokens or advance to another family.

**Previous: [demand-sized staging](MISTRAL_K_STAGE_BUDGET.md).** Real GPU 0,
4 GiB hard host RAM/no swap. A smaller ring saved 87.375 MiB live GPU memory
without increasing either allocator peak. Retaining three 2.25 MiB attention
weights on first warm demand saved 17.12% mean latency (4/4 pairs), but raised
peak reserved memory by 2 MiB. Same full scores; no claim of total-VRAM parity.
[Shared gate/up](MISTRAL_K_FFN.md) and [zero spin](MISTRAL_K_WORKER_POLICY.md)
failed their speed gates. Fresh 4 GiB head-to-head: HARP 138.11 vs unchanged
llama.cpp 58.20 ms/token, TTFT 10.02 vs 5.03 s. Lost all four pairs.
RAM FFN dot averaged 66.77 ms alone, above the entire control time in
each pair. Next: target RAM FFN arithmetic and activation crossings together,
not more SSD caching in a zero-warm-read regime. No family promotion.
785 Linux tests passed; no new weights or pending runs.

**Previous: [Mistral first-token authentication and native projection expansion](MISTRAL_K_COLD.md).**
Same two requests, real model, single WSL RTX 4090, 2/4 GiB hard RAM,
zero swap, no new download. Cold decoder weights read 4,187,357,184 B
in 480 frames. Body + frame SHA cost 3.21 s in the serial first forward.
Parallel SHA alone reduced TTFT 17.0% / 15.8%. Concurrent SHA plus
mandatory-only prefill lookahead: 4/4 OOM at 2 GiB; 29.5% faster at
4 GiB. Never substitute the secondary arm for the failed primary.
Separate CUDA expansion of one demanded projection at a time saved
23.4% / 24.2% TTFT vs the same HARP path; all eight pairs, identical
full scores, traffic and KV. No whole-model materialization. Raw roots
`$r/kcold.Tj95k4`, `$r/kcoldtime.2uVCFv`, `$r/kexpand.8uVLIW`.
Fresh head-to-head against llama.cpp Q4_K_M: warm 779.66 vs 896.54
ms/token (2 GiB, four wins), 150.53 vs 56.55 (4 GiB, four losses).
TTFT 9.49 vs 4.95 s / 9.96 vs 4.73 s. Four identical Mac/WSL audit
digests; 775 Linux tests passed. No jobs remain. Next: isolate shared
input and computation for resident RAM gate/up FFNs at 4 GiB; keep the
validated cold GPU path fixed. No family promotion or total-VRAM claim.

**Previous: [Mistral equal-byte attention placement, QKV and RAM row ablations](MISTRAL_K_PLACEMENT.md).**
4 GiB/zero swap, GPU 0: grouping RAM attention inputs beat separate CPU
calls but lost to the old GPU dispatch. Native GGML RAM rows preserved
scores exactly and gained 5.40%, missing the 10% cutoff. Reassigning
the same 2,831,155,200 host / 1,354,235,904 GPU projection bytes to keep
attention on GPU cut weight H2D from 772,276,224 to 7,077,888 B/token;
207.91 → 161.10 ms, passed every-score tolerance and all four pairs.
Against hybrid b6000 Q4_K_M: 161.97 vs 57.95 ms/token; TTFT 13.04 vs
4.86 s. No equal-total-VRAM or publication win. No new model download.
36 fresh clients; four matching Mac/WSL audits; 768 passing Linux tests.
Next: isolate cold authentication costs without dropping integrity; the
4 GiB GPU/CPU path also still needs faster host FFN work. No jobs remain.

**Previous: [Mistral critical disk waits and two-job dense decode window](MISTRAL_K_STALL.md).**
At 2 GiB, the old consumer waited 429 ms/token for 58 authenticated disk
bundles (147 ms read, 279 ms verify/materialize, 4 ms other; rounded).
At 4 GiB warm reads and disk waits were zero. Two pending mandatory bundles
of this token, one disk worker: 876 → 774 ms/token against the same HARP
path, 4/4 wins and identical scores/bytes. Separate 2 GiB external comparison:
770 vs 890 ms/token against b6000 Q4_K_M, p95 821 vs 978, 4/4 wins;
1.916 vs 2.443 GB read/token. First token lost 12.35 vs 4.96 s. No
formal two-budget or total-client-VRAM win, no new family. WSL
`$r/kstall.PESyAx` and `$r/kwindow.Ofpsxu`, same Mac audit digests.
Next: group actual RAM attention inputs at 4 GiB and check every score;
investigate cold-frame authentication separately. No new downloads.

**Previous: [full Mistral packed vocabulary head and two-budget external clock](MISTRAL_K_HEAD.md).**
At unchanged host FFN placement the single-token head cut warm means by
10.12% (2 GiB) and 23.45% (4 GiB); both four-pair gates and full-score
parity passed. On two requests not used to select the host FFNs, the fixed
candidate vs hybrid llama.cpp Q4_K_M: 876 vs 908 ms/token at 2 GiB,
1.916 vs 2.443 GB read/token, only 3/4 pairs faster; 212 vs 56 ms at
4 GiB, essentially no warm reads on either side. TTFT lost at both.
No publication or family gate. WSL `$r/khead.gXcQiS`, Mac
`build/khead-gXcQiS`; 40 fresh clients, both audits match. Next: measure
the critical wait for verified SSD bundles at 2 GiB separately from warm
RAM attention transfers and CPU/GPU boundaries at 4 GiB. No jobs remain.

**Previous: [Mistral activation-only transfers for RAM-resident FFNs](MISTRAL_K_HOST.md).**
GPU 0, 4 GiB host, no swap, 55 of 224 warm projections computed on CPU.
FP32 preserved logits but lost speed; Q8 gained speed but failed full-score
parity. Two-term Q8 activation correction passed both on the same two
development requests: 356.65 → 287.02 ms/token, four of four wins and
zero out-of-tolerance logits. Weight H2D 2,831,155,200 → 772,276,224 B;
2,129,920 B activation H2D and 1,925,120 B D2H. Not a win against llama.cpp
or a new family gate. Separate real-weight/synthetic-input vocabulary-head
probe: 82.072 → 0.423 ms, **not** a model clock. Next: integrate that head
for single-token decode, keep prefill unchanged, then matched fresh requests
at 2/4 GiB. WSL `$r/khost.WOxUpQ` and `$r/khost-residual.k8RFej`;
matching offline audits. No jobs remaining.

**Previous: [Mistral packed transfers vs the real external token clock](MISTRAL_K_TRANSFER.md).**
Two staging slots preserved every score/byte and cut paired warm means
1090 → 933 ms (2 GiB) and 441 → 367 ms (4 GiB). A separate stream alone
did not beat same-stream staging. Private guest-cache-cold, same host
4 GiB/zero swap, physical GPU 0: 357 vs 56 ms/token versus llama.cpp hybrid
Q4_K_M; all four matching pairs lost. No equal-total-VRAM or cross-family
claim. WSL `$r/ktransfer.RIqH5J`, Mac `build/ktransfer-RIqH5J`; three
matching audit digests, 740 WSL tests. No jobs remaining. Next: test the
actual CPU cost of direct compressed FFN projection and activation-only
movement; faster copies alone leave 2.831 GB/token on PCIe at 4 GiB.

**Previous: [fresh Mistral requests, shared vs self-generated histories](MISTRAL_K_REQUESTS.md).**
GPU 0, two new WikiText-train and two Shakespeare windows; 16 prompt IDs,
eight selections, 24 masked packet clients. Exact scores across 2/4 GiB,
all 64 internal argmaxes equal. Conventional llama.cpp Q4_K_M: 31/32
common-history matches, four of four full eight-token free continuations
identical. On the single common disagreement original weights preferred
llama.cpp's choice; neither picked the text target. No new download.
56 warm steps/budget: 58 direct misses (1,916,223,488 B) per step at 2 GiB,
none at 4 GiB, but >2.83 GB H2D at either. WSL `$r/krequests.qsSTeu`,
Mac `build/krequests-qsSTeu`. No model-family promotion or cross-engine
speed verdict. Next: isolate warm RAM→GPU transfer on the actual projection
sizes; native total-client admission is still required for a system win.

**Previous: [Mistral K repeat verification and one-bundle lookahead](MISTRAL_K_VERIFY.md).**
GPU 0, 2 GiB host. The two SHA paths consumed 48% of the synchronized
warm clock. Same bytes and logits: parallel repeat witnesses cut normal
warm mean 3.062 → 1.553 s/token (first forward +4.5%); a separate matched
experiment overlapping just one required bundle cut 1.549 → 1.166.
Both passed their frozen gates. At 32 common-history positions, all logits
bit-identical; 31 warm steps averaged 1.064 / 0.394 s at 2 / 4 GiB.
Four Mac/WSL audits identical, 725 WSL tests passed. WSL
`$r/kverify.bt7zva`, Mac `build/kverify-bt7zva`. No new weights,
defaults, equal-total-client timing or external quality claims. Next:
freeze these research settings and test on independent requests with
own-history and common-history separated before any publication claim;
the native external-engine gate remains required (Ubuntu SSH unreachable).

**Previous: [direct K-plane single-token Mistral decode](MISTRAL_K_FUSED.md).**
Physical GPU 0 only, same authenticated codes, same file/H2D traffic.
New CUDA kernel vs matched FP32 expansion: mean 6.221 → 3.775 s/token
(2 GiB) and 3.597 → 1.010 (4 GiB). All eight pairs improved. All
224 projections were fused after prefill; independent full-history logits
agreed within 0.00001336 with the same argmax. No extra model weights.
WSL `$r/kgemv.r0GxGD`, Mac `build/kgemv-r0GxGD`. WSL 716/716 tests.
Separate 32-selection common history with extra RAM: 31/31 warm reads
zero at 4 GiB and exactly 1,916,223,488 bytes each at 2 GiB. Same logits
across budgets; 32/32 external argmax agreement on this prompt. Audit
hashes reproduced on Mac. Next: profile residual I/O, auth and H2D on
this fused path at 2 GiB before changing scheduling. Native SSH timed out.
This is a K-format mechanism control, not novel-quantizer or external
engine superiority, and WSL does not certify the total GPU client cap.

**Previous: [Mistral demand-filled projection cache](MISTRAL_K_CACHE.md).**
Same full codes and logits, same packed vocabulary, 16 fresh real GPU 0
requests under hard 2/4 GiB host limits. Adding 800 MiB to the GPU packet
budget lowered warm mean 8.530 → 6.225 / 4.569 → 3.600 s per token.
All eight paired requests improved. Separately, using spare RAM without
changing GPU slots eliminated all warm projection file reads at 4 GiB,
not H2D; at 2 GiB 1,916,223,488 B/token still came from files. All three
WSL/Mac receipts equal; 711 WSL tests passed. WSL `$r/kcache.lMHFcC`,
Mac `build/kcache-lMHFcC`. Next: fused packed decode to remove full FP32
projection expansion (74% of the synchronized 4 GiB warm diagnostic).
No equal-total-VRAM, native external-engine, or cross-family pass yet.

**Previous: [full K Mistral vocabulary memory result](MISTRAL_K_AUX_MEMORY.md).**
Physical GPU 0, no new weights. Exact same full codes, packed embeddings
and a tiled 32,000-class head: ready live PyTorch allocations 1,001.02 →
177.05 MiB, request peak 1,338.48 → 514.42 MiB. All four common-history
argmaxes matched; max packed/dense score difference 0.00000763. Old
WikiText/Shakespeare target regressions passed all 8,192 entries. No
equal-total-VRAM or speed claim. Two WSL/Mac audits identical; 706
tests passed on WSL. WSL `$r/krank.kP7yli`, Mac `build/krank-kP7yli`.
Next: reinvest released bytes in demand-filled full-prefix packet cache;
measure actual traffic and cost without extrapolating these four steps.
Native SSH still timed out. No cross-family promotion.

**Previous: [input-dependent rank-one correction](MISTRAL_K_RANK.md).**
With the same 16 truncated weights, training-only screen on fresh text
removed 23.79% of remaining V error but 4.76% of down error; both
positive, down missed the predeclared 5% gate. Do not promote or run a
language benchmark for that arm; the memory result above uses full K.

**Previous: [Mistral fractional residual fill screen](MISTRAL_K_FILL.md).**
Fixed the same 16 absent packets, compared the old fill, free half-step,
trained row offsets and full model on 4,096 new WikiText **train** targets.
Learned PPL 16.381 vs 16.420 baseline and 16.374 full; its upper
relative-PPL bound vs baseline is +0.090%, not below zero. Neither
candidate advances; no fresh confirmation or latency run. The measurable
extra 163,840 file / 81,920 H2D bytes do not buy a demonstrated language
gain. Probe: median local error removed by learned / oracle scalar
23.96 / 24.20% (V) and 21.54 / 21.70% (down); fitting a better scalar
is not the main headroom. WSL `$r/kfill.lJ4jcW`, Mac `build/kfill-lJ4jcW`;
both audit files match, GPU idle. Next: a training-only bound on a
different, input-dependent residual direction with an explicit byte
budget. Native Ubuntu SSH returned no route; cross-family gate still closed.

**Previous: [selective omission of Mistral K residual packets](MISTRAL_K_TAIL_SELECTION.md).**
GPU 0, no new downloads. Training-only selection of 16 final packets beat
its equal-byte complement on two fresh 4,096-target panels (PPL −8.98%
and −10.25%). Chosen vs full: +0.17% / +0.96% PPL. WikiText passed;
Shakespeare's one-sided 95% upper bounds vs full and external Q4_K_M
were +1.75% and +1.27%, both above 1%: **reject promotion**.
125,894,656 fewer aligned projection bytes per forward; not a timing or
physical-storage measurement. Missing packets physically excluded in
the workers. WSL `$r/ktail.q0eNje`; Mac `build/ktail-q0eNje`; audits
byte-identical, 696 tests passed on WSL, GPU idle. Do not reuse these
panels for tuning or run a deployment benchmark for this candidate.
Next: training-only test of missing-bit reconstruction, accounting for
all extra bytes; native equal-total-client system gate remains outstanding.

**Previous: [smaller progressive K-anchor development control](MISTRAL_K_ANCHOR.md).**
GPU 0 matched all 485 GGML FP32 matrix-prefix hashes, with only packed
planes visible. The full conventional anchor passed the two open language
panels at 4,187,357,184 aligned projection bytes per forward (23.53% below
HQRA). Truncating the last plane in 32 Q6_K projections traded another
6.01% for unacceptable +8.73% / +13.28% PPL vs llama.cpp. Do not promote
that arm. Both own- and common-history four-token decodes passed all
32,000-score checks and matched the external argmaxes. Mac/WSL audits
match, GPU idle. WSL `$r/kanchor.Zb7skB`; local `build/kanchor-Zb7skB`.
This is a control using **external** K codes, not a new quantizer victory;
no equal-VRAM latency or cross-family promotion. No new download.

**Previous: [Mistral private cold-file and live-client audit](ANCHOR_CLIENT_ADMISSION.md).**
12 developer requests, 160/160 predictions equal to independently archived
score argmaxes. No new model download. The 32-token Q4_K_M control at 4 GiB
read only 4,345,856 process bytes across all 31 warm intervals, versus
75,450,155,008 for HARP. Even perfect packet placement in the frozen HARP
pools cannot bridge that gap. Verified guest-page-cache cold start, not
physical SSD cold. All scopes had max events; 2 GiB long Q4 exceeded the
strict peak by 260 KiB. No speed or equal-VRAM verdict. WSL and Mac audits
match. WSL `$r/anchor-admit.FKCAXB`, local `build/anchor-admit-FKCAXB`.
Next: native MPS client/peak validation; any changed representation must
go through its own quality and systems gates. No cross-family promotion.

**Previous: [single-staging Mistral transfer overlap](ANCHOR_TRANSFER_FENCE.md).**
Compared with the four-worker authenticated blocking path, GPU 0 passed
8/8 development pairs: mean warm seconds/token 3.264 → 2.237 (2 GiB),
2.050 → 1.402 (4 GiB), at identical bytes and packet allocations.
32 own-history + 32 common-history emissions matched independent
full-vocabulary no-KV references. Isolated 197-copy control: 187.10 /
179.62 ms (blocking / queued). WSL and Mac audits identical; no GPU job left.
WSL `$r/anchor-fence.vFlEmh`, Mac `build/anchor-fence-vFlEmh`.
Freeze explicit `--auth-workers 4 --fenced-upload` for native-system
qualification, not a change of default or evidence against Q4_K_M.
Next: prove both actual native client PIDs' 2,560 MiB VRAM cap and
private cold-file admission before the sealed system run. Native Ubuntu
SSH still timed out; do not promote to classic Transformer or full MoE yet.

**Previous: [Mistral demand-read frame verification on GPU 0](ANCHOR_FRAME_AUTH.md).**
Frozen model/placement and byte plan unchanged. Eight of eight developer A/B
pairs passed; mean warm seconds/token 4.378 → 3.256 at 2 GiB, 2.840 → 2.027
at 4 GiB. All serial/parallel logits bit-identical; independently checked
38 × 32,000 scores against no-KV dense-expanded packet reference. Physical
GPU rejected a damaged residual before upload. Two original shards already
present in WSL, SHA-verified again. No download, no workers left running.
Code `59244d8`, WSL `$r/anchor-phase.FuXhGg`, Mac `build/anchor-phase-FuXhGg`.
Default still serial. Next: verified transfer overlap on developer inputs;
official cold/total-client-capped comparison requires native Linux.

**Previous: [matched Mistral token-clock qualification](ANCHOR_CLOCK.md).**
GPU 0 completed eight four-step and four 32-step real requests on a
development prompt, not the publication timing panels. Under the 2 GiB
host limit both engines' 32 shared-history choices agreed (15/32 match the
actual next token); free histories diverged on token four. All 128 long
emissions matched independent score replays. WSL/Mac audits match; no job
left running. Evidence: WSL `$r/anchor-wire.61eSaJ`, local `build/anchor-wire-61eSaJ`.
Full 768-pair/1,536-process schedule sealed but NOT run. Native-only MPS
probe rejects WSL; native Ubuntu 192.168.0.36 returned no route. Next:
native private cap/cold fixture qualification in the actual two clients;
no speed or cross-family gate has passed. Do not substitute WSL clock values.

**Previous: [demand-filled compressed GPU/RAM residency](ANCHOR_RESIDENCY.md).**
Same Mistral quality table, physical WSL GPU 0, two series of six fresh
processes, real 2/4 GiB RAM scopes, zero swap. All native logits byte-identical.
Warm direct packet reads fell 17.65% / 55.55% vs no cache; H2D fell 10.04%
at both budgets. Cold direct packet cost unchanged. One initial prefill
had 110,592 extra process read bytes; keep the strict first audit failure.
Reverse-order repeat passed 24/24, and all 36 warm steps across series matched
OS read accounting. Source-absent hit and residual fallback checks passed on GPU.
WSL `$r/anchor-resident.fYELsX`, local `build/anchor-resident-fYELsX`.
No benchmark running. Next: matched total-client VRAM + Q4_K_M timing gate;
native Ubuntu SSH timed out, WSL has no verified total-client cap. No promotion.

**Previous: [native HQRA full-model KV generation](ANCHOR_NATIVE_DECODE.md).**
GPU 0 completed source-isolated native generation under separate 2/4 GiB
RAM scopes (zero swap) with the blind-quality-winning table. No jobs to
restart. Four greedy IDs matched the original packet oracle; max full-vocab
logit error 0.000020981. Source shards were hidden from both native processes.
Uncached decode costs 5,475,663,872 direct file bytes and 5,343,543,296 H2D
bytes/step. WSL `$r/anchor-native.TVRyO7/isolated`, local `build/anchor-native-TVRyO7/isolated`.
Do not use the rejected preliminary records in the parent WSL directory.
Next: verified compressed residency at fixed budgets; equal 2,560 MiB client
GPU cap and production-Q4 latency gates still open; no cross-family promotion.

**Previous: [dense Mistral single-block signal and blind quality result](ANCHOR_BLOCK_SIGNAL.md).**
GPU 0 finished the 65-arm fit, ordinary-path training gate and independent
WikiText/Shakespeare confirmation with the exact llama.cpp Q4_K_M control.
Frozen donor 4 (W4), receiver 1 (W8), others W6: PPL 19.2130 / 20.0807
vs Q4_K_M 19.3467 / 20.4682. Both internal equal-byte and external
quality gates passed; no latency, equal-total-memory or physical SSD claim.
Same W6 file bill (5,475,663,872 B) and payload (5,343,543,296 B).
WSL `$r/anchor-causal.jtPIT7/confirmation`; Mac `build/anchor-causal-jtPIT7/confirmation`.
Audits match; no worker to restart. Next: the *same* policy in an HQRA
native decode path with resident KV, two enforced RAM/VRAM envelopes and
matched quality/TTFT/mean/p95 vs Q4. Do not promote to another model yet.

**Previous: [two-corpus dense Mistral allocation verdict](ANCHOR_ALLOCATION.md).**
GPU 0 finished all HARP arms and the hash-identical llama.cpp Q4_K_M control.
No job to restart. At the W6 file budget the selected plan reduced calibration
error by 23.31% but raised held-out perplexity vs W6 by 5.81% (WikiText) and
5.03% (Shakespeare); it lost to the iso-byte rotated placement on both.
W8 passed the external quality tolerance on both but read 32.67% more than W6.
Independent WSL/Mac audits match. Small evidence: `build/anchor-allocate-LRK8uR`;
WSL: `$r/anchor-allocate.LRK8uR`. Do not tune on these panels or promote the
allocation. Next: calibration-only end-to-end loss interventions on fresh training windows.

**Previous: [full dense Mistral RTN-anchored packets](MISTRAL_ANCHOR.md).**
WSL `$r/mistral-anchor.XdKuDc`: GPU 0 completed all five paths; no run to restart.
All 224 W4 matrices matched independent static RTN exactly. Against archived
Q4_K_M only W8 cleared the exploratory language gate; do not equate it with a
W4-cost win. Keep the original weights and authenticated packs in WSL.
Next: use separate calibration data to allocate optional residuals under a
fixed byte budget; two external text panels, native latency and hardware gates remain open.

**Finished: [dense Mistral WSL screen and full precision control](DENSE_GRAM_SCREEN.md).**
`$r/dense-mistral-goal.4mPGTo/model` contains the **two verified original
Mistral shards**. No additional download for this model. Original 32-layer
NLL replay on GPU 0 matched all 64 Ubuntu window losses. The first screen
stopped at a two-byte index difference; no jobs remain to be watched or
restarted. Keep `run1` as evidence. Complete diagnostics: `run2/result.json`,
`original.json`, `audit.json`, `rtn.json`. The later run did not relax
the byte gate. MSE improved on Q/K/V vs balanced HARP but not vs static
RTN, and exact container size failed. Next: investigate a different,
RTN-anchored progressive W4 representation; do not expand this rounding
rule. See [full external gates](CROSS_FAMILY_DECISION.md); classic dense
and full modern MoE validation are still outstanding.

**Completed: [token 29, fixed-input route × expert weights](MIXTRAL_TOKEN29.md).**
GPU 0, no new shards. Restoring only the BF16 expert IDs removed over 99.7% of
the outlier error on each frozen quantized input; BF16 FFN weights alone made it worse.
Two independent runs agreed byte-for-byte. The [upstream diagnostic](MIXTRAL_TOKEN29_ROUTE.md)
found that restoring block 0's output removed expert 3 in both arms, while restoring only
block 1's attention contribution did not. The [block-0 decomposition](MIXTRAL_TOKEN29_BLOCK0.md)
localized the route-changing signal to the MoE output: the same block-0 experts [6,2]
propagated the upstream attention difference in both arms. The [eight-cell expert test](MIXTRAL_TOKEN29_EXPERTS62.md)
isolated the raw block-0 E6 output: replacing it removed block-1 E3 in every paired
condition. The mixing pair altered scores but never removed E3 without replacing E6.
The [pre-sealed 768-position holdout](MIXTRAL_E6_HOLDOUT.md) repaired 19/212 vs 13/238
wrong block-1 sets (sustained V/O-W6 vs W6→W4), breaking two correct sets in each.
The [real E6-W6 residual experiment](MIXTRAL_E6_RESIDUAL.md) retained 4/17 and 1/11
of the matched-history oracle net gain; live histories gained 13 and 4 routes / 768.
Extra direct reads: 13,730,447,360 / 15,739,781,120 B at fixed cache, or 47,841,280 B
in either arm with 72 MiB more E6 GPU slots. No runtime default change.
The [equal-VRAM transfer](MIXTRAL_E6_EQUAL_BUDGET.md) retained both gains with an observed
1,280 MiB packet pool: donating 28 MiB of attention slack and 44 MiB from E3 reduced
total reads versus unchanged E6-W6 by 28.93% / 39.86%, still above the E6-W4 control.
The [untraced decode clocks](MIXTRAL_E6_DECODE_CLOCK.md) for the same two-block
path show 8.25% / 13.01% lower mean ms/token at equal cache budget on GPU 0:
both orders agree, p95 improves, but medians rise. Not a full-model latency claim.
The [disjoint 768-token clock replication](MIXTRAL_E6_CLOCK_REPLICATION.md) kept
the donor and quotas frozen: decode reads fell 53.94% / 62.53%, mean latency
16.79% / 22.85%, and p95 39.33% / 41.54%. Medians again rose. Eight GPU 0
passes, no new shard; WSL and Mac audits match. No runtime defaults changed.

**Completed: [five blocks on fresh text](MIXTRAL_DEPTH5.md).** Only shard 3 downloaded
and SHA-256 verified. WSL `depth-04.mfd6TV/evidence.sZbn4M`, GPU 0. The V/O switch
gap fell from 0.35977 at block 2 to 0.17478 at block 4 (paired change −0.18499,
95% interval −0.53864 to −0.00657; 8/8 negative). One text drives 96% of the
mean decrease; its token 29 has a persistent block-1 activation outlier in both quantized arms.
No additional SSD bytes saved in this retention setting. All dense, chain and packet
checks passed, audit/replay identical. Next: isolate the outlier using existing assets.

**Completed: [three-block Mixtral depth pilot](MIXTRAL_DEPTH_PILOT.md).** Only shard 2 was
downloaded (4,983,004,016 bytes; SHA-256 verified); physical GPU 0. Across eight paired
requests the mixed-minus-sustained W6 gap fell from 0.03445 to 0.01389: block 2 minus
block 0 −0.02056 (95% paired interval −0.02360 to −0.01749). Both policies' errors
relative to BF16 increased. All dense, activation-chain and packet checks passed;
audit/replay identical; no extrapolation beyond block 2. WSL: `depth-012.umUm6K/evidence.OoV4m5`.

**Completed on WSL GPU 0, 2026-11-29: [56-step fidelity result](MIXTRAL_LONG_DECODE_WSL_RESULT.md).**
All seven workers finished; the audit and offline replay are byte-identical.
Late minus early excess error for prefill W6 → decode W4 versus sustained V/O-W6
was +0.00216 (paired 95% interval −0.00523 to +0.00929). All three predeclared
pilot gates passed. The switch has a real late fidelity cost versus sustained W6;
there is no clear evidence of growing excess error within 56 steps. No change to
runtime defaults. Results, provenance and artifact locations are in the linked report.
For the older launch notes below, in WSL set `r="$HOME/harpq-wsl-preflight.LPsJWC"`.

The Windows/WSL2 host rebuilt
the eight-expert block from the official first shard only (4,892,809,584 B).
Both frozen hashes matched: `receipt.json`
`d5bb96f3f35d6da017624bf094fceccfd4899b536f9660117cf2d0e56982dd1b`
and `demand-set.json`
`015a29db4224bfff54d266e8405346d1dac76545132bd537e2303e31d99d5882`.
Runner `26cb6ca`, UUID-selected physical GPU 0, 596 portable tests passed.
BF16 and dense W4 completed the warm-up and eight 6+56 inputs. The initial
run stopped before trace W4: Windows reported 1% utilization, 386 MiB, then
later 0%. Keep this partial evidence; it is not a quality decision:
read `$r/harpq-wsl-horizon.PupYsG/workers.log` and
`$r/first-shard-rebuild.KTswJZ/job.log` (user unit
`harpq-horizon-ktswjz.service`). Only report fidelity after the two final
audits match. Mac launch evidence: `build/wsl-horizon-PupYsG/` (Git-ignored).

**Alternate four-4090 Windows host: [WSL2 runtime check](WSL4090_PREFLIGHT.md).**
This is a single-GPU functional check with generated packets, not the held-out
Mixtral run. Use an ext4 scratch directory and validate the chosen CUDA UUID.
The long-decode WSL entry point is now `scripts/mixtral_horizon_wsl.sh`.
Its runbook lists the asset layout, model-free probe, transfer check and real run.
The original single-card Linux protocol and its binary pin remain separate.

**Original Mac preregistration, before the WSL launch: [long decode output fidelity](MIXTRAL_LONG_DECODE.md).**
Fresh test rows, 6 + 56 steps, BF16 vs W4 / always V/O-W6 / prefill-only V/O-W6.
Frozen before GPU inference: protocol `9e8d222`, runner `f13e38b`, offline audit
`5af66ee`. CPU toy replay checks late drift and rejects a missing last packet.
The Ubuntu host was reported offline; no SSH, downloads or GPU results for
this experiment. When the user confirms it is on, transfer the local source
bundle, clone into a fresh directory, run `bash scripts/mixtral_horizon_linux.sh --run`,
and record audited quality gates in the study report before drawing conclusions.
Mac transfer artifact: `build/harpq-horizon-7b486c2.bundle` (standalone Git
bundle, runner revision `7b486c2188fba43a2be3953a487d94541f85baea`),
SHA-256 `dd2e07362f73f123f388eb3d7d135a37f6085a2cc3ac79dd65cea5441542cf5b`.
Verified by cloning from this exact bundle on Mac, enumerating its seven
workers offline, and passing all 589 Python tests again in the fresh clone.

**Finished: [prefill-only V/O with real GPU KV](MIXTRAL_PHASE_VO.md).**
Six new held-out requests, 6 prefill + 8 consecutive decode positions each;
first-shard block 0 only. Against always-high V/O, switching W6/W8 to W4
after prefill saved 2.61%/5.08% of decode direct reads and 2.56–2.94% /
5.17–5.39% of median block decode time across three rounds. For 48 decode
positions BF16 set misses rose 3→4 / 3→5; both passed the predeclared pilot
but block output error increased. Active KV history matched its expected
high/low segments bit-for-bit. W6→W4 remains a research candidate, not a
default. Ubuntu `harpq-phase-vo.3vDKBS`, audit `1ae0b36`; next validate
longer continuations and output fidelity, not just route agreement.

**Finished: [held-out V/O packet prefixes on the actual Mixtral first block](MIXTRAL_VO_PREFIX.md).**
RTX 4090, existing shard only. Across 48 new tested positions, top-2 set
mismatches versus BF16 were 10/6/1 for W4/VO6/VO8, all during prefill.
Extra total direct payload +5.78%/+6.35%; three untraced paired decode
median increases +2.77–3.25%/+6.46–8.16%. Both passed the frozen screen;
VO6 first by the byte tie-break, not a default, full-model speed or quality result.
Next: longer held-out decode with prefill-only vs always-on V/O, preserving
actual KV history. Ubuntu `harpq-vo-prefix.f31DHi`, evidence audit `336fe6c`.

**Finished: [why the first Mixtral router changes experts](MIXTRAL_ROUTER_CAUSES.md).**
Same first shard and 64 positions; true BF16 3+1 source versus observed JIT.
W2/W4/W6/W8 order-only swaps: 7/4/0/0; different expert sets: 39/21/13/7.
Per-position pairs and actual per-forward read unions are linked in the report.
Fixed-gate Q/K/V/O interventions reproduce all packed routes; restoring V+O source
weights in the W4 diagnostic leaves 5/64 set differences. Not a latency/quality
or deployable mixed-prefix result. Both independent RTX captures and audit replays
matched byte-for-byte. Ubuntu `harpq-mixtral-router.iZ0QLq`, audit `507d71d`.

**Finished: [wider pretrained block-0 panel](MIXTRAL_BLOCK0_PANEL.md).**
No download. Sixteen fixed four-position contexts from local WikiText-derived IDs,
new KV per context; all eight experts exercised at each prefix. At W2/W4/W6/W8,
64/64 ordered top-2 and all hidden/router/K/V elements passed the quantized
oracle. All 304,960 direct packet reads matched the dense per-forward plan;
zero synchronous pack bytes at every prefix. Raw BF16 route agreement was
18/39/51/57 out of 64, not quantized-path parity. Ubuntu
`harpq-mixtral-panel.eBSA4p`, executor `45c3991`, audit `1ad0da0`.
Same-source replay reproduced the report; legacy arrays 20/20 bit-exact.

**Finished: [pretrained Mixtral-8x7B block 0 on RTX 4090](MIXTRAL_PRETRAINED_BLOCK0.md).**
Only pinned shard 1/19 downloaded, no token used. At W2/W4/W6/W8,
all ordered top-2 decisions and hidden/router/KV matched the independent
quantized oracle. Demand-mode file proof: 19,456 aligned requests match the
dense routing plan and zero synchronous pack bytes. W6 decode selected 1 and 0;
expert direct bytes 287,047,680 vs 1,148,190,720 in the all-experts control.
Ubuntu `harpq-mixtral-first.aV9Pq2`, executor `9ac9779`, auditor `541f306`.
Next experiment can expand inputs on this shard without downloading others.
No statement about trained full-model generation, latency or language quality.

**Ubuntu prototype milestone:** the [two-model end-to-end receipt and replay](RTX_PROTOTYPE_MILESTONE.md)
uses shipped generation commands at `7871a31`. TinyLlama-1.1B and Mistral-7B
each generated four fresh W4 tokens with zero weight retention. All eight
matched independently reconstructed argmaxes from the archived dense logits.
No new checkpoint, no speed claim for these generations.

**Finished: [authenticated just-in-time expert packets and matched clocks](EXPERT_PACKET_AUTH.md).**
On the Ubuntu RTX 4090, cold W6 on full-size pretrained Mistral FFNs in
controlled top-2 routes: 574,095,360 → 0 synchronous pack-scan bytes;
110,724 table bytes instead. The exact same 2,592 direct reads, 421,186,176
weight H2D bytes and output hashes were preserved. In eight fresh untraced
workers against optimized whole-pack SHA, the first two block calls together
took median 1047.77 → 862.92 ms, 17.55–17.92% lower in all four pairs.
All-GPU-hit control: 62.32 → 62.34 ms. Miniature integrated decoder: 20/20
arrays exact. Wrong trust/base rejected, invalid residual fell back. Not
pretrained Mixtral or end-to-end speed. Default unchanged. Ubuntu root
`harpq-expert-packet-auth.a5Vzzl`, native `d0c0562`, trace `bdce4d1`,
clocks `eb14eb2`: 33/33 native, 566 portable tests. Reuse the proven
path for a real routed checkpoint when its source is available; do not
count another controlled fixture as an independent model.

**Finished: [fixed total expert retention, cross-task](MIXTRAL_RESIDENCY.md).**
Across 21,176,768 EOS-limited expert accesses, CPU and RTX counts agree
per request/layer. With 16/32 slots the mixed placement beats static
pins, but ties the previous-pair control twice and incurs 0.61% / 0.82%
more misses twice. Gate 0/4; do not deploy or retune on these archives.
Ubuntu `harpq-residency.wQHP9r`, source `ef02b1b`, 564 Python tests.
Next systems gate: isolate packet-on-demand authentication versus full
expert scans on the same cache/read path, without relaxing integrity.
Authentic local pretrained Mixtral numerics still need a scoped source shard.

**Finished: [complete Mixtral-Instruct generated-token routes](MIXTRAL_DECODE_ROUTES.md).**
21,334 public XSum/WMT16 rows, 32 layers, 16 positions. CPU and RTX 4090
agree at every position. Before EOS, two sessions per layer prevent
442,542 / 425,751 opens (5.89% / 6.14% of cold-inclusive serial opens).
Not speed or physical bytes. First-row/layer-zero physical W6 controls
both had **zero** incremental traffic savings; all 64 native outputs
passed dense parity. Ubuntu `harpq-decode-routes.qeKTeb`, source `beac5fc`,
561 Python tests. Next: test the layer-residency assumption under fixed
whole-model expert capacity across tasks. No original Instruct weights used.

**Finished: [partial pretrained Mixtral prefill trace and matched RTX clocks](MIXTRAL_CENSORED_TRACE.md).**
CPU/CUDA bounds agree on all 12,100 request–layer paths. At least 1,179 and
at most 1,007,391 of 1,524,600 transitions could avoid one open under serial
single-token replay; missing IDs preclude a rate estimate. An observed pair
and its reverse were replayed with the real-size W6 Mistral expert fixtures:
second-call medians 1702.0→899.9 ms, versus 893.0→889.2 ms in the negative
control. Only the first passed the predeclared four-pair gate. 32 native
outputs agreed with dense W6; no pretrained Mixtral latency/quality claim.
Ubuntu `harpq-guard-clock.StmrdF`, sources `ef0ed3c`/`8a89952`, 559 portable
tests. Next: complete per-token generated routes (not prefill) for prevalence;
separately isolate session-open verification before attributing the clocks to I/O.

**Earlier: [native single-token Mixtral session guard](MIXTRAL_SESSION_GUARD.md).**
Opt-in `run_mixtral_block.py stream --protect-current` keeps the current top-2
sessions and leaves multi-token prefill alone. Four-prefix full miniature
decoder outputs, decisions and KV were unchanged. On controlled, full-size
W6 Mistral FFNs, session opens fell 8→6. Zero cache saved no packet traffic;
GPU retention saved 25% direct weight reads and H2D, host RAM saved 25% reads
and no H2D. Six workers, 30 vectors, independent dense max error 2.61e-8.
Not pretrained Mixtral, not natural prevalence or a latency claim. The
56/784 transition test identifies exactly what to count on a real top-2 trace.
Ubuntu `harpq-protect-experts.erFL2L`; final receipt and replay in report.

**Finished: [trained MoE routing replay and measured transfer probe](MOE_ROUTE_REPLAY.md).**
Ubuntu `harpq-router-replay.G4AKZf`; external Sage-A1.5 decode trace, not
a local Sage or Mixtral model run. 5,120 tokens across 40 layers: protecting
this token's resident experts cut modeled H2D admissions 13.72% / 4.46%.
A separate cold physical SSD→RAM→RTX 4090 replay of 32 positions used
synthetic W4 packets at the published expert shape. H2D bytes fell 4.08% /
2.17%, direct reads 3.61% / 1.94%; all four runs reproduced exact bytes.
CPU and CUDA independently agree on all full-trace counts. 552 Python
tests passed on both hosts. Native decoder integration and trained Mixtral
quality/latency remain open; do not conflate these measures.

**Finished: [equal-packet fourth-stage row selection on pretrained Mistral-7B](ROW_REFINEMENT.md).**
On the Ubuntu RTX 4090 all 32 layers favored token-adaptive rows, but the
held-out reduction in missing local correction energy was only 0.4373 percentage
points (paired 95% interval 0.4250–0.4494); the frozen minimum was 1.00.
Do not implement or retune this selector. Both arms bought the same 16/32
groups per token; four adjacent positions needed 24.78 distinct groups on
average for the adaptive arm. These are index prices, not SSD measurements.
All 4,096 reference score vectors reproduced exactly. Source `9ab410d`,
audit `6d6c993`, Ubuntu `harpq-row-refine.ZJrT6T`: finished, no model download,
547 Python tests passed on both hosts. The streaming runtime is unchanged;
pretrained MoE routing remains a separate experiment.

**Finished: [joint-budget Mistral history verification](JOINT_HISTORY.md).**
Ubuntu `harpq-second-ram.FS0bDq`, runtime `6afab5a`, eight controls
`a1574c5`, traffic and dense oracle `a1891a9`, four natural runs `6751498`.
Same second-stage RAM and GPU KV on both arms. Repeat: 4/4 proposals accepted,
seven to three decode passes at both host caps. Short plain prompt: zero
proposals. Both matched independent quantized dense decisions. The two
prospectively fixed 2 GiB natural requests each emitted 16 tokens and made
no proposals. Exactly 87,347,404,800 total decode SSD bytes in either arm:
no-go for expanding this specific timing study. A separate batch of fully
causal dense W4 forwards reproduced 32/32 natural IDs, source `df0b568`
(543 Python tests on both hosts). All study units are terminal. Do not rerun the failed
environment-only launchers; committed receipts and fresh-output commands in report.
The new [Mixtral top-2 union cost](MIXTRAL_CHECKPOINT_BLOCK.md#dört-konumu-gruplayınca-kaç-uzman-okunur)
is a metadata-only shape result, not pretrained execution. At zero weight
retention four positions span two to eight distinct experts. Measure that
union with a real router before assuming the dense grouping benefit transfers.

**Finished: [retaining the second stage in spare host RAM, Mistral-7B](SECOND_STAGE_RAM.md#rtx-4090-sonucu).**
Ubuntu `harpq-second-ram.FS0bDq`: native `5195370` (33/33 tests, no skips),
isolated fixed-input panel `eb964bf`, public CLI and text panel `2392e07`.
Both finished: 8 native trials and 8 cold four-token requests. Under the
4 GiB host / 2.5 GiB GPU cap, spare RAM served 1,360 additional packets
per warm step, avoiding 329.42 MiB of actual reads (8.53% including row and
head), with 327.52 MiB more occupied RAM and identical H2D and scores.
At 2 GiB there was no read benefit. Wide: first token 1.54–1.68% slower,
warm median interval 1.17–1.32% shorter, four-token finish just 0.23–0.37%
earlier. One prompt, two pairs; keep the feature opt-in. Next bottleneck is
bytes per emitted token, not merely where the same bytes wait. No model download.
Replay digests and commands are in the linked report; the original interrupted
supervisor run is preserved separately and never counted.

**Earlier: [live Mistral-7B precision redistribution](MISTRAL_MLP_STREAM.md).**
Ubuntu `harpq-mlp-stream.bm5eL6/study`, source `2b65ef1`: 8 isolated
native runs (2/4 GiB, AB/BA). 10 positions × 32,000 logits per run; all
match independent references, no fallback. At 4 GiB warm, 10 MiB less
aligned projection I/O and 30 KiB less projection H2D on each paired
forward; tight unchanged. Separately, the 4,096-label quality experiment
is [reported here](MISTRAL_MLP_CONFIRM.md); never equate either test with
beating GGUF or proving sustained serving speed.
The public CLI opt-in is also confirmed (source `72c0250`): two fresh
four-token requests, one per envelope, both reconstructed independently
without native kernels or cached KV; text proof `677b7cda05f7fabca14d23b62c3a4048e1abdbe9576066cc733fc9e98e7e1d94`.
All units have finished. The subsequent
[index-only RAM headroom check](COMPACT_RAM.md#sonraki-deney-boş-kalmış-ayrılmış-ram)
matched the measured base occupancy in all eight trials. The new experiment
above confirms the former index-only prediction without changing this baseline.

**Finished, rejected:** [warp table results](RESIDENT_W4_TABLE.md). 0/6 cells
passed; no runtime switch retained. Ubuntu `harpq-w4-table.Te4OOy/study`,
source `219a72e`, 33/33 native tests (no skips). Replay the existing
three traces with `audit_resident_w4.py --lane-table`. Do not rerun
to replace unmatched clocks. The original direct wide kernel is unchanged.

**Mistral tail prevalence and MLP intervention:** [protocol and counts](MISTRAL_TAIL.md).
Ubuntu `harpq-mistral-tail.gIkjfU`. On 4,096 identical teacher-forced
targets the fixed W4→W6 history selected an original-rank ≥1,000 token
67 times; 16 were ID 21984, always after newline. No ID filtering. Tail
receipt `8186787dc5214da2e1ddb92a0da1c871a93ada9b4c3f635befc84b3b690bc786`.
Factorial source `9397330`, finished unit `harpq-mlp-factor-gikjfu`.
Two histories × 11 interventions: down alone sufficient on both; shifting
one stage from gate to up restored original top-1 on both, opposite did not.
All five controls passed; independent check of both score files reproduced
all final ranks, gaps and picks. Mirrored `build/mistral-factor-gikjfu.json`
SHA-256 `dc93ca71329c0c0752c58fa38c4371212d00d80335bdb1c5b7c22de4d4268c28`.

**Finished: [train-only MLP budget screen](MISTRAL_MLP_BUDGET.md)**, preregistered
source `f34a8bc`, same private Ubuntu root, unit `harpq-mlp-budget-verified-gikjfu`.
The earlier unit without `verified` exited at the build hash check before
producing scores: pass the packet root's `study` child, not its parent.
Independent `budget-proof.json` agrees: down PPL 20.295 vs 20.901, severe
events 20 vs 33, original top-1 matches 1657 vs 1672. Not a runtime
or publication result. The [prospective holdout](MISTRAL_MLP_CONFIRM.md)
has 64 new windows and no scores at freeze. Ubuntu `harpq-mlp-confirm.X9PiWh`;
`inputs/protocol.json` SHA-256
`695f24cec5dfe914646f973e2b51948258c48762d2e360e0fb29e9a1c4a5f32c`.
Scoring source `fd2f9cb`, Ubuntu unit `harpq-mlp-confirm-x9piwh`;
522 Python tests + smoke and goldens passed before launch. Check
`scores/summary.json`, both ggml reports and three full-vocabulary score
files. **Completed:** independent verifier `b669f11` reproduced the
4,096-target decision: 22.9751 → 22.4904 PPL, severe errors 65 → 46,
ggml Q4_K_M 18.7411. No superiority over the external control. Summary
`c159ef7df74ec8db5779350ec068570096dd95a7f7b2003e8f35ea8276c7dd86`;
proof `0c798f001be9d570b08ae23205119f2ab93c8c063cfa2ebb470a9d65bb9d5bd8`.
Native transfer is a separate experiment: [two-budget streaming protocol](MISTRAL_MLP_STREAM.md).
For future source snapshots use full bundles (~2 MiB) and check
`git fsck --connectivity-only`; chaining shared clones reached Git's alternate
depth limit. Te4OOy's self-contained `independent` checkout passed 519 tests.

**Finished: shared Mistral outlier.** [Fixed-history intervention](MISTRAL_SPIKE.md)
source `142b693`, Ubuntu `/home/ilkergalipatak/harpq-mistral-spike.A8lI7e`,
unit exited successfully. Quantized MLP alone reproduced the spike; quantized
attention alone did not. Both 40-position controls passed; all four outputs
independently rechecked. See `build/mistral-spike-a8li7e.json` (SHA-256
`82054e35ceee284fc0f175946203c0d6670f71cae5d2a9e5505c213bf8c75dd4`).
This is one history, not a new default or a corpus-wide finding.

**Finished: sustained packet timing.** [Full pairs and frozen protocol](PACKET_KERNEL_32.md#sonuç-16-soğuk-mistral-7b-süreci).
Ubuntu study `/home/ilkergalipatak/harpq-sustained-packet.ebxxF5`, timed
source `b15f5e7`, unit `harpq-sustained-packet-ebxxf5.service`. It writes
`panel/case-*/{tokens.jsonl,model.json,scope.json}`. Never rerun a trial
to replace its outcome or launch another GPU workload alongside this unit.
Independent verifier `54f4071` consumed all 16: 32 outputs each, identical
scores and transfers within each prompt/budget. All four pairs in every
latency cell exceeded 5%; last-token reduction 6.26–7.30% at 2 GiB and
6.79–7.55% at 4 GiB, versus generic HARP-Q only. Raw audit mirrored at
`build/packet-clock-ebxxf5-audit.json`, SHA-256
`074b88f6d5f5b21fa401022e53b487114a426e8a0e6aa21aba6c65dd970b13e2`.
Independent, untimed dense verification passed all 4 trajectories:
246 full-vocabulary positions, 128/128 greedy IDs; worst absolute logit
error 3.96e-5. `dense/summary.json` SHA-256
`f96366ad950e320b39d1b066b1070254a376c740ceb8cdc0ab00a0a1f232df2e`.
This replay uses quantized weights, not the original checkpoint.

**Finished: resident W4 candidate and trained witness.** [RTX results and reproduction](RESIDENT_W4_WIDE.md).
Ubuntu private root `/home/ilkergalipatak/harpq-wide-w4.dsYivM`;
`study/ctest.log`: 33/33 native passed, no skips. Matched ggml b6000:
only rotating 14336×4096 passed the 85% gate (median 99.74%, six matched
orders). Four cells below, square/hot inconclusive on clocks. Not a general
W4 pass or an SSD-path speedup. The separate trained q/up/down witness passed
all prefixes, with dispatch verified in independent traces, no download.
Receipts mirrored as `build/resident-wide-dsyivm-{audit,trained}.json`.

**Finished: original Mistral on four sustained histories.** Language report
`404197d807e52710402ae591c1bc966eab7b618e3b32ab782323563ea80c1b11`.
In the 4 GiB database history, output #6 is `GroupLayout` (ID 21984),
rank 11,314 under the original. The low-budget trace on the very same
history still ranked it second behind newline. Do not pool divergent histories.
Output at `harpq-sustained-packet.ebxxF5/language.json`, with independent
score files in `language/`. The two prompt losses use identical labels;
free-response distributions must not be paired past the first different ID.

**Finished: [real streamed packet CUDA gate](PACKET_KERNEL.md#rtx-4090-sonucu).**
Ubuntu `harpq-packet-kernel.Tj09tB`, timed source `a83c618`, separate
copy referee `669df08`, extra canonical fault witness `ab2d636`. Both builds 33/33 native tests; 12 full Mistral
runs, all logits bit-identical to their validated controls. Warm-device
packet time fell 65.36–65.44%; unprofiled warm token intervals fell
5.90–5.95% at 2 GiB, 6.57–6.64% at 4 GiB. The physical H2D ledger and
canonical late-fault rollback passed. These comparisons are against the
generic HARP-Q path, not stock GGUF. Small Mac evidence mirrors:
`build/packet-kernel-tj09tb-{audit,traffic,rollback,tiny}.json`; remote artifacts
and hashes in the linked document. Do not rerun the completed timed panel.
The canonical library is opt-in; a sustained prompt panel and the separate
resident W4 comparison remain open. Same candidate library: two real
TinyLlama four-token requests matched the independent quantized reference (8/8);
zero eligible canonical chunks; the original FP32 continuation differed on
the second prompt. This series and all its follow-up waiters are finished.
Next latency check: use the two already frozen prompts in ROW_CLOCK.md, EOS
or 32 new tokens, same streamed-head 1152 MiB GPU packet cache, two host
envelopes, unprofiled A/B and B/A, independent cold processes. Compare
only equal emitted IDs and precision/traffic histories within each pair.
Do not reuse the old resident-head timing panel as the generic control.

**Finished: direct output head in real generation.** [RTX evidence, exact
limits and reproduction](OUTPUT_HEAD.md#gerçek-üretim-üç-kaynağın-ortak-okuma-tavanı).
All four cold processes passed, source `d95a056`: streamed head vs equal-precision
resident FP32, 7×32000 logits per host cap, max abs 1.72e-5; 497.16 MiB lower
peak PyTorch allocation. A required 250 MiB additional SSD/H2D per forward.
Ubuntu `harpq-stream-head.ZCt1D2/panel/audit.json`; mirrored in
`build/row-clock-psnrkq/stream-head-audit.json`. The two extra CLI traces in
`trace/` are completed; do not relaunch waiters.

**The 448 MiB reinvestment and its independent dense replay also finished.**
[Equal actual 4 GiB caps, all traffic and scores](OUTPUT_HEAD.md#448-mibı-ağırlık-önbelleğine-geri-verme).
Source `ecc39cc`, data in `harpq-stream-head.ZCt1D2/reinvest-ecc39cc/panel`;
small SHA-verified mirrors `build/row-clock-psnrkq/head-reinvest-{audit,dense}.json`.
2 GiB: 18→23 warm W6 layers; 4 GiB: same 32 layers, 238.03 MiB less warm
H2D vs the 704 MiB streamed-head lane. Against the resident head we still
lose five cold W6 layers at both caps. Max errors in the two independent
replays 1.72e-5 and 1.53e-5. No GPU experiments pending in this series.
Its single-stage packet kernel follow-up is now verified above. The head
placement result itself is not a general speedup or evidence for a trained MoE.

**All four studies below have finished.** Do not relaunch their waiters.
The output-head result is [bit-exact BF16, not general FP16](OUTPUT_HEAD.md#ubuntu-gerçek-ağırlıkta-kayıpsızlık-doğrulandı):
131,072,000 values checked by the independent reader. `head.safetensors`
and the externally pinned per-slab table remain in
`harpq-row-clock.psnrkq/head-exact-7989b39`; only the small proof is mirrored in
`build/row-clock-psnrkq/head-proof.json`. This earlier seal is the source
used by the now-tested opt-in streaming path above.
On this host `doctor --native-build /home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda`
reported device visible, ready-to-run, benchmarks_executed=false.

**Verified four-token layer admission:** both capped cold Mistral processes
at `c428a1b` and an independent dense replay passed. [Exact layers, bytes
and logits](LAYER_SPREAD.md#gerçek-model-sonucu). The 2 GiB trajectory
was 8→23 W6 blocks; 4 GiB was 8→32. SHA-bound GPU and dense scores in
`layer-spread-c428a1b/panel`; its `audit.json` is mirrored as
`build/row-clock-psnrkq/spread-audit.json`. No need to launch these units again.

[Production W4 measurement completed](RESIDENT_W4.md#rtx-4090-sonucu-85-kapısı-geçmedi).
Use Ubuntu `harpq-row-clock.psnrkq/w4-next-job/repair-b4738f8/panel/audit.json`
or Mac `build/row-clock-psnrkq/w4-audit.json`. Do not retry the first
shape or the old importer waiters. GPU outputs exact, six conditions,
relative multiply throughput medians 0.0345–0.1200×; no 0.85 pass, 28/36
matched-clock pairs. The layer study started under invocation
`2b7d9e14929c4d3fa1c246025ed94914` after the new audit. Old Mac waiter
`38381` exited before copying anything. The head-export waiter still
follows this same layer unit and checks for its complete numerical audit.

[Sustained row-placement result](ROW_CLOCK.md#rtx-4090-sonucu):
16/16 cold RTX 4090 runs, 512 generated tokens. Paired median reductions
in first / last / typical subsequent-token time: 5.43/5.67/5.72% at
2 GiB (all pass), 4.05/3.59/3.48% at 4 GiB (below the 5% gate).
Both placements gave identical logits within each prompt/envelope.
Audited JSON in `harpq-row-clock.psnrkq/audit.json` and Mac mirror
`build/row-clock-psnrkq/audit.json`, SHA-256 `4fb21899f38747c8fffcaf4ac55948f124784eb104e9e660809be960b95cea9d`.
Do not restart the completed panel. The static W4 job launched, invocation
`e4b63b5bf4374af3b8e29761de27582c`; inspect its real study below.

[Exact tiled output head](OUTPUT_HEAD.md): source `7989b39`, 479 Mac tests.
Mac-side waiter `45418` runs the offline seal + independent safetensors/Torch
bit comparison only after the layer-spread study succeeds. Expected host
subdirectory `head-exact-7989b39`; an optional 250 MiB weight stays on Ubuntu.
Only `proof.json` establishes real weight equality, not model output parity.

[Layer-selective residual admission](LAYER_SPREAD.md), opt-in source
`b4afcfc`. Public single-request generator: `--spread-w6-layers` with
the joint read cap. Native 4-token validation and independent position-
and layer-aware dense replay must run **after** the two clock-related
units and the resident-W4 experiment; never alongside a timed GPU worker.
Use the existing repaired package and row index, not new model weights.
Frozen runner `c428a1b`; 474 Mac reference tests plus smoke/goldens passed.
Mac native CPU: 13 passed, 20 explicit Linux/CUDA skips. Mac terminal
session `38381` will transfer its 28 KiB source-only bundle only after the
resident-W4 audit exists and its unit is inactive. Expected Ubuntu sibling
`layer-spread-c428a1b`, unit `harpq-layer-spread-psnrkq.service`. Check
`cpu.log`, `job.log`, both `panel/h*/run.json` and `panel/audit.json`.
Do not conflate this waiting state with GPU verification of layer spread.

The portable `doctor` previously declared NVIDIA tests unavailable even on
the Ubuntu machine. Source `27fae4d` separates device visibility, explicit
native build inspection and actually executing benchmarks. `--native-build`
is read-only. This correction is not needed to reproduce frozen experiments.

[Production static W4 comparison](RESIDENT_W4.md): source `2ff7a29`
is prepared locally. The Mistral clock panel retains sole GPU use until
it and its CPU audit have terminated successfully. A Mac-side SSH waiter
(terminal session `49216`) checks both units, the panel audit and the
464-test Ubuntu log before transferring the small source-only Git bundle.
Only then should `harpq-matched-w4-psnrkq.service` exist. Expected
Ubuntu directory under `harpq-row-clock.psnrkq`: `w4-next-job`
(`job.log`, `study/audit.json`, per-shape stdout and CUDA traces).
Check the waiter and the actual unit before taking any recovery action.
A queued command or CPU fixture is not a measured W4 throughput ratio.

[Sustained row-placement clocks](ROW_CLOCK.md), Ubuntu study
`/home/ilkergalipatak/harpq-row-clock.psnrkq`. Frozen timed source
`d2e0124` in `src`; independent CPU auditor `c1fe8d6` in `referee`.
The timer is in the parent of a fresh offline model process. Do not
substitute the four-token pilot or service runtime for token latency.
The 16 cold comparisons run serially under the user unit
`harpq-row-clock-psnrkq.service` (invocation
`c73f5607906346a4a5a87c424a0bce71`), followed by
`harpq-row-referee-psnrkq.service` (invocation
`17f9b7d85c184d76bb21d573be0aa5d1`). Reconnect to those units and
inspect `panel.log`, `panel/case-*/scope.json`, `audit.log`, `audit.json`
and `audit-tests.log`. A collected unit alone is not proof of success.
Do not restart, discard a slow condition, or launch another GPU client
on the timed host. Publish the comparison only after all pairs validate.

[Joint input-row + projection read admission](JOINT_ROW_BUDGET.md):
Ubuntu RTX study `/home/ilkergalipatak/harpq-joint-rows.rnx0Ba`.
Single-request CLI `db6a96c`, two cold no-swap envelopes `2fb7b32`.
Already includes input alignment in the cap before native dispatch; no
change to default/fixed-prefix paths. At matched precision, subsequent
one-token forward reads fell 10.71% (2 GiB host) / 6.23% (4 GiB host).
This is less I/O, not evidence of lower latency or improved perplexity.

[Mistral input rows on demand](ROW_EMBEDDING.md): study
`/home/ilkergalipatak/harpq-row-input.wKQkSs`. The three capped RTX workers
at `ed75e55` retain their original scores; audit at `5423204` against the
unchanged dense oracle. Redistributing 448 MiB of the freed 500 MiB to
projection packets cut warm aligned reads by 332.5 MiB at identical W4
scores. The original user CLI at `dfc5ef3` was opt-in and fixed-prefix only.

[Matched direct I/O vs fio](EXTENT_SERVICE.md): the real W6 Mistral extent
geometry passed the 75% threshold in all four pairs. Ubuntu source
`64dc8cc`, study `harpq-expert-source.xj8Q1m/extent-src`; raw
jobs and audited report in sibling `service`. No change to model defaults.

The offline [single-export MoE check](MOE_EXPERT_BUDGET.md#tek-pakette-kaynak--sabit-prefix--bütçe-denetimi)
ran on the RTX 4090 at `4a1c18a`, study `harpq-expert-source.xj8Q1m`.
All 446 Python tests passed on Mac and Ubuntu; the four adaptive arms
reproduced the reduced fixture, with no new checkpoint or model-quality claim.

**Current tested user path:** [budget-aware history verification and command](HISTORY_VERIFY32.md).
Source `741d729`, Ubuntu study subdirectory `budget-history-cli-src`. All
four actual CLI processes and the 441-test CPU suite passed; receipt
`budget-history-cli/audit.json`. Both supported packet-cache splits
produced the same eight IDs as their serial control with 7 → 3 decode
passes on the positive control. No default behavior changed. See below
for the independent cold, memory-capped comparison, not a CLI timing claim.

[Linux kabul durumu ve gerçek SSD okuması](LINUX_ACCEPTANCE.md): hangi
eşiklerin ölçüldüğü, hangilerinin açık olduğu ve 32 eski Mistral sürecinin
açılış dahil okuma denetimi. Kör çalışmanın sonuçlarından bağımsızdır.

The serial pinned-H2D control in that ledger is frozen at `85e5ff2`.
Ubuntu study subdirectory `h2d-control-src`, service
`harpq-serialh2d-c4ri7z.service` (invocation
`a40013954807446aad2b48ad10fac112`) completed all three device replays.
The historical one-slot stream achieved 99.17–99.28% of the matched
isolated H2D rate. See `serial-h2d.log` and `serial-h2d/result.json`.
The four-slot extent route still lacks its own matched control.

## 2026-11-26: blind Mistral-7B panel on the RTX 4090

All 36 cold timed scopes finished successfully. See the [two-budget timing
and traffic table](BLIND_DENSE.md#rtx-4090-36-soğuk-üretimin-tamamlanmış-zamanlaması),
the [192-target quality decision](BLIND_DENSE.md#aynı-192-gerçek-devam-tokenında-kalite)
and [protocol, input pins and read-only status commands](BLIND_DENSE.md#ubuntu-kaydı). Ubuntu study
root: `/home/ilkergalipatak/harpq-blind.C4RI7z`. The freeze (`fad43f1`,
`src`) preceded all model output; `de42c45` (`timed-src`) owns the 36
cold observations; `4e6a125` (`proof-src`) independently audits timing
and scores and runs regression tests **after** timing. The two user
services survive an SSH disconnect. Do not start a second model job,
replace a failed observation or rerun the driver against these fixtures.
No new checkpoint, download or credential is required.

Final reports: `proof/timing.json` and `proof/quality.json` (hashes in
the protocol). Both memory caps passed independent trajectory replay
and the two HARP-Q history-verification latency gates; neither beat
hybrid Q4_K_M on quality or latency. Ubuntu proof: 420 Python tests,
33/33 native tests with CUDA and direct I/O, no skips.

The requested [TinyLlama-1.1B four-token comparison](HISTORY_VERIFY32.md#tinyllama-11b-dört-gerçek-token-ve-iki-ayrı-referans)
is already complete on all 22 layers. Both prompts matched the packed
dense reference (8/8); only one full response matched original FP32.
The two reference report digests were rechecked on the Ubuntu host.

[Per-expert byte admission](MOE_EXPERT_BUDGET.md) has its own frozen
fixture protocol (`3b2fce4`) and two independent executors (`e4cdfed`,
`expert-budget-src` in the blind study root). The native and exhaustive
dense checks passed in `expert-budget/audit.json`: one of four choices
changed, at identical actual expert read/H2D bytes. Tight-budget hidden
error decreased about 1% relative; roomy was unchanged. This is evidence
about a synthetic block, not trained Mixtral or language quality.

[Transport-only lower bounds](DENSE_LINK_FLOOR.md): the completed previous
12-run Mistral comparison was independently read on Ubuntu with
`link-src` at `61b0334`. `four-token-links.json` in the study root
binds that comparison to the single-NVMe ext4 pack layout and GPU link.
At 4 GiB the W6 warm floor is 506.00 ms versus Q4's 43.21–43.38 ms;
the four-token cold floor does **not** exclude Q4. Phase-specific result,
not an attained speed. At the audited blind common horizons, 4 GiB
**does** exclude Q4 on cold completion with today's traffic in all six
requests (`blind-links.json`); 2 GiB does not.

## 2026-11-26: single-request confirmation and routed packet authentication

Main Ubuntu evidence root: `/home/ilkergalipatak/harpq-confirm8.CatXKn`.
The [Mistral protocol and results](CONFIRM_EIGHT.md) use the existing
repaired 7B weights; no model download. The 16 timed jobs belong to source
`53b272e` (`src`). The separate checks run from standalone `proof-src`
at `ea89367`. Keep the original `verify32-r*-*-A` files, do not rerun a
started timing sample to repair an auditor. The original FP32 continuation
and FP32 scores on the quantized history are different controls.
16/16 finished with no OOM. Serial vs verified: 951.48 → 852.96 s summed
completion (−10.35%), worst regression +0.55%, 248 → 218 decode passes,
97.65 GB less aligned weight I/O and 103.22 GB less weight H2D. All 256
tokens and 376/376 score argmaxes agreed; three requests saved no passes.
All three registered gates passed on these eight previously screened prompts.
This does not supersede the faster conventional controls or establish a
quality improvement over the original model.
Independent dense W4 reproduced 376/376 decisions. On the W4 histories,
the original checkpoint chose the same next token 213/256 times; all eight
free responses diverged. Original-history offline opportunity 22/248, not a
timed original-model speedup.

The [MoE fixture study](MOE_DEMAND_OPEN.md) runs separately after timing,
on `moe-src` at `7d6392f`. Do not substitute this reduced synthetic block
for a trained Mixtral model. Its private package copy, digest sidecars,
strace logs and deliberate corruption views belong outside Git. No new
weights or credentials are required for either study.
Measured: full-pack opening preads 12,877,824 B → 0 (31,052 B of demand
tables); inference weight I/O stayed 8,577,024 B. All 20 outputs matched.
Absent residual, missing base and corruption in physical padding passed
their controls with only one expert installed. Retain opt-in, not a
pretrained Mixtral or a latency claim.
Mac and Ubuntu: 415 Python tests plus smoke, demo and both golden checks.
Mac native CPU: 13 passed, 20 explicit platform skips. After the model jobs,
the measured Ubuntu CUDA/SM89 + io_uring Release build passed **33/33**
without skips (`native.log`). Use `handoff-src` in the same Ubuntu evidence
root for the integrated code and docs; the three experiment checkouts keep
their actual execution commits. Next: a disjoint dense comparison against
Q4_K_M; a trained MoE is a separate evidence gate.

## 2026-11-25: live single-request packet reuse

[Protocol, failure cases and reproduction](HISTORY_VERIFY32.md). Matched eight-run
study uses runtime `0bb1af7`, private Ubuntu checkout
`/home/ilkergalipatak/harpq-verify32.KL3D7C/src`, and the existing read-only
model inputs in `/home/ilkergalipatak/harpq-budget.Q3WGPJ/fixtures/full`.
Timed outputs are unique `verify32-r*-*` directories in that private fixture
root. Preserve started and failed samples. The external W4 dense reference is
in `/home/ilkergalipatak/harpq-response32.1FJege/proof/dense`.
The eight completed trials passed their registered gates. With repeated text
31→23 decode passes saved 26.04 GB of aligned weight reads and 27.53 GB H2D;
completion fell by 22.91%/23.25%. Without accepted proposals: 31→31 and no
byte savings. Every 32-token continuation and 47/47 argmaxes matched serial
and dense W4, not necessarily original FP32. This does not beat llama.cpp.
That study used explicit single-stream fixed W4. The newer budgeted
option and its narrower eligibility are documented in [the CLI guide](HISTORY_VERIFY32.md).
The separate fixed eight-prompt W4 screen produced 256 tokens. Offline history
replay predicted 30/248 saved decode passes (three requests saved none); **not**
a measured 12.1% speedup. All 47 cohort pass ledgers verified. Next: the
16-run single-request contrast registered in the study, without selecting
favourable prompts. Do not confuse this screen with independent hardware or MoE.
Same checkout: real TinyLlama-1.1B, 22 layers, two four-token responses,
8/8 independent packed-dense decisions reproduced; only the first response
equalled the original FP32 checkpoint. Evidence in `harpq-verify32.KL3D7C/tiny`.
407 Python tests on each host; Linux helper native 33/33, Mac native CPU 13
passed with 20 explicit platform skips. No new weights were downloaded.

## 2026-11-25: frozen 32-token conventional controls and incremental quality

All eight [matched-envelope GGUF runs](GGUF_RESPONSE32.md) reached 32 on
Ubuntu/RTX 4090. Q4_K_M 23.10–52.61 s and Q6_K 35.96–60.41 s; previous
fast HARP-Q 107.19–107.46 s, **non-interleaved**. On the two common HARP
histories, original-choice matches out of 64: HARP-Q 44, Q4 62, Q6 60.
Incremental GGUF replay reproduced all 128 of its own streaming choices;
bulk scoring missed three. Lower KL for Q6 does not require more argmax
matches. New runs and raw score matrices: `/home/ilkergalipatak/harpq-cross32.uzZwnC`
and `cross32-*` in `/home/ilkergalipatak/harpq-budget.RfLvEi`. Tested
source `fc8d6b9`. Offline, unchanged history lookup predicted 31→31
and 31→23 verification passes on these two HARP trajectories. Next test
GPU verification and KV rollback on **both**; this is not a measured speedup.
Trained MoE and independent hardware remain separate open gates.

## 2026-11-25: two frozen 32-token Mistral requests

[Protocol, memory limits and offline replay](AUTH32.md). Worker `499fd3f`,
original-checkpoint comparison `5c57ecc`, cache byte-bound analysis
`16d1a44`. The Ubuntu run is in `/home/ilkergalipatak/harpq-response32.1FJege`;
the twelve raw `response32-*` processes use the private fixture in
`/home/ilkergalipatak/harpq-budget.Q3WGPJ`. Do not overwrite the raw data.
The three-way timing is sequential. `proof/measured.json` is produced only
after independent quantized replay; `proof/quality.json` compares against
the original checkpoint on the emitted history. All twelve requests generated
32 tokens. Helper demand had the earliest first token; fast full opening
overtook it at token 9–10 and finished first. Each prompt had identical
native scores across six processes and 47/47 packed-dense argmax matches.
Original-checkpoint conditional matches were 21/32 and 23/32; both first
choices differed. Under these cache budgets an ideal placement can remove
at most 2.57% of warm aligned bytes. Next: same-prompt Q4_K_M/Q6_K at
matched limits; trained Mixtral block remains separate. No new downloads.

## 2026-11-25: single-helper authenticated reads on the RTX 4090

[Attribution, two cold envelopes, integrity checks and replay](AUTH_WORKER.md).
Eight diagnostic plus eight release Mistral-7B runs: the extra decode time
was in group verification, not the direct read. Sharing only authenticated
READV groups of at least 128 KiB reduced median decode by 14.80–16.60%
in all four matched comparisons. Same logits, traffic and 1 MiB pinned
staging. TinyLlama: both ordinary four-token streams matched independent
quantized dense replay. Build option `HARPQ_PARALLEL_EXTENT_AUTH` defaults
OFF. Evidence: `/home/ilkergalipatak/harpq-authclock.wDE0M9`. Next: freeze
independent prompts before testing serial demand, helper demand and fast
full verification through EOS/32; keep trained MoE and second GPU separate.

## 2026-11-25: matched accelerated full-scan control

[Three-arm Mistral-7B study, command lines and evidence](FAST_EAGER_SHA.md).
On Ubuntu/RTX 4090 the OpenSSL full-scan control read every byte but
recovered about 89–91% of the first-token gap against the earlier portable
full scan. Genuine demand opening retained a 2.47–2.95 s first-token
lead, lost by the 4th token (2 GiB) or 3rd (4 GiB) in both orders.
Native output files were byte-identical within each budget and matched
the dense oracle within tolerance. In the 2 GiB EOS/32-token extension
both repeats reached 32 and matched all 47 dense argmaxes: fast 107.30–107.35 s,
demand 142.78–142.96 s. Next: isolate per-group authentication on actual
aligned reads and test bounded overlap without early publication. Default build and integrity policy
unchanged. `HARPQ_FAST_EAGER_SHA=ON` builds the Linux full-scan control.
Private evidence: `/home/ilkergalipatak/harpq-fastscan.ITiJdE`; raw
limited runs: `/home/ilkergalipatak/harpq-budget.Q3WGPJ`.
The ordinary offline CLI also produced the same four token IDs for the
Turkish prompt in both modes. Source checkpoints: native `cf57584`,
short/long experiments `c21f9a5` / `813dee9`, normal CLI `3e02fc9`.

## 2026-11-25: demand-authenticated opening tested on RTX 4090

[Results, external pin, CLI, raw evidence and offline replay](LAZY_OPEN_GATE.md).
Default v2 remains eager. On Mistral-7B the new session read 24.52 MB at
open instead of 7.61 GB. All eight 2/4 GiB cold runs finished; TTFT
fell from 40.63–42.41 s to 13.10–15.17 s, but decode became slower.
Same-budget logits were byte-identical across modes. A separate accelerated
whole-pack hash took only 5.18–5.45 s; the full TTFT gap is **not** a
method-only gain. The accelerated eager follow-up is recorded above.
TinyLlama: both
four-token streams matched quantized dense replay; only one matched the
original FP32 checkpoint. No new weights, no active KV paging, no default change.
Ubuntu sources and evidence: `/home/ilkergalipatak/harpq-demand.1x5jS4`;
private capped fixture: `/home/ilkergalipatak/harpq-budget.rnCWj3`.
Native implementation `64c7739`, offline CLI/evidence harness `e8fd72b`.

## 2026-11-25: Mistral upper-prefix holdout and matched envelopes

[Independent Mistral-7B upper-prefix quality](UPPER_HOLDOUT.md): 64 new test
windows, 4,096 targets. New minus old W6 +0.00966 and W8 +0.01601
nats/target; both block intervals above zero, both below the +0.05 upper
margin. Fixed new W4/W6/W8 PPL 25.15/20.93/19.01; original 17.58,
fully GPU-resident Q4_K_M 17.92 and Q6_K 17.67. Native 4+1 samples agree.
Ubuntu quality root `/home/ilkergalipatak/harpq-upper-test.IIZMMv`.
The [actual cold memory-budget experiment](REPAIRED_ENVELOPES.md) uses
private source copies in `/home/ilkergalipatak/harpq-budget.RfLvEi`.
Its secondary mixed-history quality is 21.85 PPL, not the static W6 value.
Under the same no-swap host and 2,560 MiB CUDA-client caps, both GGUF
controls beat HARP-Q on TTFT, decode and PPL in both orderings. HARP-Q
decode medians: 2.943–2.944 s at 2 GiB, 4.106–4.119 s at 4 GiB. No
default change. The next gate at that point was [opt-in demand-verified opening](LAZY_OPEN_GATE.md)
without weakening the existing eager v2 path. Warm decode needs a separate
traffic/compute improvement. Trained MoE and another GPU remain open.

## 2026-11-25: frozen W4 improvement reproduced on 8,192 disjoint Mistral targets

On the RTX 4090, old → new HARP-Q W4 PPL **321.98 → 26.44** at exactly
the same packed projection bytes. Mean paired difference −2.500 nats/target,
95% block interval [−3.041, −1.984]; 116/128 windows improved. Conventional
Q4_K_M **19.14** and original **18.75** still lead. Native SSD execution
matched the dense packet reference at all 20 spot-checked positions. See
[frozen test, limits and offline replay](W4_DISJOINT_CONFIRMATION.md).
Ubuntu evidence: `/home/ilkergalipatak/harpq-w4-confirm.xLPxfe`.
The [rebuilt four-stage family](W4_SUFFIX_REPAIR.md) also generated four
greedy tokens with GPU KV: a cold W4 prompt and three warm W6 decodes under
the same 4 GiB direct-weight-read ceiling. Independent dense replay agreed.
These are quality and mechanism checks, not an end-to-end latency comparison.
The repaired upper tiers passed their predeclared **calibration** tolerance:
W6 PPL 19.87 → 19.95, W8 17.89 → 18.16 (both slightly worse than the old
upper tiers). Do not switch defaults or claim superiority. TinyLlama rerun
on the same host: both four-token streams matched dense quantized math;
one of two matched the original checkpoint. Both Mistral audits reproduced
byte-for-byte from raw logits on clean source `6c5ba96`. Next: independent
W6/W8 quality, then two matched-memory latency envelopes on an otherwise
idle host. Pretrained MoE remains unmeasured; no new model download.

## 2026-11-25: Mistral-7B W4 encoder calibration gate passed at equal bytes

[Frozen protocol, same-input controls, real streamed check and reproduction](W4_GROUP_BALANCE.md).
Keep the base and both FP16 scales; change 4.49% of second-stage codes by
one legal step. On the same 2,048 train-split targets: W4 PPL 183.95 → 23.42,
30/32 paired wins; conventional Q4_K_M 17.16 and original 16.88. First
four positions of the actual packed 224-projection candidate agree with dense
replay; no latency claim. Ubuntu `/home/ilkergalipatak/harpq-w4-dc.UYVR9o`.
This is a W2/W4-only candidate, not a replacement for the full four-stage
model. Next: fixed-candidate confirmation on disjoint windows and independently
rebuild/test optional higher residuals. No new model weights downloaded.

## 2026-11-25: routed vs all-expert traffic on RTX 4090

[Measured packet reads, negative control and offline reproduction](MIXTRAL_EXPERT_TRAFFIC.md).
Source `a0a9658`. One complete **reduced synthetic** Mixtral decoder block;
identical tensors on the routed/control paths at W2/W4/W6/W8. Across both
forwards and all prefixes: 630 routed vs 1,720 all-expert direct reads, each
matched to a pack, offset and length. W6 decode read 835,584 vs 3,342,336 B of
expert weights (75% reduction); both evaluated the same real top-2 decision
of the fixture router. Not a latency or pretrained-checkpoint result. Ubuntu:
`/home/ilkergalipatak/harpq-moe-control.3hxD6h/integrated-fixture`. Next independent
MoE gate is the [pinned first shard](MIXTRAL_CHECKPOINT_BLOCK.md); full-model
generation is a separate experiment.

## 2026-11-25: reject the per-packet checked-store optimization

[Four capped Mistral-7B runs, independent device counts and replay](CHECKED_PACKET_STORE.md).
Candidate `559edc0` lives on the isolated experiment branch, not in the
active runtime. On the RTX 4090, 35,328 D2D copies and as many flag resets
disappeared per warm token. Same 19-position logits, GPU KV, SSD/H2D and
35,552 status transfers. Warm median improved only 1.41% / 1.14%, below
the 5%-in-both-pairs gate. Do not retest this exact kernel as a new idea.
Artifacts: Ubuntu `/home/ilkergalipatak/harpq-gpu-finish.n7yTrF`.
Independent pretrained MoE remains a separate evidence gate; see the
[single-shard scope](MIXTRAL_CHECKPOINT_BLOCK.md). A full second large
model run cannot be inferred from the synthetic block or these timings.

## 2026-11-25: real bounded READV, CRC and compute-wait clocks

[RTX 4090 measurements, independent CUPTI capture, exclusions and replay](EXTENT_CLOCKS.md).
Native `438f132`, audit `197c53a`, Ubuntu `/home/ilkergalipatak/harpq-extent-phases.38wWSb`.
Mistral W6 warm diagnostic mean 4.125 s/token: 1.287 s compute/wait/status,
1.256 s direct READV call, 1.081 s other host codec/validation and 0.284 s
extent CRC/accounting. Same W6 logits and traffic in every arm. Two clean
opposite-order pairs; prior A/B exploratory timing excluded. Do not add
uncapped device activities to these host clocks. Next candidate: eliminate
one small D2D submission per chunk while preserving the immediate finite
status, stage transaction and exact math. No new weights or default changes.

## 2026-11-25: bounded READV in the actual Mistral/TinyLlama GPU path

[Design, timings, faults, CLI and replay](NATIVE_EXTENTS.md). Native `e782a90`,
CLI/audits `45fd069`, Ubuntu `/home/ilkergalipatak/harpq-native-extent.psIVkZ`.
Opt-in `--extent-reads`: up to four already-needed packets directly into
four registered slots. On this capped 4090, AB/BA Mistral W6 warm decode
medians 4.678→4.108 and 5.612→4.124 s/token; same 19-position logits,
SSD/H2D bytes, active GPU KV, no OOM. Baseline B was slower; don't generalize
the effect size. Independent 64-position trace reproduces every expected
SQE without crossing a cache hit. TinyLlama at the exact W4/W6 byte cap
matched dense quantized replay for both four-token streams. Retain as an
option; do not change defaults. Next: profile the remaining end-to-end
time with READV enabled before scheduling additional overlap or kernel work.
Independent pretrained MoE source remains outstanding.

## 2026-11-25: Mistral SSD replay justifies testing bounded native reads

[Protocol, actual request geometry, all four pairs and reproduction](EXTENT_REPLAY.md).
Source `83ce630`, Ubuntu `/home/ilkergalipatak/harpq-extents.OvDnT0`.
The 64-position native run matched the uninstrumented logits byte-for-byte.
First warm group: 25,311 single reads → 6,328 gapless reads (up to four
packets, 1 MiB); both read 4,048,015,360 B. The QD1 direct fio replay
reduced paired median **storage-only** time by 24.53%, winning 4/4.
No change to model execution or default reader yet. Next: a bounded native
path, including corruption/short-read, full pre-submit charging, leases,
CRC/codec and stage rollback; then check parity and end-to-end timing.
Independent pretrained MoE remains a separate open gate.

## 2026-11-25: real equal-byte K/V swap on the 4090

Source `7c52136`, Ubuntu `/home/ilkergalipatak/harpq-kvshift.5AnKxY`.
[Frozen gates, full results, checksums and offline replay](KV_SHIFT.md).
Redistributing 70 MiB of third-stage K/V weight packets across a 64-position
prefill preserved every matrix's total traffic: 32,131,952,640 SSD and
40,772,859,904 H2D bytes in either arm. Independent dense parity passed at
all 64 positions in each arm. Calibration: 28/32 wins. Confirmation: mean
−0.326 nats and 23/32 wins, **below the frozen 24/32 gate**. Keep the
research harness; no default or CLI generation policy change. Do not retune
on these windows. Next implementation priority with available models: measure
the opportunity to combine adjacent *already required* packet reads in the
current stage without gaps, loss of integrity, or speculative cross-stage
reads. The independent pretrained MoE source gate remains open.

## 2026-11-25: measured quality–cost trade-off on fresh Mistral windows

Source `f211838`, Ubuntu `/home/ilkergalipatak/harpq-frontier.JjUrQ1`.
[Frozen study, six representations, capped native pairs and replay](READ_BUDGET_QUALITY.md).
2,048 targets outside the eight earlier Mistral validation windows. Adaptive
won against fixed W4 in 32/32 windows (mean −1.646 nats), but used 88% more
warm SSD bytes and ~64% more warm-step time. Conventional Q4_K_M remains
more accurate (15.49 vs 39.45 PPL). No Pareto win; don't change the default.
Next no-download test: same **actual** total bytes by trading third-stage
K/V extents between first and last groups, not just the same upper limit.
This is a hypothesis, not a measured quality win. Use calibration-side data
before any new confirmation set. The pretrained Mixtral source gate is separate.

## 2026-11-25: bounded, live-precision weight reads on RTX 4090

Source `0e5bd54`, Ubuntu `/home/ilkergalipatak/harpq-readcap.gpfBYs`.
[CLI, exact bounds, Linux I/O, dense parity and reproduction](ALIGNED_READ_LIMIT.md).
One 4 GiB/forward weight-read allowance: full Mistral-7B used W4 → W6
with a 4 GiB host cgroup and stayed W4 at 2 GiB host, with the same
2,560 MiB CUDA client limit. Every forward's Linux block bytes equalled
the independent planned and native charged bytes. Independent reference:
all 19 argmaxes per run; 4 greedy IDs each. Exact-boundary TinyLlama CLI
passed both single and shared requests; one byte below cold W4 failed
without emitting a token. Additional TinyLlama verifier `2520ae1` compares
the two four-token streams with both independent dense packet replay and
the original FP32 checkpoint. Both match packet replay; only “The sky is”
matches the original. Raw original result: `tiny-original.json` under
the Ubuntu root above. No whole-model preload or active KV offload on the
streamed path.
The limit excludes startup and applies to streamed projection-weight reads,
not total SSD traffic or elapsed time. This does not establish a quality
win or a new competitive speed result. The separate pretrained MoE gate
below is still open.

## 2026-11-25: independent request rows on RTX 4090

Runtime `111f17d`, evidence `f3aa011`, Ubuntu
`/home/ilkergalipatak/harpq-cohort.xvCXSr`. [CLI, full timings, negative
comparison and replay](INDEPENDENT_REQUESTS.md). New opt-in `--cohort-width`
uses equal-length, unpadded request groups; active GPU KV never crosses lanes.
Actual Mistral W6 warmed throughput 2.000×/1.996× vs interleaved individual
requests, exactly half the SSD and H2D per emitted token. Both sequences
pass separate dense replay. First request's first token is later. Hybrid
Q6_K on the same inputs and caps is still ~10× faster in two-sequence mode.
TinyLlama all prefixes, row compaction, permutation, mixed lengths and eight
lanes pass. This is an offline workload milestone, not a trained Mixtral
or general-purpose serving result. See the source gate below for Mixtral.

## 2026-11-25: exact host scale conversion, NVIDIA model gate passed

Tested code `5e975a2`, Ubuntu `/home/ilkergalipatak/harpq-packetperf.2Ms48h`.
[Protocol, raw-data locations, limits and clean replay](SCALE_TABLE.md).
Opt-in CMake `-DHARPQ_SCALE_TABLE=ON`; no change to default, format, quality
or integrity checks. W6 warm Mistral decode medians fell 8.49% and 8.08%
against scalar builds in matched pairs at 4 GiB host / 2,560 MiB CUDA client.
Traffic did not change. Second prompt: all 32 generated tokens and the whole
logit trajectory reproduced; TinyLlama W4 also matched its dense reference.
This does not close the gap to Q6_K or substitute for a pretrained MoE result.

## 2026-11-25: full Mistral-7B sustained decode on RTX 4090

[Protocol, four budgeted runs and independent replay](SUSTAINED_MISTRAL.md).
Tested code `2332eb6`; Ubuntu root
`/home/ilkergalipatak/harpq-sustained.5kbMvU`. Clean audit SHA-256
`22270748692415c6e811c6735bcc03f2be3816b3e12812e0b145d25e8e30d6e6`.
The streamed W6 path generated 32 tokens at both 2 and 4 GiB of host RAM
with a 2,560 MiB CUDA client cap. Native logits were identical across
budgets; dense W6 independently selected all 32. At 4 GiB the within-request
median decode was 4.995 s vs 0.293 s for conventional Q6_K. No dense latency
win. Avoid GPU slot compaction as a traffic lever under this base policy:
even its ideal bound is below 0.02% of weight H2D. The remaining pretrained
Mixtral milestone and its separately scoped source are described below.

## 2026-11-25: checkpoint-named Mixtral decoder block, offline pilot ready

Source `dda800b`, Ubuntu `/home/ilkergalipatak/harpq-mixblock.lzQO1n`.
[Single-command protocol, disk budget and exact evidence boundary](MIXTRAL_CHECKPOINT_BLOCK.md).
All four prefixes pass hidden, top-2 router and GPU KV parity on the **reduced
synthetic shard**. Clean export + three-process replay reproduces the
identical audit. Max absolute kernel-vs-packed-dense error 2.385e-7 or less.
Mac/Linux 312 Python tests, smoke and both goldens; unchanged native Mac suite
10 passes / 18 explicit platform skips. Real metadata confirms one shard
has the embedding rows and 31 block parameters; no real Mixtral weight,
quality result or full decode is claimed.

The numerical pretrained gate still needs the actual pinned first shard.
Source choice (existing file or scoped 4.89 GB public download) has been
requested; do not repeat routine confirmations, silently fetch the whole
checkpoint or use credentials from conversation. Start from the offline
command above when that choice arrives.

## 2026-11-25: cold expert-local verification on the 4090

Source `88adce2`, Ubuntu `/home/ilkergalipatak/harpq-lazy.6CbcVf`. See
[identical pack proof, real file opens, cold pairs, negative controls and replay](LAZY_EXPERT_PACKS.md).
Full eight-expert fixture: only directories 2 and 6 opened; same W6 output with
the other six physically absent. Cold AB/BA at identical 24-matrix payloads:
1,822,437,376 → 670,920,704 Linux block bytes through first result in both
pairs; next pass unchanged at 287,047,680 B. Seven routed cases passed.
No new model download or pretrained Mixtral result. Mac/Linux 308 Python tests;
smoke/goldens pass. Native unchanged; Mac 10 passes / 18 platform skips.
The previous global production path was rerun on the 4090; its seven-case
numeric/traffic summary SHA remained `af0b7069d481c3f7b153c1300b325d2df9ff60de13059e7c266fc62a94cca49f`.

Next: prepare the real Mixtral block-0 adapter for **checkpoint** expert names,
learned gate and independent reference. First-shard payload scope is separate.

## 2026-11-25: controlled top-2 expert execution on RTX 4090

Source `d51a3b0`, native `5e409a5`, Ubuntu `/home/ilkergalipatak/harpq-routed.hJqL1W`.
[Router, numbers, failed first-use accounting and replay](MOE_ROUTING_PILOT.md).
No new weights: actual Transformers Mixtral block, deterministic gate and
eight existing full-size Mistral FFNs. All 102,400 components pass independent
dense parity in seven cases. W6 one-token forward: two of eight experts,
six calls, 287,047,680 direct bytes, 280,790,784 weight H2D bytes.
Recorded first use separately; during subsequent forwards every projection's
process block-read delta equalled its requested aligned bytes. At open, the
global v2 pack SHA scan is **not** expert-selective. No pretrained Mixtral
quality or performance claim. Mac/Linux 302 Python tests, smoke and both
goldens; native unchanged from the 28-test validation below.

Next no-download gate: per-expert integrity scope and cold first-use dispatch.
The actual Mixtral block-0 shard remains separately scoped.

## 2026-11-25: on-demand stage-source reuse passed the warm-decode gate

Release source `5e409a5`, Ubuntu experiment root
`/home/ilkergalipatak/harpq-stageio.TTTuRI`. See [measurements and offline
replay](STAGE_SOURCE_REUSE.md). No download, model format change or new
precision policy. Opt in with `--reuse-stage-source`; per-packet remains the default.

- Mistral-7B W6, 4 GiB host / 2,560 MiB CUDA client: matched warm-decode medians
  5.832 → 5.022 s and 5.851 → 5.033 s. Same 25,311 direct reads/token,
  4,048,015,360 block bytes and 5,294,946,304 weight H2D bytes; direct
  source opens fall to 484. All 608,000 logits identical to the previous
  dense-checked W6 run. Not a win over the conventional Q6_K control.
- TinyLlama W4: four generated IDs `278,4046,29889,13`, zero weight retention,
  seven position-wise argmaxes agree with the independent dense W4 oracle,
  max absolute logit error 1.431e-5. Active KV remains on GPU.
- Mac and Linux: 298 Python tests each, smoke and both goldens. Mac
  native 10 passes / 18 explicit platform skips; Ubuntu native 28/28.
  Clean-checkout audit SHA-256:
  `1ce8a72eb1b18385c7418e4f29493faa3e21a553f11064b7864fa953e74418d1`.

Next: exercise the actual top-2 MoE routing path on the 4090 using existing
FFN packets and a controlled gate; count reads from unselected experts and
check against a dense routed block. This is an adapter test, not pretrained
Mixtral evidence. The real Mixtral block-0 download remains independently gated.

## 2026-11-25: where a warm Mistral W6 token waits

Source `907c19f`; Ubuntu evidence, clean checkout and bundle:
`/home/ilkergalipatak/harpq-phases.WZyFpd`. See [phase definitions, hardware,
individual device activities and replay](MISTRAL_DECODE_PHASES.md). No new weights.

- Two matched clean ON/OFF pairs, plus a retained but timing-excluded pair
  whose last sample overlapped CPU tests. All use the prior validated
  compact pack, private cold model files, 4 GiB no-swap / 2,560 MiB MPS cap;
  all preserve the four IDs, complete 19×32,000 logits, GPU KV and traffic.
- Exclusive HOST phase medians: 2.161 s SSD submit/wait including direct CRC,
  1.553 s host validation, 1.195 s compute/wait/finite and 0.505 s setting up
  25,311 direct reads. These are not measurements of pure disk or kernel service.
- Separate uncapped process, first warm decode only, Nsight/CUPTI, same logits:
  34,304 physical H2D copies (5,294,946,304 B, 235.631 ms total) and 35,328
  packet GEMV kernels (398.256 ms). Do not add these to the host times.
- Clean replay reproduced `bdebcd634cd8132d024ff76937dcd2c4c0c8af79d22c7a2958895b858a2b666a`.
  Mac and Linux: 296 Python tests, smoke and both goldens; Mac CPU build
  10 native passes/17 explicit skips; RTX 4090 diagnostic CUDA build 27/27,
  plus the dedicated four-prefix ownership/one-shot/invalid-call test.
  Rebuilt normal .so differs in binary SHA from the prior normal .so but
  its separate capped `phaseRelease` run reproduced the full logit file,
  five packet ledgers, occupancy, KV and all three observed block-read deltas.

Next bounded engineering experiment: reuse the direct file/queue for consecutive
misses within one projection stage; verify error paths, immutable-file checks,
FD lifetime and unchanged bytes/logits before evaluating the prespecified ≥5%
decode gate. No asynchronous overlap or larger MoE inference claim.

## 2026-11-25: compact on-demand RAM bases, tested on both models

Measured source `c26ed65`, recovery bundle and verified clean checkout in
`/home/ilkergalipatak/harpq-compact.SwNGQu`. See [measured caps, raw evidence,
and replay command](COMPACT_RAM.md). No new weights, defaults or disk format.
Use `scripts/generate_packed.py --compact-ram --cache-mib 256 1280` with
the new bridge to opt in. The RAM slab holds bases **only on first use**.

- Full TinyLlama W4, 22 layers, all four generated IDs match an independent
  dense W4 model, 7/7 argmax and 224,000 logits within tolerance.
- Mistral W6 fixed/compact then compact/fixed. Identical 19×32,000 logits;
  4.603 → 4.048 GB of warm direct reads/token, matching measured process
  block reads on all 12 decode steps. Weight H2D unchanged at 5.295 GB.
  Each arm retained GPU KV. Both pairs favored compact for decode, not
  consistently for first token; the prior conventional Q6_K still wins.
- Source hashes for native code, scripts and tests in the measured tree match
  the clean checkout. Independent replay returned the same summary bytes.
  Mac and Ubuntu: 293 Python tests, smoke and both golden checks. Mac CUDA-OFF:
  10 native passes, 17 explicit platform skips. Ubuntu CUDA-ON sm_89/G++12:
  27/27 pass; all four prefixes and seven compact integrity/clear scenarios.

Next in-scope diagnostic: attribute actual warm W6 decode stalls at these
caps before implementing speculative prefetch. No MoE weight result; the
[single-shard plan](LARGE_MODEL_PILOT.md) remains separate.

## 2026-11-25: bounded Mistral W6 and two practical GGUF controls

Measured code `6d4c3b6`; Ubuntu evidence, private file copies and clean source:
`/home/ilkergalipatak/harpq-budget.Vff0L5`. No downloaded model weights; Q6_K
was locally quantized from the prior verified checkpoint. [Study and reproduction](CONSTRAINED_W6.md).
Entry point `scripts/generate_packed.py --cache-mib GPU_MIB RAM_MIB` keeps the
old default. TinyLlama 0/256 MiB GPU/RAM retained the same four output IDs with
zero GPU packet hits; this does not move the compute or KV to CPU.

Seven cold-file, fresh-process Mistral conditions. 2/4 GiB cgroup caps, no swap,
2,560 MiB NVIDIA MPS CUDA-client cap (in-process allocation success / OOM /
success witness), per-worker dedicated daemon shut down after each run. On
4 GiB, HARP-Q W6 256 vs 1,280 MiB packet RAM: 5,190,451,200 → 4,603,248,640
SSD bytes/decode; H2D unchanged. All native logits matched across budgets.
Hybrid Q6_K was faster and more accurate on the frozen validation subset
(PPL 10.8797 vs W6 12.4062). Tight 2 GiB Q6_K incurred ~4.046 GB read/decode;
this is a genuine offload comparison, not only a fully resident control.

Clean replay reproduced the memory/I/O summary
`590e423e918c1320fce441753c1455b693f5d5252e2b946b5ad4c6f7bc3b9d41`
and Q6_K quality summary `e3d54f61b3ec1e8f9a887594bc99cd87ff4158689bc49cbc7ab78cc72ce4a149`
byte-for-byte. Native CUDA library unchanged. Next: opt-in compact RAM placement
for immutable selected base packets, same 4 GiB scope, matched W6 logits, targeted
integrity/fallback tests and a cold/warm measured comparison. The catalog predicts
555,233,280 B/token in additional read savings, not a demonstrated speedup.

Mac and Ubuntu both passed 291 Python tests, smoke and both golden checks.
Mac CPU-only CTest: 10 passed and 16 explicitly skipped. Ubuntu CUDA-ON
sm_89/G++12 CTest: 26 passed, none skipped. The clean external CUDA control
binary also matched the measured binary byte-for-byte. No MPS service or
CUDA compute job was left running after verification.

## 2026-11-25: launch-inclusive scaling, live requests and a real external control

Tested source `8e4aad4`. Ubuntu evidence and clean Git checkout:
`/home/ilkergalipatak/harpq-scaling.jt8xOD` (`verified/` from `source.bundle`;
the measured scripts, native source and tests matched the clean tree). No new
model weights were downloaded. The pinned upstream llama.cpp tool and temporary
F16/Q4 GGUFs were kept outside Git. [Protocol, results and commands](PROMPT_SCALING.md).

- `scripts/generate_packed.py --stream --prompt ... --prompt ...`: one open
  model/packet cache, a fresh GPU KV per request, token IDs flushed immediately.
  Five requests across TinyLlama and Mistral matched independent prior captures.
- 16/32/64/128 nested prompt IDs, W4, 256 MiB GPU + 256 MiB RAM **packet**
  retention. At 128: serial/group 557.86/106.83 s launch-to-first-ID,
  421.95/53.18 GB direct reads; about 4.2–4.3 s and 3.293 GB per subsequent
  token. These are single isolated scaling trajectories, not latency percentiles.
- Actual llama.cpp Q4_K_M layer offload, same model revision/IDs. For 128,
  2/33 GPU layers got 0.686 s, 33/33 got 0.745 s launch-inclusive. The hybrid
  maps 3,900.37 MiB of CPU weights: a practical **unmatched-RAM** control.
  On the existing 1,024-target evaluation: original 10.8590, Q4_K_M 10.9499,
  HARP-Q W4 780.9948, W6 12.4062 PPL. No competitive claim.
- CPU-readable evidence: native replay SHA-256
  `d738382478d61f8bef0a5d0801364bcbf0bdec874a8daffce0e165e1b2fbeebe`;
  external timing `3c8578354668d5887b814c39beffb727aed2af5a532eff063c6ec57b89416cb8`;
  external quality `df1e1dcac0611b12ae2d4e8294c40fdebb0bdb1d1f8e93f0ff19c03b1834fabe`;
  streamed requests `7620aec4b98444676b7450361e00e126917bcd099337541e6ef8d35bb1746206`.
  Run the external drivers and request capture with `--replay`, a new result
  filename and the existing output dir to audit without running another model.
  Re-run `scripts/audit_prompt_scaling.py` to check every native logit/counter.

All four summaries reproduced byte-for-byte from the clean source. Mac and
Ubuntu each passed 288 Python tests, smoke and both golden checks. Mac
CPU-native: 10 passed, 16 explicit platform skips. Ubuntu: all 26 native
tests passed in the unchanged CUDA-ON sm_89 / G++12 build. No Mac timings
were used as NVIDIA evidence.

Next: measure comparable total working sets (GPU weights, RAM weights, fixed
buffers and active KV separately), include usable W6 and optimize the
single-token path only against a measured bottleneck. Do not make a
second large checkpoint download a prerequisite for experiments on these packs.

## 2026-11-25: packet-wise causal prefill on two real models

Ubuntu root `/home/ilkergalipatak/harpq-prefill.rJEfnc`.
Tested implementation through `a3b9e07`; `src/build/cuda` contains the
CUDA-on sm_89 build, `verified` the clean Git replay. User-entry command:
`scripts/generate_packed.py` (offline, custom text, per-phase traffic).
[How to generate your own text, evidence and replay](PACKET_PREFILL.md).
A verified SSD packet now serves 2–8 rows in one CUDA launch; optional-stage
failure rolls the entire prompt tile back. The scalar route remains the
default in existing pilots. Two models × two modes × two cache budgets:
all 224,000 logits per condition matched the pinned dense oracle and four
greedy IDs matched. On Mistral, four-token prompt, 256/256 MiB retention:
13,673,431,040 → 3,795,845,120 B SSD; three isolated timing pairs gave
15.970 s → 4.777 s median TTFT (3.350× median paired speedup; setup excluded).
Decode traffic is unchanged. The two-branch engineering controller also
stopped at the observed eight-token boundary on 17-token inputs, matching
1,088,000 dense logits; this is not a new quality policy. No downloads.

Ubuntu 26/26 native tests, no skips; Mac CPU-only 10 passed and 16 explicit
platform skips. Both ran 284 Python tests, smoke and both golden checks.
Clean-repetition summary SHA-256 `3199c0b3931fbda58f1e498c70b91bc872193fb4779b6f0a4f289d429aee41bc`;
adaptive summary `b8f1f038942a83e901304f1b65e0af2061711a833a7775ddb2443911755484c1`.
Fresh CUDA library `0d750c1a6b56e14b8ccd031ecd89f8a038cba8ddf03810d9ed1be29f04465e39`.
Next: measure longer prompts, with separate setup and decode accounting;
compare against conventional offload, not only the old scalar HARP-Q.

## 2026-11-25: Mistral prompt-history cause separated from equal-byte execution

Tested source `3913a3b`, evidence `/home/ilkergalipatak/harpq-kv.Oq38oU`.
[Protocol, controls, traffic and reproduction](MISTRAL_KV_INTERVENTION.md).
On the same 3,840 training-side targets, changing only the experimental prompt's
K vs V history raised subsequent W4 loss by 0.119 vs 2.209 nats/target. K+V
gave +2.512; moving only layers 2–31's **resulting history**, not their weights,
gave +2.511. The mean includes a heavy bad tail. Delaying the identical packet
upgrades by eight positions gave 58.08 PPL vs W4 58.31, not a deployment gate.
Two native 16-step runs read exactly 53,367,275,520 B each, with 1,024,000
reference-matched logits in total. No new weights, disk KV or speedup claim.
CPU score replay SHA-256 `73b80702a80643c4bda331b5ac16435495909b6cfe73e6c7b00030a01f11e065`;
native audit `4919937e557e69257b17128447ac18e3a0abf4d55c915674fa2b4574f2c67b4a`.

Next system step on existing packs: process a short prompt projection-by-projection,
reuse each verified packet across the causal prompt's rows before advancing, and
compare against token-serial W4 at the same memory cap. Require per-prefix parity
and rollback before measuring Mistral full-prefill SSD/H2D and time to first token.
Do not claim decode savings from prefill reuse or tune another fit-only policy.

## 2026-11-25: causal prompt controller works; the two-placement quality hypothesis failed

Tested source `6548ba6`, RTX 4090 evidence `/home/ilkergalipatak/harpq-signal.UUfSZJ`.
[Protocol, causal interventions, byte counts and replay](MISTRAL_CAUSAL_SIGNAL.md).
The optional controller collected eight W4 block-1 output scalars on GPU, then
latched the next placement after the eighth forward. A separate median-threshold
fixture exercised both branches on real SSD→RAM→GPU packets, with one host
feature scalar per prompt, 20/20 matched argmax, 640,000 logits and max abs
0.00011623. It is not a successful learned policy. On 3,840 separate admission
targets even hindsight selection gained only 0.00543 nats vs the best fixed
placement (gate 0.05). Do not score confirmation for this candidate.

In the exploratory same-text intervention, changing only prompt attention in
blocks 0–1 increased subsequent W4 NLL by 2.512 nats/target, vs 0.466 for MLP.
Do not assume the exact KV component, or transfer this result to other models.
Next dense question: swap or recompute actual early K/V histories under matched
suffix weights and estimate whether a different prefill policy has enough quality
headroom at matched bytes. Do not continue tuning this two-placement classifier.

Mixtral [metadata preflight and staged byte limits](LARGE_MODEL_PILOT.md):
995/995 names map to the installed Transformers meta graph; all 31 block-0
tensors are in 4,892,809,584-byte shard 1. No Mixtral weights or forward here.
The user's resource choice determines first-shard vs full-checkpoint scope;
do not infer it from disk space. No token needed for this metadata check.

## 2026-11-25: Mistral eight-block calibration gate rejected

[Full protocol, factorial diagnosis, results and replay](MISTRAL_BLOCK_INTERACTIONS.md).
Ubuntu evidence `/home/ilkergalipatak/harpq-interactions.KlDTtd`, tested source
`d8f1c7f`. A 28-pair full-model search and an eight-singleton ranking selected
the same blocks 12–19. On separate training-side acceptance text (2,048 targets)
PPL was 14.6851 vs W4 16.5980, equally priced stride8 79.3238 and W6 12.0370.
The candidate improved only 7/16 windows over stride8, below the required 11.
No test loss, new model download, runtime promotion, or native check of the
rejected candidate. The separate 4,096-target confirmation is still unscored.
All CPU gates pass on Mac/Ubuntu (270 Python tests each, smoke and both goldens).

Next: stop sweeping fixed eight-block combinations on observed windows. On new
training-only text localize the large losses at attention vs MLP projections;
then test whether a runtime-available signal can avoid bad windows within a
fixed read budget. Retain W6, no-change and static equal-byte controls. Any new
policy needs its own frozen admission criterion and independent confirmation.

## 2026-11-25: live read-budget Mistral and the limits of block promotion

Tested source `1859dd9`, isolated Ubuntu evidence `/home/ilkergalipatak/harpq-mixed.IZ5ueW`.
[Protocol, accuracy table, native counters, hashes and reproduction](MISTRAL_MIXED_PREFIX.md).
The existing Mistral-7B weights did not change. Train-only ranking selected 8/16 blocks
for W6 on a W4 backbone; frozen before scoring 4,096 separate test targets. Sample PPL:
original 11.68, W4 124.26, W6 13.05, cal8 994.23 vs stride8 158.29, cal16 14.75
vs stride16 16.22. Only the 16-block hypothesis passed; it beat stride in 16/32
windows. Do not treat local error reduction or more packets as a language quality ordering.

The separate live runner uses actual native cache occupancy, an explicit eligible list,
and a 4 GiB per-forward aligned weight-read cap. On the RTX 4090 it selected W4 when
cold, then cal16 on all six warm forwards; historical-precision dense replay confirmed
all four generated IDs and 224,000 logits (max abs 2.10e-5). No new model download,
latency claim, production default or mixed-schedule PPL claim. CPU 264/264 on both
hosts; CUDA native 26/26 with no skips. Mac summary copies: `build/mistral-mixed-evidence/`.

Next: freeze a separate calibration-side, end-to-end quality gate and investigate
block interactions at matched bytes. Do not pick new profiles on this test sample;
use a new untouched confirmation set and repeat useful points on another model/device.

## 2026-11-25: equal-budget Mistral base retention and held-out quality

The opt-in native base plan is demand-filled, tier-disjoint and session-scoped.
At 256 MiB GPU + 256 MiB RAM, warm forward SSD extents fell by 480 MiB and
weight H2D by 255.02 MiB versus demand retention at identical reservations.
All 224,000 W4 logits remained byte-identical to the previous streaming run.
Source `68bc4c6`, evidence root `/home/ilkergalipatak/harpq-residency.nHKSPK`.
See [paired timings, exact counters and replay](MISTRAL_BASE_RESIDENCY.md).
A separate [held-out precision experiment](MISTRAL_HELDOUT_QUALITY.md) uses
the frozen Mistral tokenizer and 1,024 next-token targets across eight disjoint
windows (targets within each window are dependent). No model download.
Original/W4/W6 sample PPL: 10.8590 / 780.9948 / 12.4062, checked from raw
logits. Treat the current uncalibrated Mistral W4 representation as a failed
quality pilot, not as a competitive operating point. Use different text for
future calibration and freeze the larger confirmation sample before evaluation.

## 2026-11-25: streamed Mistral-7B on the Ubuntu RTX 4090

Isolated evidence root: `/home/ilkergalipatak/harpq-mistral.1EkKjY`.
The two pinned shards passed local SHA-256. Real block 0 passed all four
prefixes against a one-matrix dense oracle before shard 2 was fetched.
All 224 projections across 32 layers are packaged (47,104 v2 packet records).
Both W4 weight budgets generated the same four tokens as the distinct dense
process; all seven full-vocabulary logits arrays passed, max abs 1.63e-5
(rounded up). Neither budget reduced disk or H2D traffic at this cache size.
Use [the Mistral pilot record](MISTRAL_STREAMING_PILOT.md) for the model-wide
result, settings and replay. No Mixtral download; no paper-quality speed claim.

## Earlier prerequisite: independent memory-bounded dense reference

RTX 4090, existing TinyLlama only: one reusable dense GPU weight buffer passed
the frozen mixed-prefix four-token check; the entire logits file matched the old
resident oracle byte-for-byte. See [memory, scope and replay](LARGE_MODEL_PILOT.md#yoğun-referansın-gpu-sınırı-mevcut-tinyllama-ile-doğrulama).
No Mistral weights were used for that prerequisite.

## Earlier checkpoint: four-token TinyLlama parity on RTX 4090

The user approved the offline, full-model pilot. All nine cases matched a separate dense
reference reconstructed from the same v2 packets. See [results, limitations and replay](STREAMED_TINYLLAMA_PILOT.md).
Measured source: `d3ccdde`; isolated Ubuntu run: `/home/ilkergalipatak/harpq-st.gKCN4t`.
No larger model was downloaded during the TinyLlama experiment.

## Historical request: device-resident real-model streaming connection

The user explicitly requested implementation and RTX4090 testing after C2. Existing code
inspection confirms `CachedChunkSession::Run` still takes/returns host vectors and copies
per-chunk finite-check rows to the host. No device-tensor/model adapter has been implemented.
The next “Tamam devam et” APPROVES the module boundary/build order in root
`CAPABILITY_MAP_STREAMED_MODEL.md`: `device-projection` → `streamed-tinyllama`.
The first module's APPROVED contract is `docs/SPEC_DEVICE_PROJECTION.md`: borrowed
contiguous FP32 device vectors, caller-stream ordering, synchronous ready-on-return output,
GPU finite checks with scalar status only, unchanged v2 stage/cache semantics and explicit
traffic/workspace proof. Reuses the existing GEMV device view, not a second cache/runtime.
The user's “onaylıyorum” approves that contract. The implementation plan and task list
DP0–DP8 in `tasks/plan.md` and `tasks/todo.md` were explicitly APPROVED together on2026-11-04.
DP0–DP8/checkpoint D are complete: the public GPU operator, cache/traffic/lifetime proofs,
16 checks on actual TinyLlama q/down projections and independent audit. Start with
[`DEVICE_PROJECTION.md`](DEVICE_PROJECTION.md) for results, hashes and reproduction.
The next module is streamed TinyLlama, not another native operator benchmark.
Its [contract](SPEC_STREAMED_TINYLLAMA.md) was subsequently approved and exercised. The original read-only Ubuntu
preflight matched all 154 projections to an all-meta scaffold and counted 47 shared F32
tensors; no weight construction, adapter implementation or full-model forward was tested.
No C2 retry is authorized.
Read-only preflight on192.168.0.36: RTX4090/driver580.178.04 healthy, no compute process,
existing pip check passes; nvcc12.0.140/G++12.4.0/CMake3.28.3 available. PyTorch wheel uses
CUDA12.6; validate the eventual bridge compatibility without silently upgrading dependencies.

2026-11-24 DP3: isolated Ubuntu source/build at
`/home/ilkergalipatak/harpq-dp34.wD3UDx/src` (DP2 code base b8e21e5); profile
`build/profile.json`, preflight logs one directory above. Explicit CUDA/io_uring ON, arch89.
Boundary regression reproduced an accepted same-device foreign context before the fix; then
`ctest --test-dir build/cuda -R native.device_projection.boundary --output-on-failure` passed on RTX4090.
Mac reference 233 tests, smoke and both goldens passed; project-local CMake only.

DP4: `native.device_projection` initially failed linking the missing implementation. Final
RTX4090 run passed all 48 cases (prefixes 1–4; zero/seeded-random/fixed inputs; bias/no bias;
two tail-shaped matrices; default/nonblocking streams). Output bits matched host Run and
NumPy met atol=rtol=2e-4. No activation arrays returned. Traffic fields are self-reported:
the independent copy and workspace ledger is DP6. Linux CUDA/uring ON 25/25 tests, no
skip (107.23 s suite wall time; not inference latency). Mac native CPU 9 pass/16 skips;
Ubuntu CPU-only, CUDA/uring OFF, 9 pass/16 skips. Both reference suites 233/233, smoke and
goldens. Linux Ubuntu 24.04.4, driver580.178.04, nvcc12, GCC12, arch89, ext4 /dev/nvme0n1p4.
At the DP3 isolated root: `dp4-red.log`, `dp4-focused.log`, `dp4-suite.log`,
`dp4-cpu-suite.log`; `src/build/profile.json` SHA256
98f24ba54bd72d62aef99ae22e1c67450283a24140871bd3e75f44f4c6b08aec;
DP4 probe f2e381ea6ff874463584a59a5cf0e33d3f7fef63a36f367c012335ebf50e1192;
CMakeCache 6a010af849d584ab012e43b3c01726a1db7b9c7c2192278b666539bc59c372a7.
Proposed external model scope/budgets in `docs/LARGE_MODEL_PILOT.md`; no new model downloaded.

DP5a (tests only): clean independent Ubuntu checkout at
`/home/ilkergalipatak/harpq-dp5.Z4wAFZ/src` from checkpoint B
`ad7281d14cd16585f598fc8740cbd8d0b4c2553a` (bundle SHA256
024c526b087dd07fca421f917f0507187e68c97c5acbd0839376f9677fced173).
Profile/CPU/smoke/goldens and original 48-call operator test reproduced there before extending
the harness. `../dp5a-focused.log`: 48 zero-cache plus 32 cache/rollback calls pass.
The latter exercise C=8192, (G,R)=(0,0)/(2C,0)/(0,2C)/(2C,2C); actual hits, eviction,
dependency bypass, clears, mixed host/device use and late optional CRC failure after two
chunks. Additional NaN input/Inf bias attempts leave counters, cache and output unchanged
and a valid retry succeeds. All 26 counter fields, including both policies, match legacy.
Next: complete DP5 hard failures, then DP6 independent copy/allocation/ordering proof.
No large-model inference or throughput result is attributable to these tests.

DP5b completed in the same isolated Ubuntu checkout. See `../dp5b-red.log`,
`../dp5b-focused.log` and `../dp5b-suite.log`. The seven new device hard-failure
tests confirmed the actual error cause, poisoned state, retry/clear rejection and
untouched caller output before publication. CUDA/io_uring mandatory ON 25/25 tests
passed, zero skips, including the old cached lifetime and GEMV tests. The test hook
changes the mtime of a disposable fixture only. No production source changed. DP6 next.

DP6/checkpoint C completed: `/home/ilkergalipatak/harpq-dp6.8XyMBP/src`, same RTX/driver,
explicit CUDA/uring ON. 80 valid calls (including fallback), seven fatal cases and a
two-stream 257→129→3 chain. Test-only ELF wrappers classify actual synchronous/asynchronous
CUDA copies by direction and address: registered weight sources, reserved GPU slots,
4-byte per-call flag, workspace and caller output. Input uploads and oracle readback outside
the operator; an independent intermediate-range watch spans **both** calls. GNU C++ array
allocation hooks check the actual ordinary RAM payload size; CUDA allocation/register/free
check G/R/C, transient workspace and release. Delayed producer/seeds/publication and a
queued consumer during a fault are covered. This is not a system-wide profiler or a speed test.
CPU reference 233/233 on both systems, smoke/goldens; Mac CPU-native 9 pass/16 explicit
skips; Ubuntu CUDA-native 25/25, zero skips (111.97 s suite, not latency). Final focused probe
SHA256 128d3447788247d5757ac136f8f8126aafec91916d057cb090eadc8361154104,
CMakeCache 4235ee0dd6b2c11ff1ba5b9d1715804c4aa6624e72e0e770850e11b067c81569.
Logs one level above source: dp6-final-probe.log, dp6-full-ctest.log, dp6-mutants.log.
Disposable mutant builder: `scripts/check_device_projection_mutants.py --new-directory NEW`
(run with existing Linux pilot interpreter). Extra activation row D2H and omitted stage
event wait both exit CTest 8; restored source a7b6893ebd15424d160caeeeb9d688b97327ece62dcc6d0b84e5b47f24e19970
passes. Operator/quantizer unchanged. Next: verify pinned real B1 artifacts in DP7.

DP7/DP8, 2026-11-24: measured clean checkout 0c9913d in
`/home/ilkergalipatak/harpq-dp7.6S2CdF/src`; 16/16 native/NumPy checks, maximal
absolute difference 5.364418029785156e-7. Independent Linux audit recomputed all 16
from the original B1 source packages, not from a second fit. Full Linux CUDA25/25
without skips; Linux CPU/uring ON 10 pass, 15 explicit CUDA skips; Mac CPU9 pass,
16 platform skips; both hosts 236 Python tests/smoke/both goldens. Logs in the parent:
real.log, audit.log, reference.log, final-cuda.log (SHA256
dada66e23fedfddd3eaa6486dd3b8e25ffa423ca1090eaf1ee34b01775ecc80f), cpu.log.
Mac audit metadata under build/dp7-audit.cMqBSt; no weights/teacher arrays/large
artifacts committed. All reproducible inputs and command lines are in DEVICE_PROJECTION.md.
Next: model-level adapter contract for all 154 TinyLlama projections and total budgets.
The larger-model proposal remains separate; no new download was performed.
2026-11-04 fresh SSH check: same RTX4090/driver/nvcc, no compute process, pip check passes,
1.2TiB free on /dev/nvme0n1p4. No Linux environment change. At DP0, source/test/build/lock
files matched the C2 checkpoint; subsequent DP1/DP2 native changes are recorded below.
DP0 isolated root: `/home/ilkergalipatak/harpq-device-projection.sGers3`.
Mac reference baseline passed233 tests, smoke and both goldens (`build/dp0-mac-reference.log`).
Initial Mac native configure could not start (`build/dp0-mac-native.log`). The user explicitly
approved project-local CMake installation:3.28.3 from https://pypi.org/project/cmake/3.28.3/,
wheel SHA256 f27187ae016b089d1c1fca6a24b3af58f9d79471097eaa3b7a7a7623ad12ea89.
Use `build/tools/cmake-3.28.3/cmake/data/bin/cmake` and sibling `ctest`, not a changed PATH.
System settings, runtime locks and bundled Python environment were not modified. This is
the sole additional environment action explicitly approved during implementation.
Mac native9 pass/13 explicit CUDA/Linux skips (`build/dp0-mac-native-installed.log`).
Linux d20bb7f baseline:233 reference tests/smoke/goldens; explicit CUDA/io_uring ON,
arch89/G++12 Release CTest22/22 pass with zero skips (`dp0-linux.log` at the isolated root).
Profile SHA256064648b8403352598fa2fa237558d3e093391666f2883cce204ed037827b8bfb;
native probe20d118c91996d5662c86dc4d76e235cc8f50abd31184fd370fb26768a363305b;
CMakeCache44ad9a256f53bbd75ba57161a90c51bf67f2137f8cc13b71cdd0e9b44fd3d699.
Source bundle `build/dp0-baseline.bundle` / Linux `baseline.bundle` SHA256
11d9555037892382a71c55e8d13ad94d079cf9e0729890e01a043fd0f3915950.
`dp0-linux.sh` retains exact commands. `host-baseline/` retains four-budget52-call
host-probe inputs/outputs and original v2 fixture for DP1 differential replay; NumPy/policy
oracle passes. Its `hashes.json` SHA2565536424bf39b7cd561fe10e192e5474ad3b6020245be9d4eaf3231b99ad79d4b.
Do not edit the baseline checkout/artifacts. DP0 archive `dp0-evidence.tar.gz` is on both hosts,
SHA2562f27f1c2153637e1d343df5aa5b648ad647df7368afe034f4c1105a1d682dc21.

DP1 is complete: the one cache/stage/I/O executor is now `cached_chunk_execution.cpp`;
private `SessionProjectionIo` separates activation work while host Run keeps its copies,
finite check, accumulation and publication order. Workspace cleanup remains inside the
execution exception boundary, after packet leases drain. No public device API exists yet.
Mac `build/dp1-mac-native.log`:9 pass/13 explicit skips. Linux `dp1/` checkout,
`dp1-linux.log`:22/22 CUDA/native pass, zero skips. `dp1-replay.log`:52 exact response and
FP32-bit comparisons match. A missing CommitStage mutation failed (`dp1-mutation.log`),
was restored/hash-checked, rebuilt, and followed by passing52-call replay and both cached
CTest cases (`dp1-restored-replay.log`, `dp1-restored-ctest.log`). `dp1-verify.sh` records
the exact review experiment. Five-axis review found no changed validation/cache policy,
unbounded allocation or public API; no speed claim accompanies the private dispatch.
DP1 clean source5da9ae05a2c5210a2aec9485aab3118ca08e5678; native files matched the tested
checkout before adopting that commit without force/overwrite. Source bundle SHA256
f79bb620d66ed34c498831eba3fce9bf496549c17a37d1cd53321b09912a30b0.
`dp1-evidence.tar.gz` SHA256feed5da38e1b400f31684fe2503c134c13035c650dae6bac7a48323d4ab22f40.

DP2/checkpoint A complete: private `device_finite.hpp/.cu` resets/reduces one GPU uint32 flag
over input/bias on the supplied stream. No helper allocation, host activation copy or hidden
device synchronization. It is not wired into host Run or a new device operator yet.
Test-first evidence: `dp2-red-build.log` has the expected missing LaunchFiniteCheck symbol;
`dp2-green-test.log` has406 finite +10 invalid-view cases on RTX4090 (default/nonblocking,
NaN/Inf, signed zero/subnormal/max finite, tails/grid-stride, dirty status and unchanged bits).
The test harness uploads/readbacks fixture arrays; those are not claimed to be operator traffic.
An omitted-reset mutant fails with the expected oracle mismatch; restoration hash verifies
and full CUDA CTest23/23 passes without skips (`dp2-mutation-test.log`, `dp2-final-ctest.log`).
Linux CPU-only10 pass/13 explicit CUDA skips (`dp2-linux-cpu.log`); Mac9 pass/14 explicit
CUDA/Linux skips (`build/dp2-mac-native.log`). Final233 CPU tests/smoke/both goldens pass on
each host (`dp2-linux-reference.log`, Mac `build/dp2-mac-reference.log`). GPU compute list is empty.
Five-axis review: bounded256-thread/1024-block scan, addressable-count guard, prior CUDA error
propagation, one flag/no payload allocation, no public ABI or new runtime dependency.
CUDA12.0 contracts checked against NVIDIA's [isfinite documentation](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-math-api/group__CUDA__MATH__SINGLE.html)
and [stream-ordered memset](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__MEMORY.html).

DP2 clean source `b8e21e514440afe5a0726fcf4dfb8e8b3f8a04b3`; tested native files were
matched to that commit before adopting it, with a clean final Linux checkout. Source bundle
`build/dp2-source.bundle` / Linux `dp2-source.bundle` SHA256
909205da56dbd49e2164bc9a9f7eb1c851aae73fbcca08fac81064318fe479e4.
Finite test binary SHA256d8adda518f97671928184e05d53415606c7e3c8673712a79b1d8a80107f655d5;
CMakeCache SHA25681219a4965750c33abd523cefeadcfc683ee2b09cecc456c7b6cfa2b33c7375f.
`dp2-evidence.tar.gz` SHA256a783736906190e214c0efe9ecc0a31b22fac38e441ddac1344810fbdc7a79ce7.
DP1/DP2 small evidence archives are copied/hash-verified under Mac `build/`; they contain
logs, test XML, CMake cache, review scripts/patches and identities, no weights/packs/activations.
`baseline/`, `dp1/`, `dp2/` under the isolated Linux root are now frozen; make a new DP3
checkout from the source bundle rather than changing these measured snapshots.

Native module complete. The full TinyLlama integration remains; do not claim whole-model
streaming/performance from these operator results.
No quantizer, format/default, KV handling, model weights, runtime locks or congress prose changed.
Preserve initial full-file SHA
validation and distinguish its startup I/O from demand traffic in future evidence.

## Completed: C2 representation diagnostic (2026-11-03)

C2.0–C2.8 are COMPLETE. Full report and reproduction commands:
`REPRESENTATION_DIAGNOSTIC.md`; frozen contract `SPEC_REPRESENTATION_DIAGNOSTIC.md`.
The experiment is valid but its fixed local quality gate is **FAIL** for A10, S05 and S10.
Do not reinterpret this as a correctness failure or retry with changed thresholds/seeds.

- All21 real A05 code/FP16-scale/FP32-prefix parity checks match frozen B1 controls.
  All84 candidate pairs/63 W4 references were frozen before probe collection.
- RTX4090 teacher collection:64 windows/32768 tokens, exactly256 sampled rows per21
  projection; batch1/context512, eager FP16, TF32/cache off. Three tiny CUDA tests pass.
- CPU NumPy FP64 scoring retains all168 candidate +63 W4-reference rows,84 fit traces,
  signed/full/diagonal/realized-code/scale/endpoint statistics. No full-model PPL run.
- A10 G1/G2=.712965/1.489044; S05=1.019095/.590801; S10=.619749/.933420.
  S10 meets both mean thresholds but fails per-matrix protection (worst p1/p2=2.563668/3.282486).
  All conditions and outliers remain; no refit, favorable subset or matrix-wise mixture.
- Mac/Linux233 CPU tests + smoke + both goldens pass. Reader and no-harm mutations were
  caught, restored, force-recompiled and followed by passing tests. Tiny full21-matrix
  freeze→231-row→summary proof correctly returns UNAVAILABLE for zero reference energy.
- Linux full payload audit and Mac metadata-only independent arithmetic agree exactly,
  except the explicit verification label. No compute process remains; locked pip check passes.
  New native kernels/CTest, latency, VRAM savings or SSD streaming are NOT claimed.

### Recovery and immutable evidence

SSH: `ilkergalipatak@192.168.0.36`, key `/Users/ilkergalipatak/.ssh/harpq_ubuntu_ed25519`,
existing HostKeyAlias192.168.0.101; retain strict host-key checking.
Linux root: `/home/ilkergalipatak/harpq-representation.rJgnfF`.
Existing interpreter: `/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python`.
RTX4090, driver580.178.04, Ubuntu24.04/kernel6.11.0-28, ext4, Ryzen9 7950X;
torch2.7.1+cu126/torch CUDA12.6, NumPy2.3.5, transformers4.51.3, Python3.12.3.

Clean source snapshots: `preparation/` c16c512, `collection/` a56fb73,
`evaluation/` 66cc506, `analysis/` 87f7d3d. Full commits are in the report.
Do not edit these measured checkouts or overwrite `prepared/`, `probe/`, `results/`.
The earlier `preflight/`, `checkpoint-a/`, P0/C1/B1 roots also remain unchanged.

SHA-256:

```text
prepared/catalog.json  4c4becf4721830116fcef353f790be51f698bd931d4ae094d58ec12f4e0de299
prepared/protocol.json f47bbc4af8127f826e812f209676297cfc83a524918574054cb65d69607f6c27
probe/collection.json  f13fb5295946694f053f3bb63f5ec60997ccbe661a04169d581a3c0732a23764
results/results.json   dc2fd90b9f21f5a6572ec3abcadd3e9786773cb569eccb419d6d8649889f85dc
summary-linux.json     dfef163b63773daa27831d82086afd3ca04e456b2aa14bab061505773a1f7ebd
summary-mac.json       1c282c1441341cb9b8bf23fedca54a9c915991f3ab87c7f854a5d52ac2bf26d3
c2-final-evidence.tar.gz a1804c5f594332bb25fbabfbca608f41c2c0f5cba0cdef8f36a0141c0f6402e6
```

Small JSON/log archive is at the Linux root and Mac `build/c2-final-evidence.tar.gz`;
Mac extraction `build/c2-final-evidence.OFMPLG/`. No weights/NPZ/packs/activations inside.
Mac summary is separate from the archive, also copied/hash-checked on Linux.
Linux rehashed191 prepared files and21 probe NPZs; Mac checked85 prepared metadata files,
collection and results identities, but did NOT claim NPZ verification.
The report lists run/test logs; Mac final tests `build/c2-summary-mac.log`, Linux
`analysis-linux-tests.log`. `environment-final.log` records final hardware/pip/process state.

Source bundles, present in Mac `build/` as c2-NAME.bundle and Linux root as NAME.bundle:

```text
preparation 313e7884e217091e02b616319e7f57893ed3b0828e78f3e1ac3788157e20f3c9
collection  2e888d139a5f869f4027f6ae3a153ee57afd78f294a65ac2092eb09f88cf1d0e
evaluation  a4cca2e8ecb82dfdc99814a8d85b6d7d4497b68605097fd1500fee600c32ecad
analysis    2f55e53000dbd4a9a42b4939dac923f3b8b00228af1cb7a60057bc4852198248
```

Earlier preparation-only archive `c2-prepared-evidence.tar.gz` and Mac
`build/c2-prepared-evidence.rw9iNS/` remain, SHA
`d4df2cec044b6c46e7baf52f87700fa49a83d9810cbf8f8e2b990c3803996d60`.
Initial train-only hypothesis report `REPRESENTATION_DIAGNOSIS.md` is historical;
the new `REPRESENTATION_DIAGNOSTIC.md` contains the actual frozen-probe result.

### Next boundary, not an automatic experiment

Return to on-demand SSD→bounded RAM→bounded GPU model execution: specify/implement the
device-resident activation tensor boundary, ownership and CUDA stream/event dependencies,
then small real-layer parity and bounded native model integration. Preserve existing v2
and every supported prefix's reference semantics. Do not silently load a dense whole-model
weight copy or infer usable2-bit quality. Systems correctness and representation quality
are separate gates; B1's negative low-bit result remains applicable.

C2 authorizes no additional sweep, full-model PPL, 7B/MoE download, format/default promotion
or full-Hessian implementation. S-grid is diagnostic-only and incompatible with v2/native.
No push/merge was performed. Preserve the user's unrelated AGENTS.md (+93 Arduino/Blynk
lines) and the congress concept-only document. All model artifacts remain outside Git.

## Completed: B1 calibrated W4 baseline (2026-11-03)

All three preparations, full artifact freeze,20 fresh-process RTX4090 evaluations and independent
audits complete successfully in `/home/ilkergalipatak/harpq-w4-baseline.jd5fYi`. No active GPU
compute process remains. The experiment is valid, but the frozen quality triage decision is
**FAIL** (12/24 subchecks pass). HARP-Q p2 is9.52–9.86% / 11.51–11.87% higher PPL than paired
GPTQ4 on validation/test, and5.16–5.28% / 6.43–6.62% above grid RTN4. Symmetric-RTN and p4/FP16
checks pass; p4 is within1.17% of FP16, while p1 remains unusable. Every seed/prefix is retained.
All candidates were frozen before the first held-out score; no settings or stopping rules changed.

Frozen `artifact-set.json` SHA-256:
`ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034`.
Source snapshots: protocol `repo/` aba5e6d; preparation `preparation/`7c38a54;
baseline `baseline/`eb45414; proof `verified/`250883a; freeze `freeze/`b8d43ca;
all model measurements `evaluation/`04ed989; final independent checker
`analysis-audit/`e353cbe. Initial `summary-linux.json` and newer `summary-audit-linux.json` are
byte-identical. The newer checker also binds model/dataset identities to the hashed protocol.
Original payloads were rehashed on Linux. Mac independently reproduces every numerical value,
provenance field and raw-result hash, with only its explicit payload-verification flag false.

Mac/Linux201 CPU tests, smoke/goldens pass. CUDA synthetic gates validate all20 dispatches,
all prefix weights, unchanged shared parameters and exact32,768-target NLL accounting.
All154 projections in each preparation observe65,536 calibration tokens; HARP-Q/GPTQ pairs
share token IDs/order, and unquantized GPTQ TRAIN replay is exact. All prefix physical/logical
pack budgets match P0. Native q/down proofs cover24 checks (three seeds × two matrices × four
prefixes), max absolute error9.5367431640625e-7; these are correctness checks, not new native
CTest/throughput evidence. Dense generation allocated peak is2.111868GiB in every condition;
ITL medians12.202–12.472ms are diagnostic, not compressed-execution speedups.

Driver580.178.04 and the existing locked venv are reused. P0/C1 assets and upstream GPTQ
`2d65066eeb06a5c9ff5184d8cebdf33662c67faf` remain unchanged. No new model, dependency,
fitter/default/native/format or congress-document changes. No push/merge. The original
`build/w4-start-evidence.7faQHw/` archive is historical, not the completed-results archive.

Final small evidence mirror: Mac `build/w4-final-evidence.btIha1/`; Linux `evidence-complete/`
under the B1 root. All104 manifest-listed files verify on both hosts. The archive contains
raw results, inventories, source/license provenance and logs, not weights/packs/full activations.
`w4-final-evidence.tar.gz` (Mac `build/`) SHA-256:
`f54160753fffb961300983835d02b2879cb5911a9608b5295ac80602c2a69c34`.
Linux summary SHA-256: `757610157caf800f02bab18dd843de5ab65fcf7cd6d8091fd21728e05c0a44dd`.
GNU tar ignores Mac provenance extended headers; all content hashes still pass.
Final source recovery uses `w4-complete-checkpoint.bundle` / `recovery-complete/`, separate
from the unchanged measured checkouts. Verify the bundle/HEAD before using it on another host.

Historical B1 next-scope proposal (now narrowed/approved as C2 above): a bounded representation-quality follow-on addressing
base/p2 objectives and/or second-order compensation, with train-only diagnosis and a newly
frozen evaluation protocol. Larger calibration alone did not close the observed gap. Do not
promote this candidate, tune on B1 and call it unseen again, or launch7B/MoE/native model work
under this completed scope. Full20-condition table, byte/timing accounting and reproduction:
`W4_BASELINE_PILOT.md`. MoE remains explanatory in `MOE_FEASIBILITY.md`.

## Latest completed slice: C1 calibration (2026-11-03)

User approved analyzing 4-bit loss, improving calibration and retesting on RTX 4090.
Contract: `SPEC_CALIBRATION_PILOT.md`; new Linux root
`/home/ilkergalipatak/harpq-calibration.kDmHUl`. Reuse P0 assets/locked venv read-only; never
overwrite P0 prepared packs or results. Driver580.178.04 healthy, no compute process at preflight,
1.2 TB disk free, `pip check` passes. Train-only calibration; validation and fresh test windows
8–15 are evaluation only. Native and default reference behavior remain unchanged.

All preparation and eight GPU conditions complete. Legacy p2 / diagonal p2 PPL:
validation **13.535662 / 9.004859**; fresh test **24.643027 / 16.239854**. PPL decreases
33.4731% / 34.0996%, with identical physical/logical packet budgets. Diagonal p4 is +1.3305% /
+0.7021% over FP16; all predeclared C1 gates pass. Retain as opt-in, NOT as default: RTN4 is
still better (8.714992 / 15.648746); diagonal p1 has unusable PPL (55451.6 / 58614.8).
Main model execution is dense FP16 reconstruction; no compressed VRAM/throughput/Pareto claim.

Source/checkouts remain frozen: collection `3a99a7f`; fitter `22376c1` in `repo/`; evaluation
`58689f2` in `evaluation/`; native checker `d63c175` in `proof/`; result checker `33f5621` in
`analysis/`. `legacy/`, `joint/`, `diagonal/`, `collection/` and all results must not be overwritten.
Final documentation/source recovery is delivered separately as `calibration-checkpoint.bundle`
and `recovery/`. P0 and the primary Linux checkout/venv remain unchanged.

Mac/Linux 174 CPU tests, smoke/goldens pass; CUDA NLL/KV, collection and calibrated installation
gates pass. Existing explicit CUDA-ON/GCC12/SM89 native binary passes 16 calibrated all-prefix
checks (2 real matrices × 2 candidates × 4 prefixes), max absolute error 2.146e-6. No new full
native CTest claim. Profiler's first command omitted PYTHONPATH; corrected command passes and
failed log is preserved. Independent NLL/PPL, pairing/hash/byte and timing checks pass; no GPU
process remains. Full results, settings, limitations and commands: `CALIBRATION_PILOT.md`.

Small evidence archive `calibration-evidence.tar.gz`, mirrored on Mac at
`build/calibration-evidence/`, SHA-256:
`fb3474d09740f4816fd57b2d0d04dff0691a373c7178f4f86bd571feedd637de` (both hosts).
The independent summaries are byte-identical. Model weights/packs/full activations stay outside
Git and the small archive. No push/merge, dependency upgrade or congress-document update.

Next research gate: freeze broader separate calibration/evaluation and a strong calibrated W4
baseline; investigate residual RTN gap and unusable 2-bit base before native full-model/scaling.
These observed evaluation subsets are no longer unseen data for subsequent design choices.

## Completed: real-model P0 pilot

User now authorizes plan update and a bounded pretrained-model pilot on RTX 4090. This supersedes
the completed experiment's no-new-model authorization boundary, not its rejection decision.
See `SPEC_REAL_MODEL_PILOT.md`, `RESEARCH_PLAN.md` and active task entries. New isolated Linux root:
`/home/ilkergalipatak/harpq-model-pilot.XXprIs`. Primary checkout/venv and historical evidence remain
untouched. Driver 580.178.04 is healthy; GPU has no compute process at preflight, 58 GiB RAM and
1.3 TB disk free. Separate PyTorch CUDA wheel runtime is not the system nvcc 12.0 toolkit.
P0 completed on source `8e97d2b9c6c0b7c52b838f849699d0f4bc004749`: six conditions on
TinyLlama-1.1B/4096 held-out next-token targets. FP16/P1/P2/P3/P4/RTN4 PPL:
10.353681 / 1439700.047768 / 17.585211 / 11.484214 / 10.533099 / 11.501997.
P2 exceeds the predeclared +20% triage threshold (+69.85%); P4 passes +5% (+1.73%).
Decision: investigate low-bit representation quality before new scheduling. No novelty/Pareto claim.
All execution is dense FP16 reconstruction: allocated generation peak 2.111868 GiB in every
condition, warm synchronized-forward ITL medians 12.191–12.380 ms; NOT compressed/offload gains.
Full accounting, scope and next gates: `REAL_MODEL_PILOT.md`. Mac/Linux 164 tests, smoke/goldens,
and standalone CUDA model-oracle/KV/prefix gate pass. Six raw results verified; GPU process exited.
No new native CTest claim. Primary Linux checkout and all previous evidence remain untouched.

Evidence mirror: Mac `build/model-pilot-evidence/`, Linux root above. Final evidence archive SHA-256:
`781034f9774790241d1b0ad951b8df867ea94ed9d52fab8c657ef65d9747f06e` on both hosts.
Source bundle `build/model-pilot-runner.bundle` / Linux `model-pilot-runner.bundle` SHA-256:
`db057c1bfd3d05d751e2cd81b365ebfd93c1def066309d0cc3a0e09ba2f4afb1`.
`prepared/` contains 154 v2 matrix containers and the asset/token inventory; leave weights/packs
there, outside Git. Reproduction commands: `SPEC_REAL_MODEL_PILOT.md`. No push/merge performed.
Latest documentation/source recovery checkout: Linux root `recovery/`, cloned from
`model-pilot-checkpoint.bundle`; the measured `repo/` stays frozen at `8e97d2b`.

## Latest completed slice: borrowed validation V0–V8

Final experiment decision: **reject**, after the allowed confirmation also misses the regression
gate. Confirmation primary: control 9.346279 ms, candidate 8.508859 ms, median paired speedup
1.098417; all five primary pairs improve. Other paired median ratios exceed 1.05:
`tail/p1/repeat/gpu1` = 1.068267 and `wide/p4/repeat/gpu32` = 1.05008266. Do not round the latter
down to a pass. No third block or threshold adjustment. All 5040 full/confirmation trials and
25200 calls pass functional checks; this is a performance acceptance failure, not numerical failure.

The candidate validator, private headers/test and cached runtime switch are removed in `1f4c725`.
Codec/cache runtime and native CMake files match pre-experiment `070fa08`;
explicitly requesting the rejected option now fails configuration. Owning variant provenance,
strict benchmark oracle and paired research runner remain. The experiment is recoverable at
`9d384fd` and in `measurement.bundle`; the measured Linux checkout/evidence are unchanged.
Source-binding hardening `8597261` was developed on Mac while Linux remained frozen at `9d384fd`;
recorded CMake source roots pass the new guard.

Final clean delivery source `1f4c72535465e7423b04ee53bf83d15d51af61ec` was tested separately at
`/home/ilkergalipatak/harpq-validation.SzSrdR/delivery`. Mac and Linux each pass 158 Python tests,
smoke and golden checks. Restored Mac codec passes direct Clang ASan/UBSan; Mac CMake is absent,
so no Mac CTest result is claimed. Linux CPU-OFF/io_uring-ON passes 10 tests with 12 explicit
CUDA-only skips (5.15 s); CUDA-ON/io_uring-ON passes **22/22 with no skips** (107.27 s), GCC/G++12,
SM89, Release, diagnostics OFF. The removed experimental validator accounts for the change from
23 candidate CTests to 22 delivery CTests. An explicit borrowed-ON configure exits 1 with the
intentional rejection message. Owning-path smoke passes **42 trials / 84 calls**; all 67 artifact
hashes verify on Mac. This final smoke is correctness evidence, not a third performance block.

Logs/CMake caches/CTest details: delivery `build/final-{python,cpu,cuda,smoke}.log`,
`build/rejected-on.log`, `build/validation-{cpu,control}/`, and
`build/cache-evidence/final-owning-smoke`. Mac mirror: `build/validation-check/delivery/`.
Cross-host final evidence archive SHA-256:
`b4b2fd237066cb908467970a85fc0cbd176ef29bbbfc9acda7cc80d3070c0f38`;
final smoke summary: `6e43ce62e1514a74d5875f14092f24a6a08e527ebf05347d0a63ef545ae1a627`.
Raw results, full settings, rejection ratios and observer-I/O limitation are in HOST_BASELINE.
The primary Linux checkout, unrelated AGENTS.md user edit and concept-only congress document
remain untouched. No additional experiment, default activation, push or merge is authorized.

Re-run delivery correctness using the existing locked environment:

```sh
make test smoke golden-check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake -S . -B build/validation-cpu -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/validation-cpu -j 8
ctest --test-dir build/validation-cpu --output-on-failure
cmake -S . -B build/validation-control -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DHARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/validation-control -j 8
ctest --test-dir build/validation-control --output-on-failure
```

## Historical experiment progress (superseded by the final decision above)

V7 first full block completes all 2520 trials / 12600 calls on measured source `9d384fd` with
all numerical/traffic/policy/memory checks. Primary warm RAM32 median: control 9.336540 ms,
candidate 8.493588 ms; median paired speedup 1.100919, all five pairs improve. The block decision
is nevertheless `reject`: `tail/p1/alternate/gpu1` exceeds the 1.05 regression gate (median
candidate/control 1.101981, range 0.963356–1.414801). This warm GPU-hit condition has no measured
SSD/H2D traffic; timing ambiguity is not proof that the regression is harmless. Use the single
preauthorized identical full confirmation block, with no code/threshold/fixture changes and no
excluded conditions, at `build/cache-evidence/validation-confirmation`. Preserve the first block
at `validation-sweep`. The final rejection and rollback are recorded above.
Known measurement limitation: a read-only archive/copy of first-block evidence occurred during
the early confirmation block (transfer command 5.18 s, observed progress about 350/2520 afterwards).
Do not hide this observer I/O or exclude affected trials; no further evidence transfers while
confirmation runs. First-block 2538 artifact hashes verify on Mac.

V4/V5 and checkpoint C pass. Runner source `9d384fd` passes 157 Python tests on Mac and Linux;
CPU-OFF has 11 passes/12 explained skips. RTX smoke verifies 252 trials / 504 calls, all three
shapes and both extreme prefixes. No speedup decision follows from smoke. The clean measured
checkout is `/home/ilkergalipatak/harpq-validation.SzSrdR/measurement`;
the initial `repo` with baseline/V1–V3 logs remains intact. Bundle SHA-256:
`0cea368c2459d059f897d1db48c579fc6a9968f39be17c73dece37eb30d68e6f`.
Both variants were rebuilt there. Raw smoke evidence and hashes are under its
`build/cache-evidence/validation-smoke`, mirrored at Mac `build/validation-check/measurement/`.
V6 passes: skipped-RAM-CRC mutant fails the poisoning assertion, then extraction-time restoration
recompiles `cached_chunk_session.cpp.o` and the cache test passes (73.95 s). Clean measured source
passes 23/23 CTests in each explicit CUDA-ON variant (107.14/107.47 s), no skips; Linux GCC12
ASan/UBSan passes the exhaustive validator test. Mac sanitizer and the other two rejected mutants
are recorded below. Host sanitizer success is not device memcheck coverage. V7 subsequently ran
in the clean `measurement` checkout, output `build/cache-evidence/validation-sweep`.

The user approved the V0–V8 implementation sequence with "Uygula". V0/V1 and checkpoint A pass
in isolated `/home/ilkergalipatak/harpq-validation.SzSrdR/repo`. Baseline `fcc68a3`: 152 Python tests
on each host, Linux CPU-OFF 10 passes/12 explained skips, CUDA-ON 22/22 passes (107.77 s).
Profile: RTX 4090, driver 580.178.04, CUDA 12.0.140, kernel 6.11.0-28, GCC/G++ 12. The verified
start bundle SHA-256 is `11acbcba32cea06ecd0e183f2d05e362659e1d15ff8f8ca6cda6193b71acea21`.
V1 adds only a private allocation-free validator; public owning decoder is unchanged. Mac Clang
ASan/UBSan and Linux UBSan pass exhaustive 65,536 half patterns, golden/unaligned/truncation/error
and allocation tests (the counter also detects owning-decoder allocations). Linux CPU now has
11 passes/12 explained skips. V1 red evidence is a missing-symbol failure before implementation.
Mac CMake remains unavailable; direct sanitizer builds are not CTest or NVIDIA performance evidence.
Logs: Mac `build/validation-check/`, Linux `build/baseline-*.log`, `build/v1-final.log`.
V2a/V2b pass: default-OFF build option and the two cached call sites are connected. Both explicit
CUDA-ON variants pass 23/23 CTests with no skips (candidate 107.43 s, control 107.13 s). The new
scratch assertion failed before integration (`build/v2b-red.log`) and passes afterwards. Mac stub
compilation succeeds with both flags. Missing-last-scale and accepted-trailing-byte mutants fail;
restored source is identical to V1 and freshly compiled Mac ASan/UBSan passes. Mutation binaries
are separate files, never the evidence executable. V3 followed with provenance/integration proof.
V3/checkpoint B pass: runtime-owned variant reporting is now in probes/benchmark, including the
unchanged serial validation path. Both variants pass cache lifetime/GEMV CTests (76.94/77.10 s),
and Mac still passes 152 Python tests. Missing-provenance and wrong-variant checks fail as expected;
logs `build/v3-{red,wrong-variant,candidate,control}.log`. V4 then added the strict benchmark oracle.
No speedup was claimed at this stage. Primary checkout,
historical evidence, unrelated AGENTS.md and concept-only congress document remain untouched.

Engineering resumed after the separate congress concept document (`a4996fd`). The user approved
`SPEC_BORROWED_VALIDATION.md` with "Onaylıyorum devam et": remove validation-only temporary storage
in cached RAM-hit/SSD-miss paths while preserving every check and owner. The V0–V8 implementation
sequence and task list are now approved in `tasks/plan.md` and `tasks/todo.md`.
The runtime switch was implemented/default OFF, measured, then removed after rejection. Earlier
test counts below describe historical diagnostic source, not the delivery runtime.

Cache diagnostics D0–D5 are complete after "uygula": collector `ffdeb2f`, runtime markers/fault
proof `259f9fe`, measured runner/source `1f9ccf139c1bbb0e1bd84305861201399889b6f0`.
Workspace: `/home/ilkergalipatak/harpq-cache-diag.b0Idpr/repo`. Mac/Linux: 152 Python tests;
explicit CUDA-ON with diagnostics OFF/ON each passes 22/22 CTests. CPU-OFF: 10 passes/12 explained
skips. Final clean-source smoke: 84 trials / 168 calls; full sweep: 1260 trials / 6300 calls.
All outputs, traffic, policy, memory and phase/source counts pass; all 126 source hashes match.

Wide prefix-4 warm RAM32: OFF 9.036 ms, ON 9.213 ms; ON host-validation region 6.588 ms.
Zero-retention ON: 8.448 ms SSD submit/wait and 5.481 ms host validation. These are combined
host intervals, not pure NVMe, DMA or kernel service. Three of 126 workload groups exceed the
predeclared 5% paired-median warning and are labelled intrusive. Full ranges and limits are in
HOST_BASELINE. No runtime optimization, overlap, tool repair, model download or publishing occurred.
The primary checkout, unrelated AGENTS.md edit and K9 workspace/evidence are untouched.

Diagnostics remain compiled out by default; the public API, kernel, synchronization and integrity
checks are unchanged. The bounded collector reports a conservative 648-byte storage allowance.
Mac Clang ASan/UBSan and Linux UBSan cover the collector; no new full-runtime sanitizer or device
memcheck success is claimed. Mac CMake is absent, so Mac native validation is the explicit direct
compiler test, not CTest. The historical device-instrumentation launcher limit remains unresolved.

Four deliberate mutants are rejected/restored: double counting, missing unwind, inconsistent
totals, missing runtime root. A restoration initially carried an mtime older than its mutant
object: correct source hashes but stale executable. The active-observation gate caught it
(`available=0`, `closed=0`). Extraction-time mtimes (`tar -m`) and a build log confirming the
affected object recompilation restored the passing gate. Failed `diag-final-on.log` and
`diag-investigate.log` are retained; the passing final ON evidence is `diag-restored-on.log`.
Never treat source equality alone as proof of mutant removal from an executable.

Measured full sweep starts from a clean `1f9ccf1`; earlier overlays are retained under ignored
`build/diag-transferred-sources/` and reconciled before that run. Full artifact directory:
Linux `build/cache-evidence/diag-sweep`, Mac `build/diag-check/linux/cache-evidence/diag-sweep`.
All 1277 artifact hashes and 31 transferred log hashes verify on Mac. Final smoke evidence is
`diag-smoke-final`; an earlier passing `diag-smoke` is separate. Synthetic pack fixtures alone
were created/removed by their owning temporary-directory runner; no original packs were changed.

| Diagnostic evidence | SHA-256 |
| --- | --- |
| 126-file `source-final.sha256` | `f03e703927f25c19142ced802b093fe2d1c810af7edf2404b4dbc3cbb1c03f01` |
| Source-only `diag-source.bundle` | `001491ad961b07b5e56d26b58b16ee1257b05f8b60ceb46d2195d474c1e405c4` |
| OFF benchmark | `becfd86ae6ad22119a1ccbea9386d2a1bfc874fe0ea505b21766b40e3394c377` |
| ON benchmark | `e13e7e4d39d400fb72676f3875c524ecd5af76e794a6e6f40963f0844477dfe7` |
| Full `summary.json` | `4a859a7c39ef29dd76c0eee00606006241fd7fba4c519d5e4ef4790a73fa214f` |
| Full `sha256.json` | `eea1d5ab6156e67a7596e32d6bd872eff3cb7449f44556d0aebcefa619c639d4` |
| `diag-final-off.log` | `61b584f90006996a9aef32d8983c04257030d363668aa19dc42b76fef1189906` |
| `diag-restored-on.log` | `967127890fe720104e10a8a7f0ca66af767627813744712c1c47640c4f3d1ffe` |
| `diag-final-cpu.log` | `0b8e8d579cb379afda02991d17b734bf5656fdaf658223ff6a6aaa5dc186c5e1` |
| `diag-final-python.log` | `404ad08de29752bbd084c89c2182c6f610dac0a572af0d512370d1126f916251` |
| Mac `mac-final.log` | `5614c0cc4e566b83a438a229a927732358223ed7e012312893cb9821585774cc` |
| `diag-logs.sha256` | `1cf83fdaa185c2b9c2a88c2c13cd819ed58ab874b1e699cb30e9e3211caa40a8` |

K9 matched measurements and K10 evidence/recovery are complete after explicit user approval of
checkpoint D and the RTX 4090 comparison. Tested source: `25d5f11`, independent oracle `ae5d13b`.
RTX 4090: 1260 full trials / 6300 calls and 42 smoke trials / 84 calls pass; CUDA-ON 20/20 CTests,
zero skips. Mac/Linux: 147 Python tests pass. All 121 source hashes match. Wide prefix-4 repeated
A medians: serial 18.489 ms, zero 18.452 ms, GPU32 1.477 ms, RAM32 9.050 ms; approximately
113 ms construction/SHA is separate. Pressure and clearing reduce/remove benefit; some cache
cases regress. See HOST_BASELINE for ranges/counters/limits and the K9 report/recovery below.
No runtime/kernel/policy tuning, trained-model downloads, toolchain repair or publishing occurred.
The user's subsequent "devam et" accepts checkpoint E delivery; "uygula" then approves
`SPEC_CACHE_DIAGNOSTICS.md`. The diagnostic implementation/proof state is recorded above.
The historical K9 recovery bundle remains the `ea8721e` checkpoint, not current diagnostic source.

K8 is complete after the user's "Devam et" following K7: source `0e03e8b` on both hosts.
RTX 4090: 20/20 CUDA CTests, no skips; 282 cache cases / 2454 calls; focused host UBSan passes.
Mac/Linux: 140 reference tests pass. Seven deliberate mutants were rejected and restored.
Final Release testing also found a real v2 stage-seed race: both cached and serial v2 execution
now finish default-stream initialization before nonblocking compute. The delayed-seed regression
fails against NumPy without this fix. All 118 source hashes match. Checkpoint D's functional
evidence was subsequently approved by the explicit K9 request recorded above.
Device memcheck still cannot instrument the application. No performance claim, model download,
package/driver repair, publishing or primary-checkout modification occurred. See the K8 report below.

K7 ordinary-RAM retention and promotion is implemented after explicit user approval:
implementation `dad32e1`, proof `651f05f`. Lookup is GPU → RAM → SSD with independent tier
budgets and one pinned staging slot. RTX 4090: 20/20 CUDA CTests, zero skips; 160 session cases /
1578 calls; four rejected mutants restored. All 118 source hashes match. A fitting RAM-only warm
prefix reads zero SSD bytes but still copies/uploads its logical weights. K8 subsequently extends
that proof above; K9 now adds matched measurements. See the K7 evidence and current recovery below.

K6 is complete after explicit user approval: implementation `2b79022`, expanded proof `b5b3aee`.
GPU-only retention reuses verified packets across calls; fitting warm calls have zero weight
SSD/H2D traffic. RTX 4090: 20/20 CUDA CTests, no skips; 84 session cases / 739 calls; host UBSan
and five mutation checks pass. All 118 source hashes match. The user subsequently approved
checkpoint C and K7 above. At the K6 milestone RAM Run was still gated; no latency claim.

K5 is complete after the user's "devam et" approval of checkpoint B: Run implementation
`23fba88`, expanded proof `91298c5`. Real v2 files execute through a persistent zero-retention
session and the unchanged CUDA GEMV. RTX 4090: 20/20 CUDA CTests pass, zero skips; the new gate
covers 41 cases / 213 calls. Host UBSan and five mutation checks pass. All 118 source hashes match.
At that K5 milestone retention was gated; the subsequent K6 evidence is recorded above/below.

K4 is complete following the user's explicit approval: ownership source `47183e5`, expanded
lifecycle proof `ebb8a5a`. RTX 4090: 19/19 CUDA CTests pass, zero skips; focused host UBSan passes.
Mac/Linux: 139 Python tests pass; Linux CPU-OFF eight pass/eleven explained skips. All 117 source
hashes match. This historical checkpoint B was subsequently approved for K5 above.

Prior checkpoints: the user approved `docs/SPEC_WEIGHT_CACHE.md` / D-033 ("tamam uygula").
`tasks/plan.md` and `tasks/todo.md` K0–K10 execution plan/tasks are approved ("devam et").
K0–K2 are complete at `14c059a`: Python and native deterministic retention policies, not a GPU
weight cache yet. 139 Python tests pass on Mac/Linux; 18/18 CUDA-ON CTests pass without skips.
CPU-OFF: eight passes/ten explained skips. Python/native replay matches 29 traces / 3563 events;
Mac ASan/UBSan, Linux policy UBSan and two rejected mutants provide additional coverage.
The user approved checkpoint A with "devam et". K3 (verified-RAM-to-pooled-GPU bridge) is complete
at `d60cd25`; the subsequent K4 ownership gate is recorded above and below. Fresh K3 Linux
profile/CPU gate on `cde872e`: driver 580.178.04, 139 Python tests passed, CPU-OFF eight passed/ten
explained skips. K3 passes all 18 CUDA-ON CTests, focused host UBSan and three mutation checks.
All 112 selected source checksums match after restoring the deliberate mutants. The isolated Linux
workspace is clean at the committed source; the complete recovery bundle below includes its docs.
The unrelated AGENTS.md user edit, primary Ubuntu checkout and existing CUDA kernels are untouched.

Previous milestone: C1–C9 bounded v2 execution and matched-capacity measurements are complete.
The user requested proceeding after checkpoint C. Source `f369244` adds a checked benchmark
around the unchanged C++/CUDA serial path; no kernel, packet default or runtime algorithm changed.
122 Python tests pass on Mac/Linux; all 17 CUDA-ON CTests pass without skips. CPU-OFF remains a
separate gate (seven pass/ten explained skips), not a statement that the GPU is unavailable.

195 full trials and 15 smoke trials on RTX 4090 compare 64/256/1024 KiB caps. For synthetic
`257x32769`, prefix 4, execution medians are 34.551 / 18.637 / 13.816 ms; startup validation is
separately 61.331 / 55.963 / 55.802 ms. Small `129x7` rows fail the <=1.2 read-amplification goal
at 1.594 for every cap. See `HOST_BASELINE.md` for ranges, memory tradeoffs, byte accounting and
limits. This is not LLM throughput, optimized W4 acceptance, lazy startup or copy/compute overlap.

Approved spec `docs/SPEC_CHUNKED_CONTAINER.md` and D-032 retain the 256 KiB default, whole-stage
rollback and mandatory SHA/CRC. C8 test workspace:
`/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/validated-repo` (now with tested source overlays).
The primary Linux checkout and unrelated user AGENTS.md edit remain untouched. Use the complete
chunk-capacity recovery bundle/clean clone below, not an older bundle or the test workspace HEAD.

Previous v1 Linux verification: 2026-10-30 Europe/Istanbul on native Ubuntu 24.04 / RTX 4090,
driver `580.178.04`, code checkpoint `aede20cd5009703b78ce688572be41bd2f7c9ff0`.
All 87 Python tests pass on Mac/Linux and all 15 CUDA-ON CTests pass on Linux. The native v1 reader
now validates actual Python-written manifest/index/pack files and exposes matrix descriptors to
the public C++ `RunContainerGemv` API: real O_DIRECT reads → registered host slot → pooled GPU
destination → existing serial progressive GEMV. Its 47 CPU/GPU contract cases cover every prefix,
metadata round trips, missing optional packs and malformed/corrupt input. Mac ASan/UBSan, Linux
host UBSan and three reader mutants pass their intended checks. The test weights are synthetic;
this is not a real LLM, cache/overlap result or performance claim. CUDA memcheck's previously
diagnosed launcher failure remains unresolved, not passing evidence.
Historical five-trial 1 MiB SSD-to-GPU throughput (checkpoint `298a197`) improved from 2.246 to
2.719 GB/s with the fixed destination pool and CRC enabled. That measurement was not repeated or
relabelled as streamed-GEMV throughput; full ranges and scope are in `HOST_BASELINE.md`.
Earlier Mac and performance evidence is dated separately below. This file is the recovery source if the
Codex task cannot be handed off directly.

Earlier native work: CRC acceleration `6da9b95`, destination diagnostic `47c8c55`, fixed pool `c003163`,
matched bridge comparison `298a197`, streamed GEMV `5399b18`, and native containers `aede20c` are local on
`codex/crc32c-acceleration`. No merge or GitHub push has been performed. Runtime acceleration is
retained. Native container-to-GEMV integration is complete. Work directory:
`/home/ilkergalipatak/harpq-container.CnHfk1/repo`; primary Linux checkout remains untouched.
This slice is serial stage accumulation, not fused multi-packet overlap or a full-model runtime.

Driver blocker resolved on 2026-10-30 after the user's reboot: loaded and installed NVIDIA module
versions are both `580.178.04`, `nvidia-smi` succeeds, and the bounded 64 KiB H2D probe passes.
Before reboot, loaded `580.173.02` versus installed/NVML `580.178.04` produced a driver/library
mismatch and `cudaErrorCompatNotSupportedOnDevice`; those failed probes are not passing evidence.
No reboot, package repair or security-setting change was performed by the agent. Full new-driver
verification passed in an isolated Linux clone; the main Ubuntu checkout is unchanged.

## Repository

- Remote: `https://github.com/ilkergalipatak/harp-q.git`
- Working branch: `codex/crc32c-acceleration` (local; no merge or push yet)
- Latest measured cache source/tooling: `25d5f11069087e7fc018f625d3365d8e21b1c298` (K9).
- Latest validated runtime cache source/proof: `0e03e8b670fedc26354ccabcab1c3a21474fd7ff` (K8).
- Prior validated two-tier source: `651f05f6a4d5bcf5e6c40e91bbc30f0c58f703eb` (K7).
- Prior validated GPU-retention source: `b5b3aee5c82557b8b0c883f635b8fb6fbb4af75b` (K6).
- Prior validated zero-retention source: `91298c52ad7b937ac143fced0fb9a6c34dd343f0` (K5).
- Prior validated session/lifecycle source: `ebb8a5ad8654fc3f771e767ab3760adfa2d65c8d` (K4).
- Latest validated RAM-to-GPU transfer source: `d60cd252daf4042cec6260e30799c1ceb5e57695` (K3).
- Latest validated policy/CPU/CUDA-regression source: `14c059a43b17b37637f64e4f9909db71311708bd` (K0–K2).
- Latest matched-capacity measurement source: `f36924469a6dc26e70d8eab4915b5936d0c9822a` (C1–C8).
- Functional runtime checkpoint: `b8f763906368517faf09bc685c6c76fb899d825a` (C1–C7).
- Reference-only checkpoint: `b1a20e1b9190042b754e99b01a35e7e9c37722ca` (C1–C3).
- C8 Linux tests used the isolated `f834b0f` clone plus source overlays, byte-verified against the
  latest source commit. Use the complete bundle/new clean clone below, not that old Git HEAD,
  to recover the implementation.
- Previous pooled-transfer performance source: `298a1974c235d0167ac7d262a1b9d1f40dc77e73`, source-list SHA-256
  `4c8a7f0d8e1211822ea043fdb711670e9d4844d17ab6bba7299e8fba3d500ef4`
- Historical clean-checkout SSD-H2D baseline: `decdf707f4963b0aefae83d9252b304ef8728cc5`
- Historical GEMV/performance baseline: `2a6c481a077fd11e46fc5e68a6da10b78389a9d5`
- Python package: `harpq`, Python 3.11+
- Native floor: CMake 3.24+, C++17; CUDA toolkit 11.8+ when enabled
- Validated Mac runtime: Python 3.12.14, NumPy 2.3.5
- Validated Ubuntu runtime: Python 3.12.3, NumPy 2.3.5
- Dependency locks: `requirements/runtime.lock`, `requirements/build.lock`

The repository-relative layout is portable. SSH keys, host addresses, model weights, generated
packs, raw profiles, and benchmark artifacts are intentionally absent from Git.

## Implemented state

Python remains the semantic and offline oracle:

- `quantization.py`: deterministic tile-capable signed-int2 `2+2+2+2` residual quantization,
  packing, prefix decode, and progressive matmul.
- `distortion.py`: activation-weighted MSE, empirical Hessian proxy/error, stable KL, and prefix
  profiles.
- `integrity.py`, `container.py`, `matrix_codec.py`: CRC32C/SHA-256, versioned manifest/binary
  index, 4 KiB pack alignment, stage codec, dependency checks, and optional fallback.
- `chunk_codec.py`, `chunk_runtime.py`, `chunk_container.py`: lossless tile-row chunks,
  matrix-wide atomic stage commit, opt-in v2 file format and bounded POSIX reader (`FORMAT_V2.md`).
  Native v2 now consumes these files; the offline quantizer still owns resident source matrices.
- `allocator.py`: exact precedence-aware multiple-choice knapsack reference.
- `scheduler.py`, `simulation.py`: deadline/cache policy, dependency-safe eviction, physical versus
  logical byte accounting, deterministic trace serialization, and exact replay.
- `synthetic.py`: small deterministic Transformer for prefix functional accuracy.
- `hardware.py`: passive capability report and bounded opt-in Linux RAM/fio/CUDA probes with target
  filesystem and fio provenance.
- `cli.py`: `doctor`, `profile-host`, `demo`, `quantize`, `inspect`, `simulate`, and `replay`.

The first three native correctness/performance-bring-up slices are validated:

- `native/src/stage_codec.cpp`: dependency-free little-endian stage payload decoder, manual FP16
  conversion, signed-int2 prefix dequantization, CPU progressive-linear oracle, geometry checks,
  and incremental CRC32C. GNU-compatible x86-64 builds now select an SSE4.2 CRC path at runtime;
  other targets retain the portable loop. `HARPQ_FORCE_PORTABLE_CRC32C=ON` forces the control path
  for differential tests, never disables checksum validation (D-028).
- `scripts/generate_native_golden.py`: deterministic Python-to-C++ golden generator. Its checked
  fixture uses original shape `5x9`, padded shape `8x16`, tiles `4x8`, group size 4, a `2x2` tile
  grid, edge padding, four stages, and prefixes zero through four.
  Its `--streamed` fixture adds procedural signed-int2/FP16 stages with original shape `3x129`,
  padded `128x256`, default `128x128` tiles and group size 32. Both headers are drift-checked.
- `native/src/cuda_oracle.cu`: correctness-first CUDA stage materialization plus pedantic cuBLAS
  SGEMM. It remains the differential oracle, not a throughput implementation.
- `native/src/progressive_gemv.cu`: batch-one asynchronous fused GEMV. It decodes a contiguous
  signed-int2/FP16 residual prefix directly from device views, accumulates in FP32, and never
  materializes an FP32 weight matrix. Pointer/count contracts and buffer lifetimes are explicit.
- `native/benchmarks/h2d_benchmark.cu`: bounded, page-aligned `cudaHostRegister` H2D denominator
  with CUDA-event timing and sampled D2H checksum verification.
- `native/benchmarks/destination_benchmark.cpp`: bounded serial fresh-versus-reused CUDA
  destination diagnostic using the existing host ring; no production pool or SSD access.
  `scripts/benchmark_destinations.py` validates paired trials and preserves evidence.
- `native/benchmarks/gemv_benchmark.cu`: exploratory direct-decode versus matched-naive W4 timing.
  The W4 path is CPU-oracle checked and the JSON explicitly says `acceptance_evidence=false`.
- `native/src/packet_ring.cpp`: contiguous page-aligned slots with distinct format-I/O and host
  allocation alignment, generation-tagged move-only leases, and deterministic
  `free -> filling -> ready -> H2D-in-flight -> free` transitions.
- `native/src/packet_io_posix.cpp`: synchronous buffered `pread` correctness backend with exact
  extent validation, `EINTR`/partial/EOF handling, cancellation, logical CRC32C, required-versus-
  optional failure policy, backpressure, and explicit legacy-unpadded-tail telemetry.
- `native/src/cuda_packet_ring.cpp`: exact-or-fail whole-ring `cudaHostRegister`, one owned
  nonblocking copy stream, per-slot events, a pread-to-H2D compute-stream wait, and shared CUDA
  ownership across filling/ready/in-flight leases. Unprovable DMA safety or failed unregister is
  fail-closed with `SIGABRT`; memory is never silently recycled or freed.
- The canonical v1 Python writer now zero-pads each non-empty pack tail to 4096 bytes while readers
  retain buffered compatibility with old unpadded terminal tails.
- Root/native CMake: `HARPQ_ENABLE_CUDA=AUTO|ON|OFF`; explicit `ON` fails without CUDA, while a
  CPU-only test run records all ten CUDA-dependent tests as explained CTest skips. CUDA architectures
  supplied through CMake or `CUDAARCHS` are preserved; otherwise the project defaults to `sm_89`.
- CPU CI runs the Python suite, CLI smoke, generated-fixture drift check, and native CPU CTest on
  macOS and Ubuntu. The Linux job installs liburing and builds the direct-I/O adapter in `AUTO`
  mode; macOS records a reasoned direct-I/O skip. Both jobs record explicit CUDA skips.

The fourth slice passed its Linux correctness gate on 2026-10-29:

- `native/src/direct_packet_io_linux.cpp`: Linux CPU-only `io_uring + O_DIRECT` adapter using strict
  `STATX_DIOALIGN`, bounded ordinary reads into `PacketRing` slots, cooperative cancellation,
  logical CRC, and a distinct legacy `buffered-only` outcome. It has no fixed-buffer registration,
  fork support, or throughput claim. The fifth slice composes it with CUDA ownership below.
- `scheduler.py` trace v2: caller-supplied ordered `ServiceObservation` values, exact
  `(service_class, logical_bytes, physical_io_bytes)` rolling-p95 buckets, auditable estimate
  sources, and unchanged v1 replay. I/O/H2D component durations are audit-only; the observed
  critical path drives deadlines.

The fifth slice adds a lifetime-safe storage-to-device path:

- `CudaDirectPackFile` retains a private CUDA ring facade and drains outstanding original CQEs
  before releasing its registration owner. Ready packets remain usable after both caller facades
  are destroyed. Required/optional/backpressure/cancellation semantics remain those of the reader.
- `CudaPacketTransfer` owns the destination allocation and H2D lease; destruction proves DMA
  completion before releasing either. Consumers must retain it through downstream compute.
- Host-observed storage-submission-to-device-ready durations use service class
  `direct-h2d/host-observed-v1`; failed or abandoned transfers emit no successful sample. The caller
  supplies global sequence IDs when exporting. CPU polling, CRC, dispatch and per-upload allocation
  remain part of the critical path; these are not isolated device-event timings.
- `scripts/check_native_feedback.py` checks the native fixture's nine observations against exact
  byte/class buckets, default p95 selection and deterministic trace round-trip/replay.

The measurement slice adds `harpq_transfer_benchmark` and `scripts/benchmark_transfers.py` without
changing runtime algorithms: bounded QD1 direct/bridge timing, fio QD1/QD8, and isolated pinned H2D.
It records five-repeat medians/ranges, raw commands, snapshots and hashes; no acceptance/model or
overlap claim. Full settings and current results are in `HOST_BASELINE.md`.

The native container slice adds `HARPQ::container` and `HARPQ::container_gemv` (D-031). The reader
has bounded metadata, private pinned JSON/SHA headers, canonical-path and progressive-geometry
validation, and retained pack descriptors. The GPU API takes caller input/bias vectors, not test
sample metadata; it reports effective prefix, stop reason and read/application byte accounting.
Each host/GPU packet buffer is capped (64 MiB default); this is not a total-memory cap. Mandatory
startup hashes scan all present packs without loading whole packs into RAM. See verification below.

The v2 slice adds `ChunkedContainerReader` to `HARPQ::container` and the opt-in
`HARPQ::chunked_container_gemv` / `RunChunkedContainerGemv` API. Private file/hash/JSON helpers
are shared without changing v1 behavior. Runtime validates/decode-checks one chunk, uploads it
to one reusable device packet, then accumulates its local contribution into a candidate output.
Only an entirely successful stage swaps candidate/committed outputs. Optional payload failures
discard the stage; base, file-identity, arithmetic and CUDA failures remain fatal. Actual packet,
validation-copy, vector and wasted-work accounting is reported separately (`FORMAT_V2.md`).
No full FP32 weight matrix, new kernel algorithm, cache, overlap or active-KV paging is added.

Architecture decisions are in `DECISIONS.md`; file/layout contracts are in `FORMAT.md`; benchmark
gates are in `BENCHMARK_PROTOCOL.md`; the measured host summary is in `HOST_BASELINE.md`.

## Verified commands and results

### 2026-10-30 — matched chunk capacity and recovery (C8–C9)

Code `f369244`, contract/test checkpoint `f6c01ca`. Reuse checkpoint C's explicit ON/Release
CMake settings in `validated-repo`, then run:

```sh
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_chunks.py \
  --build build/chunk-cuda --scratch "$PWD/build/chunk-scratch" \
  --output build/chunk-evidence/cap-smoke --smoke
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_chunks.py \
  --build build/chunk-cuda --scratch "$PWD/build/chunk-scratch" \
  --output build/chunk-evidence/cap-sweep
```

The new output directory must not exist. Native shape/cap/iteration bounds and all error exits
are checked; the Python runner independently validates every warm-up/measured output and exact
work/allocation counts. Startup reports constructor wall time (metadata plus SHA, not pure hash)
and index/present-pack hash volume. Full settings, results and all limits are in
`BENCHMARK_PROTOCOL.md` / `HOST_BASELINE.md`; no timing is reused from the old transfer benchmark.

122 Python tests, doctor and both goldens pass on both hosts. CUDA: 17/17, no skip; CPU-only:
seven pass/ten explicit skips. The new benchmark harness, compiled with strict G++12 host UBSan,
passes 15 real-GPU cases. Its linked runtime/kernel archives are not instrumented in that build;
the preceding C7 host-runtime sanitizer evidence remains separate. Device memcheck is still
unresolved. In-memory mutants disabling numerical checks or exact counter comparison trigger
two and twelve failed assertions respectively; no mutated code is retained.

All 106 source hashes match Mac/Linux. All 33 smoke and 210 sweep artifact hashes validate after
transfer to `build/chunk-cap-check/linux/`; raw logs and synthetic weights stay out of Git.
Source-manifest/binary/summary hashes and the test workspace are recorded in HOST_BASELINE.
Additional log hashes: `c8-cuda.log`
`06ee30129d398bd6c326c4c338eaecf81bf4e907eabdd60f45d8583712532fef`,
`c8-final-cpu.log` `9317a07094d3a8384b5c77ec19ab646f874085fa4f9c2f6f8438fb575fbc6a11`,
`c8-ubsan.log` `e460872f07e9dcbfa4e64e53446fd996232f6a2c23427df978c46867b55d5279`.

### 2026-10-30 — native v2 GPU checkpoint C (C4–C7)

Source commits: shared private safety `ff0a5b5`, native reader `52f4f3e`, transactional GPU
composition `c667112`, expanded failure/allocation tests `b8f7639`. No dependency or v1 wire/CLI
change. Technical review covered malformed-input admission before weight scans, checked chunk
geometry, immutable retained descriptors, distinct candidate/scratch buffers, exception scope
and completion before packet reuse. Two intentionally broken variants were tested separately;
no mutated source is shipped.

Environment: native Ubuntu 24.04, kernel `6.11.0-28-generic`, RTX 4090 (24 GiB class), NVIDIA
`580.178.04`, CUDA `12.0.140`, GNU C++/CUDA host `12.4.0`, architecture 89, Release, CMake 3.28.3,
Python 3.12.3 / NumPy 2.3.5. Scratch is on ext4 `/dev/nvme0n1p4`, Samsung 980 PRO 2 TB. The passive
profile does not establish O_DIRECT support; the successful real direct-read tests do. Model:
synthetic matrices only, batch one, no Transformer context. These are correctness tests, not a
warmed/repeated throughput protocol; benchmark smoke output is not a new performance claim.

Run from `/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/repo` (or a recovered clean clone):

```sh
mkdir -p build/chunk-evidence build/chunk-scratch
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python -m harpq.cli profile-host \
  --output build/chunk-evidence/profile.json
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-scratch" make check \
  PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  NATIVE_BUILD_DIR=build/chunk-cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/chunk-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/chunk-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-scratch" ctest --test-dir build/chunk-cuda \
  -V --output-junit "$PWD/build/chunk-evidence/c7-final.xml"
```

Results: 115 Python tests, doctor and both golden checks pass on Mac and Linux. Linux CPU-OFF:
seven native passes and ten explicit CUDA-disabled skips. Linux CUDA-ON: **17 passes, zero skips**.
The existing v1 probe still passes its 47 cases on both CPU/GPU. New v2 probe: 50 CPU cases and
66 GPU cases. Reader tests check exact metadata/codes/scales, resource/extent bounds, reordered
records, dependencies, missing optional packs, symlink/FIFO rejection, SHA/CRC and post-open file
changes. GPU cases include all four prefixes, every supported group size, 1/2/3/4-stage catalogs,
bias/no-bias, padded edges, `257x4097` and `129x32769` matrices, and cancellation-heavy inputs.
Tolerance remains `abs(error) <= 2e-4 + 2e-4*abs(reference)`; it was not widened.

For residual stages 1–3, CRC and codec failures at the first/middle/last chunks discard the entire
candidate stage. Read/H2D/discarded counters include wasted work; required base failures throw.
Injected registration, allocation and late consumer-wait errors remain fatal; a clean retry
passes. A pending second-allocation fault proves the runtime does not allocate another device
packet while processing later chunks. Actual host/device packet storage is bounded by capacity;
validation copies and activation/output vectors are counted separately. The packet budget is not
a total-process/whole-model memory cap. All present packs are still SHA-scanned at opening.

Mac direct Clang `-Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
-fno-sanitize-recover=all` builds pass the 50 CPU cases (CMake remains unavailable there).
Linux host UBSan passes all 66 GPU cases; a reproducible build against the existing kernel archive:

```sh
g++-12 -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -D_FILE_OFFSET_BITS=64 -DHARPQ_CHUNK_GPU=1 -Inative/include -isystem native/third_party \
  native/src/stage_codec.cpp native/src/container_reader.cpp native/src/chunked_container_reader.cpp \
  native/src/packet_ring.cpp native/src/packet_io_posix.cpp native/src/direct_packet_io_linux.cpp \
  native/src/cuda_packet_ring.cpp native/src/cuda_direct_packet_io.cpp \
  native/src/chunked_container_gemv.cpp native/tests/chunked_container_probe.cpp \
  build/chunk-cuda/native/cuda/libharpq_progressive_gemv.a -luring -lcudart -pthread \
  -o build/chunk-evidence/chunk-ubsan
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-scratch" \
  /home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/check_native_chunks.py \
  --probe build/chunk-evidence/chunk-ubsan --gpu
```

The CUDA kernel archive is not sanitizer-instrumented. The previously diagnosed CUDA memcheck
launcher problem remains unresolved and was not rerun; host UBSan is not device-memcheck evidence.
A separate partial-stage-publication mutant fails numerical comparison; a separate early packet
release mutant fails the live-device-lease invariant. The latter is a deterministic ownership
assertion, not proof from a physical race detector. Per-chunk synchronization and small D2H finite
checks remain intentional correctness overhead, pending later performance work.

Evidence: remote `build/chunk-evidence/` under the test workspace; Mac copies in
`build/chunk-native-check/linux/`, with Mac logs in its parent. All 103 tracked build/native/Python/
test/requirements files match byte-for-byte across hosts. Source-list SHA-256:
`0b4d213684f1262efb075f771a38e29171cdebe1d4d92b3445997bf407f8a7f6` (`source.sha256`).
Raw logs, binaries, synthetic packs and profiles are ignored, not committed.

| Artifact | SHA-256 |
| --- | --- |
| `c7-final-cuda.log` | `f0eb67587640d4c93b430b3b36d4a0ffb45a74bcb2202f4153d0cfbd2f3fd3bc` |
| `c7-final-cpu.log` | `6a434f3cdf7942d058309fdc7e94a0c3c3c5038c3871d87c649b8c9318ae2406` |
| `c7-ubsan.log` | `91711e493277f416d647096692372ed53250aadca76c4244e12af016ad94a94b` |
| `c7-final.xml` | `587778e431c95e40a0ab1147fc72772656e07349c0f69398e184795d92b44749` |

### 2026-10-30 — chunk reference checkpoint A (C1–C3)

Source commits: C1 `80087b8`, C2 `98c001f`, wide/cancellation tests `4dbf0a2`, C3 `b1a20e1`.
No existing v1 source, native implementation, dependency lock or CLI default changed. New APIs
are explicit opt-ins. Review found and closed two metadata validation gaps: unpaired Unicode
surrogates and non-array dependencies. Both failures were reproduced before their fixes.

```sh
# Mac, source b1a20e1:
make test smoke golden-check \
  PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3

# Isolated Linux clone, same source; profile is passive, no bandwidth probes:
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  -m harpq.cli profile-host --output build/chunk-evidence/profile.json
make check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  NATIVE_BUILD_DIR=build/chunk-cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON
```

Both hosts: 115 Python tests (28 new), doctor and both golden drift checks pass. Linux CPU build:
six native CTests pass, nine CUDA entries explicitly skipped because CUDA was OFF. Existing
v1 container, stage, ring, buffered/direct-I/O and CRC-smoke tests remain green; these are not
new v2 native tests. CPU compiler is GNU 13.3.0; CUDA is not compiled in this gate and future
CUDA work still requires g++-12/sm_89. Host: Linux 6.11.0-28, RTX 4090 24 GiB, driver 580.178.04,
Python 3.12.3, NumPy 2.3.5; Mac Python 3.12.14/NumPy 2.3.5. This initial checkpoint was CPU-only;
the CUDA follow-up is recorded separately below. No new sanitizer run is claimed.

Coverage includes exact packed-code/scale reconstruction at every supported prefix, group sizes
1–128, padded edges, numeric ordering beyond chunk 9, wide 129×32769 and cancellation fixtures,
bias-once execution, first/middle/last residual rollback, malformed coverage/geometry/versions,
SHA/CRC, metadata limits, Unicode, FIFO/symlink rejection and post-open file changes. Numerical
tolerance stays `2e-4 + 2e-4*abs(reference)`. No real-model quality or NVIDIA throughput claim.

In-memory mutants were rejected by their intended assertions: C1 wrong source-column slice;
C2 candidate aliasing committed output; C3 omitted present-pack SHA check; C3 omitted exact
dependency check. Production files were not mutated. Local evidence is `build/chunk-check/`;
Linux originals are `build/chunk-evidence/` in the isolated clone, copied to local `linux/`.

| Artifact | SHA-256 |
| --- | --- |
| Mac `c3-mac.log` | `b9c200699f2565b6264c6a7e4328e9867eedbbb29ea21846cffdd219e4e571b8` |
| Linux `cpu-gate.log` | `f60b6eba4389e949a5b9ee9cfabf7d46e4fcd9a3690353e74d01b6db23c71831` |
| Linux `profile.json` | `2601b1e277209c38aa010a129813a4409353170d7f6a2a4cbcd92298a0fe03f1` |
| `c1-mutation.log` | `19c4e58030a573a23ace0c274aef3bf85bddc986241abe5fdbde63adcf068e94` |
| `c2-mutation.log` | `7fe9f7559d1023f5b37ded6d56f5043802f7b5cfffd5f862bfa6b2c97c03229b` |
| `c3-sha-mutant.log` | `f25fed09eb230c6e432ff08c93e0df4baa2d33d96b0ef8dd813620935b9be1f4` |
| `c3-dependency-mutant.log` | `0c9cb3d43cdab018a06ddd3a6f4389303e8455eabe72054d505af897b351bcbe` |

Limits: startup still hashes all present packs; metadata is bounded but resident; Python's
local FP32 chunk is not native allocation evidence. Writer default cap is 256 KiB, reader input
ceiling is 256 MiB unless explicitly reduced; neither is a total-model memory guarantee.
Writer reserves a new destination, publishes manifest last, and can leave an incomplete directory
on failure (no overwrite/deletion). It is not crash-atomic. V2 currently requires empty boot data.
No overlap/cache/model adapter or per-chunk mixed precision was introduced. C4 starts only after
checkpoint review; the known CUDA memcheck launcher issue remains unresolved.

### 2026-10-30 — requested CUDA-ON follow-up

User requested GPU testing after the CPU-only checkpoint. Verified clean Linux checkout
`54e0504b1cb3a909256c387ca3d47df89a102779` in the same isolated clone; no source/runtime change.
Driver 580.178.04, CUDA toolkit 12.0.140, G++ 12.4.0, CMake 3.28.3, RTX 4090 (sm_89), Release.
Scratch resolves to ext4 `/dev/nvme0n1p4`. The earlier passing CPU gate remains separate.

```sh
mkdir -p build/chunk-cuda-scratch
cmake -S . -B build/chunk-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/chunk-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-cuda-scratch" \
  ctest --test-dir build/chunk-cuda -V \
    --output-junit "$PWD/build/chunk-evidence/cuda-tests.xml"
```

Result: **15/15 native CTests passed, zero failures, zero skips**. These include CUDA oracle,
progressive GEMV, registered packet ring, direct-I/O bridge, streamed GEMV, v1 container GEMV,
H2D and GEMV smoke checks. The real manifest/index GPU probe passed all 47 contract cases;
the independent CPU probe also passed 47. CMake cache confirms CUDA/io_uring ON and architecture
89. This validates the existing CUDA path, not a v2 GPU implementation. No optimized-W4,
whole-model, overlap or sustained-throughput acceptance claim; no CUDA memcheck run.

Logs remain in the Linux clone's `build/chunk-evidence/`; matching Mac copies are in
`build/chunk-check/linux/`: `cuda-configure.log`, `cuda-build.log`, `cuda-gate.log`, `cuda-tests.xml`.
SHA-256 of `cuda-gate.log` is
`6f7d3621da3e2e5d620c973965519f44ea0847bcb7219cc412523f96d2dcacdc`;
`cuda-tests.xml` is `83d794e71889cf7a3d150b3f060f3d67943633f8056798ede9df1319f77cceef`.
The existing recovery bundle contains the exact tested source; these follow-up logs and this
local handoff update were produced afterwards, without changing or republishing the bundle.

### 2026-08-09 — previous baseline

On the original Mac, using the bundled interpreter:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  -m unittest discover -s tests -v

mkdir -p build/native-direct
c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  -I native/include -I native/tests \
  native/src/stage_codec.cpp native/tests/stage_codec_test.cpp \
  -o build/native-direct/stage_codec_test
build/native-direct/stage_codec_test

c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  -pthread -I native/include \
  native/src/stage_codec.cpp native/src/packet_ring.cpp \
  native/src/packet_io_posix.cpp native/tests/packet_ring_test.cpp \
  -o build/native-direct/packet_ring_test
build/native-direct/packet_ring_test

c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  -pthread -I native/include \
  native/src/stage_codec.cpp native/src/packet_ring.cpp \
  native/src/packet_io_posix.cpp native/tests/packet_io_test.cpp \
  -o build/native-direct/packet_io_test
build/native-direct/packet_io_test
```

Result: **67 Python tests pass**, the generated header drift check passes, and stage codec,
packet-ring, and packet-I/O tests pass with strict Apple Clang. Packet-ring and packet-I/O also
pass ASan+UBSan on this Mac. CMake is not installed locally, so the CMake-driven CPU test was
verified on Ubuntu and remains covered by macOS GitHub Actions. The runtime source commit's
[CPU reference workflow](https://github.com/ilkergalipatak/harp-q/actions/runs/31330702569)
completed successfully on its first attempt.

On the Ubuntu RTX 4090 host, the clean clone at
`9cc7dc593ab8c650dd7d21a41dd31e4b2492e246` first passed the full CPU gate:

```sh
make check PYTHON=.venv/bin/python \
  NATIVE_BUILD_DIR=build/evidence-9cc7dc5-cpu NATIVE_CUDA=OFF
```

Result: 67 Python tests, CLI doctor, golden drift, stage codec, packet ring, and buffered `pread`
pass; the five CUDA-only CTest entries are skipped with an explicit reason. CUDA was then
configured explicitly:

```sh
cmake -S . -B build/evidence-9cc7dc5-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/evidence-9cc7dc5-cuda --parallel
ctest --test-dir build/evidence-9cc7dc5-cuda --output-on-failure
```

Result: all eight tests pass: the three CPU tests plus `native.cuda_oracle`,
`native.progressive_gemv`, `native.cuda_packet_ring`, `native.h2d_smoke`, and
`native.gemv_benchmark_smoke`. In addition to prior prefix/kernel coverage, the ring test covers
registered-host pointer identity, byte-exact H2D, pending-slot non-reuse, generation reuse,
facade-before-lease destruction, synchronous `pread` integration, compute-stream event ordering,
recoverable CUDA failures, and fail-closed `SIGABRT` subprocesses. `AUTO` with a hidden GPU marks
all five CUDA tests skipped; `ON` with a hidden GPU fails. The host reports RTX 4090 / compute
capability 8.9, two async engines, CUDA runtime 12.0, and driver API compatibility 13.0.

The source-linked 64 MiB registered-H2D run measured 26.8710 GB/s. The exploratory `4096x4096`,
prefix-two GEMV run measured 82.872324 us versus 67.3894405 us for its matched-naive W4 helper, a
ratio of 0.813171844. The W4 helper matched its deterministic CPU oracle with maximum error zero.
This is not the formal 85% gate: the denominator is deliberately marked non-production and GPU
clocks were uncontrolled. Exact commands, raw artifact SHA-256 values, and the size sweep are in
`HOST_BASELINE.md`.

A separate CUDA-off CMake build passes all three CPU tests and marks all five CUDA tests skipped
with an explicit reason. Apple Clang ASan+UBSan passes packet ring and packet I/O; CUDA-ring UBSan
passes on Ubuntu. CUDA-ring ASan fails during CUDA runtime device discovery with
`cudaErrorMemoryAllocation`, so it is not valid sanitizer evidence. `compute-sanitizer` 12.0 is
installed, but its packaged launcher could not instrument the earlier executable
(`target application terminated before first instrumented API call`) even with the packaged
injection path; do not claim a CUDA memcheck pass until that toolchain issue is fixed.

The bounded host profile verified `io_uring + O_DIRECT` on the selected ext4/NVMe scratch
filesystem. The raw JSON reports remain ignored on that host. See `HOST_BASELINE.md` for the exact
hardware and smoke measurements.

### 2026-10-29 — fourth slice from committed source

The Ubuntu clone was clean before and after testing at
`44eac3e6e81ac824ca8929ca65dd89d8934d6fee`. This closes the previously blocked Linux rerun of the
terminal-operation ownership fix, liburing API check, strict trace-v1/v2 schema validation, and
restricted AUTO skip policy. The earlier Mac worktree passed 74 Python tests; Mac tests were not
rerun during this Linux verification.

Environment: Ubuntu 24.04.4, kernel `6.11.0-28-generic`, Python 3.12.3, NumPy 2.3.5, CMake 3.28.3,
G++ 12.4.0, CUDA toolkit 12.0.140, liburing 2.5, RTX 4090 (24,564 MiB), NVIDIA driver 580.173.02.
Both direct-I/O test directories resolved to ext4 on `/dev/nvme0n1p4`, mounted `rw,relatime`.

Run from the repository root:

```sh
CXX=/usr/bin/g++-12 CMAKE_BUILD_PARALLEL_LEVEL=4 \
  HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/evidence-44eac3e-20261029-cpu" \
  make check PYTHON=.venv/bin/python \
    NATIVE_BUILD_DIR=build/evidence-44eac3e-20261029-cpu \
    NATIVE_CUDA=OFF NATIVE_IO_URING=ON

cmake -S . -B build/evidence-44eac3e-20261029-cuda \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON -DBUILD_TESTING=ON \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/evidence-44eac3e-20261029-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/evidence-44eac3e-20261029-cuda" \
  ctest --test-dir build/evidence-44eac3e-20261029-cuda --output-on-failure
```

Results: all 74 Python tests, CLI doctor, and golden drift passed. The CUDA-OFF build passed four
CPU/direct-I/O tests and explicitly skipped the five CUDA tests. With CUDA and io_uring both `ON`,
all nine CTest entries passed with no skips, including direct reads, the CUDA oracle, fused GEMV,
registered-ring lifetime/fault tests, and H2D/GEMV smoke tests. The liburing compile/link API check
passed in both builds.

CTest logs remain in the ignored build directories on Ubuntu:

| Log | SHA-256 |
|---|---|
| `build/evidence-44eac3e-20261029-cpu/Testing/Temporary/LastTest.log` | `0cae9380ec680d9d086791f26be8f7869d62590215eb0d6235d92b89fbb3c1c2` |
| `build/evidence-44eac3e-20261029-cuda/Testing/Temporary/LastTest.log` | `1c61d87aa6c2c96537712d44fcb39524ef777d1af0f20d066b7540a507b4ede6` |

This run adds correctness evidence only. Sanitizers, hidden-device/AUTO cases, full fio/H2D
benchmarks, and model-quality/throughput evaluation were not rerun. The earlier performance
measurements remain tied to `2a6c481`; the bridge was implemented in the next slice below.

### 2026-10-30 — owning direct-H2D bridge

Tests ran in an isolated Ubuntu directory, then SHA-256 comparison of every tracked file under
`native`, `src`, `tests`, `scripts`, plus root CMake/Makefile/pyproject, verified exact equality with
the clean pulled commit `913211e42fc9e7778c995eda240b8b5fa40d3643`. No model weights or large
artifacts were committed. The target was the same RTX 4090, driver 580.173.02, CUDA 12.0.140,
G++ 12.4.0, Python 3.12.3/NumPy 2.3.5, liburing 2.5 and ext4 `/dev/nvme0n1p4` (`rw,relatime`).

Reproduction commands (run from the repository root; test directories must exist):

```sh
make test smoke golden-check PYTHON=.venv/bin/python
cmake -S . -B build/bridge-cpu -DHARPQ_ENABLE_CUDA=OFF \
  -DHARPQ_ENABLE_IO_URING=ON -DBUILD_TESTING=ON -DCMAKE_CXX_COMPILER=/usr/bin/g++-12
cmake --build build/bridge-cpu --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/bridge-cpu" \
  ctest --test-dir build/bridge-cpu --output-on-failure

cmake -S . -B build/bridge-cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/bridge-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/bridge-cuda" \
  ctest --test-dir build/bridge-cuda --output-on-failure
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/bridge-cuda" \
  build/bridge-cuda/native/cuda/harpq_cuda_direct_packet_io_test --json \
  > build/native-service-observations.json
PYTHONPATH=src .venv/bin/python scripts/check_native_feedback.py build/native-service-observations.json
```

Results: 74 Python tests, doctor and golden drift pass on both Mac and Linux. CUDA-OFF/io_uring-ON
has four passes and six reasoned skips. CUDA-ON/io_uring-ON has ten passes, no skips. The bridge
test covers byte equality against pread and D2H; facade and abandoned-operation lifetime; CRC,
required/optional, cancellation/backpressure and legacy tails; event-record retry/event-query
failure; compute-stream ordering; concurrent read polling and observation validity. Nine real
fixture transfers (three at each 64 KiB/256 KiB/1 MiB physical size) round-trip and replay exactly
through the Python scheduler. They are not model or throughput measurements.

A separate CUDA-ON/io_uring-ON build with
`-DCMAKE_CXX_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"` built and
passed `harpq_cuda_direct_packet_io_test` (C++ host-path UBSan, not CUDA device memcheck). Hiding
the GPU with `CUDA_VISIBLE_DEVICES=""` made the explicit-ON bridge executable exit 1, not skip.
Temporarily inverting the observation-completion condition made the test fail as expected; the
condition was restored and the full CUDA suite passed afterward. AUTO-hidden-GPU, ASan,
compute-sanitizer, matched fio/H2D throughput, overlap and real models were not rerun. Mac native
CMake tests were not rerun because CMake is absent from the current Mac PATH.

Copied evidence is retained under the Ubuntu clone's ignored
`build/evidence-913211e-20261030/` directory:

| Artifact | SHA-256 |
|---|---|
| `cpu.log` | `c737300909822fe0f04a4b5fe966c1207f8e4550f16b5d091d736321c69108be` |
| `cuda.log` | `4b0f247a66cea833b58d7bb87839626c1ff9cba1790c38930730c2bd7e74a1c5` |
| `ubsan.log` | `14568b45e58458c46b574ce0da63691cade6a3655098cb4a994f5c71801cc2d7` |
| `native-service-observations.json` | `1929ede78a3465fda6ab418c785501bfa402e95bb0c6ee3e519d3b5d37a3012d` |

The source-list digest below was identical in the tested directory and clean clone:
`5b9e177897ff758cfb0a798016c47786a87887c3298fbb5dfe0bc5e676e0aa10`.

```sh
git ls-files -z CMakeLists.txt native src tests scripts Makefile pyproject.toml \
  | xargs -0 sha256sum | sha256sum
```

### 2026-10-30 — repeated transfer measurement

Clean `decdf707f4963b0aefae83d9252b304ef8728cc5` was rebuilt in Release on Ubuntu for the actual
measurement. The separate verification directory's source digest matched it exactly:
`2f858b6806db6381b31995e58cf034c7c1ad6b4a928eb6b24754043af3b21edb` using the source-list command
above. All 78 Python tests, doctor and golden drift passed on Mac/Linux; all ten CUDA-ON/io_uring-ON
native tests passed. The benchmark smoke round additionally rejected bad size/volume/mode and
CRC-corrupt files in both direct/bridge modes, and checked byte totals/D2H. Inverting the fio
zero-write guard caused its unit test to fail; after restoring it all 78 Mac tests passed again.

The actual sweep used three sizes, five repetitions, 16 MiB warm-up and 256 MiB timed volume per
case. At 1 MiB, median fio QD1/QD8 was 3.532/5.478 GB/s; isolated H2D was 25.925 GB/s; the unchanged
native direct+CRC/bridge paths reached only 0.582/0.542 GB/s. These results establish a measured
software-path bottleneck; they do not justify disabling CRC or claiming throughput acceptance.
The native I/O stage includes CRC and dispatch, so isolate/profile those before attributing cost.

Raw results, GPU snapshots, method differences, uncertainty and checksums are in `HOST_BASELINE.md`.
All 117 result JSON hashes were verified and the temporary 256 MiB synthetic pack was removed.
Test logs remain under the Ubuntu clone's ignored `build/evidence-decdf70-20261030/`:

| Artifact | SHA-256 |
|---|---|
| `cuda.log` | `c145b1ccf98413503defd6ae698ddcd197bf05e6dca4857d779ca24b2d630a7f` |
| `smoke-sha256.json` | `c95d6c643d1ccad9626011e6d0758b87920a84ce89d085e40ceeda85009071f3` |

No new CPU-only native configure, sanitizer, model, optimized-W4, cold-cache or overlap run was
performed in this measurement slice. No CUDA/runtime algorithm, quantizer, format or dependency
was changed; the user's unrelated local `AGENTS.md` edits were preserved.

### 2026-10-30 — CRC diagnostic preparation (later checkpointed in 4122ca4)

Added `native/benchmarks/crc32c_benchmark.cpp`, its CMake target/smoke entry, and independent
bitwise-oracle regression tests for CRC32C. Tests cover lengths 0–65 across 16 offsets, 4 KiB and
64 KiB boundaries plus 1 MiB, three seeds, empty/null contracts and incremental splits. The input
ends at its allocation boundary to expose tail over-reads under AddressSanitizer. No runtime
algorithm, public API, dependency or disk format changed.

Verified locally with the bundled Python and Apple Clang:

```sh
make test smoke golden-check \
  PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
mkdir -p build/crc-check
c++ -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I native/include -I native/tests \
  native/src/stage_codec.cpp native/tests/stage_codec_test.cpp \
  -o build/crc-check/stage_codec_sanitized
build/crc-check/stage_codec_sanitized
c++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -I native/include \
  native/src/stage_codec.cpp native/benchmarks/crc32c_benchmark.cpp \
  -o build/crc-check/crc32c_benchmark
build/crc-check/crc32c_benchmark --smoke
```

All 78 Python tests, doctor, golden drift, expanded stage-codec ASan/UBSan tests and benchmark
smoke JSON checks passed. Invalid CLI arguments are rejected. Inverting the benchmark's oracle
comparison in an ignored test copy makes its smoke run fail as expected. The portable process
clock error check uses an explicit cast because Apple's `clock_t` is unsigned.

CMake is still absent on this Mac; the new CMake entry and Linux/GPU runs were subsequently
verified below. No Mac rate is NVIDIA evidence. `perf` exists on Ubuntu, but
`perf_event_paranoid=4` denies even the task-clock event; keep that setting unchanged.

### 2026-10-30 — post-reboot Linux verification

Isolated clone: `/home/ilkergalipatak/harpq-crc-verify.fMcI3j`. The primary Ubuntu checkout remains
clean at `1013fd2`; no Git push or merge was performed. At this verification point the diagnostic
changes were uncommitted; they were subsequently checkpointed in `4122ca4`. The original local
`AGENTS.md` edits were preserved and not transferred.

From the isolated clone (using the existing locked Ubuntu venv):

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DHARPQ_ENABLE_CUDA=OFF \
  -DHARPQ_ENABLE_IO_URING=ON -DBUILD_TESTING=ON -DCMAKE_CXX_COMPILER=/usr/bin/g++-12
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" make check \
  PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  NATIVE_BUILD_DIR=build/cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DHARPQ_ENABLE_CUDA=ON \
  -DHARPQ_ENABLE_IO_URING=ON -DBUILD_TESTING=ON -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" ctest --test-dir build/cuda --output-on-failure
build/cpu/native/harpq_crc32c_benchmark > build/evidence/crc32c.json
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda --scratch build/scratch --output benchmarks/results/reboot-smoke --smoke
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda --scratch build/scratch --output benchmarks/results/reboot-baseline
```

Create `build/scratch` and `build/evidence` first; for reruns use new output paths, never overwrite
the recorded evidence. CPU gate: 78 Python tests plus five native CPU/direct-I/O tests passed;
six CUDA entries were explicitly skipped in the CUDA-OFF build only. CUDA-ON gate: all 11 tests
passed, zero skipped. GCC 12 `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer` also
passed the expanded stage-codec test with `-Wall -Wextra -Wpedantic -Werror`. Smoke invalid-size,
volume/mode and both direct/bridge CRC-corruption checks passed.

At 1 MiB, five-trial medians were fio QD1/QD8 3.486/5.592 GB/s, isolated H2D 25.924 GB/s,
native direct+CRC 0.583 GB/s and SSD-to-GPU bridge 0.541 GB/s. Standalone hot-buffer CRC cost was
1537.752 µs per 1 MiB packet (0.682 GB/s), supporting CRC as a substantial optimization target,
not an exact decomposition of runtime latency. Full ranges, small-packet variation, scope and
driver/background caveats are in `HOST_BASELINE.md`. No runtime algorithm was changed.

All 117 full-sweep and 18 smoke artifact hashes were verified, and scratch was empty after cleanup.
Test logs in `build/evidence/` have SHA-256:

| Artifact | SHA-256 |
|---|---|
| `cpu.log` | `08fcb7badd06df1cb80abb1266961943716b2d50a83e6e4dc80cbe3d089693f4` |
| `cuda.log` | `f91cdf07d894482ef33055ff7b9e570d9cf210d0a7c926e98451bd50ef1329e8` |
| `stage-sanitized.log` | `6b72e8b0dcd5c6fa7c97c51ed39412b2f7d11e80944d11285b4b421dd66ccf6b` |

### 2026-10-30 — SSE4.2 versus forced-portable verification

Workspace: `/home/ilkergalipatak/harpq-crc-sse.g3QAP5/repo`, cloned from the `4122ca4` Git bundle
and patched with the now-committed optimization. All tested source hashes match `6da9b95`.
`build/evidence/source.patch` preserves the pre-commit diff; `source-sha256.txt` lists all tracked
files under `CMakeLists.txt native src tests scripts Makefile pyproject.toml` in Git order.
Source digest, binary hashes and full measurement records are in `HOST_BASELINE.md`.

Use separate build directories for auto (`HARPQ_FORCE_PORTABLE_CRC32C=OFF`) and control (`ON`).
For each mode, configure CPU tests first with explicit CUDA OFF / io_uring ON, then CUDA ON /
io_uring ON, GCC/G++ 12, architecture 89, Release. Example auto commands:

```sh
cmake -S . -B build/cpu-auto -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=OFF -DHARPQ_ENABLE_IO_URING=ON -DHARPQ_FORCE_PORTABLE_CRC32C=OFF \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" make check \
  PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  NATIVE_BUILD_DIR=build/cpu-auto NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/cuda-auto -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON -DHARPQ_FORCE_PORTABLE_CRC32C=OFF \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda-auto --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" ctest --test-dir build/cuda-auto --output-on-failure
build/cpu-auto/native/harpq_crc32c_benchmark > build/evidence/crc-auto.json
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda-auto --scratch build/scratch --output benchmarks/results/smoke-auto --smoke
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda-auto --scratch build/scratch --output benchmarks/results/sweep-auto
```

Create scratch/evidence directories first and use new result filenames/directories for reruns.
For control, use distinct `cpu-portable` / `cuda-portable` directories and force portable ON.
The actual measured order was the complete portable probe/smoke/sweep, then the complete auto
probe/smoke/sweep; modes were not interleaved. No clocks, sysctls or user processes were changed.

Verification: 78 Python tests, doctor and golden drift pass on Mac/Linux; five CPU/direct-I/O
tests pass in each CUDA-OFF build with six explicit CUDA skips; all 11 tests pass in each CUDA-ON
build with zero skips. Both Linux paths and the Mac ARM fallback pass ASan+UBSan. Tests include
every short length/alignment, nonzero incremental seeds, null/empty input, large boundaries,
single-bit corruption and irregular chunks. An ignored tail-skipping mutant failed as intended.
A GDB breakpoint confirmed the SSE function was selected; auto disassembly contains CRC
instructions and the forced-portable binary does not. Physical non-SSE x86 and x86 Clang/MSVC
were not tested. Both transfer smoke runs rejected invalid inputs and corrupt CRCs.

Each full sweep has 117 verified JSON artifact hashes; each smoke has 18. All 15 CRC checksums
match between variants. Scratch was empty after the runner removed its own files. Local ignored
copy: `build/crc-check/linux-sse-evidence/`. Raw test logs remain in remote `build/evidence/`:

| Artifact | SHA-256 |
|---|---|
| `cpu-auto.log` | `eab9e3d485fc11c258ba431eb61557fa58e00d46614ece4b80c302072efa8f52` |
| `cpu-portable.log` | `67999d7d6296d4de35927b244084662102692a838a5da88c1e9461ec722c617a` |
| `cuda-auto.log` | `dc3074957da744c2f7b12127b16d4c48fca1fd68e7f60e9d41d51d2387674d02` |
| `cuda-portable.log` | `4a0f2507216beea74615788d6a536a03879256cdd2071a0a95f7f287e5bae556` |
| `sanitized-auto.log` / `sanitized-portable.log` | `6b72e8b0dcd5c6fa7c97c51ed39412b2f7d11e80944d11285b4b421dd66ccf6b` |
| `mutant.log` | `11636bc34a178a6a5b3ee710084fd61fabebcc54b01a46a8a83dd98381c7feff` |
| `dispatch-gdb.log` | `12e87d2b233893b89747d3a13673ef2f213d0284a5131af82b82864296da4445` |

## Destination allocation diagnostic — 2026-10-30

Isolated workspace: `/home/ilkergalipatak/harpq-destination.1iPAYo/repo`, cloned from the previous
`e7e930f` bundle with a source overlay subsequently committed as `47c8c55`. The source manifest
matches on Mac and Linux; its digest is listed above. The primary Ubuntu checkout and prior CRC
evidence remain untouched. The existing venv is `/home/ilkergalipatak/projects/harp-q/.venv/bin/python`.

CPU gate: `make test smoke golden-check` with that Python; Release CMake `build/cpu` with explicit
CUDA OFF, io_uring ON and G++ 12, then build and CTest. Results: 83 Python tests, five CPU tests,
seven explained CUDA skips. Configure `build/cuda` with explicit CUDA/io_uring ON, G++ 12,
`CMAKE_CUDA_HOST_COMPILER=g++-12`, architecture 89, Release and BUILD_TESTING ON; build with four jobs
and run CTest. All 12 tests pass with zero skips. Mac ran Python/doctor/golden checks only for this
slice; no local CMake or GPU result is claimed.

```sh
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_destinations.py \
  --build build/cuda --output benchmarks/results/destination-smoke --smoke
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_destinations.py \
  --build build/cuda --output benchmarks/results/destination-sweep
```

Both completed with full-payload pre/post D2H verification and exact work counts. All 15 JSON
artifact hashes verified after transfer to Mac (`build/destination-check/`). Five new validator
tests cover complete pairing, skipped/unverified reports, invalid counts/times and hidden reuse
allocations. Inverting the verification guard in an ignored Python copy fails the tests; inverting
native D2H equality fails smoke with the expected mismatch. The native benchmark and linked host
ring/I/O/codec sources also pass `-Wall -Wextra -Wpedantic -Werror` and UBSan smoke. Temporarily
hiding the GPU for one process makes explicit CUDA-ON CTest fail, not skip; the normal smoke passes
afterward. No settings or packages were changed.

CUDA memcheck is **not passing evidence**: its default invocation cannot find the installed
injection library. Specifying `/usr/lib/nvidia-cuda-toolkit/compute-sanitizer` resolves that lookup,
but the tool then exits 255 before its first instrumented API call. The unchanged H2D executable
fails identically under the tool; both run normally without it. The remaining launcher issue is
unresolved. Preserve `build/evidence/memcheck*.log`; do not silently mark the check successful.

Evidence SHA-256:

| Artifact | SHA-256 |
|---|---|
| `build/evidence/cuda.log` | `e19282ed7813f630fd186baeba82d827a22954767080d36b8fa335e21e497b32` |
| `build/evidence/cpu.log` | `85063de717541b130de0ff70d1fd0ed3f1d6241659343c1621e37fe4e8a15b54` |
| `build/evidence/ubsan.log` | `97063d2ab6bb754d93c8e6457cf3fd1ddf5587ed2c5930e591becf8354dd6889` |
| `benchmarks/results/destination-sweep/summary.json` | `5789cf3cbfdea85a04d37258acd4de3b7f7d472440c4cd65e873c13432060bf0` |

## Fixed device-pool verification and comparison — 2026-10-30

User-approved `SPEC_DEVICE_POOL.md` is implemented; see D-029 and `tasks/todo.md`.
Workspace: `/home/ilkergalipatak/harpq-pool.s0G7oL/repo`, initially `7f165ab` plus the source overlay
subsequently committed as `298a197`. The source-list digest above matches Mac and Linux. The primary
Ubuntu checkout and prior experiment directories remain unchanged. No model files were downloaded.

The pool preallocates fixed-capacity destinations and consumer streams. Admission returns empty on
exhaustion with ready data retained; capacity/device errors and H2D enqueue failures are retry-safe.
H2D Wait/Poll does not free the device slot. Transfer destruction drains H2D and owned-stream work
before reuse; moves and facade destruction retain correct ownership. Pooled async users must use
`consumer_stream()` on the pool's device; the old allocating path keeps its original contract.
`service_class_id` distinguishes pooled observations from the old static class identifier.
The destination byte budget excludes CUDA allocator/context/stream overhead.

Validation:

- Before CUDA implementation, passive hardware profile and CPU-OFF/io_uring-ON `make check` passed:
  83 then-existing Python tests, five CPU tests and seven explained CUDA skips. After runner changes,
  all 85 Python tests, doctor and golden checks pass on both hosts. No Mac CUDA timing is used.
- Release CUDA-ON/io_uring-ON build with G++ 12, CUDA host G++ 12, architecture 89 passes all 12 CTests
  with no skips. The bridge test now includes capacity, reuse/non-aliasing, moves, facades, padded
  64/256 KiB/1 MiB payloads, dependency/H2D errors and isolated fail-stop cleanup checks.
- Wrong-device validation is exercised by fault injection, not a second physical GPU. Controlled
  queued consumers finish before release/move assignment. An ignored mutant omitting the stream
  wait fails with `consumer not drained before reuse`. Child abort checks disable their own core
  dumps and unlink only their own fixtures before the deliberate abort.
- Bridge, ring, direct-I/O and codec sources plus the bridge test compile under G++ 12 with
  `-Wall -Wextra -Wpedantic -Werror -fsanitize=undefined -fno-sanitize-recover=all`; the suite passes.
  An initial test-loop copy warning was fixed before this strict build passed.
- Existing native feedback still exports nine real allocating-path observations; exact bucket
  selection and trace round-trip/replay pass. Pooled class identity is unit checked, but no live
  native scheduler or production pooled calibration has been integrated.
- CUDA memcheck was not relabeled or repaired; its prior launcher failure remains an explicit
  verification limitation. No package, driver, clock, power, permission or sysctl changes were made.

Reproduction uses the CPU/CUDA commands in `SPEC_DEVICE_POOL.md`, with the shared locked interpreter
`/home/ilkergalipatak/projects/harp-q/.venv/bin/python` and build directories `build/cpu`, `build/cuda`.
After correctness:

```sh
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda --scratch build/scratch --output benchmarks/results/pool-smoke --smoke --include-pooled
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_transfers.py \
  --build build/cuda --scratch build/scratch --output benchmarks/results/pool-sweep --include-pooled
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" \
  build/cuda/native/cuda/harpq_cuda_direct_packet_io_test --json > build/evidence/feedback.json
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  scripts/check_native_feedback.py build/evidence/feedback.json
```

Use new output directories for reruns. Smoke includes corrupt-CRC rejection for all three native
modes. All 132 sweep and 20 smoke JSON hashes verified on Mac (`build/pool-check/`); the scratch
directory has no remaining fixture files. Measurement details and full ranges are in HOST_BASELINE.

| Artifact | SHA-256 |
|---|---|
| `build/evidence/cuda-final.log` | `83f5fdbd1881052bc31f7e90583225751e387700a5a8d05407950807ba93d28d` |
| `build/evidence/ubsan.log` | `5a060d3f1a30f42067c6529bba477dd270792c662c5ed6dd7ab0e17c9133c1fc` |
| `build/evidence/mutant.log` | `ff08a82185df65ce4d4931fe938059bf7f9be1854c0064b5b1e78b0f01a3d0f1` |
| `benchmarks/results/pool-sweep/summary.json` | `d2ced6253b100547e9c5548a59e93799efa5f1365c7587525db71d820b34588a` |

## Known limits — do not overclaim

- The direct-decode CUDA path is batch-one GEMV only. It has no tensor-core/GEMM path and is not yet
  optimized against a production or library-parity static-W4 implementation. Its current naive-W4
  ratio is exploratory and cannot satisfy the ≥85% acceptance gate.
- The cuBLAS path still materializes FP32 weights by design because it is the correctness oracle.
- A native v1 container/index reader and serial GPU API now exist; there is no live native scheduler
  or packet cache. The bridge offers per-packet allocation and an opt-in fixed destination pool.
  The pool owns completion
  only for its own consumer stream; allocating transfers retain caller-managed compute lifetimes.
  Neither path proves fixed io_uring buffer use, asynchronous GPU overlap or model throughput.
- The CUDA ring registers its complete fixed allocation and has one copy stream plus per-slot
  events. It has no bounded registration-capacity probe, multi-ring concurrency policy, or measured
  runtime queue depth yet. Its catastrophic CUDA-safety policy is deliberately fail-stop rather
  than quarantine/recovery.
- The current v1 container makes one packet per whole matrix stage, not per tile/chunk. Fine-grained
  adaptive SSD/cache placement requires a measured coalescing/chunking decision and likely a
  versioned format extension.
- The reader scans every present pack for SHA-256 at opening. This startup I/O is not included in
  RunContainerGemv stage-byte counters. Its buffer budget excludes metadata, codec-validation
  copies, input/bias and output vectors. Large whole-stage packets are rejected, not silently split.
  Pack immutability is a precondition; retained descriptors/timestamps are not publisher signatures
  or a hostile concurrent-writer snapshot guarantee.
- No PyTorch custom op, Mistral/Mixtral adapter, real checkpoint, or model-quality evaluation exists.
- The repeated SSD/H2D sweep is a bounded warm synthetic baseline, not production acceptance.
  After CRC acceleration, native direct reaches 75.9%/88.5% of its diagnostic QD1 fio denominator
  at 256 KiB/1 MiB, but only 45.9% at 64 KiB. Small-packet order sensitivity, runtime H2D, overlap,
  real-packet read amplification, TTFT, inter-token latency and Pareto gates remain open.
- Native service observations now populate trace v2 in a functional integration check; their
  small synthetic sample set is not production calibration. No live native scheduler is connected.
- Direct-I/O operation IDs are monotonic only within one `DirectPackFile`; multi-pack tracing must
  key them by source as well. Catastrophic submit ambiguity/`IORING_CQE_F_MORE` and the less-used
  `Poll` terminal branches do not yet have the deterministic fault-injection coverage used by the
  CUDA ring.
- The encoder's fitting step is residual least-squares round-to-nearest, not yet a multi-prefix
  GPTQ-style optimizer.
- Active KV cache remains in GPU/RAM and must not be paged to SSD in this prototype.

## Serial streamed-GEMV verification — 2026-10-30

Code checkpoints: compact fixture `5bd2376`, integration `5399b18`. Built from `b228941` plus the
byte-identical overlay in `/home/ilkergalipatak/harpq-stream.mSjdNy/repo`. Hardware profile is
`/home/ilkergalipatak/harpq-stream.mSjdNy/profile.json`; the driver remained `580.178.04`.
Explicit scratch path resolves to ext4 `/dev/nvme0n1p4` (Samsung 980 PRO). CUDA 12.0.140,
G++ 12.4, sm_89, Release; CUDA/io_uring both explicitly ON. No performance sweep in this slice.

Reproduce with the locked Linux Python environment:

```sh
make check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/native-cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/native-cuda --parallel 8
mkdir -p build/scratch
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" ctest --test-dir build/native-cuda --output-on-failure
```

Results: 86 Python tests on each host; Linux CPU-OFF five pass/eight explained CUDA skips;
CUDA-ON all 13 pass, zero skips. Mac ran Python tests, doctor and both golden checks; native Mac
targets were not rebuilt in this slice (CMake unavailable in the current shell). No Mac timing
is NVIDIA evidence. The new test covers 40 normal runs across two fixtures, bias/no-bias,
prefixes 0..4 and exact repeated-output checks. Every optional position is tested for missing,
CRC-invalid, codec-invalid and pre-cancelled residuals; adjacent residual swaps, required-base
failures, standalone residual rejection, undersized destination, exhausted-pool retry and early
reader/ring/pool facade destruction are covered. Numeric tolerance: abs `2e-4` + rel `2e-4`.

The default-tile packet is 10,260 logical bytes / 12,288 physical bytes. One registered read slot
and one reusable GPU destination feed serial stage additions; a separate admission test uses two
host slots to hold a blocker. Golden CPU arrays remain in the harness for checking, so this is
not evidence of bounded RAM usage for a large model. CRC32C protects each actual disk read;
procedurally reconstructed payload CRCs also match the Python encoder. Manifest/SHA-256 loading
and the scheduler simulator are not yet connected to this native harness.

TDD: the new golden test first failed for the absent mode; the compiled integration first failed
with the missing compute connection. Final strict G++ `-Wall -Wextra -Wpedantic -Werror` + UBSan
(`-fsanitize=undefined -fno-sanitize-recover=all`) passed for the harness and all linked host
codec/ring/direct-I/O/bridge sources, using the existing CUDA kernel archive. Mutants removing
the contiguous-prefix check and launching prefix zero instead of the contribution both failed
with their intended assertions. These are not CUDA memory-sanitizer results. The known launcher
failure and lack of real multi-GPU validation remain unresolved.

Evidence lives in remote `repo/build/stream-check/`; local copy is under
`build/stream-check/evidence/`. The seven changed code/test files match across hosts, as checked
by `source.sha256` (manifest digest `fe1d77e4e0dc4685e8adf02f429b9ea460137560d1394488eca0d129a5791f4c`).

| Artifact | SHA-256 |
| --- | --- |
| `final-cuda.log` | `6dc3dc1f288b776f6ccc7a06ef55a508c0e246fec6517cc7597f2f04eed47913` |
| `ubsan.log` | `6a1425ca28116ca9dac39166603f879233840dd9fcc31bcab46f92ea3653cf78` |
| `no_dependency.log` | `20f36db161ad9ec1d964021653883a8ca08038f249d2f337583469bc94da2649` |
| `no_contribution.log` | `3ca2c6754ddd0b75d37062056b9c3d8bec715006d1da9a0a09883db399638448` |

## Native manifest/index → GPU verification — 2026-10-30

Code checkpoints: private dependencies `9b98757`, reader `04d264c`, shared serial helper `fe487d9`,
public integration `aede20c`. Isolated Linux clone: `/home/ilkergalipatak/harpq-container.CnHfk1/repo`,
based on `744e65c` with a source overlay verified byte-for-byte against the final code checkpoint.
The primary checkout and Mac's unrelated AGENTS.md user edit are untouched.
Hardware profile: `/home/ilkergalipatak/harpq-container.CnHfk1/profile.json`. Ubuntu 24.04.4,
kernel 6.11.0-28, Ryzen 9 7950X, 61 GiB RAM, RTX 4090 24 GiB, driver 580.178.04,
CUDA 12.0.140, G++ 12.4, sm_89, Release; liburing 2.5 and ext4 `/dev/nvme0n1p4` on Samsung 980 PRO.
CPU/profile gate completed before GPU work. No performance sweep or model download in this slice.

Reproduce from the final branch using the locked Python/NumPy environment:

```sh
make check PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/native-cuda -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/native-cuda --parallel 4
mkdir -p build/scratch
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" ctest --test-dir build/native-cuda --output-on-failure
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/scratch" \
  /home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/check_native_container.py \
  --probe build/native-cuda/native/cuda/harpq_container_gemv_probe --gpu
```

Results: 87 Python tests on each host, CLI doctor and both golden drift checks pass. Final Linux
CPU-OFF CTest: six pass/nine explicit CUDA skips. CUDA-ON: all 15 pass/zero skips. The container
driver independently quantizes two matrices (`3x129`, `129x7`), with default `128x128` tiles,
group size 32 and four stages, and writes real v1 files through the Python writer. GPU outputs
match NumPy at all 2/4/6/8-bit prefixes (abs `2e-4` + rel `2e-4`); tests include default zero bias,
invalid public prefix/input/budget, shorter indexed prefix and every missing residual pack.
Each packet is 10,260 logical / 12,288 physical bytes. Multiple matrix offsets and Unicode IDs
are exercised. Logical bytes applied and physical bytes actually read are checked separately,
including a failed optional CRC read that must not advance the committed prefix.

All 47 contract cases pass on CPU and GPU: exact metadata, bounded integer/JSON handling, SHA/CRC,
path/symlink/FIFO rejection, extents/geometry/dependencies, truncated data, and post-validation
padding modification. Legacy unpadded v1 tails pass CPU decoding but are explicitly refused by
the GPU direct path. Present SHA-invalid optional packs fail opening; missing optional packs
degrade. Tests create only scoped temporary synthetic packs and remove them on completion.

Mac CMake remains unavailable; direct Apple Clang builds with `-Wall -Wextra -Wpedantic -Werror`
and `-fsanitize=address,undefined -fno-sanitize-recover=all` pass all 47 CPU cases. Linux strict
G++ host UBSan instruments the public API, reader, codec, ring, direct-I/O and bridge sources;
the existing CUDA kernel archive is linked without sanitizer instrumentation. All 47 GPU cases
pass. This is not CUDA memcheck evidence; its known launcher failure remains open.

TDD observed missing-reader and missing-GPU-compute failures before implementation. Added numeric
precision and invalid-UTF8 cases exposed silent integer rounding and unsafe raw parser diagnostics;
both regressions now pass. Three controlled Mac mutations (omit SHA check, weaken dependency
closure, omit file identity/timestamp check) each fail their intended case. No mutation is shipped.

Evidence is under `/home/ilkergalipatak/harpq-container.CnHfk1/`; Mac copies are in
`build/container-check/evidence/`. Mac sanitizer/mutation logs are in `build/container-check/`.
All 16 changed source/dependency/build files match across hosts: `source.sha256` manifest digest
`ba31fb01f2caa2ffd6664850d21cef917d03f52f462ca58b368264a5767788c2`.

| Artifact | SHA-256 |
| --- | --- |
| `api-cuda.log` | `58a27d8cf8d5ccdc7d6c8cfdadd91bd2ee15c82439bb77e5949c860de216945f` |
| `api-cpu.log` | `48711d856a57d7c178ad62d62ed570f90fb0150ad1e2a2fb74a810dc7255de37` |
| `api-ubsan.log` | `908d2a3485e6dd9c2bafdfb635d3179b3265cea50d49b1d40273a15cd8290764` |
| Mac `mac-sanitized-final.log` | `a4d9778c548e6c7aeb7095681d2d43200cfad24f175ce0c9d9e1336c98dcdf26` |

## K0–K2 cache-policy checkpoint A

Isolated Linux workspace: `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.
Initial approved-plan/source bundle `cache-start.bundle` contains `83fd372`; SHA-256
`d9248503d18d6f728aec004d03d2cd4772cd1ac05725b2430d1a5dc8895cefe7` matches both hosts.
The working clone was clean-fast-forwarded from a second verified `cache-policy.bundle` to
`14c059a43b17b37637f64e4f9909db71311708bd`, with no source overlays. That functional bundle's
SHA-256 is `dbf2a3c8683930fb149388a744158c058f3247dd51e29909c4ef5ec29c5b5218`.
The complete checkpoint bundle below also carries the later documentation-only handoff.

K0 captured `build/cache-profile.json` without an active SSD sweep: native Ubuntu, kernel
6.11.0-28-generic, RTX 4090, driver 580.178.04. Baseline source passed 122 Python tests and
17 CUDA-ON CTests; CPU-OFF seven passed/ten explained skips. The passive doctor reports
`odirect_available=false`; the explicit io_uring-ON direct-I/O CTests pass on the selected scratch
filesystem. Do not reinterpret the passive field as evidence that the validated direct path failed.

K1 adds `src/harpq/weight_cache.py`: immutable budget configuration, validated packet keys,
read-only admission plans, prefix-closed suffix eviction, protected holds, detached snapshots and
independent GPU/RAM/SSD demand accounting. Failed source validation counts an attempt but no
admission/transfer. The oracle does not model partial physical reads or numerical stage commit.
Commits: `ea82320` and `6c390bd`; 17 new tests, 139 total. Initial missing-module RED and a later
budget-mutability regression RED were observed before their implementations passed.

K2 adds portable `WeightCacheTier`, opaque owner/revision-bound plans and checked native counters.
The probe independently composes two tiers and compares every event against Python, including
residency, hits, evictions, bytes, holds, clears and failed calls. UTF-8 ordering is unsigned;
chunk/stage indices are numeric. Native full-cache replacement uses a bounded protected-stage
index and victim scan; no throughput claim is made. Policy payload reservations are modeled:
the policy allocates only metadata, not pinned RAM or VRAM. Runtime allocation proof was deferred
to K4+ at this checkpoint; the subsequent K4 evidence is recorded below.

Verification on functional source `14c059a`:

- `make test smoke golden-check` with each host's locked interpreter: 139 tests pass on both.
- Linux CMake `build/cache-cpu`: CUDA OFF, io_uring ON, G++ 12; eight pass/ten explicit CUDA skips.
- Linux CMake `build/cache-cuda`: CUDA/io_uring ON, G++/CUDA host G++ 12, architecture 89,
  Release, BUILD_TESTING ON; all 18 CTests pass, zero skips. Build with four jobs and run CTest
  using `HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch"`.
- Focused checker: `scripts/check_native_weight_cache.py --policy-probe <binary>`: 29 traces,
  3563 events plus native stale/foreign-plan, immutable-key, overflow and ordering checks.
- Mac lacks CMake: native policy/probe compiled directly with Clang C++17, `-Wall -Wextra
  -Wpedantic -Werror -fsanitize=address,undefined -fno-omit-frame-pointer`; replay passes.
- Linux policy/probe compiled with G++ 12, `-fsanitize=undefined -fno-sanitize-recover=all`;
  replay passes. These are host-code checks, not CUDA memcheck; its prior launcher issue remains.
- Disabling native dependency checking fails trace 0/event 1; charging entry count instead of
  full slot capacity fails trace 0/event 0. Both mutants were compiled and rejected by replay;
  source was restored and final sanitizer replay passed before transfer.
- All 112 selected source/build/dependency/test files pass cross-host SHA-256 comparison.
  `build/cache-check/source.sha256` (Linux `build/cache-source.sha256`) hash:
  `12c78d6490f8455dc6bb92b557debf2b51ed5d76a31a985f939ac944619c7e60`.

Evidence stays ignored in the Mac `build/cache-check/` and Linux workspace `build/`:

| Evidence | SHA-256 |
| --- | --- |
| Linux `cache-profile.json` | `9b0abd2763345814af814225917b8445ce29753b2d24485fd43a24450dd80d4d` |
| Linux `k2-python.log` | `b8fc095c5e16a4efd0bef922dad95ca87f68e590ea2f255d913f50c907904aeb` |
| Linux `k2-cpu.log` | `75c8a544eb3736b854ce934dbb722ff7ccf50fd24fe32f0e97615f1ea860beb3` |
| Linux `k2-cuda.log` | `5fb112010e49b7b24518be5eb0b5489cb08f8f175f967f9789cc09e15cc574ab` |
| Linux `k2-ubsan.log` / Mac `k2-mac-final.log` | `6f2ffff4ab173820ee0e42bb0013427526d422fa94bd8f57116ca162b5e36766` |
| Mac `k1-mac-final.log` | `5bc6d7dcde9de2100049b16122d54d5c9d7c3970c7eb3b24ae67059edd40056c` |

## 2026-10-31 — K3 verified-RAM pooled transfer

Source: `d60cd252daf4042cec6260e30799c1ceb5e57695`, tested in
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`. Native Ubuntu 24.04, kernel
6.11.0-28-generic, RTX 4090 (24,564 MiB), driver 580.178.04. G++/CUDA host G++ 12,
CUDA architecture 89; CUDA and io_uring explicitly ON, Release, BUILD_TESTING ON.
Fresh passive profile: `build/k3-profile.json`. CPU/Python phase gate preceded the CUDA change:
139 Python tests, doctor and golden checks pass; CPU-OFF eight pass/ten explained CUDA skips.
Python and portable native source did not change in K3; no new Mac GPU result is claimed.

`CudaPacketTransfer::TryEnqueueFromRam` consumes a verified ready lease only on successful
admission. Invalid/moved/undersized/device-incompatible pools throw; full pools return `nullopt`.
Both preserve retryability. The destination comes from the fixed pool, never an overflow CUDA
allocation. One registered host slot can recycle after H2D while multiple independent GPU
destinations remain owned. Transfer destruction or move-assignment drains the owned consumer
stream before a destination is reusable. External consumer streams remain rejected for pooled
transfers. Existing direct and allocating controls are unchanged.

The producer must verify CRC and required codec invariants before publishing the RAM lease.
This bridge does not perform disk I/O or validate the codec. It copies only logical bytes and
emits `ram-h2d-pooled/host-observed-v1`, with zero physical disk bytes and zero I/O service time.
Host copy/validation occurs before that observation interval. This is not isolated CUDA-event
timing or an SSD service sample; the existing nine direct observations/replay remain unchanged.

Verification:

- The initial focused test failed because the new API did not exist (`k3-red.log`), then passed.
- One-host/two-device-slot retention, exact bytes after host overwrite, bounded exhaustion/retry,
  empty/moved/undersized pools, injected device/enqueue/dependency/query failures, moves and
  facade-before-transfer destruction pass. Reset and move-assignment both drain queued consumers.
  Device mismatch is fault-injected on this single-GPU host, not a multi-GPU validation claim.
- Full CUDA CTest: **18/18 pass, zero skips**. Run `cmake --build build/cache-cuda --parallel 4`,
  then `HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch" ctest --test-dir build/cache-cuda --output-on-failure`.
- Focused `native.cuda_direct_packet_io` also passes host UBSan in `build/cache-ubsan`.
  Configure like the CUDA build, but Debug with
  `-DCMAKE_CXX_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"`
  and `-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=undefined`; build target
  `harpq_cuda_direct_packet_io_test`, then use CTest `-R '^native.cuda_direct_packet_io$'` with the
  same scratch environment. This instruments host C++, not CUDA device code. CUDA memcheck's
  previously diagnosed launcher issue is still unresolved.
- Three temporary mutants fail at their intended checks: invented disk bytes, inverted capacity
  predicate and omitted shared consumer wait. The release test synchronizes after observing the
  broken contract so the mutation experiment itself does not race freed output storage.
  All mutants were restored; full CUDA CTest passed again (`k3-restored-cuda.log`).
- All 112 source/build/dependency/test files match across hosts; `k3-source.sha256` hash is
  `248c52d10081fb4e6ff52824ce8c478edabc7e32990d71dc9395f67e248cd385`.
  The three known source overlays were reverse-applied from their verified patch before a clean
  fast-forward to `d60cd25`; hashes were checked again afterward. No user changes were discarded.

Raw evidence is ignored in Linux `build/` and Mac `build/cache-check/k3-linux/`:

| Artifact | SHA-256 |
| --- | --- |
| `k3-profile.json` | `3df5016ddb637ceb6d4780dca8bfb0312d30beda347e838da96999a87920d9e9` |
| `k3-baseline-python.log` | `1969d67eb7ee9786e58a49928119c98021b296c3fe92139448a3ed58726eda95` |
| `k3-baseline-cpu.log` | `ead940df0349fad5e06c6d1f48b52114f7d2058edeb6a262e89eae07cc69b22d` |
| `k3-restored-cuda.log` | `35ddc8324262531c07564aefce306241df44de59894461130eb7654b0acc41c1` |
| `k3-ubsan.log` | `6caa619f90f0c83ccbdb113ccfae6751c4da355f6b3c18f148ad5e7c0e82f9a6` |

This closes K3, not checkpoint B or the complete cache. No session, real-model cache workload,
latency improvement, W4/fio/H2D acceptance or overlap result is claimed.

## 2026-10-31 — K4 session ownership / checkpoint B

Implementation `47183e5`, test proof `ebb8a5a`, isolated Linux workspace unchanged:
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`. Starting HEAD `94b9ed2` passed the fresh
CPU/Python phase gate and passive `build/k4-profile.json`: native Ubuntu 24.04, kernel
6.11.0-28-generic, RTX 4090 (24,564 MiB), driver 580.178.04. No driver or system changes.

`HARPQ::cached_chunk_session` adds an opt-in, noncopyable/nonmovable C++ API. The constructor
owns and SHA-verifies the v2 reader, checks fixed budgets/address arithmetic/host-page alignment,
then allocates one registered host slot, one streaming GPU slot, optional GPU retention slots
and ordinary non-pinned RAM. Zero retention creates no retention pool or RAM payload. Allocation
failure does not shrink budgets or fall back to another backend. There are no new dependencies.

`Stats()` returns a detached value. `ClearWeights()` drains retained consumers, empties entries
and preserves allocated storage, cumulative counters and high-water values; it does not rehash
or reopen files. Device/thread/reentrant access is rejected before mutation. Poisoned state is
inspectable but cannot clear or run. Destruction on the wrong thread or during an active call is
fail-stop; subordinate RAII owners select their device when releasing resources.

Memory reporting covers exact payload reservation and the session/entry-array bookkeeping size,
not whole-process memory. Reader metadata, pool/ring control allocations, allocator/CUDA/context/
stream/event resources and caller/return vectors remain excluded. No per-call vectors or codec
scratch are allocated by K4. Budgets cannot be resized after construction.

Run explicitly throws `logic_error` without work or poisoning. Tests seed private entries using
real v2 bytes and the K3 transfer bridge solely to prove teardown; this is not demand lookup,
admission, eviction, GEMV execution or cache-hit performance. Wrong-device/poisoned/busy states
are injected through a private test layout; this single-GPU run is not multi-GPU evidence.

Verification on the restored final source:

- Initial test failed on the missing API before implementation (`k4-red.log`).
- Actual successful `cudaMalloc/free` and `cudaHostRegister/unregister` calls are counted using
  test-only linker wrappers. Zero/nonzero budgets, high-water bounds through failure, repeated
  registration/allocation/stream-creation/ordinary-RAM failure and retry leave no counted CUDA
  payload/registration or reader FD leak. RAM's full allocated extent is also exercised.
- One host slot seeds two retained destinations. Clear and destruction wait for a queued consumer;
  storage addresses, totals and high-water values survive repeated clear. Wrong-thread and active-
  call destruction produce the expected SIGABRT in fresh exec children, with core dumps disabled.
- Invalid/overflow budgets, copied configuration, detached stats, reader limits, missing files
  and corrupt index/pack SHA checks pass. The corruption harness initially selected empty
  `boot.pack`; selecting a nonempty weight pack fixed the test without changing the runtime.
- Full CUDA/io_uring ON, Release, G++/CUDA host G++ 12, architecture 89: **19/19 pass, no skips**.
  Use `cmake --build build/cache-cuda --parallel 4` then the same scratch/CTest command as K3.
  Focused gate: `ctest --test-dir build/cache-cuda -R '^native.cached_chunk_lifetime$' --output-on-failure`.
- Linux CPU-OFF: eight pass/eleven explained CUDA skips. The session stub test verifies that its
  constructor throws `ContainerDirectUnavailable` before returning skip 77. Mac direct Clang
  C++17 `-Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`
  validates the same unsupported stub; this is not Mac CTest or GPU evidence. 139 Python tests,
  doctor and both golden checks pass on Mac/Linux.
- Linux `build/cache-ubsan` Debug, host `-fsanitize=undefined -fno-sanitize-recover=all
  -fno-omit-frame-pointer`, linker `-fsanitize=undefined`: focused lifecycle gate passes. It
  instruments host code only; CUDA memcheck's previous launcher problem remains unresolved.
- Reversing the thread predicate, charging logical rather than slot bytes, and omitting GPU
  entry release from Clear each fail the intended test. All mutations were restored before the
  final full CUDA/CPU gates. Source implementation is byte-identical to `47183e5`.
- All 117 source/build/dependency/test hashes match: `k4-source.sha256` SHA-256
  `23c5dd47dcd86c2ee51b20c4126a58183d01ffe07a2c418ad2543b9c8b9bd158`.
  Verified overlays were reverse-applied from their exact patch, then the isolated clone was
  clean-fast-forwarded to `ebb8a5a` and checked again. Primary checkout and AGENTS.md untouched.

Ignored evidence: Linux `build/k4-*`, Mac `build/cache-check/k4-linux/`; Mac-only logs in its parent.

| Artifact | SHA-256 |
| --- | --- |
| `k4-profile.json` | `cdcc9e405c2a39078c01d50c98c062ac02475da3ab8455de1f09151d4676e0ea` |
| `k4-final-cuda.log` | `2967c56d4c49ee8a6404dfb0f1d32404efedf69f22c86c2ceab88fdab4b205d7` |
| `k4-final-cpu.log` | `dc999a41f76e433d8d880832275b12bfa67b6d2af4bf7818c1dd5cef20bda079` |
| `k4-ubsan.log` | `56f62a452ff3a39ec804d8a6e37b2e187d05bbd03ad4db7b2efe65908c14d2f0` |

Checkpoint B covers the K3 bridge plus K4 ownership. It does not close K5 execution, K6/K7
retention, performance, real-model quality or any production acceptance gate.

## 2026-10-31 — K5 zero-retention session execution

Source `91298c52ad7b937ac143fced0fb9a6c34dd343f0`, implementation `23fba88`; isolated Linux
workspace `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`, starting at `f2aa0e5`.
Fresh passive `build/k5-profile.json` and pre-CUDA CPU/Python gate: native Ubuntu 24.04,
kernel 6.11.0-28-generic, RTX 4090 (24,564 MiB), driver 580.178.04; CUDA toolkit 12.0, G++ 12.
No packages, driver, primary checkout, kernels, formats or CLI defaults changed.

The zero-budget `Run` now uses the owned SHA-verified reader and fixed registered/GPU streaming
slots. It preserves stage-major/chunk-major arithmetic, bias and finite checks, with candidate/
committed output vectors and one whole-stage commit point. Missing or corrupt optional residuals
return the last complete prefix without negative caching. Invalid arguments/shape/cap reject before
work and leave the session usable. Required I/O/codec, identity, CUDA, arithmetic, allocation and
counter-exhaustion failures poison it; only Stats and destruction remain available. Checks cover
each used pack before access and every touched pack before return, including reused-reader calls.

Counter headroom is checked conservatively before work. Per-call and cumulative counters separate
requests/SSD attempts, physical/logical reads, weight H2D, completed chunks, committed bytes and
discarded-stage work. Required read errors retain reported completed bytes. H2D bytes mean logical
bytes successfully enqueued, as in the serial control, not physical traffic of a failed enqueue.
Final identity failure returns no output even if completed-stage counters are already visible.

Only packet workspaces and the reader persist: vectors, codec validation temporaries, touched-pack
flags and direct-I/O source setup still allocate per call/packet. Workspace stats are lifetime
high-water of observed capacities, not live allocations after Run. Validation peaks cover payload
and successfully decoded arrays, not decoder-internal temporaries on a throwing decode. Existing
reader/control/allocator/CUDA/caller-output exclusions remain; this is not a process-memory bound.
Nonzero GPU/RAM budgets may construct under K4 but Run rejects explicitly until K6/K7.

Verification:

- Test-first RED failed because K4 Run was unavailable (`build/k5-red.log`), then the implemented
  path passed. `native.cached_chunk_gemv` now covers **41 deterministic cases / 213 calls**.
- Prefixes 1–4, biased/unbiased, changing inputs/matrices, UTF-8 IDs, row/column tails and scale
  groups 1/32/128 agree with NumPy (abs/rel `2e-4`) and the unchanged serial CUDA path. Independent
  descriptor sums check per-call/cumulative read/H2D/commit/rollback counters.
- CRC and codec corruption at first/middle/last chunks of each optional stage, missing optional
  packs, repeated failures/clear, base corruption, four vector-allocation failure positions,
  early/late consumer errors, nonfinite arithmetic, counter exhaustion and pre/post-use mutation
  all obey rollback/poisoning. A changed pack after an earlier successful call also rejects.
- Test-only CUDA allocation/registration wrappers verify fixed packet storage and cleanup after
  every operation; retained streaming leases must be empty. No new packet destination can be
  allocated during Run. Fatal retries/Clear leave totals unchanged; Stats remains inspectable.
- Full Release CUDA/io_uring **ON**, G++/CUDA host G++ 12, architecture 89: **20/20 pass, no skips**.
  Linux CPU-OFF: **eight pass/twelve explained skips**, not a claim CUDA is unavailable. 139 Python
  tests, doctor and both golden checks pass on Mac/Linux (Linux at the fresh baseline phase gate).
- Mac CMake is unavailable; direct Clang C++17 ASan/UBSan validates the unsupported rejecting stub,
  exit 77. This is not Mac CTest or GPU evidence. Linux Debug host UBSan passes both session gates;
  it is not device instrumentation. The known CUDA memcheck launcher issue remains unresolved.
- Five mutants fail: inverted commit predicate; wrong touched-pack selection (missing optional
  coverage); omitted final identity check (post-use mutation); missing poisoning (warm mutation);
  partial-stage output commit (late optional corruption). All were restored. Runtime source is
  byte-identical to `23fba88`; full CUDA/CPU and UBSan gates ran after restoration.
- All **118** selected source/build/test/dependency hashes match before and after exact reverse-
  patch removal/clean fast-forward to `91298c5`. `k5-source.sha256` SHA-256:
  `20f9194febc1d494626d4d1deb91c80fabdab29466e64fcaf9eae5d989f319ae`.

Reproduce in that isolated checkout with the explicit configure commands in `SPEC_WEIGHT_CACHE.md`:

```sh
cmake --build build/cache-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch" ctest --test-dir build/cache-cuda --output-on-failure
# Focused gate:
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/cache-scratch" ctest --test-dir build/cache-cuda \
  -R '^native.cached_chunk_(gemv|lifetime)$' --output-on-failure
```

Ignored evidence: Linux `build/k5-*`; Mac copies `build/cache-check/k5-linux/` and Mac-specific
`build/cache-check/k5-mac-*`. No cache-latency, TTFT, real-model or optimized-W4 acceptance claim;
existing microbenchmark smoke remains only regression coverage. K6 is needed for checkpoint C.

| Artifact | SHA-256 |
| --- | --- |
| `k5-profile.json` | `6f6998684c906edc49a5750ce5746466831ce8ff5575fbd58175c34c526460d4` |
| `k5-final-cuda.log` | `53556d731c8e8cceed88998b3e7956b123b7551671b341f45560dccff5908131` |
| `k5-final-cpu.log` | `4d83f4d15753db901fd44e97255a916160de080fe4ef2806c27f73fcb9fd8d90` |
| `k5-ubsan.log` | `f0ac7d15523e1fb4102aa9d53a0b4f114f6d13e24b03acaff19c81f41042ed5f` |

## 2026-10-31 — K6 GPU retention / checkpoint C

Source `b5b3aee5c82557b8b0c883f635b8fb6fbb4af75b`, implementation `2b79022`; same isolated
Linux workspace, starting at `7e10a6e`. Fresh profile/CPU phase gate: Ubuntu 24.04, kernel
6.11.0-28-generic, RTX 4090 (24,564 MiB), driver 580.178.04, CUDA toolkit 12.0, G++ 12.
Primary checkout, unrelated AGENTS.md edit, kernels, formats, dependencies and CLI are untouched.

`CachedChunkSession::Run` accepts GPU-only retention and preserves the zero-budget control.
Native `WeightCacheTier` supplies deterministic admission/victims/slots, prefix closure and held-
lease protection. No replacement policy was reimplemented. A miss uses a retained slot only when
admitted; otherwise the existing mandatory streaming slot computes the same requested precision.
A hit uses already verified packed device bytes with no weight read/upload, but still checks file
identity before use and before return. Input/bias and results are recomputed on every call.

Completed transfers retain their GPU destinations, while explicit Wait recycles the single host
slot. Victim destruction drains the owned consumer before reuse. During hit compute, the transfer
is locally owned so an exception drains it before call vectors unwind; the policy hold prevents
eviction. Successful upload/compute precedes new residency commit. Optional-stage rollback keeps
verified siblings without returning partial candidate output. Clear empties policy and payload
state while preserving storage/counters/high-water/demand sequence; held entries reject Clear.

Runtime counters count actual released victims even if replacement enqueue/compute fails, with
no false admission. Poisoned policy internals may be partially applied and are never reused;
Stats measure remaining transfer-owned payloads and completed/failed work, not a recoverable
cache. A fresh session is required after poisoning. GPU-hit logical bytes count source selection,
including a subsequent failed identity/compute check. Request count is the demand sequence.

Payload budgets are exact fixed-slot reservations, not whole-process bounds. Policy slot/key and
temporary-plan metadata are bounded by slot count/reader limits but excluded from measured
bookkeeping, alongside existing control/allocator/CUDA exclusions. Vectors/validation still
allocate per call; direct-source setup remains per miss. RAM retention, prefetch, overlap, automatic
budget sizing, model integration and cache latency measurement are not part of K6.

Verification on restored final source:

- Initial RED reports the K5 nonzero-retention gate (`k6-red.log`). GREEN then exercises fitting
  reuse and unchanged zero-retention/serial paths. Final gate: **84 cases / 739 calls**.
- Eight budgets (1/3/6/7/8/12/24/32 slots at 8 KiB), changing inputs/prefixes/matrices, clear/reuse,
  row/column tails and group sizes 1/32/128. Wide/scale-dense cases also use 64 KiB slots and
  a 2 MiB GPU budget. No benchmark tuning or default-cap change.
- NumPy abs/rel `2e-4` and exact serial computation comparisons pass at prefixes 1–4. Independent
  Python policy replay checks source counts, admissions/bypasses, cascade victims, final keys,
  slot indices, recency, holds and memory high-water after each healthy operation.
- The 24-packet `a/İ` prefix-4 fixture initially reads 196,608 physical SSD bytes and uploads
  123,360 logical weight bytes. Repeated fitting calls have 24 hits, zero SSD bytes and zero
  weight H2D. Test-only `cudaMemcpyAsync` wrapping independently counts actual weight uploads;
  activation copies and old-serial control uploads are excluded from the per-call comparison.
- Active holds force pressure fallback; queued consumers must finish before an incoming upload.
  A test-only H2D guard refuses unsafe overwrite during the deliberate early-release mutant.
  Existing actual allocation/registration wrappers verify fixed storage and cleanup.
- Early/middle/late optional CRC/codec faults at every residual stage preserve output commit and
  valid sibling residency; retries read only the failing packet when siblings fit. Missing optional
  packs, warm mutation before/after use, cached arithmetic failure, allocation/counter exhaustion,
  rejected invalid input and failure after actual eviction all pass their expected assertions.
- Explicit CUDA/io_uring ON, Release, G++/CUDA host G++ 12, architecture 89: **20/20 pass, no skips**.
  CPU-OFF: eight pass/twelve explained skips. 139 Python tests, doctor and both golden checks pass
  on Mac/Linux (Linux at the fresh phase gate). Use the spec's configure commands and the K5
  focused/full CTest commands above; target names are unchanged.
- Linux Debug host UBSan passes both session gates (host CXX/linker flags as K5). Mac direct Clang
  C++17 ASan/UBSan validates the rejecting unsupported stub, exit 77; CMake is still unavailable
  on Mac. Neither result is CUDA device instrumentation; its prior memcheck launcher issue remains.
- Five mutants fail: inverted hit predicate, missing host recycle, stale policy after Clear,
  missing pre-use warm-file check, and omitted consumer synchronization. All were restored; the
  shared `cuda_direct_packet_io.cpp` is unchanged. Final full gates ran after restoration.
- All **118** source/build/test/dependency hashes match before/after exact reverse-patch removal
  and clean fast-forward to `b5b3aee`. `k6-source.sha256` SHA-256:
  `370d0ce650ae71034e69fdf440205eee1b7f539172298358c2408a61a0cfff54`.

Ignored evidence: Linux `build/k6-*`; Mac copies `build/cache-check/k6-linux/`, Mac-specific logs
`build/cache-check/k6-mac-*`. This proves functional GPU reuse, not TTFT/LLM throughput, a cache
latency speedup, optimized-W4 acceptance or completion of the two-tier cache. Checkpoint C is
ready for user review; K7 is not implemented or approved by this checkpoint report.

| Artifact | SHA-256 |
| --- | --- |
| `k6-profile.json` | `6cd72c142a11990681dd1a606143cac7f9b974416c75f4ffbf09ac8496ac809a` |
| `k6-final-cuda.log` | `d72592e52873a017e6690887675c5256fc0310c5518d6cf901a5f80a54252915` |
| `k6-final-cpu.log` | `5a237be62d6eaff5cacb31188771ce60f98ec9dc61eb1353efd50802e5afd5d9` |
| `k6-ubsan.log` | `17c6d484ff983630b1e87021e191b5425a96494d1893a6a615dd4d3d2c0ed0ab` |

## 2026-10-31 — K7 ordinary-RAM retention and GPU promotion

Source `651f05f6a4d5bcf5e6c40e91bbc30f0c58f703eb`, implementation `dad32e1`, starting from
`8c41333` on both hosts. Same isolated Linux checkout and RTX 4090 environment: Ubuntu 24.04,
kernel 6.11.0-28-generic, driver 580.178.04, CUDA toolkit 12.0, G++ 12, Release, explicit CUDA and
io_uring ON, architecture 89. No model download, production data, kernel/format/dependency/CLI
change, publishing or primary-checkout modification. The unrelated user AGENTS.md edit is preserved.

The session owns fixed ordinary-RAM payload slots, not pinned retention memory. It checks GPU,
then RAM, then disk; RAM and GPU prefix closure/replacement are independent. Verified SSD loads
admit to RAM before GPU. RAM hits recheck CRC/codec/geometry and immutable pack identity, copy
logical bytes into the single registered slot and use the existing K3 pooled transfer. GPU eviction
does not demote with D2H. Budget pressure streams without changing requested precision. Internal
RAM corruption is fatal/poisoning, unlike optional disk failure's whole-stage rollback.

The two-tier Clear preflights held state and revision overflow for both policies before mutation.
Its additive native `ValidateClear()` is the only policy API change; victim ordering is unchanged.
RAM admission remains visible in poisoned stats if a later GPU consumer fails. RAM hit demand
bytes and actual staging-copy bytes are distinct; H2D remains successfully enqueued logical bytes,
not partial-DMA measurement on enqueue failure. Payload budgets exclude the documented metadata,
validation, allocator and driver overhead; this is not a total-process memory cap.

Verification:

- Initial RED fails explicitly at the old K7 RAM gate (`build/k7-red.log`). Final restored tests
  cover 160 cases / 1578 calls: all prefixes, changed inputs/bias, two UTF-8 matrix IDs, tails,
  64-KiB wide/scale-dense geometry, zero/one-slot/oversubscribed/asymmetric budgets and exact replay.
- Independent Python policy oracle matches both tiers' residency, recency, holds, admissions,
  evictions/cascades, occupancy/high-water and source/traffic counters. A test-only CUDA wrapper
  checks actual weight H2D; registration/allocation ledgers enforce one pinned/streaming slot.
- RAM-only `129x257`, group 32, prefix 4, batch one, `C=8192,G=0,R=196608`: 24 packets.
  Cold read is 196608 physical SSD / 123360 logical SSD and H2D bytes. After that one warm-up,
  a warm prefix-4 call has 24 RAM hits, zero SSD bytes, 123360 staging-copy and H2D bytes.
  These are exact functional byte counts, not timed measurements or an LLM context workload.
- RAM-only and mixed optional CRC/codec failures at stages 1/2/3 and chunks 0/3/5 preserve stage
  rollback and retry only the failed packet when fitting. Missing residuals, warm pack changes,
  invalid-input retry, counter exhaustion, internal RAM CRC/codec corruption, GPU consumer failure,
  held/revision-overflow Clear and pending-consumer GPU eviction during RAM promotion are covered.
- Full explicit-ON suite: 20/20 passed, zero skips (`build/k7-final-cuda.log`). Linux CPU-OFF:
  eight passed / twelve explicit CUDA skips (`build/k7-final-cpu.log`). Mac/Linux reference:
  139 tests plus smoke and golden checks pass. Mac CMake is unavailable; the unsupported-session
  stub instead compiles with ASan/UBSan and returns explicit skip 77, not NVIDIA evidence.
- Four temporary mutants were rejected: inverted RAM-hit predicate, omitted RAM CRC, omitted
  second-tier Clear preflight, omitted RAM-to-pinned copy. All were restored; focused CUDA gates
  pass again (`build/k7-restored.log`). No transfer primitive or kernel mutation remains.
- Linux host UBSan Debug repeats both focused gates successfully, including all 160 cases /
  1578 calls (`build/k7-ubsan.log`). This instruments host C++, not CUDA device instructions.
- Five-axis review: CRC/file boundaries and fatal-vs-optional handling preserved; consumer ownership
  and fixed reservations retained; one existing policy/bridge reused without dependencies. The
  linear policy and per-hit validation/copy cost are deliberate baseline costs, not optimized claims.

The passive profile intentionally leaves O_DIRECT unverified until an active fio probe; actual
native direct-I/O tests above passed. No fresh fio/bandwidth or cache-latency benchmark was run.
CUDA device memcheck's known launcher limitation is still open; host sanitizers are not a device
race detector. K8 broader adversarial checkpoint and K9 matched measurements remain pending.

118-file manifest `build/cache-check/k7-source.sha256` SHA-256:
`2d7eef828387b47353966c335a6f54c7d4d8c675a0a242211a8e7083bf31f47c`.
Ignored logs/profile are Linux `build/k7-*`; local copies are `build/cache-check/k7-linux/` and
`build/cache-check/k7-mac-*`. Git contains neither packs nor large outputs.

Evidence SHA-256 (same on both hosts):

| File | SHA-256 |
| --- | --- |
| `k7-profile.json` | `21dd6f39055ef9e17c3f2da89b93b02e13e2a4758b8bdf1883a93b6e12dc4a30` |
| `k7-final-cuda.log` | `87ba7c544ae20c1f4808dffea4fed4379273480b925a5a96aa96f6fdd38a4842` |
| `k7-final-cpu.log` | `837e14fa6d78d69b3ae7a8a6f499d2e05448e3c4bf82d7f06ac6418c94155db7` |
| `k7-ubsan.log` | `af29a63311487a58c0787c13e070478f7d5e6b4e0b9a3dfd1f7220a6d93d4936` |

## 2026-11-01 — K8 integrated proof / checkpoint D review

Source `0e03e8b670fedc26354ccabcab1c3a21474fd7ff`, starting from `b7bb3a9` on both hosts.
Test slices: `e0242ca` (direct-read faults), `610264e` (queued-consumer lifetime), `dfb7c44`
(accounting/replay); the final commit fixes initialization ordering and adds its regression.
Same isolated Linux workspace, Ubuntu 24.04/kernel 6.11.0-28-generic, RTX 4090/24564 MiB,
driver 580.178.04, CUDA toolkit 12.0, G++ 12, Release, explicit CUDA/io_uring ON, architecture 89.
Scratch filesystem is ext4 on `/dev/nvme0n1p4`. CPU-OFF is a separate build. The fresh passive
profile and CPU baseline passed before CUDA work.

Proof added:

- 80 direct-I/O fault/retry cases cover zero-byte EIO, aligned short read followed by EOF, EINTR,
  fatal base failures and optional first/middle/last chunk failures across all residual stages.
  Both tier policies and traffic match the independent oracle; verified siblings survive rollback.
  Injection overrides CQE results after a real read, so fault-byte counts are **reported completion
  accounting**, not physical SSD traffic or performance evidence.
- 20 queued-compute interruption cases fail after a real kernel enqueue at early/middle/final
  positions, cold and GPU/RAM/mixed warm. Completed prior stages and discarded current-stage
  SSD/logical/H2D work are exact; reuse/Clear reject a poisoned session without new traffic.
  An owned-stream callback and free guard expose premature vector release safely. This is not
  a cancellation API or device race detector. Clear/destruction also drain entries populated by Run.
- Seeded two-matrix/input/prefix/Clear traces repeat byte-identical JSON and match the independent
  two-tier oracle. Warm unused-residual changes are detected when later touched; post-use changes
  return no output. Actual allocation/registration peaks and descriptor counts are checked, with
  serial-control allocations excluded from session peaks. Policy Clear preflight stays read-only.
- Test reports independently check physical/read-logical and physical/committed-logical ratios.
  A zero denominator is JSON `null`, while zero physical bytes over positive committed bytes is
  zero. Production Stats remains raw counters; no new runtime reporting API was introduced.

Correctness repair found during the final gate:

The first Release rerun failed cached/serial parity. A stale-mutant object was suspected, but a
clean-first build still failed; that hypothesis was not accepted as the cause. Delaying each
default-stream D2D stage seed reproduced a NumPy mismatch in 128/129 rows (maximum absolute
error 0.71640015). Both v2 paths lacked an explicit dependency before nonblocking compute.
`cudaStreamSynchronize(nullptr)` after each seed now completes that copy and earlier input/bias
initialization. Four new cases / 20 calls cover every prefix and all tier modes, without relaxing
tolerances. The serial control needed the same repair. See D-033 and its NVIDIA API references.
K8 therefore changes seven source/test/build files rather than the estimated five; policy, kernels,
format, public API and dependencies are unchanged. Historical C8 timings predate this repair;
do not present them as current-path performance or silently reuse them as the K9 serial baseline.

Final verification after the repair:

- 20/20 explicit CUDA-ON CTests pass, zero skips; **282 session cases / 2454 calls**. Existing
  benchmark smoke tests run as regressions only; their timings are not acceptance evidence.
- Mac and Linux: **140 Python tests**, smoke and golden checks pass. Linux CPU-OFF: eight passes,
  twelve explicit CUDA skips. Mac CMake is absent; portable policy ASan/UBSan and 29 traces /
  3563 events pass via direct Clang; the unsupported-session stub returns explicit skip 77.
- Linux Debug host UBSan: policy, lifetime and all 282 session cases / 2454 calls pass (three
  focused CTests). This instruments host C++, not device instructions.
- Seven mutants rejected: inverted dependency; GPU and RAM logical-instead-of-slot charge;
  doubled H2D; partial-stage commit; omitted queued-consumer join; fabricated zero-denominator
  ratio. All restored. The seed regression separately fails the original runtime. Final builds
  and full gates use restored source plus only the documented initialization fix.
- Existing compute-sanitizer 2022.4.1 retried without installation/configuration changes: normal
  two-call control exits 0; default memcheck exits 13 (injection library not found); the installed
  injection-library path exits 255 before the first instrumented API. **No device memcheck pass**.
- Five-axis review preserves fault boundaries, safe lifetime guards and existing test/oracle
  structure, with no production instrumentation or new dependencies. No cache latency claim.

All 118 source/build/test/dependency hashes match before and after exact reverse-overlay removal
and clean fast-forward of the isolated checkout. `build/cache-check/k8-source.sha256` SHA-256:
`a6cc07d1ca0c939f851cabc5d429ffb5d6deb139dda85bd355fa42f1c7b40c22`.
Ignored evidence remains Linux `build/k8-*`, Mac `build/cache-check/k8-linux/` plus Mac-specific
logs. `k8-evidence.sha256` verifies every copied log/profile/helper on both hosts; no raw artifacts
or unrelated AGENTS.md edits were committed. Source-only bundle SHA-256:
`ec8541642cb16c5f1182cde76ae01a8be136edb6f27d6a589f85c8d205da4cd9`.

| Evidence | SHA-256 |
| --- | --- |
| `k8-profile.json` | `613f43a213e2322aacdab31bc4c1d309da37876344849d454b74bd16b4c9bfcc` |
| `k8-final-cuda.log` | `87e46a2718c48fbaf999a7136739fd492ec8cc43d7a3f022c13e7da695bea717` |
| `k8-final-cpu.log` | `8ca56cb0859f71aba2b73e3c90d581ff078935b2d7c078dbad29f3091f7c9ef4` |
| `k8-ubsan.log` | `9baf20b12813141013ad9f5cc5ae483488c528884c5b5280893f8f20a73fab87` |
| `k8-device-instrumentation.jsonl` | `aa374728b5e015ba54275bdfa7eb6f58dc5c8d98f5c5ed67c997a17269d0ba1d` |
| `k8-seed-red.log` | `117c28b0fcccdeea09ca05d8a7a861a9a9f0291a0f169bd83ce0403374207d2d` |

## 2026-11-01 — K9 matched measurements / K10 recovery

Explicit user request: compare serial, zero-cache and GPU/RAM-cache latencies on RTX 4090.
Checkpoint D is approved. Source commits `ae5d13b` and `25d5f11` add an independent measurement
oracle, bounded native JSON benchmark, checked Python runner, seven tests, CMake target and protocol.
No production runtime/header/kernel/policy/dependency changes versus `9aadcab`.

Isolated measured checkout: `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.
Full sweep ran from clean `25d5f11069087e7fc018f625d3365d8e21b1c298`; byte-verified source overlays
used for earlier smoke/regression checks were reconciled before this sweep. Historical transferred
source copies remain under ignored `build/k9-transferred-sources/`, not uncommitted runtime edits.
121 build/native/Python/test/lock SHA-256 checks pass on both hosts. Manifest:
`build/cache-check/k9-source.sha256` (Linux: `../k9-source.sha256`), hash
`92ab55df712d3435645ef35b1848c5e04980286677714f4ea305e1d86d9c0015`.
Source-only `k9-source.bundle` SHA-256:
`5dc00138abcb0d031a0e7abcf742bdc9a3c9911b00d009b7493b849e68460eb3`.

Fresh non-invasive Linux profile and CPU phase gate precede GPU work. Ubuntu 24.04.4,
kernel 6.11.0-28, Ryzen 9 7950X, RTX 4090 24564 MiB, driver 580.178.04, CUDA 12.0.140,
G++ 12.4, ext4 Samsung 980 PRO 2 TB. Release explicit CUDA/io_uring ON, G++ 12 host compiler,
architecture 89. Primary Ubuntu checkout, desktop workload and GPU clocks remain untouched.

Final verification after last code change:

- Mac and Linux: 147 Python tests, smoke and both golden checks pass.
- Linux CPU-OFF: eight passes/twelve explained CUDA-only skips; explicit CUDA-ON: 20/20 passes,
  zero skips (including K8's 282 cache cases / 2454 calls). CPU-OFF is not a GPU availability claim.
- K9 smoke: 42/42 trials, 84 checked calls. Full: 1260/1260 trials, 6300 checked calls, of which
  2520 warm-up and 3780 measured. Three shapes, four prefixes, three traces, seven modes, five trials.
- Numerical and exact accounting validator mutants each fail; original source restored before
  final suites. No relaxed numerical tolerance or disabled checksum. No K9 sanitizer rerun;
  K8 host sanitizer results remain historical and device instrumentation remains unresolved.
- Mac CMake remains unavailable; no Mac native CTest or NVIDIA performance claim is inferred.

The first smoke failed during host profiling, before native benchmark calls, because its subprocess
lacked PYTHONPATH. A failing regression and explicit `env PYTHONPATH=<repo>/src` fix are included.
Failed `build/cache-evidence/k9-smoke` is retained; passing smoke is `k9-smoke-v2`. All full
measurements used the fixed committed runner. Unavailable tests/errors never become passing skips.

Reproduce from the isolated repository after the spec's explicit Release CUDA configuration:

```sh
cmake --build build/cache-cuda --target harpq_weight_cache_benchmark -j2
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_weight_cache.py \
  --build build/cache-cuda --scratch "$PWD/build/cache-scratch" \
  --output build/cache-evidence/k9-new-smoke --smoke
/home/ilkergalipatak/projects/harp-q/.venv/bin/python scripts/benchmark_weight_cache.py \
  --build build/cache-cuda --scratch "$PWD/build/cache-scratch" \
  --output build/cache-evidence/k9-new-sweep
```

Use existing target-filesystem scratch and new output directories; never overwrite evidence.
Fixed C=256 KiB; nonzero tier budgets 1/32 MiB, mixed G1/R32; identical coordinate inputs/weights.
NumPy checks every output; independent policy replay checks traffic, retention and actual bounds.
Timings distinguish CUDA init, constructor/SHA, Run, Clear, destruction and subprocess wall time.
Main result: fitting warm GPU cache removes weight SSD/H2D, fitting RAM cache removes SSD only.
Wide A/B exceeds the 32 MiB tier, reducing reuse; 1 MiB-only modes get no hits there. No-reuse
cache overhead can regress. Full ranges, byte counts, startup cost and uncontrolled-clock limits
are recorded in HOST_BASELINE. This is neither full-model inference nor lazy SHA startup.

Raw evidence remains ignored on Linux under `build/cache-evidence/k9-{sweep,smoke-v2,smoke}`;
Mac copy: `build/cache-check/k9-linux/`. All 1276 full-sweep artifact hashes validate on Mac,
as do 14 transferred `k9-*.log` hashes. Raw packs were temporary owned synthetic fixtures only.

| Evidence | SHA-256 |
| --- | --- |
| Native benchmark executable | `63fa5f3679ba67ba2622ce0aaee8f470d9fef159852a37f4d794fe4f5145be5e` |
| Full sweep `summary.json` | `835f78d6e6617bcda1b6b1d6b5f26da49ce94487ac465cb167f4ee3ef6612d5e` |
| Full sweep `sha256.json` | `ce2f569d8b43ca75ab2e1aa8b2b271dfc0b0a9166eb2132cdaf9ed2e22236aad` |
| `k9-profile.json` | `1faea5bc087ac801535afb24f70cd4e5058bf890115f555834ded3402496e0bf` |
| `k9-final-cuda.log` | `ac78c2f725769753885f69a5ff41da9c277c6878479623fa7668980ecd134760` |
| `k9-final-cpu.log` | `c8670e8c017a56b02dc461e405785a4f17189825408d29678f8258c914754a90` |
| `k9-final-python.log` | `6e437546091ddf75bb33c1134cb0e11d0bf7c45a7f7c7ca5ae7caca3c0f12f40` |
| Mac `k9-final-mac.log` | `7c937ff08df289ce04f927dd0f91a8468b3347203370a9d54dfc734ccfc36733` |
| `k9-logs.sha256` | `9d531ccbc2ae7efd9710650a5bd1bd7321c03f95fb3ee36a62c214641898e0eb` |

## Exact next implementation action

Current (2026-11-24): review docs/SPEC_STREAMED_TINYLLAMA.md after native checkpoint D.
Historical optimization constraints below describe the older K/V work.

K0–K10, diagnostics D0–D5 and borrowed-validation V0–V8 are complete. The approved experiment
improved the primary endpoint but failed the no-regression gate in both blocks; the candidate is
rejected/reverted, not awaiting activation. Preserve both blocks and the allocating runtime.
Any further optimization needs a separately agreed scope and measurement protocol; there is no
automatic third block or threshold relaxation. No prefetch, overlap, scheduler integration,
automatic budget sizing or model work is implied. Keep serial, zero-retention, GPU-only and
RAM-only controls and ownership semantics. Python remains the offline oracle, not the hot path.
No trained-model download is authorized. Prefetch is absent, so speculative-traffic counters must
be zero/disabled rather than mislabelling demand eviction as wasted prefetch.
Keep 256 KiB as the default until representative workloads/memory budgets justify a policy change.
Small-row padding and full-pack startup hashing remain explicit limitations, not solved by a cache.
Use the recovered clean clone below and preserve D-028–D-032 and the allocating control path.

If overlap is later approved, measure it with an event timeline, not component sums.
The small-packet SSD method-order effect remains open. CPU sampling is permission-blocked;
CUDA memcheck launcher diagnosis is also outstanding. The pool's warm serial speedup is not TTFT.

Production scheduler feedback must be calibrated for its actual service class and exact byte
bucket. The 80% H2D, 75% fio, read-amplification and optimized-W4 gates remain open. Do not begin
Mistral/Mixtral integration yet; a separately approved adapter and model-quality protocol are still needed.

## Recovery on either machine

The newest commits are local on `codex/crc32c-acceleration`; nothing in this slice was pushed or
merged into main, and the primary Ubuntu checkout was not modified. `git pull main` does not
retrieve this unpublished work. Latest complete V0–V8 recovery bundle (source plus docs):
`/home/ilkergalipatak/harpq-validation.SzSrdR/validation-checkpoint.bundle`
(Mac: `build/validation-check/validation-checkpoint.bundle`). Verify `git bundle verify` and
the adjacent `.bundle.sha256` sidecar on both hosts; use its `codex/crc32c-acceleration` ref.
Exact delivery HEAD comes from `git bundle list-heads`, avoiding a self-referential hash here.
Clean recovery clone: `/home/ilkergalipatak/harpq-validation.SzSrdR/recovery-repo`.
The final tested `delivery` clone stays at runtime source `1f4c725`; recovery adds only this
documentation closeout. Measured `measurement` remains at `9d384fd`, initial `repo` preserves
baseline/mutation logs. Full experimental source is also in `measurement.bundle` (SHA-256
`0cea368c2459d059f897d1db48c579fc6a9968f39be17c73dece37eb30d68e6f`).
Raw evidence is not bundled: use the measured/delivery directories or their ignored Mac mirrors
under `build/validation-check/`. No model weights or secrets are included.

Historical complete diagnostic D0–D5 recovery bundle (source plus docs):
`/home/ilkergalipatak/harpq-cache-diag.b0Idpr/cache-diagnostics-checkpoint.bundle`
(Mac: `build/diag-check/cache-diagnostics-checkpoint.bundle`). Verify `git bundle verify` and
the adjacent `.bundle.sha256` sidecar on both hosts; use its `codex/crc32c-acceleration` ref.
Exact delivery HEAD is given by `git bundle list-heads`, avoiding a self-referential document hash.
Clean recovery clone: `/home/ilkergalipatak/harpq-cache-diag.b0Idpr/recovery-repo`.
It and the measured `/home/ilkergalipatak/harpq-cache-diag.b0Idpr/repo` are clean at the same
delivery HEAD with all 126 selected source checksums matching. Builds/raw evidence stay in the
measured workspace and ignored Mac copies, not Git/bundles. No push/main merge occurred.

Historical complete K9–K10/checkpoint-E recovery bundle:
`/home/ilkergalipatak/harpq-cache-measurement.EgRkt1/cache-measurement-checkpoint.bundle`
(Mac: `build/cache-check/cache-measurement-checkpoint.bundle`). Verify with `git bundle verify`,
compare its same-directory `.bundle.sha256` sidecar on both hosts and use its
`codex/crc32c-acceleration` ref. The source-only K9 bundle hash is in the report above; the complete
bundle also includes the subsequent documentation commit. Its exact delivery HEAD is given by
`git bundle list-heads` rather than a self-referential commit/hash embedded in this file.
New clean recovery clone: `/home/ilkergalipatak/harpq-cache-measurement.EgRkt1/repo`.
The measured workspace remains `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`, fast-forwarded
to the same documentation HEAD without changing its tested build sources. Both clones are clean,
and all 121 selected source checksums match. Raw evidence/builds are not in the bundle; use the
measured workspace or ignored Mac copies above. No push, merge or primary-checkout change occurred.

Historical complete K8/checkpoint-D recovery bundle:
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-functional-checkpoint.bundle`
(Mac: `build/cache-check/cache-functional-checkpoint.bundle`). Verify it with `git bundle verify`,
compare its same-directory `.bundle.sha256` sidecar on both hosts and use its
`codex/crc32c-acceleration` ref. The source-only `k8-source.bundle` hash is in the K8 report above.
The clean working/recovery clone remains `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.

Historical complete K7 recovery bundle (source plus docs through `b7bb3a9`):
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-ram-retention.bundle`
(Mac: `build/cache-check/cache-ram-retention.bundle`). Verify it with `git bundle verify`, compare
its same-directory `.bundle.sha256` sidecar on both hosts and use its `codex/crc32c-acceleration`
ref. Source-only `k7-source.bundle` SHA-256:
`d43e588aeca217e770b97f988179a910f62caf51ab4d8b32d13360233ddf6308`.
The clean working/recovery clone remains `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.

Historical complete K6/checkpoint-C recovery bundle (source plus docs through `8c41333`):
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-gpu-retention.bundle`
(Mac: `build/cache-check/cache-gpu-retention.bundle`). Verify it with `git bundle verify`,
compare the same-directory `.bundle.sha256` sidecar on both hosts and use its
`codex/crc32c-acceleration` ref. The source-only `k6-source.bundle` is also retained; SHA-256:
`f144b864c8bbfc5bd1b60c512ae5bffb28eb6dbca483cfccc4e4c652d444580d`.
The clean working/recovery clone remains `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.

Historical complete K5 bundle (through `7e10a6e`):
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-zero-retention.bundle`
(Mac: `build/cache-check/cache-zero-retention.bundle`). It does not include GPU retention.

Historical complete K4/checkpoint-B bundle (through `f2aa0e5`):
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-session-ownership.bundle`
(Mac: `build/cache-check/cache-session-ownership.bundle`). It does not include K5 execution.

Historical complete K3 recovery bundle (through `94b9ed2`):
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-ram-bridge.bundle`
(Mac: `build/cache-check/cache-ram-bridge.bundle`). Verify it with `git bundle verify`, compare
SHA-256 on both hosts and use its `codex/crc32c-acceleration` ref. A same-directory
`cache-ram-bridge.bundle.sha256` sidecar records the checksum without a self-referential doc hash.
The clean working/recovery clone is `/home/ilkergalipatak/harpq-weight-cache.xuJhuL/repo`.

Historical complete checkpoint-A recovery bundle:
`/home/ilkergalipatak/harpq-weight-cache.xuJhuL/cache-policy-checkpoint.bundle`
(Mac: `build/cache-check/cache-policy-checkpoint.bundle`). It contains K0–K2 source plus that
documentation checkpoint, not K3. The source-only K3 bundle `k3-source.bundle` is also retained;
its SHA-256 is `40a0d3773008074a30cea722ff45af3eec30d1af914fc8e9bbbb454034c9c73c`.

The historical complete C1–C9 baseline recovery bundle (through `409ad2a`) is
`/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/validated-chunk-capacity.bundle`
(Mac copy: `build/chunk-cap-check/validated-chunk-capacity.bundle`); clone its
`codex/crc32c-acceleration` branch into a new directory for recovery without the chat.
It includes C1–C9 and the baseline handoff; `git bundle verify` and cross-host SHA-256 checks
establish transfer integrity. It does not include the later cache spec/plan/policy work; use the
diagnostic D0–D5 bundle above for current work. A clean historical baseline recovery clone is
`/home/ilkergalipatak/harpq-chunk-gpu.RoLPqP/capacity-repo`.
The `repo` and `validated-repo` test workspaces retain overlays/build evidence and historical Git
HEADs; do not mistake those HEADs for tested source, reset them or copy macOS AppleDouble sidecars.
The older `validated-chunk-gpu.bundle` remains beside the new bundle as C1–C7 recovery evidence.
The earlier reference-only bundle remains in `/home/ilkergalipatak/harpq-chunk-ref.8iDPyv/`.
Its source-only bundle used for the C1–C3 Linux gate is also retained
as `chunk-reference-source.bundle` beside it, at `b1a20e1`, SHA-256
`211077383132eb0d672b4f1512a1f0e39ab002621ba5f083d87f9252485a4441` on both hosts.
Earlier `build/container-check/validated-container.bundle` is historical v1 evidence only.
For the latest local branch, install the
locked Python dependencies and run:

```sh
make check PYTHON=.venv/bin/python NATIVE_CUDA=OFF
```

On the NVIDIA host, follow with the explicit CUDA CMake command above. If direct task handoff fails,
start a new Codex task in the clone and instruct it:

> Read AGENTS.md, docs/HANDOFF.md, docs/DECISIONS.md, docs/FORMAT.md, docs/FORMAT_V2.md,
> docs/SPEC_CHUNKED_CONTAINER.md, docs/SPEC_WEIGHT_CACHE.md, tasks/plan.md, tasks/todo.md,
> docs/BENCHMARK_PROTOCOL.md, docs/RESEARCH_PLAN.md, docs/PRIOR_ART.md, and
> docs/HOST_BASELINE.md completely. Run the CPU suite and CUDA CTest. Continue from “Exact next
> implementation action” without changing v1 observable semantics unless a new decision is
> recorded.

Before stopping future work, update this file with the branch, verified commands, environment,
unresolved failures, and one exact next action.
