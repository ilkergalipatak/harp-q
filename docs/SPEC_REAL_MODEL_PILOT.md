# Pretrained dense pilot P0 — measurement contract

Approved scope: update the research plan and begin real-model testing on the RTX 4090.
Date: 2026-11-01. This is a small discovery/integration pilot, not publication evidence.

## Fixed inputs and conditions

- Public Apache-2.0 `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`.
  Resolve its immutable commit before downloading; safetensors only, no remote code or login.
  Frozen revision: `59f6f375b26bde864a6ca194a9a3044570490064`.
- `Salesforce/wikitext`, `wikitext-2-raw-v1`, immutable revision and file SHA-256.
  Frozen revision: `b08601e04326c79dfdd32d625aee71d232d685c3`.
  Test: concatenate text with two newlines, tokenize without special tokens, take the first
  eight non-overlapping 513-token windows. Score 512 next-token predictions per window:
  4096 total. Each window resets context. This is a subset/reset-context PPL, NOT full WikiText PPL.
  Validation supplies the fixed first 128 prompt tokens for latency; no calibration or fitting
  on text. Future tuned algorithms require separate train calibration and fresh evaluation.
- Six conditions: original FP16; HARP-Q prefixes 1/2/3/4 (nominal 2/4/6/8);
  symmetric per-row/group128 RTN W4, an intentionally simple control, NOT GPTQ/AWQ.
- Quantize only decoder block attention/MLP Linear weights (seven named projections per block).
  Leave embeddings, LM head, normalization and biases FP16; report parameter coverage and
  their exact bytes. Tile128, group128, four existing int2 residual stages, unchanged encoder.
- One matrix per v2 container keeps CPU preparation bounded and prevents full-model index limits.
  Store all four stages once. Per-prefix deployed-byte accounting includes selected aligned
  packs plus FULL four-stage index/manifest metadata, plus unquantized parameter bytes.
  Also report total stored artifact bytes and code/scale payload bytes. Not nominal bits alone.
  The result field `serialized_harpq_bytes` is specifically actual selected v2 pack/index/manifest
  bytes PLUS unquantized tensor payload bytes. It excludes tokenizer/config and safetensors
  envelope overhead for those remaining tensors; it is not an independently exported complete
  deployable checkpoint size. The full original download remains on disk during this pilot.

## Execution and metrics

Use a fresh process per condition, eager attention, batch1, FP16, eval/inference mode, fixed
seed, TF32 disabled, no compilation and no CPU/MPS fallback. Require CUDA explicitly.
Original checkpoint always supplies the starting weights; prefixes are independently decoded
from integrity-checked v2 files, never applied on top of another condition.

- Quality: sum FP32 next-token cross-entropy, divide by the exact target count, exp(mean NLL).
  Record per-window sums/counts; reject nonfinite logits/loss. No assumed monotonic PPL.
- Latency: one warm-up generation, then three measured identical requests, 128 input tokens,
  exactly 32 greedy output tokens (EOS does not terminate this fixed workload). CUDA synchronize
  around each forward+argmax. TTFT excludes model loading/tokenization; ITL covers the next
  31 tokens with GPU-resident KV. Report raw samples and medians/p95, no tail-confidence claim.
- Memory: actual CUDA allocated/reserved peaks, model parameter bytes, process RSS high-water;
  report quality and latency GPU peaks separately. RSS includes CPU loading/preparation and
  is not a steady-state cache budget. CUDA allocator statistics exclude driver/context memory.
- Provenance: clean source commit, fully resolved packages, model/data revisions and hashes,
  token-ID hash, host profile, driver/GPU, framework CUDA, precision/attention and all settings.

`execution_backend=torch_dense_reconstruction` for quantized conditions; `torch_dense_fp16`
for the control. All weights are resident FP16 while executing. No SSD/H2D traffic, compressed
VRAM, offload, cache benefit or HARP-Q speedup may be inferred from these measurements.
Null/explicit not-measured fields are preferable to fictitious zero offload counters.

## Gates and failure policy

Before measurements: deterministic helper tests, exact serialization/prefix parity, Linux CPU
regression suite, CUDA availability, clean source and locked assets/dependencies. Keep failed
output directories, refuse overwrites, stop on OOM/nonfinite/integrity/coverage errors; no silent
smaller model/prefix/context retry. Weights and raw outputs stay outside Git.

Exploratory triage, fixed before seeing results: prefix4 PPL >1.05× FP16 or prefix2 >1.20× FP16
flags representation improvement as a priority before scheduler optimization. These are NOT
acceptance thresholds for publication. Passing does not establish competitive low-bit quality;
compare to RTN, then strong calibrated controls at matched serialized bytes on a 7B model.
Preserve all six conditions and failures. One fixed pass; no selective reruns to improve timing.

## Sources and boundaries

- [TinyLlama model card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T)
- [WikiText files/license](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1)
- [HF context-window perplexity caveats](https://huggingface.co/docs/transformers/v4.51.3/en/perplexity)
- [Pinned Llama API](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/llama)
- [Official PyTorch wheels](https://pytorch.org/get-started/previous-versions/)

PyTorch is an optional model/evaluation harness, not a replacement for native C++/CUDA.
The system toolkit and the wheel's bundled CUDA runtime are recorded separately.

## Reproduction

Use a new Linux directory with `venv`, `assets`, and a clean `repo` checkout. Install the
resolved `requirements/pilot-linux.lock` with PyPI plus
`--extra-index-url https://download.pytorch.org/whl/cu126`. Keep the original project venv intact.
No torchvision, executable remote model code, pickle checkpoints or paid services are required.
The lock is generated from the tested Python 3.12 Linux environment, not a Mac runtime lock.

Download exactly the constants above with `huggingface_hub.snapshot_download`, `token=False`,
`allow_patterns=['*.json', 'model.safetensors', 'tokenizer.model']`, `local_dir=assets/model`.
Fetch test/validation `wikitext-2-raw-v1/*-00000-of-00001.parquet` via `hf_hub_download`
with the dataset revision and `repo_type='dataset'`, `token=False`, `local_dir=assets/data`.
The preparation inventory records each downloaded file's SHA-256 and exact input token hashes.

From `repo`, with paths below relative to its isolated parent:

```sh
make test smoke golden-check PYTHON=../venv/bin/python
PYTHONPATH=src ../venv/bin/python scripts/check_model_pilot.py
PYTHONPATH=src ../venv/bin/python scripts/profile_host.py --output ../hardware.json
PYTHONPATH=src ../venv/bin/python scripts/run_model_pilot.py prepare \
  --assets ../assets --output ../prepared
```

Then run six NEW processes, in fixed order `fp16 p1 p2 p3 p4 rtn4`, substituting CONDITION:

```sh
PYTHONPATH=src ../venv/bin/python scripts/run_model_pilot.py measure \
  --assets ../assets --prepared ../prepared --condition CONDITION --output ../result-CONDITION
```

Each output path must not already exist. Preserve interrupted/failed paths; do not overwrite or
relabel them successful. The runner requires a clean checkout; the user's unrelated local edits
stay on Mac and are not included in the source bundle. No kernel change occurs in this slice.
