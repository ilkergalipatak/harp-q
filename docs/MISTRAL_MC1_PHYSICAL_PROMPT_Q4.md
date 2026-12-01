# Physical MC1 vs Q4_K_M on the same 16 causal positions

Descriptive systems-to-quality bridge, not a new holdout or noninferiority
test. Use all eight registered clock prefixes (WikiText and Shakespeare,
rows 64/192/320/448), including the five that failed dynamic issued-rank
admission. Use only the **original unmodified** physical MC1 arms. No
manual band substitution, rollout-dependent target or result-based row
filter. The 2 and 4 GiB MC1 scores are identical for each arm/prompt;
count them once. Report four row means per source, 16 shifted corpus
targets per row, 128 targets total; no confidence interval or p95.

Run the existing pinned Q4_K_M GGUF on WSL2 RTX 4090 GPU 0 with
llama.cpp full 33-layer offload, a new explicit `quality16` invocation of
the existing causal score path. Batch one, all logits, 16 supplied input
IDs, context cleared between prompts, 8 CPU threads, no timing. The
17th ID is a target **only**. In a fresh second process reverse the order
of the eight prompts; require all FP32 score bits to match after undoing
the reversal before interpreting cross-model scores. Record both loader
placement logs and raw hashes. Do not treat these duplicate scores as
additional samples. GGUF is fully resident in GPU memory; this is **not**
a matched memory or latency comparison.

## Result

Both GPU-0 Q4 processes completed and reversing the requests reproduced
all 4,096,000 FP32 logits bit for bit. The actual streamed MC1 score
archives, including the failed fidelity rows, were authenticated against
the 48-scope qualification. Positive differences mean worse than Q4.

| Source (4 prompts, 64 target occurrences each source) | Fixed − Q4, nat/target | Fixed relative PPL | Dynamic − Q4, nat/target | Dynamic relative PPL | Dynamic lower-loss prompts |
|---|---:|---:|---:|---:|---:|
| WikiText | +0.048377 | +4.96% | −0.011588 | −1.15% | 3/4 |
| Shakespeare | +0.109200 | +11.54% | +0.116606 | +12.37% | 0/4 |

In row order 64/192/320/448, the dynamic-minus-Q4 NLLs were
−0.005995 / +0.126073 / −0.058487 / −0.107942 (WikiText) and
+0.126314 / +0.151080 / +0.069672 / +0.119357 (Shakespeare).
These are **eight prompts, not 128 independent samples**. Across the
four Shakespeare prompts, physical dynamic minus its own as-issued dense
reference was just +0.00001400 nat/target; this cannot explain the
+0.116606 gap to Q4. As a retrospective check, the archived dense MC1
and Q4 64-target window means on these same four rows give +0.024100
nat/target (+2.44% PPL) on Shakespeare and −0.002945 (−0.29%) on WikiText.
Those are the previous 64-wide score paths, not 64-token streamed runs.
Changing both target population and scoring regime is not evidence
that the difference is caused solely by position or context length.
Neither this short prompt panel nor the [earlier 65,536-target quality
study](MISTRAL_MC1_STATIC_CONTROL.md) replaces the other.

Environment: same RTX 4090 GPU 0, driver 610.88, WSL2/ext4. Build
`scripts/llama_prefix_control.cpp` with `g++ -std=c++17 -O2`, includes
`llama/include` and `llama/ggml/include` and the existing llama-build/bin
`llama, ggml, ggml-base` libraries. No benchmark clock or residency cap
on Q4. `scripts/score_mc1_q4_prompt.py collect WORK CONFIRM EXE GGUF`
records raw scores; `audit WORK QUAL CONFIRM RECORD_SHA EXE_SHA SOURCE_SHA`
needs no GPU or weights. The Mac matched every discrete field in the WSL
report; maximum absolute difference across floating fields was 8.89e−16
(rounded up). See [fingerprints](evidence/mistral-mc1-quarter.sha256).

## Next registered deployment-quality panel (no scores opened)

Keep the deployed, unassisted dynamic-retain policy, same MC1 bank and
2 GiB host cap; no use of any oracle rank, including at layer 20.
Evaluate the 16 causal prompt positions at rows `16*j + 7`, j=0…31,
of **each** sealed 512-window source. One row in each contiguous stratum
of 16; no clock-prompt overlap or redrawing. All 64 prefixes are distinct.
SHA-256 of the 32 × 17 IDs per source in row-major little-endian uint16:
WikiText `c9eac06e37e7656feaa0bc3c06d7098c503fbf29211ccaf539af1ac65aec7e63`;
Shakespeare `e663cb2f3621b7342fddde5fa9bf34d5713ff83b40b4b308359e9c52e129e9ac`.
This is a new physical panel of previously studied **corpora**, not a
never-seen dataset. Use matched-width Q4, same inputs, reversed-order Q4
identity control; do not filter rows on HARP-Q's greedy output/rank.
First reproduce the physical prompt-only measurement on an original
sentinel, including scores and actual I/O, before running new physical
workers. For each source report every paired row and their equally
weighted mean. For a sensitivity bound, average each four consecutive
rows into a block, then resample its eight blocks with replacement in
50,000 draws (NumPy PCG64, seed 1607 separately per source; linear 95th
percentile). Only advance a **short-prompt noninferiority signal** if
the upper paired mean difference is ≤ ln(1.01) on both sources. Describe
the uncertainty with only eight blocks; this is not a cross-corpus
guarantee. No external speed claim at this stage.
