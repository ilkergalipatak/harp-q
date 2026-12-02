# Choose ordinary V4 up-weight codes using the activation geometry

Register before encoding or scoring. No new model/data, publication panel E,
runtime transform or extra matrix. Use the fixed, disjoint 32 × 64 fit histories
of the earlier block codec study, no target labels. Run the original quantized
V4 carrier (20 up W4; 60 down W4, of which 12 W6). For each layer and each
group of four adjacent *logical input* channels of the up projection, measure
the uncentered 4 × 4 input Gram matrix. Divide by the layer's mean diagonal,
then shrink 10% toward identity. Fit on all 2,048 positions. This block-diagonal
metric ignores interactions outside each four-channel vector. This is not full
Hessian compensation or a new decoding format.

Encode only up G0 and its W4 child; each uses the original 256 × 4 codebook,
unsigned indices, FP16 scales, widths and ordered dependencies. Start from
the original encoder's emitted group, then alternate metric-aware index
assignment and scale estimation three times. Keep the best *rounded* candidate
per scale group, including the starting one. Recompute the child from the
actually emitted parent, never mix banks. A fit statistic is never needed
by the language worker. Down, gate, attention, budget and routing rule unchanged.

On A (64 windows, 3,072 suffix targets), reproduce the old control byte-for-byte
and measure unscaled candidate language loss. Internal pass requires ≥1% lower
pooled PPL, improvement in both halves and a paired one-sided window 95% upper
NLL below zero. External margin remains Q4_K_M upper relative PPL ≤+1%.
Only an internal pass warrants replication on the existing development C.
Weight/metric SSE alone never passes language. No serving speed, new family or
hard joint Pareto claim from a layer-major oracle. If internal pass, next also
establish direct selected-frame execution/latency; otherwise do not promote.

## Outcome: valid equal-size coding, negative language result

WSL2 RTX 4090 GPU 0, existing Mistral-7B-v0.1, isolated 4 GiB
zero-swap scopes. Original fit control scores were bit-identical with
and without statistics collection. The 32-layer candidate used 543,162,368
parent bytes plus 513,802,240 child bytes and no runtime Gram bytes.
Original and candidate planned 422,051,840 framed optional bytes per
token. This does **not** establish equal cache hits or physical latency.
All 64 overlay files were rehashed; all frames decoded with the existing
V4 codebook and were attached to their own parent. 128 sampled real scale
groups gave the same metric SSE as independent FP64 index enumeration.

Raw suffix PPL: original **12.0280**, candidate **12.0606**, Q4_K_M
**11.6832**. Candidate minus original +0.271%, halves +0.048% / +0.494%,
one-sided paired upper +1.072%, 33/64 window wins; versus Q4 +3.230%,
upper +4.787%. Neither gate passed; no C run, no serving adoption or
claim that activation-aware quantization in general fails. The quantizer
changed, not just the output scores; the observed direction was still
unfavorable. Diagnose paid and unpaid role limits before tuning again.

WSL phases: `gram-fit`, `gram-bank ROOT D FIT_RESULT_HASH`, then
`gram-screen ROOT D CATALOG_HASH` via `run_conditional_up_wsl.sh`.
The isolated language worker cannot see the offline Grams or BF16 shards.
Portable replay: `PYTHONPATH=src:scripts python scripts/audit_v4_gram_up.py
D PANEL_A REGRET_Q4 REUSE_EVIDENCE screen`; append `--raw` where the
original binaries exist. [Ledger](evidence/mistral-v4-gram-up.sha256);
private archive SHA-256 `eda4d6db15d026154a3e175f751bd6f2ca332f36581693f55fdc5f89d24e0f73`.
All statistics/decisions reproduced on Mac apart from one last-bit
difference in the reference Q4 exponentiation.
