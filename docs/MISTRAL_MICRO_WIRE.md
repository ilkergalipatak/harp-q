# Mistral: prompt-only qualification of the eight-page candidate

Freeze before running. The [host admission](MISTRAL_MICRO_HOST_ADMISSION.md)
used matched histories, not free generation. Give each fresh child **only**
the first 16 IDs of row 0 of the same WikiText or Shakespeare panel over
stdin. Do not mount either panel, reference scores, continuations or prior
results inside the child. Generate four greedy tokens or stop at EOS (2).
Emit READY and each TOKEN on stdout; an independent parent records their
arrival before the next emission. No teacher IDs after the prompt.

Use one GPU 0 at a time. Dense quantized control for each prompt: original
unpermuted matrices, compute each growing history independently, no physical
worker predictions. Physical order: 2 GiB WikiText, 4 GiB Shakespeare,
4 GiB WikiText, 2 GiB Shakespeare, no swap. Same package, eight-page policy,
QD64, inputs streamed by row, 1,008 MiB GPU slots and 1,728 MiB torch ceiling
as the preceding study. Active KV stays on GPU. Prefill intentionally advances
one position at a time; this qualifies an actual request and its causal order,
not competitive prefill throughput.

Require correct live events/EOS, full-score parity (max abs ≤0.003,
max row relative L2 ≤0.0001), same greedy choices and same selected page
sets at every position, and bit-identical outputs across host budgets. Verify
all per-position packed file and H2D bills, including cold reads. Preserve
failed scopes and the original inputs; do not retune or replace prompts.
This is not an external race, hard whole-client GPU cap or language-quality
study. A live TTFT observation here is not a publication latency estimate.
