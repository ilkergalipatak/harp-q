# Mistral admission: a single pass through mandatory weights for 16 prompt IDs

Frozen before the GPU run. Use the same frozen model, maps, 16-ID prompt
pair, four greedy emissions or EOS, slot budgets and visibility rules as
[serial prompt-only qualification](MISTRAL_MICRO_WIRE.md). Four fresh
WSL GPU 0 scopes in order 2 GiB WikiText, 4 GiB Shakespeare, 4 GiB
WikiText, 2 GiB Shakespeare, swap disabled. No serial/dense archives,
full text or continuations mounted in the child.

Run causal attention over the prompt with GPU KV. Visit each of the 224
mandatory projections once; apply its compressed bytes to all positions.
In each up projection independently rank and read 472 pages per position
using the same authenticated QD64 reader and existing one-position staging.
No union, dense matrix materialization or new weight slots. After first
emission use the existing single-token path and the same KV. Record actual
history, queue, row, cgroup and parent-observed emissions.

Require at both host caps: all prompt and continuation logits within the
existing 0.003 absolute / 0.0001 row relative-L2 limits, unchanged greedy
IDs and selected page sets vs both original physical and independent dense
controls; exact across new host budgets. Match the sealed **5,902,041,088
file B and 5,788,270,592 H2D B** prediction for prefill, and the serial
warm bill in decode. Never treat a memory kill, missing proof or mismatch
as a pass. Compare single-pair first-token times descriptively; a latency
claim needs fresh counterbalanced repeated pairs. Not an external clock.

## Qualification result

All four workers passed. Single RTX 4090 GPU 0, WSL2/ext4, driver 610.88,
torch 2.7.1+cu126, batch 1, eight CPU threads; no warm-up. All 224 mandatory
acquisitions per prompt were authenticated disk reads. All 512 sets of
optional reads per prompt (32 layers × 16 positions) were authenticated and
billed, and all 16 embeddings were charged. Each worker had exactly
5,902,041,088 framed file B (also its guest process read-byte delta) and
5,788,270,592 B H2D during prefill. Serial: 57,102,696,448 / 30,430,855,168
file B at 2 / 4 GiB, 61,915,922,432 H2D B at both. **No storage-level NAND
counter or reduction in continuation traffic claimed.**

At each cap both four-token continuations matched the serial and independent
dense controls, all 38 full score rows within tolerance, all 1,216 selected
page sets unchanged. Maximum absolute logit difference vs dense: 0.0002184;
two within-set rank differences on Shakespeare, none on WikiText. The new
physical arms were bit-identical across caps. Host peaks below limits, no
OOM; 1,717,567,488 B peak torch reserved in each worker. Parent-observed
TTFT for WikiText / Shakespeare: 13.39 / 13.45 s (2 GiB), 13.77 / 14.29 s
(4 GiB). These are **not** matched repeated clocks. WSL study
`qconfirm.935ocF/micro-layer-v1`, worker `056080f`, audit `3a900d6`;
Mac reproduced [the same report bytes](evidence/mistral-layer-prefill.sha256).

## Independent clock registration

Only after the above qualification passed. Freeze sixteen **new** workers:
two pairs per budget/prompt cell, serial then layerwise or reverse, change
which starts across cells and reverse both cell and within-cell order on
repeat. Same mask, weights, CPU threads, model, host cgroup and no-swap
limits, GPU 0, no prior output mounted, no deliberate file eviction or warm-up.
Measure from parent launch to first received TOKEN, READY-to-first separately
and each subsequent inter-token interval. Require all outputs, choices,
weight bills, live requests and quotas to match their respective qualified
arm in every period. The internal TTFT screen passes only if each of the
eight paired layerwise TTFTs is at least 20% lower; never pool away a loss.
Report all pairs and ranges, no confidence interval from two prompts or
claim about production p95, NAND, decode speed or external competition.
