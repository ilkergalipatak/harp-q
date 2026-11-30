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

## Clock result: the first-token gain survived order reversal, not a decode win

16/16 fresh scopes finished; no OOM, swap, or cgroup max events. All
new score/page archives matched their own previously qualified arm byte
for byte, including every live continuation. The 16 reports reconciled
every prefill and continuation byte bill. Same RTX 4090 environment as
qualification. Durations below start **before worker launch**.

| Host budget, prompt | Round 1 serial → layerwise TTFT (s) | Round 2 serial → layerwise TTFT (s) |
| --- | ---: | ---: |
| 2 GiB, WikiText | 39.083 → 13.349 | 38.640 → 13.080 |
| 2 GiB, Shakespeare | 38.767 → 13.185 | 38.775 → 13.107 |
| 4 GiB, WikiText | 33.027 → 13.653 | 28.725 → 14.204 |
| 4 GiB, Shakespeare | 32.798 → 13.939 | 32.780 → 13.496 |

All **8/8** paired TTFT reductions exceeded 20%; the observed range was
50.55–66.20%. After READY, the ranges were 35.217–35.568 → 9.777–9.917 s
(2 GiB) and 24.903–29.342 → 9.966–10.559 s (4 GiB); initialization alone
does not explain the change. During **continuation**, the mean of 12
intervals per budget/arm was 1.801 → 1.883 s at 2 GiB and 1.309 → 1.137 s
at 4 GiB. No consistent decode gain, no reduction in warmed weight traffic:
the experiment changed how the prompt is evaluated, not the continuing
single-token path. Largest cgroup peaks: 2,039,791,616 B (2 GiB),
3,772,088,320 B (4 GiB); torch peak reserved 1,717,567,488 B in every arm.
No total-client GPU cap, external comparison, or generalization to longer
prompts. Worker `05aed81`, auditor `8f6ba35`, WSL archive
`qconfirm.935ocF/micro-layer-clock-v1`.
The Mac independently reconstructed the byte-identical report from
[all 64 clock receipts](evidence/mistral-layer-prefill-clock.sha256) and their score files.

## Reproduction without downloads

Use separate, new, private directories for `QUAL` and `CLOCK`; for each
put the tracked worker tree under `src/` and the sealed `rows.sha` and
`leaf-queue.so` at its root, as in [prompt-only qualification](MISTRAL_MICRO_WIRE.md).
With the same GPU UUID, eight threads and offline environment (do not set
the environment to use a different GPU), run from each worker checkout:

```sh
python scripts/launch_qcompact.py layer-prefill "$ROOT" "$QUAL" "$SWAP" "$LANG_STUDY" \
    "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB"
# Only after qualification passes, from the registered clock worker checkout:
python scripts/launch_qcompact.py layer-clock "$ROOT" "$CLOCK" "$SWAP" "$LANG_STUDY" \
    "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB"
```

Never relaunch over partial evidence. Pin each period's start/end scope,
result and parent stream JSON; the result seals the corresponding full
score archive. Then replay independently (the old serial folder is `WIRE`):

```sh
PYTHONPATH=src:scripts python scripts/audit_micro_layer.py "$QUAL" "$WIRE" \
    "$ANCHOR" "$SWAP" "$QUAL/receipts.sha256"
PYTHONPATH=src:scripts python scripts/audit_micro_layer_clock.py "$CLOCK" "$WIRE" \
    "$QUAL" "$CLOCK/receipts.sha256"
```
