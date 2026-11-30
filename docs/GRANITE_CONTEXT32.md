# Granite: does selective I/O still help after the first three decode steps?

Prospective extension, registered before drawing the new prompts or running
the new oracle. This is a systems replication, not a language-quality test.
Do not open a held-out quality split, change the rank policy or download data.

1. First replicate the [seven-position clock](GRANITE_COALESCED.md) from
   scratch with the corrected binaries (59fccfd), the same two physical
   caps, qualifications, ABBA order and gates. Keep the two archives separate.
2. Freeze **16 new 16-token input spans**, one per equal stratum of the
   existing publisher-tokenized WikiText train stream. Seed 620421; visit
   candidate starts in a uniform random permutation per stratum. Exclude
   specials and any four-gram shared with the two old seven-ID histories,
   any earlier short-panel seven-ID history, either 64-window past-8 panel,
   or any previously accepted new prompt. No content, routing or timing
   filter. Use the first 16 IDs of the first two old panel-A rows as unscored
   warm-ups. No substitution if qualification fails.
3. An independent publisher-weight eager quantized oracle on GPU 0 starts
   empty GPU KV for each request and consumes one actual token at a time.
   Append 16 greedy IDs, without EOS truncation. Seal all 32 complete
   vocabulary rows and ordered expert selections, both projection masks,
   inputs and byte identities. The native process only sees token IDs.
4. Compare original stage files to coalesced extents on that **same**
   policy, precision and placement, first 224/288 then 384/320 MiB host /
   tracked engine, zero swap. Qualify every logit bit, ordered route,
   requested/actual prefix, source, exact file/H2D bytes and actual read
   ranges against the independent oracle. Do not time past a failed gate;
   retain the first failure, including its location, even if subsequently fixed.
   The longer KV must be device-resident and charged to the same cap.
5. If both arms qualify, clock ABBA as before: two warm-ups per wave,
   eight measured requests/wave, reverse both waves and measured requests
   on odd periods. Primary outcome: the 16 continuation forwards (indices
   16–31), 512 intervals/arm/budget, **16 prompt clusters**. Require mean
   and p95 ratios ≤0.90, at least 12/16 paired prompt-mean wins, and an
   upper one-sided 95% paired prompt-bootstrap mean ratio <1 (5,000 draws,
   seed 620420). Report both budgets, file calls and bytes, not only wins.
   These are 32-position requests, not production-length contexts.

**Interpretation of ms/token here.** The host monotonic interval starts
after reading the input ID and before clearing the cache at request start,
embedding lookup and the layers. It includes synchronous expert reads,
integrity checks, H2D, compute and writing the diagnostic full score row;
it ends before printing the per-step counters. Only positions 16–31 enter
the primary statistic. It excludes process startup, initial shared-bank
admission and presentation time. It is neither TTFT, device-kernel time,
physical-NVMe bandwidth nor API serving latency. The on-device shared bank
is 253,333,504 B; it is **not** all model weights. The expert prefixes are
the demand-loaded part and active KV stays on the GPU.

## Frozen inputs and replay

Registration `396bc8a`. WSL locally verified the original tokenizer files,
train parquet, both past-8 panels and both earlier chronological ID files
before sampling. `granite_workload_freeze.py TRAIN ASSETS PAST_INPUTS OUT
--context32 SHORT_ORACLE_DIR` emitted `input/prompts.json` with SHA-256
`76f45a67fdfb4cce83c68cd7785927107bb7f5039204933bcf7fb34b215eeac6`.
The archive is `progressive-1/native-granite-v1/context32-v1`. Do not
substitute fresh downloads or regenerated prompts with a different digest.

Run `granite_workload_oracle.py ASSETS FIT PROMPTS ORACLE_DIR --context32`
in a separate 6 GiB/no-swap GPU-0 scope; its weights and scores are never
bound into the native process. `granite_context_oracle_audit.py ARCHIVE
ORACLE_SHA` verifies the complete dense score rows, greedy feedback IDs,
two projection masks, routes and all four serialized ID streams. Its I/O
totals are **forecasts**, not physical reads.

Build the two native executables from `96597d0` with explicit CUDA ON,
SM89, G++ 12, Release and `HARPQ_GRANITE_CONTEXT32=ON`. Use
`HARPQ_GRANITE_TIGHT_FULL=ON` only for the 224/288 budget. Default builds
still support the original seven-position protocol. The 25 extra positions
require exactly 1,228,800 additional KV bytes (24 layers × K/V ×
512 BF16 values × 25). The audit charges these before any expert retention.
For each new qualification wave, run `bash scripts/run_granite_layout.sh R
SRC NATIVE_STUDY tight|wide wave32 EXE_SHA stages|extents WAVE ORACLE_SHA`
in the offline WSL environment. It writes a sealed worker receipt; if any
score or route differs, it preserves the report and returns nonzero.

**Dense reference result.** The two unscored warm-ups plus all 16 new
requests completed on GPU 0, 576 full vocabulary rows altogether. Excluding
warm-ups: 256 generated IDs, 512 score rows, 12,288 ordered layer routers
and 196,608 selected projection requests. All 16 greedy continuations
per prompt and both projection masks were checked; independently replayed
Mac and WSL audits had identical bytes. The one-/two-GPU-slot policies
forecast 128,289,472,512 / 109,423,951,872 expert file bytes for the
complete measured requests including prompt processing. These are not
native measurements or latency numbers. [Evidence ledger](evidence/granite-context32.sha256).

## First native qualification: stopped, not timed

The first stage-file worker completed normally in the 224 MiB host group,
zero swap, zero OOM/kill. Peak host charge reached the cap; peak tracked
engine memory was 290,611,312 B (under 288 MiB). Across eight measured
requests (warm-ups excluded) 158/256 full score rows and 253/256 argmaxes
matched the dense oracle. Of 6,144 layer decisions, 5,934 had identical
ordered top-eight IDs, 171 differed only in order, and 39 changed the set
of experts. An order change can also change which top-two experts get W8.
The request IDs were teacher-replayed from the oracle's genuine greedy
history; the 253/256 count is **not** agreement of two autonomous generations.
For every actual native route the projected sources, depth, file calls/bytes
and H2D replay were correct. The numerical failure already occurs with the
**separate-stage reader**, before coalesced comparison. This does not
implicate missing packets, and it does not establish longer-context speed.
No second wave, wider-budget admission or long clock was promoted from this
failure. Mac replay reproduced the complete failing report, including every
position. The short-clock and long-admission findings must remain separate.

**Localization.** We chose the two measured histories with the earliest
nonexact score, breaking ties by ID; no prompt was replaced. Dense hook
capture reproduced the original oracle, and a two-request native debug
worker reproduced the failed scores, routes and packet trace exactly. The
first differing captured component in history 6 was in the attention
context (zero-based position 12, layer 2, channel 171, BF16 bits
16084 → 16085); in history 4, position 15, layer 1, channel 67,
48797 → 48798. One component in each. This is upstream of expert selection.

An independent Q/K/V reconstruction from the authenticated shared bank and
identical normalization inputs reproduced both dense contexts. In both
cases native-style Q, K and V projection dots matched reference, as did
the isolated softmax. At 13 keys there was no Q·K error; at 16 there was
one. Using **the same reference probabilities** and the worker's two-chain
attention-value sum reproduced both native contexts, one component off
the dense result each time. A purely serial sum matches the 13-key case
but still misses at 16: do not deploy that as a general fix.

**Model-free counterexample.** On GPU 0, probe Q·K and attention-value
matrix products in their actual strides/shapes for every key length
1–32, without model tensors. FP32 lane/tree candidates fit to two
cancellation seeds (620422/620423, including virtual zero-padding) had
survivors for 63/64 shape/operation pairs. Those frozen choices also
passed seed 620424 with nonunit BF16 operands. At 24 keys **no tested
attention-value candidate passed the original cancellation panels**;
passing the easier nonunit check alone does not fix that failure.

At fixed output coordinates, put three values, +2²², −2²² and 0.03125,
in the first three positions of V, zeros elsewhere, and multiply by ones.
On lengths 13, 23 and 25, 2/6 permutations preserve 0.03125. At length
24, all six yield zero, identically across all heads/channels. An ordinary
fixed binary FP32 round-to-nearest addition tree would preserve the small
term when the two large opposite terms meet first. This rules out simply
reordering scalar additions as a general solution; it does **not** identify
a specific cuBLAS algorithm or hardware instruction. No fit or tuning was
applied to the native decoder. Reproduce with `granite_long_bmm_probe.py
SEED --padded [--nonunit]` and `granite_value_probe.py --same-component`.

**Next admission test, not a claimed fix:** isolate the two attention
matrix products using the pinned reference library/dispatch, without
loading a model or any expert. Require the same-coordinate cancellation
control and BF16 output parity on every length and an independent seed.
Measure handle/scratch memory under the actual guard; reserve and account
for it under both unchanged budgets. Only then test the repaired full
decoder, first the archived failing wave, then all registered requests.
Leave latency closed on any mismatch or memory failure. No change to the
short default, quantization, caching policy or tolerances.

**Follow-up:** the [isolated arithmetic and budget tests](GRANITE_BMM_ADMISSION.md)
separate a numerically correct but host-OOM cuBLAS implementation from a
compact CUDA implementation. The latter now passes the original failing
full-model wave. Keep this archive and the repair's archive distinct.

## Independent clock on the corrected reader

On WSL2/ext4, one RTX 4090 (GPU 0, driver 610.88, CUDA toolkit 12.9,
G++ 12, SM89), batch one, the full registered ABBA followed the eight
admission workers. The joint report verifies **24 distinct nonoverlapping
scopes**. Each layout/budget supplies 512 decode intervals: two repeats
of 16 prompts × 16 positions. The confidence unit is the prompt, not the
individual forward. Same native arithmetic, frequency map and byte count.

| Host / tracked GPU | Mean ms: stages → extents | p95 ms: stages → extents | Mean / p95 reduction | Prompt wins | Upper 95% paired mean ratio |
| --- | --- | --- | --- | ---: | ---: |
| 224 / 288 MiB | 610.87 → 488.61 | 640.00 → 509.86 | 20.01% / 20.34% | 16/16 | 0.8010 |
| 384 / 320 MiB | 535.50 → 439.63 | 581.07 → 479.14 | 17.90% / 17.54% | 16/16 | 0.8261 |

Chronological A–B–B–A period means in ms: tight **610.41, 488.59, 488.62,
611.33**; wide **534.01, 443.23, 436.03, 536.98**. Both budgets passed
all four preregistered thresholds. In each paired layout the guest expert
bytes and H2D bytes matched (respectively 63,414,829,056 / 62,556,930,048 B
over one tight decode traversal and 53,362,753,536 / 58,532,659,200 B
over one wide traversal). The improvement is associated with fewer calls
at the same bytes, **not** lower precision, novel language quality or a
comparison with an external runtime. This is a matched-history clock;
see the separate [prompt-only generation gate](GRANITE_SELF_FEED.md).
The publisher's two weight shards total about 2.67 GB and fit on an
unrestricted 24 GB RTX 4090. It is the **enforced experimental budgets**
that prevent full residence here. This demonstrates a working bounded
path, not superiority to keeping the entire Granite model in available VRAM.

Archive: `context32-v1/compact-v1`. The [ledger](evidence/granite-context32-clock.sha256)
pins both executables, all 24 raw worker receipts and the final reports.
From the project run `PYTHONPATH=src:scripts python scripts/granite_layout_report.py
ARCHIVE ARCHIVE/receipts.sha256 pair --context32
ef78ce309ea9776cfd54170c2ac09cdeb65d88cebdaa6033a46825f35b5fc336`;
compare the output byte-for-byte with `ARCHIVE/pair.json`.
Independent Mac replay from the actual scores, routes, I/O logs and worker
receipts produced **identical report bytes** (SHA-256
`7129e90782db872e2d178a85c76961293a66aa382e7119b60f7e16fb0bf712a4`).
