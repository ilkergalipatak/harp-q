# Granite: request-start-only refinements

Follow the [registered context decision](GRANITE_PAST8.md). Test the same 128
training windows, with either zero or eight preceding IDs. A true empty KV
permits top-two W8 on the first input, each other selected expert is W6.
Every later input uses exclusively W6 even when a new scoring chunk begins.
Compare to always-refine and always-W6, require paired one-sided 95% upper
PPL ratio ≤1.01 versus always-refine in **all four** cells. Report native
BF16 separately. No new data or assets, no held-out promotion or timing.

Cold W6 must reproduce its archived losses and predictions. Verify ordered
routes and both upgrade masks at every position, including the unscored
prefix. On the separate two seven-ID histories, compute a full-model dense
BF16-arithmetic reset-policy oracle from publisher weights, not the packet
reader. In two fresh 384/320 MiB zero-retention native workers compare all
14 complete score rows, 336 ordered expert lists, both projections' depths
and file bytes. Expect 291 MiB for each reset and 270 MiB for each other
position. Compare actual guest kernel read counters separately. Admission
and identity do not prove speed; failure of quality cannot be rescued by
lower traffic.

## Decision and measurements (RTX 4090 GPU 0, 2026-11-30)

**Reject reset-only as the new default.** It reduced authenticated file traffic
but missed the registered quality gate in one of four development cells.
No held-out data opened, no new model/download, no latency run. The two
WikiText train panels have 64 windows × 64 next-token targets each; the
cold and past-8 conditions reuse the *same* targets. Eight additional
unscored real tokens supply the warm KV. This is dense numerical scoring of
the 24-layer Granite-3.1-1B-A400M-Base, separate from native I/O below.
Same group-32 nested RTN representation and router throughout the mixed arms.
“Always” means upgrading just the top two of **eight selected experts** to
W8; it does not mean all weights are W8. Shared weights stay BF16.

| Panel and past | PPL (reset / always / W6 / BF16) | Reset/always ratio | One-sided 95% upper | ≤1.01? |
| --- | --- | ---: | ---: | --- |
| A, empty | 20.962 / 20.834 / 22.139 / 20.772 | 1.00614 | 1.01114 | No |
| A, 8 IDs | 16.002 / 15.943 / 15.930 / 15.871 | 1.00369 | 1.00880 | Yes |
| B, empty | 22.176 / 22.149 / 23.308 / 21.965 | 1.00118 | 1.00545 | Yes |
| B, 8 IDs | 16.639 / 16.642 / 16.639 / 16.647 | 0.99981 | 1.00225 | Yes |

Paired four-window block bootstrap, 5,000 draws, seed 620414, per panel;
lower PPL is better. The A-cold estimate was only +0.61%, but its upper
bound was +1.11%. Do not average away this failure. Against all-W6,
reset-only reduced cold PPL by 5.32% / 4.86% but did not improve the two
warm panels reliably. The upper ratios against BF16 were 1.01648, 1.01498,
1.01374 and 1.00256 in table order. Archived cold W6 losses and predictions
reproduced exactly. Both projection masks checked at 835,584 layer-positions
across the two new arms, including the unscored prefix.

**Independent physical replay.** WSL2/ext4, driver 610.88, CUDA 12.9 build,
SM89, batch 1, two fixed seven-token histories. No expert retention; active
KV and the shared BF16 bank stay on GPU. No expected routes or logits in
native workers. In each of two fresh 384 MiB/no-swap scopes with a 320 MiB
device allocation guard, all 14 × 49,152 float32 logits matched the dense
quantized oracle bit-for-bit, as did all 336 ordered route lists and all
5,376 projection fetches. Engine allocations peaked at 246.73 MiB (not
total board VRAM); host group peaks were 115.20 and 115.44 MiB.

Both reset positions read **291 MiB** and each of 12 continuations read
**270 MiB**. In each run the guest kernel read counter agreed *at every
position*. Across the 14 positions: **3,822 vs 4,074 MiB**, saving 252 MiB
(6.19%; 7.22% on continuation alone). Excludes shared-bank startup;
guest file reads do not measure NAND traffic. No timing, warm-up, serving
percentile or quality-matched speed claim. Two further corrected-build
always-refine workers retained the previous scores, routes and per-read
trace hashes.

**Why a kernel changed.** Both initial workers matched only 13/14 complete
score rows and 335/336 ordered routes. Boundary capture found the *first*
error on the last token of request 2, layer 9, before routing: one BF16
attention-context component out of 1,024. Q/K/V, rounded dot products and
attention probabilities agreed; serial reduction of seven weighted values
did not. Independent triple-cancellation probes identified two interleaved
FP32 sums for the small value BMM. At length seven the serial version
missed 35 synthetic outputs on one seed and 50 on the other (16,384
values per seed); the corrected rule missed none at any length from 1–7.
No expected model outputs or token-specific exceptions were added.

**Replay.** WSL archive `progressive-1/reset-v1`; keep prior sibling
archives. [Worker, executable, diagnostic and report SHA-256s](evidence/granite-reset.sha256).
`granite_past_run.py` produces the two numerical arms;
`granite_reset_oracle.py` seals the separate tokenwise dense oracle.
The native supervisor's `--reset-only` is opt-in. Run from the repository:

```sh
PYTHONPATH=src:scripts python scripts/audit_granite_reset.py "$RESET" docs/evidence/granite-reset.sha256
```

Mac and WSL replays agreed on every decision, I/O count, digest and upper
bound; two point ratios differed by at most 2.23e-16. WSL: 996 Python
tests passed. Mac: 969 passed, 27 explicit skips; CPU native: 13 passed,
20 platform skips. Next: keep always-refine weights and routes fixed and
test the *native* small on-demand prefix cache under the same tight caps;
separate cache traffic from precision-policy effects. Do not claim the
earlier 640 MiB PyTorch cache result applies to a 320 MiB native engine.
