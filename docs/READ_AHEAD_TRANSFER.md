# Can the single-request selected read overlap transfer across architectures?

The [Granite mechanism](GRANITE_READ_AHEAD.md) can read an *already known*
next expert while working on the current one. Dense models do not acquire
an eight-expert list. Test the analogous dependency, not just the word
“prefetch”. No new weights, datasets or GPU workers for this screen.

**Classical encoder–decoder, prospective trace test.** In the existing
[Marian WMT24++ profile](MARIAN_FETCH_SPLIT.md), each of six fc2 layers
chooses exactly one residual band from its own current activation. There
is no next selected band in that layer. After the selection, the existing
W4 base projection is independent of the selected residual. Price a single
read of *that* band in parallel with *that* base projection. Do not use
future layer activations, pretend that validation disappears, or count
RAM/GPU hits as file misses.

Replay the original four-process fetch-split result and its sealed
per-layer observations. For each actual continuation file miss compute
`min(direct-preadv duration, same-layer base interval)`; sum across misses
and divide by the measured whole continuation decoder time, separately
for the two fenced forward/reverse periods. Keep all 16 scored teacher
segments, drop sentence starts and the two warm-ups exactly as before.
Reconcile original miss counts and full syscall nanoseconds. Report counts,
raw read share, eligible-base duration, ideal matched share and both
periods. No grouping across positions, layers or rounds: an idle or
cache-hit layer cannot lend time to a different file miss.

This is an optimistic *fixed-duration model of this narrow change*,
not an actual overlap, speed estimate for the fused decoder, or an
architectural upper bound. If ideal recovered time is below 5% of the
original decoder in either period, do not launch this specific Marian
GPU change on the strength of these traces. If both reach 5%, profile
the live fused worker before deciding; do not claim a prospective gain.
The folded-static comparison remains as [originally measured](MARIAN_UNPACK.md).

**Dense decoder.** Do not substitute Granite's clock for Mistral's own
[matched lookahead study](MISTRAL_SCAN_COST.md). That candidate read
the *entire next residual scan*, not just later router-selected experts:
448 MiB of residual file reads, 59 MiB residual H2D per warm token.
Means improved on both texts, but WikiText p95 improved only 4.1% and
the registered two-text 10% gate failed. The alternative selected-only
QD64 path read 86.8% fewer residual bytes yet was slower than the
lookahead scan. These are separate placement/codec experiments, not
latency evidence for the later quality-qualified dense policy.

### Classical result: about 2% matched headroom, not a GPU speedup

We reproduced the four-period primary report before pairing each original
file call with its own base interval. Each row below has 959 continuation
positions and 2,429 band misses on the **same 16 segments** of the 256-segment
WMT24++ cohort; the two orders are not different test sets.

| Fenced order | Decoder (ms) | In preadv (ms) | Base on misses (ms) | Sum of per-miss minima (ms) | Ideal matched share |
|---|---:|---:|---:|---:|---:|
| Forward | 6,643.12 | 403.64 | 132.12 | 132.12 | 1.989% |
| Reverse | 6,695.44 | 398.98 | 132.87 | 132.77 | 1.983% |

Although 5.96–6.08% of the measured time was inside preadv, only about
2% can be paired with this independent work if the original durations
are held fixed. Neither order reaches the prospective 5% criterion.
No Marian kernel, translation, weights, GPU timing or quality score was
produced by this analysis. This does not rule out a different pipeline.
Replay with `PYTHONPATH=src:scripts python scripts/screen_marian_single_ahead.py WMT_STUDY`.
The [source fetch receipts](evidence/marian-fetch-split.sha256) pin the
primary report; output SHA-256 is
`13d3b040de1935be71683477245a6583c657102252cb5ce207d47ad355e09b43`.
Mac and WSL produced that same digest [independently](evidence/granite-read-ahead-repeat.sha256).
