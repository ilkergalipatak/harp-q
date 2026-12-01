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
