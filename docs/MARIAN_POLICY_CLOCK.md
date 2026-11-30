# Cost of adaptive Marian translation versus a folded static deployment

## Registered comparison

Before collecting timings: compare the [qualified wide dynamic](MARIAN_CACHE_CLOCK.md)
and [fold-once static](MARIAN_STATIC_PHYSICAL.md) paths, without changing their
calibration. Use only the existing 256 WMT segments (170 documents), no new
text or tuning. Six decoder fc2 projections differ, the shared backbone does not.
Folded static is an eligible comparator because all six unpacked W4 matrices
already fit. Wide dynamic uses extra code slots; this is **not** an equal
allocation or an equal-quality comparison.

Eight fresh sequential GPU 0 processes: first greedy translation, then teacher
forcing. Within each task: wide then folded (forward panel); folded then wide
(reverse panel). Always warm up on the first two canonical sentences; exclude
them from scoring. Same batch one, two CPU threads, 4 GiB host/no swap,
offline namespace and synchronized decoder clock as the old clock. Report
projection installation plus whole-model CUDA upload separately, excluding
prior shared state load and CUDA initialization; this isn't process launch TTFT.
Per-sentence timing includes encoder, cache-tag reset where applicable, first
ID and remaining decode; excludes receipt aggregation/serialization. The
dynamic selector and its per-step physical instrumentation remain in the clock.

Primary endpoints: (1) natural free translation ms/source, allowing real output
lengths to differ, (2) subsequent teacher decoder-call ms on identical target
positions. For each report dynamic/folded ratio of pooled means, absolute cost
in ms and pooled p50/p95; report both round ratios. Two-sided 95% percentile
interval for ratio, drawing 170 documents with replacement, preserving all
their segments and both paired rounds, 5,000 draws seed 620429. Call an endpoint
slower (faster) only when both round ratios and its interval are above (below)
one; otherwise inconclusive. No post-hoc passing subgroup. Intervals measure
panel sampling, not hardware variation; there are only two temporal repeats.

Reject incomplete, overlapping or reused workers, wrong setup or memory
envelope, changed part hashes, or any warm-up/scored ID, stop, loss bit, band,
range or transfer receipt differing from that arm's own pinned qualification.
Do not require the two policies to generate the same free translation. Relate
cost to the previously measured +0.341 chrF2 points on this **same** panel;
this is not an independent quality replication or a whole-model baseline.
