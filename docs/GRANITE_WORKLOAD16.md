# Granite: prospective 16-prompt native cache replication

Freeze before looking at new model scores, routing, occupancy or time. No
downloads or WikiText test data. Use the same Granite tokenizer, WikiText
train parquet, placement exported from development B, always-refine weights,
seven-position decoder, native binary and 384/320 MiB limits as the
[two-history pilot](GRANITE_NATIVE_CACHE.md). No placement retuning.

Divide the publisher-tokenized train stream into 16 equal consecutive
strata. With seed 620419, sample one distinct four-ID span per stratum;
exclude tokenizer specials, previous pilot four-grams and all four-grams
in the two past-8 development panels, including repeated text at other
locations. No content, uncertainty or route filter. Seal the prompts first.
A publisher-weight dense quantized worker then appends three genuine greedy
IDs to each and seals full score hashes and ordered routes for all seven
positions. The audited native process receives only token IDs, never scores
or routes. Two legacy histories are unscored warm-ups at the beginning of
each eight-prompt wave; clear KV and expert cache per request.

Qualify zero on **all** prompts against the dense oracle before timing.
Also check frequency and seeded controls: require exact full logits and
routes plus per-projection prefix, source, file and H2D replay. Require
frequency to beat both controls on panel file and H2D totals and on both
metrics for at least 12/16 individual prompts. Report failures; never
replace a prompt. On parity failure, diagnose the zero path, compare cache
independently if useful, and keep the clock closed until corrected.

Clock only if qualified: four fixed periods zero/frequency/frequency/zero,
both waves per period; reverse wave and measured prompt order on odd
periods. Last three positions, two periods per arm: 96 decode intervals per
arm, **16 independent sampling units**, not 96 independent prompts. Require
pooled mean and p95 ratios ≤0.90, at least 12/16 prompt mean wins, and a
paired 5,000-draw prompt bootstrap upper 95% mean ratio <1 (seed 620420).
This is an in-engine workload replication, not a language-quality test or
external throughput claim.
