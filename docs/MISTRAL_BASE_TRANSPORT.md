# Mistral MC1: base-only wire across projection families

This is a separate byte-feasibility screen, not a revision of the
[failed down-only codec](MISTRAL_MC1_REPLICATION.md). Before reading any
new compression sizes, fix the workload to the four sealed physical row-256
workers, 2/4 GiB host caps, batch one, three warm steps per prompt. Keep
the 1,008 MiB GPU packet budget and the original slot choices. No new data,
inference, weights, allocation, or quality tuning.

Read stage zero of **all 224 projections** from the serving sources:
original attention and gate, grouped up, trained MC1 down. Reconstitute
each compact payload with the authenticated O_DIRECT reader. Independently
encode each stage as 64-KiB records using zlib level 1, shorter of raw or
compressed, including the same four-byte header per block. Verify every
decoded record equals its input. Require the down-family stage-zero
hashes and block accounts to reproduce the previous screen exactly.

Credit only stage-zero bytes of matrices that actually cross the host to
device boundary in the original decode; **do not** count GPU hits, change
the residuals, or encode the embedding or selected up-pages. Report per
projection family and cap with all twelve original transfer bills intact.
Advance only at ≥5% savings of **total** H2D at both caps. A pass admits
testing an actual GPU decoder and its costs, not a speed claim. A failure
stops this zlib design. Timing awaits an admitted compute path; neither
CPU compressibility nor a copy-only clock measures serving latency.
