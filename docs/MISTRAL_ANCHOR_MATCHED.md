# Equal placement: do smaller frames reduce live target reads without more H2D?

Conditional registration, before running this arm. Require the four-layer
[uncached graph](MISTRAL_ANCHOR_JOINT.md) to pass endpoint checks first.
The uncached arm changes two things: disk layout and retention. To isolate
layout, keep the original request-local GPU/host placement, native
lookahead and scratch ownership. Route native target cache **misses**
through the verified aligned frames before submitting the existing loan.
An admitted GPU hit must do neither file I/O nor H2D; an admitted host
hit must perform H2D but no weight read. Neither tier preloads anything.
The transient target still needs its own complete paid chain each step.
Use the original matched four prompts and unsplit graph, fresh processes,
no new weights, texts or clock comparisons. This is not a new quantizer.

Require per-target observed reads, actual CUDA copy outputs, 4-KiB
aligned bytes, paid source identities, physical cache contents and hits
to match the original placement. Compare all other traffic, four local
input/output digest pairs, full logits, KV and generated IDs with the
first panel's stock. A mechanistic win means strictly fewer aligned
target bytes on each history, no extra target H2D, no larger *owned*
RAM or GPU cache and no change to outputs. Independently report
memory.high, board usage, and host process read counters; a host or
board veto forbids any latency promotion. No cross-model promotion.
