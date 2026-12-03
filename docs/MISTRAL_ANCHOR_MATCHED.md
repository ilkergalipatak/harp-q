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

## Measured: modest read reduction at the same placement and outputs

All four fresh GPU-0 workers completed and both independent audit runs
produced identical results. The original placement was GPU/GPU/host/
transient for layers 4/14/16/26 respectively. Per nine-prediction
request the four complete parent+child chains were fetched **1/1/1/9**
times. On decode the GPU-resident layers had no target read or H2D;
the RAM-resident layer performed only H2D; the transient layer was
read, authenticated and transferred. The original native prefetch loan
for layer 26 remained active and used the reconstructed extent.

| Per request; four existing development prompts | Stock | Equal placement, framed |
|---|---:|---:|
| Four target reads | 396,361,728 B | 376,061,952 B |
| Four target H2D | 660,602,880 B | 660,602,880 B |
| Other common reads | 6,455,033,856 B | identical |
| Gate/up stream reads | 16,382,951,424 B | identical |
| All serving weights, nine forwards (excludes startup) | 23,234,347,008 B | 23,214,047,232 B |
| Owned packed GPU / host cache | 1,073,479,680 / 400,490,496 B | identical |

All **144** local projection input/output pairs, the 36 complete score
vectors, KV digests and greedy decisions matched stock; compare against
the unsplit hybrid-Q4_K graph, not BF16. Actual full target bytes saved:
**20,299,776 B (19.36 MiB), or 5.12% of targets but only 0.0874% of
all serving-weight reads** per request. The guest process read counters
include non-weight faults; the table uses the model's aligned storage
ledger, not hardware NAND counters. The matched workers had zero
memory.high events and sampled 2538 MiB on board, the same sampled
peak as stock. Two stock controls had memory.high events; no clocks,
no external throughput, no aggregate model-memory improvement claimed.

WSL `anchor-matched.XDLyaw`, offline audit scripts in
`anchor-joint-audit.1yNCgr`. From the matched output leaf in the
registered environment replay the latter's `audit_matched_anchor.py`
and `audit_anchor_denominator.py` against `report.json` and
`denominator.json`. [Matched evidence](evidence/mistral-anchor-matched.sha256);
[matched stock and uncached evidence](evidence/mistral-anchor-joint.sha256).

**Decision:** keep the cache-aware source as a verified functional
control. Do not scale this specific four-target change on the premise
that it solves end-to-end latency. Even *free reads* for these targets
could remove only 1.71% of stock weight traffic. Gate/up accounts for
70.51%; distinguish its mandatory parent/middle stream from the optional
terminal and compare at the same quality and cache budget against an
equally optimized static path. Existing [base transport](MISTRAL_BASE_TRANSPORT.md)
and [static twin](MISTRAL_STATIC_LANE_TWIN.md) results still apply.
Open no Marian/Granite confirmation or new downloads on this result.
