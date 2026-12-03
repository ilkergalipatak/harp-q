# Terminal residual path on full Mistral

## Registered profile (not a latency competition)

Keep the [qualified early down-loan path](MISTRAL_DOWN_LOAN.md), hybrid
precision, fixed inputs, budgets, and all integrity checks. GPU 0 only,
one warm row (4), two measured rows (40,41), one 16-token prefill plus
eight single-token decodes. No new model or validation data. No change
to timing gates or cache placement. The previous external panel found
a +127.90 ms/position disadvantage when HARP read terminals, versus
−77.36 ms without a terminal read; this association is not a causal
decomposition. Do not rerun native Q4 or open cross-family confirmation
for this profile.

Trace unmodified O_DIRECT preadv, native base/middle/terminal checks,
the terminal host bytearray construction, H2D on the actual device
timeline and the consuming expand kernel. Distinguish prefill, ordinary
streaming (steps 1,2,8), filling a newly allocated cache (3), hits
(4–6), and release plus direct demand (7). Prove each terminal pointer
is the cached slice or the actual on-demand upload passed to the kernel.
Match all device chains, even for the odd layers with no terminal.
Validate offsets/dependency order, entire address multiset, actual H2D
totals, full scores, active KV, memory cap and original data sources.
Report time in distinct intervals as a union when overlaps are possible;
the expand kernel consumes all stages, not only the terminal.
Reject quantitative timing attribution if the absolute pooled decode
median perturbation exceeds 10% against uninstrumented E on the same
rows. Do not silently drop ambiguous groups or change the cutoff.
