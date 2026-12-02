# Does changing one down projection change the final next-token loss?

Registered after fixed-input geometry, before reading intervention scores.
Trellis reduced local applied SSE in 31/32 layers on both paths but
worsened the down-only language result. Measure **downstream** effects
instead of inferring them from squared output norm. No new model/data,
fit, layer subset selection, test corpus or panel E. This is an explanatory
intervention on previously used calibration A, not a deployment candidate.

Freeze up at V4 everywhere. From each of two all-down backgrounds (V4 or
two-state), swap exactly one layer to the opposite codec; additionally
swap each of four predefined contiguous eight-layer blocks as a unit.
Every arm runs the complete causal model on its own hidden states and
reranks subsequent purchases with the same cheap router and fixed bill.
Keep every original parent/child chain intact. Each isolated worker also
runs its untouched background; require the prior logits byte-for-byte.

Orient all contrasts as **two-state minus V4**: add-one vs none on the
V4 background, all vs remove-one on the two-state background. Report
paired 64-window means, both halves, agreement across backgrounds, aligned
directions vs fixed-input SSE, four actual block interventions, and sum
of singleton changes vs full observed change (not assumed additive).
Use a paired centered window bootstrap max-absolute deviation across the
72 layer/block contrasts (10,000 draws, seed 620519) for simultaneous
95% intervals in mean NLL units. Results guide a subsequent independently
fitted candidate, never an A-selected subset tested on A.
