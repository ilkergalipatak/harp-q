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

### Result: matched singleton and block interventions

Both untouched controls reproduced the earlier complete causal outputs
byte-for-byte. All-down two-state minus all-down V4 was +0.016254 NLL.
Layer 1 (second block, zero-based) was the only singleton with a
simultaneous interval excluding zero on **both** backgrounds: +0.014411
[+0.005509,+0.023312] on V4; +0.013897 [+0.004996,+0.022799] on
two-state. This is the same layer whose local projection SSE fell 67%.

| Block indices | Add block on V4, ΔNLL | Retain block on two-state, ΔNLL |
|---|---:|---:|
| 0–7 | +0.017988 | +0.014848 |
| 8–15 | +0.002044 | +0.000386 |
| 16–23 | +0.002692 | +0.002090 |
| 24–31 | −0.002980 | −0.003923 |

Only the first block interval excluded zero on both backgrounds. 22/32
singletons agreed in sign across backgrounds. Sum of singleton effects
minus the full change was +0.010721 / −0.007418, respectively: they
are not independent pieces of a causal total. Full WSL audit checks 74
raw score files against compact window/token losses; a model-free Mac
replay uses the bound compact representation. The first add-worker
invocation was rejected before inference due to a CLI argument collision;
it is not an experimental arm.
