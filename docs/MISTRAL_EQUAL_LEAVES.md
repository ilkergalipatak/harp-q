# Equal-byte progressive width vs depth, dense Mistral

Register before scoring. The confirmed W6/23 engine buys four 143,360 B
leaves for each of 23 ranked FFN bands at every layer. Each extent contains,
in order, up's W4 refinement and down's T4/T6/T8 refinements. Does paying
less for the tail of the rank list improve the quality of *the same amount
of on-demand data*? Freeze W6 attention, BF16 exact down coordinates, gate
W4, up/down G0 bases, learned channel order and provisional gate×up group
energy. No fit, new weights, text, checkpoint, external labels or reserve
files in model workers.

| Arm | Up W4 groups | Down T4 | Down T6 | Down T8 | Leaves per layer |
|---|---:|---:|---:|---:|---:|
| Sealed W6/23 control | 23 | 23 | 23 | 23 | 92 |
| Primary: widen to 30 | 30 | 30 | 30 | 2 | 92 |
| Broad/shallow diagnostic | 46 | 46 | 0 | 0 | 92 |

Nested sets are prefixes of the same stable energy rank on **each arm's own
hidden states**. Every group still has both mandatory parents; no later leaf
alone. Arithmetic price 32 × 92 × 143,360 = 422,051,840 optional bytes per
decode position. Broader arms use more extents, so equal framed bytes do not
imply equal I/O latency. The language scorer expands endpoints for independent
quality testing; it is not a serving benchmark. Validate all four physical
prefixes against NumPy on a tile in every layer, and reproduce the original
23-group predictions on both panels before interpreting other arms.

Primary requires paired 95% upper NLL <0 vs W6/23 on both pre-existing
64-window panels; separate external development upper relative PPL ≤+1% vs
matched Q4_K_M. Same 48 suffix targets/window, fixed 10,000 window bootstrap
draws. Report shallow results even on reversal; do not choose it post hoc
as a new primary. Real selected partial reads, an integrated kernel, longer
clocks and separate hardware remain separate gates for a winning policy.
