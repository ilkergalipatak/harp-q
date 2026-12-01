# Does joint on-demand service help Marian's small band cache?

Prospective trace-only screen on the existing scored 256 WMT24++ sentences
and their actual six decoder fc2 band IDs; both free greedy and matched
teacher histories. No GPU clock, no new translation, no quality or speed
inference. This is not a retrospective choice of sentences with common bands.

Pair consecutive scored rows (128 disjoint pairs) in sealed manifest order;
exclude warm-ups. Repeat each pair in both lane orders. At each budget
keep one initially empty, inclusive LRU per layer for the entire pair:
narrow 1 GPU / 2 host slots, wide 2 GPU / 4 host. Serial serves the whole
first sentence then the second **without resetting**. Paired serves equal
decode positions until one ends, then the tail alone. Within a layer serve
distinct bands in lane order, consume immediately; one acquisition suffices
when both select the same code. No prefetch, extra slot or dequant cache.
First validate every single-sentence tier, byte and range receipt against
the original changing placements. File miss = 40 KiB, H2D from file or RAM
= 32 KiB. These are optional residuals only; do not count the resident W4
base as new savings.

Report same-band frequency among **co-active layer/steps**, and separate solo
tails. Sum bytes over all pairs per lane order; report paired versus warm
serial and how many pairs save both file and H2D bytes in both orders.
Consider a physical joint-cache traffic trial only if **both** byte sums drop
by >=10% in **each** order, on **both** history types at **both** budgets.
Otherwise keep this policy closed for this configuration. A failed forecast
does not rule out batching shared dense computation or another cache policy.
