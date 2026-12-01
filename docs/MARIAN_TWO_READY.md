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

## Result: the predefined traffic gate failed

All single-sentence tier sequences, ranges and bills reconciled with the
previous physical qualification. The 128 adjacent pairs were all across
documents; both lane orders used the same pairs. In free generation 5,661
of 32,658 co-active layer/steps selected a common band (17.33%), with 39,468
additional solo layer/steps. In matched teacher forcing the counts were
6,307 / 35,610 (17.71%), with 38,070 solo. The 256 segments represent
170 documents; the two lane orders are not independent samples.

| History / slots GPU,host | File bytes, paired change vs warm serial, forward / reverse | H2D change, forward / reverse | Pairs saving both in both orders |
|---|---:|---:|---:|
| Free, 1/2 | +0.50% / +0.51% | +2.84% / +2.89% | 22/128 |
| Teacher, 1/2 | −0.003% / +0.021% | +1.99% / +1.96% | 12/128 |
| Free, 2/4 | +0.28% / +0.44% | +0.50% / +0.51% | 26/128 |
| Teacher, 2/4 | −0.109% / +0.289% | −0.003% / +0.021% | 24/128 |

These are simulated **optional-band** bytes, not measured joint latency.
One shared acquisition can remove a duplicate, but alternating requests
also changes which codes remain in a tiny cache. There is no consistent
net traffic saving at fixed capacity. Do not port this specific traffic
optimization to Marian or claim transfer from the MoE result. No Marian
GPU rerun. Reproduce with `PYTHONPATH=src:scripts python scripts/screen_marian_two_ready.py
WMT_STUDY`, using the [immutable prior receipts](evidence/marian-cache.sha256).
Registration `e574e63`; canonical JSON SHA-256
`9d1afda191453f743a742c53c5403a954a75e0420789c67cea9197c673137235`.
