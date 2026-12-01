# Missing-tail reconstruction, same requested leaves

Freeze before measuring weights or target losses. The [headroom
experiment](MISTRAL_DOWN_FIXED_HEADROOM.md) localized a suffix loss to
omitted down tails. The [quad layout](MISTRAL_DOWN_QUAD_LAYOUT.md) did
not demonstrate an equal-byte gain. Here change only the value used when
the optional residual is absent, not the leaf identity policy or a single
stored weight. The present parent already contains sign even when its
decoded magnitude is zero.

Fit two shared unsigned-magnitude tables on **even-numbered down layers
only**, one for W4 parents (8 codes), one for W6 parents (32). For each
parent code estimate sum(scale × signed-target-magnitude) / sum(scale²),
project to that code's magnitude interval and round to FP16. Fit no
activation/target labels. In each 128-row stripe, sample every 16th
output row starting at (layer + stripe index) mod 16, all input columns;
authenticate full parent files and both BF16 source shards. Use FP64
sufficient statistics. Validation: every odd held-out layer must reduce
its sampled BF16 parent-weight SSE. Pooled improvement must be at least
5% for W4 and 1% for W6. Do not refit after validation or open
language scores if this fails. This is sampled weight fidelity, not
quality on a missing-packet workload.

If passed, use the same even-only table on all 32 layers; isolated
Windows/WSL2 GPU 0 workers, original center optimizer (W6 gates, W8
attention, natural up 59/448, down 112/224). Keep each selected weight
at the original upper value; add the parent correction *only* to omitted
columns. Selected-packet computation never needs checkpoint BF16. No
other prefix changes. The two tables total 80 bytes, one 4096-byte
aligned resident object; charge an equal identity object in the control
and disclose overhead versus the unmodified engine. Unchanged dense
oracle stage bill per batch, not measured file or pinned-device traffic.

Compare on qlang train fit only (32 × 65 IDs), with intervals disjoint
from qgroup, qswap, qleaf, qpredict and PROMPT_DEV. No publication reserve
or new downloads. Primary: relative PPL on positions 17–64, paired 95%
two-sided whole-window bootstrap, 10,000 PCG64 draws, seed 620482. Pass
only with interval wholly below zero and identity/control arithmetic and
projection witnesses passing. First 16 descriptive. A pass qualifies a
separate deployment/transfer check; no claims about SSD latency or
external superiority from this study.
