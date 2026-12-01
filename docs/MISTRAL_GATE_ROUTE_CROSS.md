# Does the W6 gate change language loss through arithmetic or packet selection?

Development diagnosis of the [failed all-gate W6 comparison](MISTRAL_GATE_TAIL_TABLE.md).
Before capturing tapes: use only the sealed 64 x 65 PROMPT_DEV inputs and
the three preceding GPU 0 W6 model artifacts. No model or data downloads;
no WMT, no hidden reserve, no new precision sweep. Do not promote a forced
route as a serving policy.

Each cell names the gate **arithmetic first** and the 59-of-448 up-band
**tape second**. For each comparator (original W6 and calibrated-anchor
ordinary W6), run the 2 x 2 cross with HQGT. The table/table cell is shared:
seven isolated full-model forwards. Re-capture the three natural routes
only to obtain the actual band IDs absent from the earlier hashes. Require
all 4,096 target losses and every layer/phase selection record to reproduce
the corresponding archived diagonal exactly. A crossed cell must consume
the donor's actual ordered band IDs, not merely a matching count or the
recipient's live ranks. Model weights, IDs, downstream computation and
maps otherwise remain unchanged. All seven cells must retain the original
224 projection calls and W6 stage bill. These dense quality-oracle reads
are not token-by-token SSD reads or latency measurements.

Score positions 17–64 primarily and 1–16 separately. For comparator C and
table T, let A=CC, B=TC, C'=CT, D=TT (mean target NLL per window).
Arithmetic at the two fixed tapes is B−A and D−C'; selection at the two
fixed codecs is C'−A and D−B. Report each, their symmetric averages and
the interaction D−B−C'+A. Averages add to D−A in **NLL**, not percentage
PPL. Paired 95% percentile intervals resample 64 whole windows, PCG64
620473, 10,000 draws. For a larger *signed contribution to degradation*,
require the interval of arithmetic-average minus selection-average (B−C')
to exclude zero; label a common explanation only if both comparator
crosses agree. Intervals describe this development panel, not an independent
population. A null or mixed answer is a result.

For each natural pair count exact ordered equality, same set/different
order, different set, and how many of the 59 bands must be replaced.
Report per phase across all 32 layers, 64 windows, 64 positions. No
interpretation of a rank-only change as extra I/O. Frozen maps associate
each band with 32 unique up channels/eight residual pages.

## Separate headroom diagnostic (before seeing crossed losses)

Fix the entire original W6 donor tape. On the same inputs run one more
full-model forward, replacing **only** the 32 MLP gate outputs with
FP32 matmul on the authenticated checkpoint's BF16 gates. Use that actual
output in the MLP product as well as its internal SiLU state. Compare
against the original/original cell, not against an independently routed
model. Also compute ordinary W6 gate projections at these exact changing
hidden states and accumulate squared output error vs BF16 separately for
the first 16 and last 48 positions. Count diagnostic W6 reads and the
additional BF16 tensor payload separately. This is deliberately not an
equal-byte deployment, a full BF16 model or a guaranteed performance
upper bound for quantized downstream layers. No new fitting.

Primary diagnostic: suffix BF16-minus-original NLL, 95% paired-window
interval (PCG64 620473, 10,000 resamples); below zero across the interval
indicates recoverable loss under this fixed tape. Above zero indicates
harm under that intervention; otherwise unresolved. Report first 16
separately and do not use either sign to reverse the failed W6 gate.

## Cross result: frequent small changes, no resolved dominant mechanism

WSL2/ext4, RTX 4090 GPU 0, Mistral-7B-v0.1. Seven fresh 4 GiB/no-swap
workers on one boot. No substitutions. All 12,288 diagonal target losses
and all natural ordered tapes reproduced the three prior records exactly.
The four crossed cells matched the donor selection and phase hashes at
every layer. Each forward read 5,880,938,496 logical stage bytes; HQGT
also read its one 4,096-byte sidecar. These are not seven independent
quality panels and not a physical deployment clock.

Suffix effects (milli-nats/target, positive = greater loss for HQGT;
paired two-sided 95% intervals). The last column tests dominance directly.

| Control | Arithmetic, averaged over both tapes | Selection, averaged over both codecs | Interaction | Arithmetic − selection |
|---|---:|---:|---:|---:|
| Original W6 | +1.428 [−0.501, +3.346] | +0.266 [−0.203, +0.742] | +0.030 [−0.040, +0.124] | +1.162 [−0.869, +3.145] |
| Same-anchor ordinary W6 | +0.701 [−2.965, +4.232] | +0.401 [−0.210, +1.053] | −0.034 [−0.125, +0.060] | +0.301 [−3.539, +3.935] |

The two average effects sum to the previously observed +1.694 and +1.102
milli-nats. In the first 16 positions, arithmetic/selection were
−2.089/+0.485 and −2.122/+0.610 respectively; both dominance intervals
also included zero. Do not assign a definitive percentage of the loss to
either part. Mac independently reproduced every phase/effect interval from
the window means, using bootstrap multiplicities instead of indexed draws.

| Natural pair (suffix only) | Layer/positions with different sets | Same set, order only | Replacements out of 5,799,936 selected bands |
|---|---:|---:|---:|
| Original vs HQGT | 83,286 / 98,304 (84.72%) | 15,018 | 141,809 (2.45%) |
| Same-anchor vs HQGT | 90,369 / 98,304 (91.93%) | 7,935 | 191,577 (3.30%) |

No suffix row was identical in the exact ranked order. Frequent set
changes usually exchange few bands: 1.44/1.95 on average per layer/position,
out of 59. Independent physical-address searches reproduced all set-count
histograms. In an exploratory rank check, 135,702/141,809 and
175,417/191,577 removed control bands came from ranks 52–59 of the donor
control. That identifies near-cutoff sensitivity, **not** additional SSD
traffic or the causal effect of those ranks on NLL.

Reproduction: run `scripts/run_gate_route_cross_wsl.sh` in an **attached**
WSL session. The first detached launch timed out in Windows GPU admission
before producing a score or tape. Its directory is retained; all seven
qualified cells are in `gate-scale-v1/table-development-v1/route-cross-v1/attached`.
Use `scripts/audit_gate_route_cross.py` on the raw cells and
`scripts/replay_gate_route_cross.py VERIFIED SHA256` for the portable
arithmetic check. [Pinned sources and receipts](evidence/mistral-gate-route-cross.sha256).

## Fixed requests: restoring all 32 BF16 gates did not recover suffix quality

An eighth full-model worker consumed the original W6 tape, including the
same 59 requested up bands at each layer/position. Only the values used
for the 32 gate projections came from the BF16 checkpoint. All 224 ordered
projections and the donor requests were verified. Relative PPL below is
BF16 gates versus original W6 gates; positive means worse.

| Phase | Targets | Relative PPL (paired two-sided 95% interval) | Windows with lower BF16 loss |
|---|---:|---:|---:|
| First 16 | 1,024 | −0.220% [−0.735%, +0.311%] | 37/64 |
| Last 48 (primary) | 3,072 | +0.213% [+0.030%, +0.397%] | 28/64 |

W6 gate preactivation relative L2 against BF16, evaluated on the same
intervened hidden states, was 0.0260 / 0.0250 (first 16 / last 48).
The original 5,880,938,496 stage bytes per oracle forward were retained
for the diagnostic, with an **additional** 3,758,096,384 logical BF16
tensor bytes. This is neither a matched-byte deployment nor an SSD clock.
The independent Mac replay reproduced both window-paired intervals; use
`scripts/replay_gate_route_cross.py VERIFIED SHA256 --headroom` on the
pinned `bf16-fixed-original/verified.json`.

Decision: stop tuning these gate tables for language on this panel.
Restoring gate fidelity alone did not rescue this fixed selection in an
otherwise quantized stack. This does not establish why BF16 hurt, or
that BF16 hurts in other models. Next compare the quality bought by
optional up vs down residual packets on existing **calibration** inputs
outside these development windows. Match SSD and H2D byte budgets before
advancing a candidate to a full-model test; leave the reserve unopened.
