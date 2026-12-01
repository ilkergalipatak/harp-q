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
