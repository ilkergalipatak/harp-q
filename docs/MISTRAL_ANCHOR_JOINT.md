# Four cold-exact matrices in one live Mistral request

Registration before launch. On Windows/WSL2 physical RTX 4090 GPU 0,
use exactly layers 4, 14, 16 and 26 whose two-prefix file identities were
[previously verified](MISTRAL_ANCHOR_LAYER_PRICE.md). Run four existing
16-token prompts, batch 1, nine greedy predictions/eight true feedbacks.
Each prompt gets a fresh original and a fresh four-target process.
No new assets, prompts, restored KV from disk, tuning or timing panel.

Change only how those four down weights are supplied. Keep the model's
original unsplit native GPU expansion and linear operation. Read each
weight exactly once at its point of use, also for 16-token prefill.
Verify physical ownership: four independent catalog identities, 129
aligned direct reads/target/call incl. index, ≤30 MiB each; zero target
retention on host and GPU, common 512 KiB aligned staging, single
existing packed host and dense device scratch. No target gets credit
for hits from the original memory placement. Independently report native
storage/H2D, unchanged off-target traffic, guest process read counters,
owned RAM/GPU cache and sampled board. Slot savings are not board/RSS
savings. GPU KV always resident; hash-only validation.

Require all four actual activation and projection digests in order at
each step equal the fresh original; all raw 32k score vectors, complete
KV digests and generated IDs must equal the archived **unsplit** stock.
Fail on a wrong dependency, actual input token, tier, billed bytes,
or tensor identity. Any host high event vetoes clocks; retain failures
and distinguish functional checks from resource qualification. This
is four Q4_K targets in a mixed model, not a new whole-model codec.

## Result: exact computation at a substantial traffic cost

All eight fresh GPU-0 processes completed on WSL2. Four requests,
four projections × nine unsplit steps: **144/144** local input/output
pairs matched stock; all 36 full-vocabulary vectors, GPU KV digests
and greedy decisions matched the archived unsplit stock bit for bit.
The four framed targets issued 18,576 guest direct reads in 144
on-demand acquisitions, all at 31,338,496 B (116 KiB below cap).

| Per nine-prediction request | Stock | Uncached framed |
|---|---:|---:|
| Four-target guest aligned reads | 378 MiB | 1,075.921875 MiB |
| Four-target actual H2D | 630 MiB | 1,134 MiB |
| Other common reads / H2D | 6,156 / 8,959.5 MiB | identical |
| Owned packed GPU cache | 1,073,479,680 B | 1,007,419,392 B |
| Owned host cache | 400,490,496 B | 367,460,352 B |
| Sampled total board peak | 2,538 MiB | 2,446 MiB |

The stock tiers in layer order were GPU/GPU/host/transient. Removing
retention saved **63 MiB GPU and 31.5 MiB host owned cache**, but
multiplied target reads by **2.8464** and H2D by **1.8**. Framing is
not itself evidence that every token should evict its weights. Control
and candidate both triggered host memory.high (stock 939/305/0/0;
candidate 536/0/0/0). No latency or external efficiency claim.

Two negative receipts matter. In `anchor-joint.rQV2G6` the first
prefill succeeded but layer 26's native decode lookahead still claimed
the common buffer, conflicting with its new reader. Its model exit 1
is preserved. The fix selects a single source **before** asynchronous
submission. The new ledger binds the actual eight remaining loan
releases per decode (nine in stock). The rerun `anchor-routed.v5sZGT`
completed. Its initial auditor mistook the largest live extent for the
mapping length. Actual receipts show the unchanged **107,520,000 B
virtual host mapping** and 234,881,024 B device scratch in all eight
workers. The frame reader uses one extra 512 KiB aligned staging area;
entropy-decoder temporaries are not included in that figure. Mapping
length is not resident memory. Corrected offline audit of the same GPU
files, twice, in `anchor-joint-audit.1yNCgr`: SHA-256
`ca2be461386c633400b5a44ff7cd6c5304c764a29923f82f1a26dbbc4461f165`.
Run its `audit_joint_anchor.py` from the original model output leaf
in the registered environment. [Checked digest list](evidence/mistral-anchor-joint.sha256).
The [equal-placement comparison](MISTRAL_ANCHOR_MATCHED.md) isolates
layout from the large effect of removing cache residency.
