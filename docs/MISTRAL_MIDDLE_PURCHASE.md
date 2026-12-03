# Can a paid prefix identify which Mistral middle packets to buy?

Mechanism screen registered before opening component lengths or scores for
this allocation. Use only the existing 448-group census and the 32 archived
2,048-position development activation tensors. No new dataset, model, text,
language evaluation, or latency clock. WSL2 GPU 0; keep the existing
four-high/five-low, 210 MiB then zero native slot schedule. High calls
retain the original hybrid endpoint. On low calls, in each even layer buy
all middles, seven of fourteen terminals; in each odd layer buy all parents,
seven of fourteen middles. No orphan stage. All unchanged weights and
original source-index debits stay charged. Report minimum and maximum total
request bytes across *all* masks at these quotas against stock and the
best whole-group static high-endpoint cache; not new physical I/O counts.

First GPU pass: on each actual layer input compute the squared L2 norm of
each 1,024-channel FFN group after SiLU(gate) times up. Use ONLY the paid
prefix: protected middle on even layers, HQRPAIR1 parent on odd layers
(use the previously stored per-layer/role four centers). Read the actual
parent range alone on odd groups and parent plus authenticated middle on
even groups; no original GGUF, terminal, static bank or odd middle access
by this pass. Stable descending score, lowest group ID for ties. Seal
choices before the second process is admitted. One input per choice:
this models width-one decode, not separate physical reads per position
of a batched prefill.

Second GPU pass: see the actual next stage and compute per-position,
per-group squared product difference from the high endpoint, without
using targets or changing the frozen choices. Groups have disjoint output
channels, so SSEs add **before the down projection**. Use first 1,024
positions for a strong fixed comparator: retain seven groups/layer with
largest mean *actual error* if omitted, then freeze. Last 1,024 evaluate
that comparator, paid-score selection, an equal-count alternating layout,
and a privileged per-position best seven (diagnostic, not deployable).
Also report the prior all-middle low operating point, which does not buy
the same mix. Verify low/high numerical decoding against native fields
on real source stripes. Quantify bytes at the real masks separately from
this local numerical error.

A useful selector must cut held product SSE by at least 5% versus the
fitted static choice, in **both** halves of the held positions, without
being worse in either layer parity pooled. This is a local development
screen; it does not certify language quality. A 5% whole-weight saving
against stock AND optimized static high is necessary, not sufficient:
the static policy may store stand-alone low endpoints too. Price a
fixed-mask dual-version control with a charged extra index and reported
extra storage, same high-window cache. Separate a preknown fixed mask
from an oracle that tells a flat reader the dynamic mask for free.
No comparative GPU clock or cross-family promotion on this screen alone.

## Result on WSL2 GPU 0

Real Mistral-7B-v0.1, RTX 4090, driver 610.88, deterministic FP32, TF32
off. The policy read 448 parents, 224 even middles, **no terminals or odd
middles**. A separate examiner read 448/448/224, reproduced all paid
energies, and passed 128 native-stripe endpoint checks. Fit: first 1,024
teacher inputs; development assessment: next 1,024. No timing.

| Seven upgrades in each of 32 layers | Held squared product error, summed |
|---|---:|
| Fixed alternating groups | 522,426 |
| Fixed seven chosen by fit error | 476,291 |
| Seven chosen by this input's paid energy | 435,615 |
| Privileged best seven on this input | 401,142 |

Dynamic vs fitted: **8.54% lower**, 7.67% and 9.44% in the two halves;
5.23% even / 8.92% odd. The mask changed on 32,751/32,768 layer-inputs
relative to fixed. Every possible mask at these quotas bills exactly
**21,046,247,424 B** per nine-forward request, 9.42% below stock and 5.29%
below optimized constant-high flat. Fixed seven with stand-alone variants
bills 21,061,533,696 B with 656,478,208 B extra on disk (includes index).
These are charged serialized lengths, not physical throughput.

The old all-middle low route bills 21,110,472,704 B with SSE only 99,574.
Seven per layer is a material restriction: [removing it at the same byte
budget](MISTRAL_MIDDLE_RATE_CONTROL.md) reverses the win above. See the
[physical read witness](MISTRAL_MIDDLE_DEMAND.md) and the [full-model
language comparison](MISTRAL_MIDDLE_LANGUAGE.md).

WSL `gate-transport.wJ5azr/middle-live.0ta7Ba`; [ledger](evidence/mistral-middle-purchase.sha256)
relative to its parent. Pins include pre-result protocols, staged code,
private arrays and receipts. The initial setup lacked historical Python
module aliases; no scores admitted from it. The final worker uses the
digit decoder in `support.sha256`. With the ledger's `POLICY_PIN` and
`ERROR_PIN`, replay `"$py" audit_middle_purchase.py | cmp - summary.json`.
