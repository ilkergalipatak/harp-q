# Can a small conditional tail table keep W4 and restore higher prefixes?

One CPU-only, weight-only follow-up to the [signed-digit reach bound](MISTRAL_GATE_REACH.md).
It is not an arm of the ongoing document screen. No language data, model
scores, GPU or downloads. No change to serving code or the released HQRA
interpretation. Hierarchical scalar codebooks themselves are not a novelty claim.

Keep both existing calibrated W4 bodies (sign, 3-bit magnitude anchor and
FP16 scale) unchanged. Condition new tail levels on the 8-valued anchor.
One shared table has four W6 reproduction values per anchor and four W8
values per W6 branch, stored as 160 little-endian FP16 values (320 bytes).
Nearest-center encoding at both stages; lower-index ties. Reconstruct in
FP32 using stored scale, sign and table value. A future framed pack must
charge the table and its integrity/alignment and H2D cost; this experiment
does not demonstrate a storage, speed or language win. Never use new
digits with the old HQRA decoder.

Fit only on even-indexed Mistral gate layers (0,2,...,30); evaluate once on
all odd layers (1,3,...,31). Weight the normalized-magnitude histogram by
scale squared, since the objective is BF16-space SSE, not normalized MSE.
Round normalized magnitude to a 1/512-wide histogram grid in [0,32] and
reject overflow; use exact within-bin first moments. Ignore zero-scale
groups at fit (their reconstruction is fixed). Use four weighted-quantile
seeds (midpoints), 24 deterministic Lloyd updates, keeping empty centers
at their prior value. Round parents to FP16 before assigning training
bins to children. For empty branches repeat the parent. During evaluation
use actual weights rather than histogram midpoints. No parameter sweep.

Advance only if W6 and W8 each have lower aggregate held-out weight SSE
than original HQRA, with both no worse in at least 12 of 16 odd layers.
Also reproduce the original fitted packet SSE per scored layer. Check that
the 2-bit W6 and W8 labels can be packed and unpacked and that W8 is only
decoded under its own W6 parent. An empirical pass invites a versioned
operator experiment, not an inference quality, Pareto or novelty claim.

## Result on the 16 layers not used to fit the table

The shared 320-byte table passed the registered **weight-only** gate.
Both tail depths beat their original SSE in all 16 odd-indexed gates
(939,524,096 BF16 weights). The table was sealed after fitting the other
16 layers and before evaluating these. Both lower-stage bodies were reused.

| Squared weight error vs BF16, summed across held-out gates | W6 | W8 |
|---|---:|---:|
| Original HQRA scales and tails | 16.858898 | 4.922388 |
| Calibrated W4 anchor with ordinary HQRA tails | 23.482698 | 13.446783 |
| Same calibrated anchor with the shared conditional table | **6.840048** | **0.444138** |

This is 59.43% / 90.98% less SSE than original HQRA at W6 / W8; the
improvement versus the calibrated pack's own tails is 70.87% / 96.70%.
The compact layer totals were independently recomputed on Mac. Other
layers of one model are not other models or language-test documents.
This alternative has exactly the previous W4 predictions at W4; it
cannot reverse the [negative calibration decision](MISTRAL_DOCUMENT_RESERVE.md#result-q4-tolerance-passes-calibration-superiority-does-not).
All [evidence pins](evidence/mistral-gate-reach.sha256) are relative to
`deployment32-v1`. We did not measure CUDA output or throughput here.

## Next operator qualification, fixed before running it

Keep the ordinary base and W4 frames byte-identical; give the optional
tail frames a distinct table-bound identity and a versioned manifest.
The 320-byte table must be integrity-checked, 4 KiB framed and charged
separately for a cold transfer (a warm hit is not another SSD read).
Do not silently reinterpret original HQRA tails. Qualify fallback when
the table or an intermediate stage is absent; corruption is not absence.
First operator witnesses: gates 1 and 31, all four depths, a zero row,
a signed impulse and seeded nonzero rows, plus missing-table and
missing-stage W8 requests. Verify O_DIRECT → pinned → device, the actual
files/bytes opened and fused FP32 output against a separately expanded
FP64 reference (rtol 2e−5, atol 3e−5; nonzero-row relative L2 ≤1e−5).
No WMT documents or published language scores belong in this qualification.

### Completed: two full-size, disk-backed operator inputs

On WSL, built the complete layer 1 and 31 gate files from the pinned
BF16 shards. The W2 and W4 frames are byte-identical to their calibrated
predecessors; the two higher frames bind the table and their parent chain.
A separate CPU readback verified every file SHA, unpacked the stored
digits independently and compared the actual reconstructed weights with
BF16. W6/W8 SSE reproduced the sealed held-out results to relative
tolerance 1e−11: 0.393531 / 0.025570 for layer 1, and
0.490919 / 0.031799 for layer 31. That covers 117,440,512 weights;
the ordinary HQRA reader rejected all 448 incompatible upper frames.
The compact receipt, manifest and 4 KiB sidecar are [hash-pinned](evidence/mistral-gate-reach.sha256).
This qualifies the wire inputs, **not** the table-aware GPU operator,
runtime fallback, or model quality.
