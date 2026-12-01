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

### Result: on-demand GPU operator and real missing-file fallbacks

On WSL2/ext4, RTX 4090 GPU 0 (driver 610.88; CUDA 12.9 build, SM89,
G++ 12, PyTorch 2.7.1+cu126), all 917,504 scalar comparisons passed:
16 full-size projection requests across the two gates, four activation
rows per request. Worst absolute output error 9.14e−7; worst nonzero-row
relative L2 2.16e−7 (rounded up). The FP64 reference expanded the real
packets separately. The service path used aligned O_DIRECT reads, verified
the bytes, copied compact bodies to pinned RAM and then GPU, and computed
without allocating a dense weight matrix. No clocks or full-model loss.

All eight real W8 fallback calls produced the bitwise output of the normal
available prefix. Missing table / W4 / W6 / W8 returned W4 / W2 / W4 / W6,
respectively. Across all cases, stages cost 559,677,440 file and 543,162,368
H2D bytes. The sidecar cost 4,096 file and 320 H2D bytes on the first use
of an available tail; cache hits needed neither. The cold missing-W6 view
read the sidecar before discovering the hole but uploaded **zero** table
bytes. Including that read, sidecars totaled 12,288 file and 640 H2D bytes.
Mac replayed the 16 ordered file-open lists, geometry, charges and fallback
output hashes. WSL evidence: `gate-scale-v1/table-operator-v1/run/out/verified.json`.

## Next: full Mistral W6 development test (registered before scoring)

Freeze all 32 MLP gate projections at W6 for three separate full-model
forwards: original HQRA scales/digits, calibrated W4 scales with ordinary
HQRA tails, and those same calibrated anchors with the single frozen HQGT
table. No new table fitting. Keep attention, up, MC1 down, the 59/448 live
up selector, activation dtype and accumulation operator identical. Require
224 ordered projections and identical stage-file bills. Account separately
for the candidate's one extra 4 KiB sidecar. This is **not** equal traffic
to a W4 run. Use the same FP32 dense-per-projection arithmetic across all
arms to isolate quantization from reduction order, not to measure deployment.

Use only `PROMPT_DEV`, the existing 64 x 65 development ID array; include
all 4,096 targets. Primary: candidate minus each W6 comparator in the
last 48 predictions of each window, paired whole-window one-sided 95%
bootstrap (PCG64 620476; 10,000 resamples). Both upper bounds must be
strictly below zero; both full-history mean deltas must be nonpositive.
Show prefill separately. Do not change gates or select W8 using this panel.
A pass warrants a matched-history check, **not** an external quality,
memory, or speed claim. No WMT or reserve files, no downloads.
Secondary only: display the already sealed resident llama.cpp Q4_K_M
losses on those exact IDs. Q4 is not a same-stage-byte W6 control and
cannot convert a failed primary comparison into a pass.

### Result: the W6 weight-space improvement did not transfer to language loss

All three full-model forwards completed in distinct 4 GiB/no-swap scopes
on WSL GPU 0. Each traversed 224 projections, including 32 W6 gates.
The scorer checked all 4,096 per-target losses against a second reduction;
3,072 suffix predictions were primary. Stage reads were **5,880,938,496
bytes per forward** in each arm (1,482,686,464 gate bytes), plus one
4,096-byte sidecar for HQGT. Those are oracle-forward file reads, **not
bytes per decode token**. The earlier W4 forward used 484,442,112 fewer
stage bytes.

| HQGT W6 minus comparator (relative PPL; lower is better) | First 16 | Last 48 | One-sided upper 95%, last 48 | Suffix windows improved |
|---|---:|---:|---:|---:|
| Original HQRA W6 | −0.160% | +0.170% | +0.337% | 29/64 |
| Same calibrated anchor, ordinary W6 | −0.151% | +0.110% | +0.409% | 31/64 |
| Resident llama.cpp Q4_K_M (secondary) | −4.832% | +0.263% | +0.972% | 27/64 |

Suffix PPL was 12.00485 (table), 11.98452 (original W6), 11.99162
(ordinary calibrated W6), and 11.97340 (Q4). **Neither registered W6
superiority comparison passed.** The favorable first-16 point estimates
do not override the suffix gate. Q4's upper bound was below +1% on this
development panel, not on an independent or matched-budget deployment.
The Mac replay separately reconstructed both decisions from exported
window means using scalar summation and percentile interpolation.
WSL: `gate-scale-v1/table-development-v1/{receipts.sha256,verified.json}`.

Do not advance this all-gates W6 table to external evaluation or choose
W8 on the same panel. Exploratory check of the sealed phase hashes:
every layer's ordered up-band selection tape differed for both phases
against both controls. A different hash does **not** count changed sets
or establish causation. Next useful diagnostic: on development inputs
alone, keep the W6 gate arithmetic and the up-band selection independently
switchable. Cross the two gate codecs with the same original/HQGT
selection tapes, compare all four on identical inputs, and count actual
set differences. This distinguishes an arithmetic effect from a changed
I/O decision without requesting more data.
