# Same-byte Mistral up-projection refinement: nested magnitude cells

Development-only preregistration. HQRA's W6 correction in units of the
stored scale is one of −1/2, −1/4, 0, +1/4. Test **one** alternative for
all 32 up projections only. Keep the RTN anchor, common learned channel
order, scales, stage sizes, alignment, all other tensors and quotas.
Within the clipped W4 cell [max(0,q−1/2),min(7,q+1/2)] split into four
equal bins for W6; split the selected bin into four for W8. Reconstruct
at the subcell center except at the two outermost global bins, which
reconstruct exactly 0 and 7. Clip the original magnitude before binning;
an internal boundary belongs to the upper bin. This is a uniform nested
scalar control, **not** a claim of inventing subcell quantization.

Use only the existing 64 × 64 development targets (WikiText train).
No external or held-out IDs, new weights, model downloads, timing or
confirmation sweep. First bind both source shards, all
32 original up matrices' four stage files, and CRC/digest/parent chains
for the alternative. Prove the W2/W4 bodies identical on every stripe,
all prefix reconstructions finite and the four aligned stage bills
identical for every projection. No new scales, tables, or codebooks.
The experimental namespace is distinct; never silently reinterpret HQRA.

Run four full 224-projection forwards on GPU 0: original fixed and
dynamic, then candidate fixed and dynamic. Require old development
losses and page hashes reproduced exactly. Require identical selected
pages for the fixed control, same selector and 59 eight-page bands per
token/layer for the natural dynamic route; its later choices may change.
Report both paired NLL changes, relative PPL, wins/ties/losses, aligned
reference read bills and affected layer selection hashes. On the 64
development windows use 10,000 paired bootstrap draws (PCG64 620472,
one-sided 95% upper). Advance only if both means improve, the natural
dynamic mean relative PPL improves at least 0.2% and its upper NLL
change is <0. Otherwise stop this candidate without opening external
data. Passing would warrant a preregistered external test, **not** a
serving, accuracy-noninferiority, or speed claim.

### Mechanism diagnostic, not a second promotion route

Before reading either candidate language result, additionally register a
complete weight-space accounting pass on both existing packs. Across
every original checkpoint weight of all 32 up projections, group by
absolute W4 anchor (0, 1–6, 7); report W6 and W8 squared reconstruction
error and signed error in magnitude for old and new, with counts and
per-layer totals. The diagnostics are not activation-weighted or a proxy
for the NLL gate, and cannot reopen it if it fails.

**Primary development result: do not promote.** Windows/WSL2 GPU 0,
4 GiB host cap, swap disabled, 64 WikiText-train windows, 4,096 targets.
Both baseline arms reproduced their previous loss vectors and all 32
rank receipts exactly. Each forward read 5,396,496,384 aligned logical
pack bytes in the dense reference worker (not a physical decode bill).
W2/W4 payloads were identical over all 3,584 up stripes, as were the
four aligned stage sizes. All 32 full candidate file chains were read
back; all four prefixes on the first stripe per matrix also matched
independent NumPy decoding on GPU.

| Selection | New minus old NLL (nat/target) | Relative PPL | One-sided 95% upper NLL | Window wins/ties/losses |
|---|---:|---:|---:|---:|
| Fixed: identical rows | +0.0012820 | +0.1283% | +0.0030132 | 28 / 0 / 36 |
| Natural dynamic: identical quota | −0.0027834 | −0.2780% | −0.0003984 | 32 / 0 / 32 |

The dynamic arm cleared its practical and statistical threshold, the
fixed arm failed its direction requirement. No external data opened.
This is not a latency benchmark or a general language-quality result.
For reproduction: `scripts/build_mistral_cells.py` (build offline),
`scripts/run_mistral_cells_wsl.sh` (one process per mode), then
`scripts/audit_mistral_cells.py` using the [sealed receipts](evidence/mistral-residual-cells.sha256).

**Full weight accounting.** MSE over all 1,879,048,192 original BF16 up
weights fell from 1.43820e−8 to 7.32403e−9 at W6 and from 4.19995e−9
to 4.45451e−10 at W8. The mean magnitude error (decoded minus original)
went from −4.0363e−5 to −6.1660e−7 at W6. Reductions in squared
reconstruction error by W4 anchor:

| Anchor | Weights | W6 reduction | W8 reduction |
|---|---:|---:|---:|
| 0 | 313,189,983 | 82.13% | 97.90% |
| 1–6 | 1,542,099,099 | 37.79% | 85.53% |
| 7 | 23,759,110 | 59.11% | 83.53% |
| All | 1,879,048,192 | 49.07% | 89.39% |

Run `scripts/measure_mistral_cell_distortion.py` against the two original
shards and both packs. Mac independently reaggregated all 32 sealed layer
tables and reproduced the full GPU language decision byte-for-byte; it
did not re-read the weights. The actual serving policy uses the W6 tail
on selected up rows, **not** the W8 up tail.

### Cross the representations with the two natural page schedules

The original development decision is negative (dynamic −0.278% relative
PPL, fixed +0.128%). No external panel or new tuning. A changed rank hash
alone does not prove changed physical pages or explain the dynamic gain.
Prospectively replay **the same** 4,096 development positions: capture each
representation's natural ranked 59-of-448 bands at all 32 layers. Require
both natural score vectors and all page receipts to equal the preceding
runs exactly. Count unordered set changes separately from order-only
differences, and count replacement bands over all 131,072 decisions.

On GPU 0, run both crossed full forwards: new weights on the old natural
tape, old weights on the new natural tape. Force the actual original-channel
mask (not just the reported plan); verify forced rank/extent receipts and
the same file bill. Do not force logits or hidden activations. Report
paired NLL contrasts of weight-only and route-only changes and their
interaction, each with paired window-bootstrap 95% intervals (10,000 draws,
PCG64 620473); average both possible orders to attribute the observed
total. This is an offline counterfactual using future/unavailable route
tapes, not an online policy, new promotion rule or external validation.

**Crossed result.** All four isolated GPU-0 jobs passed. Both natural
loss vectors and all per-layer receipts reproduced the first study.
Across 131,072 positions × layers, 4,206 rankings were identical,
51,723 (39.46%) changed order only, and 75,143 (57.33%) changed at
least one selected band. Only 93,850 of 7,733,248 selected band slots
(1.214%) were replaced: a large fraction of decisions changed, usually
by just one band. All 4,096 first-layer rankings were identical.

| Change (new minus old) | Mean NLL, nat/target | Paired two-sided 95% interval |
|---|---:|---:|
| Change weights, old dynamic pages fixed | −0.003001 | [−0.006352, −0.000323] |
| Change weights, new dynamic pages fixed | −0.003121 | [−0.006470, −0.000445] |
| Change pages, old weights fixed | +0.000338 | [+0.000016, +0.000663] |
| Change pages, new weights fixed | +0.000218 | [−0.000133, +0.000574] |
| Interaction | −0.000120 | [−0.000257, +0.000017] |
| Weights, averaged over both orders | −0.003061 | [−0.006413, −0.000384] |
| Pages, averaged over both orders | +0.000278 | [−0.000048, +0.000609] |
| Observed joint change | −0.002783 | [−0.006193, −0.000052] |

On these development windows, the dynamic gain survives on **either
frozen token-dependent schedule**. The changed schedule does not explain
the gain; its mean effect opposes it, with an interval including zero.
That is compatible with the *different*, globally fixed page policy
getting worse. Reproduce using `scripts/audit_mistral_cell_cross.py`,
the original study root and its `cross-v1` ledger. Do not use
counterfactual tapes at inference or promote on this secondary result.
