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
