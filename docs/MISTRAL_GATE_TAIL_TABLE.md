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
