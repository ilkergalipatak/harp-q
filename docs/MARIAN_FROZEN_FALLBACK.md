# Zero-fit transfer: can Marian use the Mistral W4 missing-tail table?

Freeze before scoring. Only the common W4 parent is interchangeable:
group 128, binary16 scale=max(abs)/7, sign bit, 3-bit magnitude. Marian
stores transposed decoder fc2 and uses HQRA additive W6 refinement, not
MC1 W6 cells. Never use the Mistral W6 table for this experiment. Apply
the exact Mistral W4 table with no Marian fit, thresholds or routing
changes. For any selected band retain ordinary Marian W6 exactly.

On WSL CPU compare all six trained decoder fc2 matrices, all 6,291,456
coefficients (not a sample). Verify complete real W4+W6 packet chains,
sealed original/W4/W6 arrays, packed old/selected reconstruction and
an independent unrounded-input formula for the candidate's W4 values.
For each of eight possible selected input bands, use one full W6 band
and seven ordinary or corrected W4 bands. Require lower original-weight
squared error in **all 48** layer/selection cases and at least 5% lower
pooled SSE, weighting each possible band equally. Report all-W4 separately.
No translation text, benchmark labels or new downloads. No language or
speed conclusion from this gate. Granite group-32 W6/W8 has different
cells: do not use this table or rerun its closed centroid studies as
if they were new transfer evidence.

## Result: do not deploy the transferred table

All 6,291,456 original Marian decoder fc2 weights, their 288 authenticated
frames (6 layers × 16 stripes × 3 stages), W4/W6 oracle arrays and
independent W4 interpretation passed. WSL CPU, 1 GiB/no swap, peak
144,506,880 B. No GPU or translation run. Pooled error fell **4.726%**,
below the 5% gate; only **32/48** layer/band placements improved.
For all-W4, without any selected band, SSE fell 4.807%. With one
selected W6 band, per-layer pooled changes (zero-based decoder index):

| Decoder fc2 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Weight SSE change | −9.12% | **+16.50%** | **+13.65%** | −12.44% | −19.35% | −15.13% |

Individual placements ranged from −19.49% to +20.60%. Identical cell
encoding did not make the estimated conditional magnitudes transferable.
Do not selectively enable the four favorable layers and call it a
predeclared success; do not spend translation-test examples scoring this
failed zero-fit variant. A different candidate would fit on Marian weights
only, validate without sharing scale groups across fit/test, and freeze
its table before any translation evaluation. Weight SSE is not chrF or
target NLL. For MoE, the [separate model-specific Granite calibration](GRANITE_W6_CENTROIDS.md)
already found improvement vs midpoint on only one of two panels.

Recovery on WSL under `classic-marian.wPmFHU/six-fc2/frozen-mistral-parent-v1`:
[`worker.tgz`, raw and verified SHA-256](evidence/marian-frozen-fallback.sha256).
Use `scripts/check_marian_frozen_fallback.py worker SEAL ORACLE PACK TABLE
CRC OUT_JSON` in a 1 GiB CPU-only scope, mounting only the three source
stages, corresponding original/W4/W6 oracles, seal and frozen table.
The reducer `scripts/check_marian_frozen_fallback.py audit RAW RAW_SHA`
rebuilds each of the 48 combinations independently from band totals.
Mac reproduced WSL's report byte-identically without exporting weights.
