# Marian-specific W4 reconstruction of missing decoder bands

This is a new candidate after the failed Mistral table transfer. Six
decoder fc2 layers, eight magnitude codes per layer. Keep original
signed scale groups of 128, ordinary stored weights and ordinary W6
on whichever band is actually selected. Fit one FP16 value per layer
and W4 code by minimizing scale-weighted squared error in its original
W4 cell. Fit only even-numbered transposed input rows, hold out odd rows.
The four complete scale groups in a row always go to the same split;
each of eight possible input bands has the same fit/test count. No
tokens, translation labels or language rankings in the fit. Six
tables total 96 bytes, one 4 KiB aligned auxiliary artifact. Keep the
same half-fit table after scoring; no refit or picking favorable layers.

Before running: require all 48 possible layer/selected-band cases to
improve held-out weight SSE, pooled reduction ≥5%. Independently
reconstruct the table from fit-only sufficient statistics and check
against direct held-out errors. This is a post-zero-fit development
test, not new independent model data.

Only on this pass, use the original (previously reported) WMT24++ EN-DE
256-segment, 170-document *development* panel, not the segment-disjoint
replication or new data. Four frozen dense GPU teacher-forced controls:
ordinary dynamic, corrected dynamic, ordinary fixed and corrected fixed.
Keep all six original fixed band IDs, or rank by the original activation
energy for dynamic. Require ordinary to reproduce the two archived
controls. Primary: corrected dynamic vs ordinary dynamic, upper one-sided
paired document-bootstrap NLL difference <0. Also require corrected
dynamic vs corrected fixed to pass the same bound, not only a comparison
to a weaker uncorrected baseline. All target tokens incl. EOS, same
registered 5,000 draws/seed as the previous WMT teacher study. Report
corrected fixed vs ordinary fixed descriptively. A pass qualifies a
separate real-streamed/greedy generation test; a fail is retained.
Teacher scores never establish chrF, free translation quality or speed.

## Weight holdout result

On the Windows host's WSL2 CPU, with no CUDA device exposed, no text
mounted and a 1 GiB/no-swap worker, the frozen Marian-specific table
reduced held-out squared error in **48/48** layer/band cases. The pooled
reduction was **13.3441%**; the individual reductions ranged from 7.4328%
to 19.2756%. The fit and test halves each contained 3,145,728 values.
Ordinary W6 was used for the one selected band in both comparisons;
with no W6 band the W4-only reduction was 13.5714%. The six layer results
in decoder order were −12.836%, −10.106%, −8.963%, −13.761%, −19.100%,
−14.930%. This differs from applying the Mistral table unchanged, which
failed the same all-cases criterion. Mac reproduced the WSL audit exactly
from the fit statistics, independent held-out direct errors and binary
table. This is a weight result, not a translation quality claim.

WSL recovery: `six-fc2/local-parent-v1`, under the existing Marian study.
Run `scripts/fit_marian_local_parent.py audit FIT_DIR RAW_SHA` using
raw SHA `6e2650350fcdc7c7d7f39d244b0baa7dbf3abea1d8e64995a68650ef35d85640`;
auxiliary table SHA `f7215efafb1bdfbce9bf262fd4824c277c1a74bb562148ac9dbdb0dd32020cec`.

## Full development teacher result: calibration helps; joint gate fails

WSL2/ext4, RTX 4090 GPU 0, driver 610.88. Four batch-one, deterministic,
TF32-off causal evaluations in independent 4 GiB/no-swap scopes. The
same 256 segments/170 documents/18,215 targets in every arm. Both
ordinary score files matched their archived SHA-256 byte for byte.
The selected band's W6 weights were unchanged; the correction was
applied only to the remaining seven bands in each decoder fc2.

| Reconstruction | Dynamic NLL | Fixed-band NLL |
|---|---:|---:|
| Ordinary | 1.561296 | 1.563017 |
| Locally calibrated | **1.556484** | 1.556927 |

Lower NLL is better. Corrected dynamic vs ordinary dynamic: −0.004812
nat/target (one-sided upper 95% −0.003765; relative PPL −0.480%;
174/256 sentence wins). Corrected fixed vs ordinary fixed: −0.006090
(upper −0.005097; relative PPL −0.607%). Corrected dynamic vs **corrected
fixed**: −0.000443 (upper **+0.000523**, 127/256 wins). The first primary
comparison passed, the second did not. This is not evidence of equality
either. No advancement to free translation, no new dataset or replication
panel, and no runtime default change.

Exploratory after the decision: pair each document's
`(local dynamic − local fixed) − (ordinary dynamic − ordinary fixed)`
using the original target-token denominator and bootstrap. The dynamic
advantage shrank by 0.001278 nat/target (central 90% percentile interval
+0.000452 to +0.002158). This interaction does not change the registered
decision; it explains why a better W4 parent is not by itself evidence
for dynamic selection.

Recovery: `local-parent-v1/teacher-v1`, source `7caef28`. Run
`scripts/audit_marian_local_teacher.py audit ROOT WITNESS_SHA FOUR_RECEIPT_SHAS`
in ordinary-dynamic, ordinary-static, local-dynamic, local-static order.
Mac recomputed the byte-identical WSL decision from all target loss rows
and the sealed text-free segment/document/length witness.
[Fit and language evidence hashes](evidence/marian-local-parent.sha256).

### Separate offline question: is band-dependent precision gain worth measuring?

Do not reopen the failed translation candidate or use another language
panel. On the same audited odd-row weights only, ask whether band-dependent
weight-error reduction could possibly improve a **diagonal isotropic**
local-error proxy over selecting the largest activation energy. In band
`b`, let `L[b]` and `H[b]` be local W4 and selected W6 squared errors;
all bands have equal size. With nonnegative activation energies `e[b]`,
the proxy after selecting band `i` is `sum(e*L)-e[i]*(L[i]-H[i])`.
This neglects within-band anisotropy and all cross terms; do not interpret
it as exact fc2 output error or language loss.

Before computing: maximize the relative decrease over *any* energies
and report all six layer bounds. If none can reach 5% relative local
proxy improvement, rule out this narrow selector as a 5% mechanism.
Otherwise it is worth checking actual activations on existing development
inputs before any new language experiment. An optimistic bound is not
a recommendation to deploy or to fit selection coefficients on odd rows.

The exact proxy ceilings are 11.60%, 6.43%, 15.47%, 21.73%, 9.90% and
10.03% by layer. Normalize the energy winner to 1: for challenger j
and positive improvement the ratio increases with its energy up to 1,
and other energies only increase the denominator. Thus the supremum is
the largest positive (gain[j]−gain[i])/(H[i]+L[j]). This depends on
near ties; it does not give the frequency of useful changes.

**Next fixed check before opening the activation results:** use all 101
positions from the already sealed ordinary-dynamic replay of the 12
authored sentences, six layers. Fit one nonnegative gain per band from
the *even* input rows of its calibrated W4 and ordinary W6 weight errors.
Rank by current band energy times that coefficient; no next token or
counterfactual output in the proposed selector. Compare against greatest
energy, the original four-calibration-sentence fixed bands and the offline
best of all eight choices. Score exact FP64 squared error of each fc2
output against original weights at the same activation, including all
cross terms. Preserve the calibrated W4 on the seven unselected bands;
the selected band uses ordinary W6. Check the archived uncalibrated
outputs independently. Before a new language run require ≥5% oracle
reduction vs energy, ≥25% recovery of that gap by the proxy, ≥8/12
sentence wins vs energy and pooled improvement vs fixed. This is a
counterfactual on the *old* trajectory, not a corrected model rollout.

**Result: do not promote this selector.** A CPU-only WSL replay, 1 GiB
host cap, no GPU device, using the authenticated earlier GPU inputs.
The model/outputs were not regenerated. On 606 layer-position choices
the oracle disagreed with energy on 206, but total squared error fell
only **0.669%** (10,703.46 → 10,631.89). The fitted proxy changed 56
choices and **raised** squared error 1.651% to 10,880.22. It beat fixed
(11,369.87), but won against energy on only 1/12 sentences and recovered
−246.99% of the available gap. No new WMT language or timing run for
this proxy. Do not interpret these squared errors as translation quality.
Replay `scripts/screen_marian_choice.py replay RAW_JSON RAW_SHA`; local
weight proxy bound: `scripts/fit_marian_local_parent.py gain-screen FIT_DIR
FIT_RAW_SHA`. Source `8fa656b`, [seals](evidence/rank-budget-marian-choice.sha256).
